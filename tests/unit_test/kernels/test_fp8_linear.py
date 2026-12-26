# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn as nn

from sglang_omni.platforms import current_platform

if (
    not torch.cuda.is_available()
    or not current_platform.is_cuda()
    or torch.cuda.get_device_capability()[0] != 12
):
    pytest.skip("FP8 linear kernels need NVIDIA SM120", allow_module_level=True)
else:
    pass

# note (emre570): the kernel modules import CuTe DSL, so they load only after the platform skip.
from sglang_omni.kernels import fp8_linear  # noqa: E402
from sglang_omni.kernels.fp8_linear import (  # noqa: E402
    install_fp8_linears,
    is_fp8_supported,
    set_fp8_weight,
)

pytestmark = pytest.mark.accelerator

# (N, K): the four decoder linears of Qwen3-ASR-1.7B and of Higgs TTS 4B, the TP4 lm_head shard, and N smaller than one tile
SHAPES = [
    (4096, 2048),
    (2048, 2048),
    (12288, 2048),
    (2048, 6144),
    (6144, 2560),
    (2560, 4096),
    (19456, 2560),
    (2560, 9728),
    (37984, 2048),
    (40, 2048),
]
# Weight-only rows (<= 64) and W8A8 rows (> 64), with partial M tiles
ROW_COUNTS = [1, 7, 16, 33, 64, 65, 300, 1100]
# Worst measured max-error ratio over these cases: 0.0034 weight-only, 0.0295 W8A8
WEIGHT_ONLY_TOLERANCE = 1e-2
W8A8_TOLERANCE = 5e-2


def dequantized_reference(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    weight = module.weight.float() * module.weight_scale
    return x.float() @ weight.t()


@pytest.mark.parametrize("shape", SHAPES)
def test_fp8_linear_matches_dequantized_weight(shape: tuple[int, int]) -> None:
    """Every output column is written, also when N does not fill the last N tile."""
    N, K = shape
    torch.manual_seed(0)
    module = nn.Module()
    set_fp8_weight(
        module, torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    )

    for M in ROW_COUNTS:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y = module.quant_method.apply(module, x)
        reference = dequantized_reference(x, module)
        assert y.shape == (M, N)
        assert y.dtype == torch.bfloat16
        error_ratio = (
            (y.float() - reference).abs().amax() / reference.abs().amax()
        ).item()
        if M <= 64:
            assert error_ratio < WEIGHT_ONLY_TOLERANCE, (M, error_ratio)
        else:
            assert error_ratio < W8A8_TOLERANCE, (M, error_ratio)


@pytest.mark.parametrize(
    "dtype, shape, expected",
    [
        (torch.bfloat16, (2048, 2048), True),
        (torch.float16, (2048, 2048), False),
        (torch.bfloat16, (2048, 2080), False),
    ],
)
def test_is_fp8_supported(
    dtype: torch.dtype, shape: tuple[int, int], expected: bool
) -> None:
    """FP16 weights and K that does not fill the K tiles keep the original linear."""
    weight = torch.empty(shape, device="cuda", dtype=dtype)
    assert is_fp8_supported(weight) == expected


def test_fp8_linear_keeps_leading_dims_and_bias() -> None:
    N, K = 2048, 2048
    module = nn.Module()
    set_fp8_weight(
        module, torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    )
    x = torch.randn(2, 5, K, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16)

    y = module.quant_method.apply(module, x, bias)
    y_no_bias = module.quant_method.apply(module, x)

    assert y.shape == (2, 5, N)
    torch.testing.assert_close(y, y_no_bias + bias, rtol=1e-2, atol=1e-2)


def test_fp8_linear_empty_batch() -> None:
    module = nn.Module()
    set_fp8_weight(module, torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16))
    y = module.quant_method.apply(
        module, torch.empty(0, 2048, device="cuda", dtype=torch.bfloat16)
    )
    assert y.shape == (0, 2048)


@pytest.mark.parametrize("rows", [1, 16, 64])
def test_fp8_linear_compiles_to_its_eager_output(rows: int) -> None:
    """Higgs TTS compiles its decode step, and fullgraph fails when the kernel breaks the graph."""
    module = nn.Module()
    set_fp8_weight(
        module, torch.randn(2560, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    )

    def step(x: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(module.quant_method.apply(module, x * 1.5))

    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = step(x)
        output = torch.compile(step, fullgraph=True, dynamic=False)(x)
    assert torch.equal(output, expected)


def test_install_keeps_an_unused_lm_head() -> None:
    """Higgs TTS never reads the text lm_head, so an FP8 copy would only take memory."""
    language_model = nn.Module()
    language_model.lm_head = nn.Linear(
        2048, 4096, bias=False, device="cuda", dtype=torch.bfloat16
    )
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.dual_gemm = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(
        2048, 12288, bias=False, device="cuda", dtype=torch.bfloat16
    )
    language_model.model = nn.Module()
    language_model.model.layers = nn.ModuleList([layer])

    assert install_fp8_linears(language_model, is_lm_head_used=False) == 1
    assert language_model.lm_head.weight.dtype == torch.bfloat16
    assert layer.mlp.gate_up_proj.weight.dtype == torch.float8_e4m3fn


def test_install_keeps_an_offloaded_decoder() -> None:
    """With cpu_offload_gb some layers stay on the host, and the kernels need every weight on the GPU."""
    language_model = nn.Module()
    language_model.lm_head = nn.Linear(
        2048, 4096, bias=False, device="cuda", dtype=torch.bfloat16
    )
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(2048, 12288, bias=False, dtype=torch.bfloat16)
    layer.mlp.down_proj = nn.Linear(
        6144, 2048, bias=False, device="cuda", dtype=torch.bfloat16
    )
    language_model.model = nn.Module()
    language_model.model.layers = nn.ModuleList([layer])

    assert install_fp8_linears(language_model) == 0
    assert isinstance(language_model.lm_head, nn.Linear)
    assert layer.mlp.down_proj.weight.dtype == torch.bfloat16


def test_install_skips_repack_without_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An FP16 model converts nothing, so its tensors do not round-trip through the host."""
    language_model = nn.Module()
    language_model.lm_head = nn.Linear(
        2048, 4096, bias=False, device="cuda", dtype=torch.float16
    )
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(
        2048, 12288, bias=False, device="cuda", dtype=torch.float16
    )
    layer.mlp.gate_up_proj.quant_method = None
    language_model.model = nn.Module()
    language_model.model.layers = nn.ModuleList([layer])

    repacked_modules: list[nn.Module] = []
    real_repack = fp8_linear.repack_on_device

    def recording_repack(module: nn.Module) -> None:
        repacked_modules.append(module)
        real_repack(module)

    monkeypatch.setattr(fp8_linear, "repack_on_device", recording_repack)

    assert install_fp8_linears(language_model) == 0
    assert isinstance(language_model.lm_head, nn.Linear)
    assert repacked_modules == []
