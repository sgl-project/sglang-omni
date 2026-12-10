# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang_omni.models.liveact.fp8_kernels import (
    FP8,
    FP8Linear,
    quantize_rows,
    scaled_gemm,
    supports_fp8,
)
from tests.unit_test.fixtures.accelerator import require_cuda


def require_fp8_gpu() -> None:
    require_cuda()
    if not supports_fp8(torch.device("cuda")):
        pytest.skip(
            "the FP8 linears run only on the GPU architecture they were measured on"
        )
    else:
        pass


def dequantized(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale[:, None]


def test_rows_quantize_to_their_own_amax():
    torch.manual_seed(0)
    weight = torch.randn(64, 96) * torch.logspace(-3, 1, 64)[:, None]
    q, scale = quantize_rows(weight)
    assert q.dtype == FP8 and scale.dtype == torch.float32
    assert torch.equal(q.float().abs().amax(dim=1), torch.full((64,), 448.0))
    torch.testing.assert_close(dequantized(q, scale), weight, atol=0, rtol=0.07)


def test_an_all_zero_row_stays_zero():
    weight = torch.randn(4, 32)
    weight[2] = 0
    q, scale = quantize_rows(weight)
    assert torch.equal(q[2].float(), torch.zeros(32)) and scale[2] > 0


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "m,k,n,bias",
    [
        (4680, 5120, 5120, True),
        (257, 5120, 5120, True),
        (77, 13824, 5120, False),
        (5, 256, 384, True),
    ],
)
def test_scaled_gemm_matches_the_dequantized_product(m, k, n, bias):
    require_fp8_gpu()
    torch.manual_seed(0)
    a, a_scale = quantize_rows(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
    b, b_scale = quantize_rows(torch.randn(n, k, device="cuda") * 0.02)
    offset = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias else None
    out = scaled_gemm(a, b, a_scale, b_scale, offset)
    expected = dequantized(a, a_scale) @ dequantized(b, b_scale).T
    if bias:
        expected += offset.float()
    else:
        pass
    assert out.dtype == torch.bfloat16 and out.shape == (m, n)
    assert ((out.float() - expected).norm() / expected.norm()).item() < 5e-3


@pytest.mark.accelerator
def test_fp8_linear_stays_close_to_the_bf16_linear():
    require_fp8_gpu()
    torch.manual_seed(0)
    linear = torch.nn.Linear(1024, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 300, 1024, device="cuda", dtype=torch.bfloat16)
    expected = linear(x).float()
    out = FP8Linear(linear)(x)
    assert out.shape == (2, 300, 2048)
    assert ((out.float() - expected).norm() / expected.norm()).item() < 0.06


@pytest.mark.accelerator
def test_fp8_linear_compiles_without_graph_breaks():
    require_fp8_gpu()
    torch.manual_seed(0)
    torch.compiler.reset()
    linear = torch.nn.Linear(512, 256, device="cuda", dtype=torch.bfloat16)
    layer = FP8Linear(linear)

    def block(x, layer):
        return torch.nn.functional.gelu(layer(torch.nn.functional.silu(x)))

    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(block, fullgraph=True)(x, layer).float()
    eager = block(x, layer).float()
    # Note (Junnan Li): Inductor quantizes the fused SiLU from fp32 without rounding it to bf16 first, so an activation near a rounding boundary lands on the neighbouring e4m3 value; that moves the output less than the FP8 rounding itself does.
    assert (compiled - eager).norm() < (eager - block(x, linear).float()).norm()
