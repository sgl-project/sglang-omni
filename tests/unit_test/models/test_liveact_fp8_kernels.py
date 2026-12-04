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

needs_fp8_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not supports_fp8(torch.device("cuda")),
    reason="needs a Hopper or later GPU",
)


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


@needs_fp8_gpu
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


@needs_fp8_gpu
def test_fp8_linear_stays_close_to_the_bf16_linear():
    torch.manual_seed(0)
    linear = torch.nn.Linear(1024, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 300, 1024, device="cuda", dtype=torch.bfloat16)
    expected = linear(x).float()
    out = FP8Linear(linear)(x)
    assert out.shape == (2, 300, 2048)
    assert ((out.float() - expected).norm() / expected.norm()).item() < 0.06


@needs_fp8_gpu
def test_fp8_linear_compiles_without_graph_breaks():
    torch.manual_seed(0)
    torch.compiler.reset()
    layer = FP8Linear(torch.nn.Linear(512, 256, device="cuda", dtype=torch.bfloat16))

    def block(x):
        return torch.nn.functional.gelu(layer(torch.nn.functional.silu(x)))

    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(block, fullgraph=True)(x).float()
    eager = block(x).float()
    # Note (Junnan Li): Inductor quantizes the fused SiLU from fp32 without rounding it to bf16 first, so a few activations land on the neighbouring e4m3 value.
    assert ((compiled - eager).norm() / eager.norm()).item() < 1e-2
