# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the fused Triton Snake1d kernel in MiniMax Music 3 DAV."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.minimax_music3.dav import (
    MiniMaxMusic3DAV,
    remove_weight_norm,
    snake,
    snake_eager,
)
from sglang_omni.models.minimax_music3.snake_kernel import (
    HAS_TRITON,
    can_use_triton_snake,
)

NEEDS_CUDA_TRITON = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA and Triton",
)


@NEEDS_CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_snake_exhaustive_bitwise_identity(dtype: torch.dtype) -> None:
    bits = (
        torch.arange(65536, dtype=torch.int32, device="cuda")
        .to(torch.uint16)
        .view(dtype)
    )
    finite = bits[torch.isfinite(bits)]
    alphas = torch.tensor(
        [0.0, 1e-6, 0.1, 0.5, 1.0, 2.5, 10.0, -3.0],
        device="cuda",
        dtype=dtype,
    ).view(1, 8, 1)
    x = finite.view(1, 1, -1).expand(1, 8, -1).contiguous()

    with torch.inference_mode():
        ref = snake_eager(x, alphas)
        got = snake(x, alphas)

    assert can_use_triton_snake(x, alphas)
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))


@NEEDS_CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(2, 96, 4097), (1, 1536, 17), (2, 16, 4, 33)])
def test_snake_shapes_and_non_contiguous(
    dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    alpha = torch.rand(1, shape[1], 1, device="cuda", dtype=dtype) * 4.0 + 0.1

    with torch.inference_mode():
        ref = snake_eager(x, alpha)
        got = snake(x, alpha)
    assert torch.equal(got, ref)

    if len(shape) == 3:
        x_nc = x.transpose(1, 2).contiguous().transpose(1, 2)
        with torch.inference_mode():
            ref_nc = snake_eager(x_nc, alpha)
            got_nc = snake(x_nc, alpha)
        assert torch.equal(got_nc, ref_nc)


@NEEDS_CUDA_TRITON
def test_snake_empty_tensor() -> None:
    x = torch.empty((2, 32, 0), device="cuda", dtype=torch.bfloat16)
    alpha = torch.ones((1, 32, 1), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        got = snake(x, alpha)
    assert got.shape == x.shape
    assert got.dtype == x.dtype


def test_snake_cpu_and_autograd_fallback() -> None:
    x = torch.randn((2, 8, 32), dtype=torch.float32, requires_grad=True)
    alpha = torch.ones((1, 8, 1), dtype=torch.float32, requires_grad=True)
    assert not can_use_triton_snake(x, alpha)
    out = snake(x, alpha)
    ref = snake_eager(x, alpha)
    assert torch.equal(out, ref)
    out.sum().backward()
    assert x.grad is not None and alpha.grad is not None


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON and torch.cuda.device_count() >= 2),
    reason="Requires at least 2 CUDA devices and Triton",
)
def test_snake_non_current_cuda_device() -> None:
    torch.manual_seed(1)
    x = torch.randn((2, 32, 256), device="cuda:1", dtype=torch.bfloat16)
    alpha = torch.rand((1, 32, 1), device="cuda:1", dtype=torch.bfloat16) + 0.2
    with torch.cuda.device(0), torch.inference_mode():
        got = snake(x, alpha)
        ref = snake_eager(x, alpha)
    assert got.device == torch.device("cuda:1")
    assert torch.equal(got, ref)


@NEEDS_CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_minimax_music3_dav_e2e_matches_eager(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sglang_omni.models.minimax_music3.dav as dav_mod

    torch.manual_seed(42)
    dav = MiniMaxMusic3DAV().to(device="cuda", dtype=dtype).eval()
    remove_weight_norm(dav)
    latent = torch.randn((1, 128, 32), device="cuda", dtype=dtype)

    fused_out = dav(latent)

    monkeypatch.setattr(dav_mod, "can_use_triton_snake", lambda x, a: False)
    eager_out = dav(latent)

    assert torch.equal(fused_out, eager_out)


@NEEDS_CUDA_TRITON
def test_snake_torch_compile_fullgraph() -> None:
    from sglang_omni.models.minimax_music3.snake_kernel import minimax_music3_snake1d_op

    torch.manual_seed(7)
    x = torch.randn((2, 64, 512), device="cuda", dtype=torch.bfloat16)
    alpha = torch.rand((1, 64, 1), device="cuda", dtype=torch.bfloat16) + 0.1

    torch.library.opcheck(minimax_music3_snake1d_op, (x, alpha))
    compiled = torch.compile(snake, backend="aot_eager", dynamic=True, fullgraph=True)
    with torch.inference_mode():
        ref = snake_eager(x, alpha)
        got = compiled(x, alpha)
    assert torch.equal(got, ref)
