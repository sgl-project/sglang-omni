# SPDX-License-Identifier: Apache-2.0
"""FP8 e4m3 linear layers for Hopper: per-token activation scales, per-channel weight scales, bf16 out."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
MIN_SCALE = 1e-12


def gemm_configs() -> list[triton.Config]:
    return [
        triton.Config(
            {"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": 128, "GROUP_M": 8},
            num_stages=stages,
            num_warps=warps,
        )
        for m, n, stages, warps in (
            (128, 256, 3, 8),
            (128, 128, 4, 8),
            (128, 128, 5, 4),
            (64, 256, 4, 4),
            (256, 128, 3, 8),
            (64, 128, 5, 4),
        )
    ]


@triton.autotune(configs=gemm_configs(), key=["M", "N", "K"])
@triton.jit
def scaled_gemm_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    # Note (Junnan Li): GROUP_M row tiles walk the columns together, so a weight tile is read once from HBM for all of them.
    group = pid // (GROUP_M * tiles_n)
    first_m = group * GROUP_M
    group_size = min(tiles_m - first_m, GROUP_M)
    tile_m = first_m + (pid % (GROUP_M * tiles_n)) % group_size
    tile_n = (pid % (GROUP_M * tiles_n)) // group_size
    rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)
    a_rows = tl.where(rows < M, rows, 0).to(tl.int64)
    b_cols = tl.where(cols < N, cols, 0).to(tl.int64)
    a_tile = a_ptr + a_rows[:, None] * K + depth[None, :]
    b_tile = b_ptr + b_cols[None, :] * K + depth[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        remaining = K - k * BLOCK_K
        a = tl.load(a_tile, mask=depth[None, :] < remaining, other=0.0)
        b = tl.load(b_tile, mask=depth[:, None] < remaining, other=0.0)
        acc = tl.dot(a, b, acc)
        a_tile += BLOCK_K
        b_tile += BLOCK_K
    a_scale = tl.load(a_scale_ptr + rows, mask=rows < M, other=0.0)
    b_scale = tl.load(b_scale_ptr + cols, mask=cols < N, other=0.0)
    out = acc * a_scale[:, None] * b_scale[None, :]
    if HAS_BIAS:
        out += tl.load(bias_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)[
            None, :
        ]
    else:
        pass
    c_tile = c_ptr + rows[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(
        c_tile,
        out.to(c_ptr.dtype.element_ty),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


@triton_op("liveact::scaled_gemm", mutates_args=())
def scaled_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """(a * a_scale[:, None]) @ (b * b_scale[:, None]).T + bias in bf16, for e4m3 a (M, K) and b (N, K)."""
    m, k = a.shape
    n = b.shape[0]
    c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    wrap_triton(scaled_gemm_kernel)[grid](
        a,
        b,
        a_scale,
        b_scale,
        bias if bias is not None else b_scale,
        c,
        m,
        n,
        k,
        HAS_BIAS=bias is not None,
    )
    return c


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A (M, K) matrix as e4m3 rows, each with its fp32 scale (amax / 448)."""
    # Note (Junnan Li): plain torch ops, so Inductor fuses an activation's quantization into the norm or GELU before it, once for the q, k and v projections of the same input.
    scale = (x.abs().amax(dim=1).float() / FP8_MAX).clamp(min=MIN_SCALE)
    q = (x.float() / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale


class FP8Linear(torch.nn.Module):
    """An nn.Linear whose weight is e4m3 with per-channel scales and whose input is quantized per token on every call."""

    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        weight, scale = quantize_rows(linear.weight.detach())
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", scale)
        self.register_buffer(
            "bias",
            None if linear.bias is None else linear.bias.detach().to(torch.bfloat16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        if not rows.is_contiguous():
            rows = rows.contiguous()
        else:
            pass
        q, scale = quantize_rows(rows)
        out = scaled_gemm(q, self.weight, scale, self.weight_scale, self.bias)
        return out.view(*x.shape[:-1], self.out_features)


def supports_fp8(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (9, 0)


def quantize_linears(module: torch.nn.Module) -> None:
    """Replace every nn.Linear under the module with an FP8Linear, freeing its bf16 weight."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, FP8Linear(child))
        else:
            quantize_linears(child)


__all__ = [
    "FP8Linear",
    "quantize_linears",
    "quantize_rows",
    "scaled_gemm",
    "supports_fp8",
]
