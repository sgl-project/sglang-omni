# SPDX-License-Identifier: Apache-2.0
"""Bitwise-exact fused Triton Snake1d kernel for MiniMax Music 3 DAV.

Replaces the 7-kernel eager sequence::

    flat + (alpha + 1e-9).reciprocal() * torch.sin(alpha * flat).pow(2)

with a single Triton pass that replays the identical fp32 opmath rounding chain
per dtype (fp32, bf16, fp16). Under torch.compile (Inductor), snake() defers to
snake_eager so Inductor can fuse Conv1d bias and ResidualUnit residual adds into
Snake1d without a custom-op fusion barrier; minimax_music3_snake1d_op remains
registered with a matching contiguous fake implementation for direct use.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None
    HAS_TRITON = False

SNAKE_BLOCK_SIZE = 2048
MAX_SNAKE_LENGTH = 65535 * SNAKE_BLOCK_SIZE
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
IS_HIP_BACKEND = torch.version.hip is not None
TRITON_LAUNCH_KWARGS: dict[str, object] = (
    {"enable_fp_fusion": False}
    if IS_HIP_BACKEND
    else {"enable_fp_fusion": False, "enable_reflect_ftz": False}
)

if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "channels",
            "length",
            "stride_b",
            "stride_c",
            "stride_out_b",
            "stride_out_c",
        ]
    )
    def snake1d_forward_kernel(
        x_ptr,
        alpha_ptr,
        out_ptr,
        channels,
        stride_b,
        stride_c,
        stride_out_b,
        stride_out_c,
        length,
        BLOCK: tl.constexpr,
        USE_TRITON_DIV_RN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        batch = row // channels
        channel = row % channels
        pos = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = pos < length
        x_off = batch * stride_b + channel * stride_c + pos
        out_off = batch * stride_out_b + channel * stride_out_c + pos

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        dtype = x.dtype
        xf = x.to(tl.float32)

        alpha = tl.load(alpha_ptr + channel).to(tl.float32)
        denom = (alpha + 1e-9).to(dtype).to(tl.float32)
        if USE_TRITON_DIV_RN:
            inv_alpha = tl.div_rn(1.0, denom).to(dtype).to(tl.float32)
        else:
            inv_alpha = libdevice.div_rn(1.0, denom).to(dtype).to(tl.float32)

        scaled = (alpha * xf).to(dtype).to(tl.float32)
        sine = libdevice.sin(scaled).to(dtype).to(tl.float32)
        square = (sine * sine).to(dtype).to(tl.float32)
        term = (inv_alpha * square).to(dtype).to(tl.float32)
        out = (xf + term).to(dtype)
        tl.store(out_ptr + out_off, out, mask=mask)

    def launch_snake1d_kernel(x: Tensor, alpha: Tensor) -> Tensor:
        shape = x.shape
        flat = x.reshape(shape[0], shape[1], -1)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        else:
            pass
        alpha_1d = alpha.reshape(-1)
        if alpha_1d.stride(0) != 1:
            alpha_1d = alpha_1d.contiguous()
        else:
            pass
        batch_size, channels, length = flat.shape
        out = torch.empty_like(flat, memory_format=torch.contiguous_format)
        if flat.numel() > 0:
            block = min(triton.next_power_of_2(length), SNAKE_BLOCK_SIZE)
            grid = (batch_size * channels, triton.cdiv(length, block))
            device_index = flat.device.index
            if device_index is not None and device_index != torch.cuda.current_device():
                with torch.cuda.device(flat.device):
                    snake1d_forward_kernel[grid](
                        flat,
                        alpha_1d,
                        out,
                        channels,
                        flat.stride(0),
                        flat.stride(1),
                        out.stride(0),
                        out.stride(1),
                        length,
                        BLOCK=block,
                        USE_TRITON_DIV_RN=IS_HIP_BACKEND,
                        **TRITON_LAUNCH_KWARGS,
                    )
            else:
                snake1d_forward_kernel[grid](
                    flat,
                    alpha_1d,
                    out,
                    channels,
                    flat.stride(0),
                    flat.stride(1),
                    out.stride(0),
                    out.stride(1),
                    length,
                    BLOCK=block,
                    USE_TRITON_DIV_RN=IS_HIP_BACKEND,
                    **TRITON_LAUNCH_KWARGS,
                )
        else:
            pass
        return out.reshape(shape)

    @torch.library.custom_op(
        "sglang_omni::minimax_music3_snake1d",
        mutates_args=(),
        device_types="cuda",
    )
    def minimax_music3_snake1d_op(x: Tensor, alpha: Tensor) -> Tensor:
        return launch_snake1d_kernel(x, alpha)

    @minimax_music3_snake1d_op.register_fake
    def minimax_music3_snake1d_fake(x: Tensor, alpha: Tensor) -> Tensor:
        del alpha
        return torch.empty_like(x, memory_format=torch.contiguous_format)

else:
    launch_snake1d_kernel = None
    minimax_music3_snake1d_op = None


def can_use_triton_snake(x: Tensor, alpha: Tensor) -> bool:
    """Return True when the eager Triton Snake1d kernel should execute snake(x, alpha)."""
    if torch.compiler.is_compiling():
        # Let Inductor trace snake_eager directly so it can fuse Conv1d bias and
        # ResidualUnit residual adds into Snake1d without a custom-op barrier.
        return False
    else:
        pass
    if not HAS_TRITON or minimax_music3_snake1d_op is None:
        return False
    else:
        pass
    if not x.is_cuda or alpha.device != x.device:
        return False
    else:
        pass
    if x.dtype != alpha.dtype or x.dtype not in SUPPORTED_DTYPES:
        return False
    else:
        pass
    if torch.is_grad_enabled() and (x.requires_grad or alpha.requires_grad):
        return False
    else:
        pass
    if x.ndim < 2 or alpha.shape not in ((1, x.shape[1], 1), (x.shape[1], 1)):
        return False
    else:
        pass
    if x.numel() == 0:
        return True
    else:
        length = x.numel() // (x.shape[0] * x.shape[1])
        return length <= MAX_SNAKE_LENGTH


def fused_snake(x: Tensor, alpha: Tensor) -> Tensor:
    """Run the fused Triton Snake1d kernel."""
    assert minimax_music3_snake1d_op is not None
    assert launch_snake1d_kernel is not None
    if torch.compiler.is_compiling():
        return minimax_music3_snake1d_op(x, alpha)
    else:
        return launch_snake1d_kernel(x, alpha)


__all__ = [
    "HAS_TRITON",
    "MAX_SNAKE_LENGTH",
    "SNAKE_BLOCK_SIZE",
    "can_use_triton_snake",
    "fused_snake",
]
