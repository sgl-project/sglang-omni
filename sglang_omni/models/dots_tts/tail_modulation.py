# SPDX-License-Identifier: Apache-2.0
"""Low-precision modulation and gated residuals for the cached DiT solver."""

from functools import cache
from typing import Protocol

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


class BlockAttention(Protocol):
    def __call__(
        self, layer: int, block: nn.Module, value: torch.Tensor
    ) -> torch.Tensor: ...


@cache
def pointwise_kernel():
    assert triton is not None and tl is not None

    @triton.jit
    def modulate_kernel(
        X,
        Scale,
        Base,
        Output,
        length,
        scale_stride,
        base_stride,
        width: tl.constexpr,
        residual: tl.constexpr,
        block: tl.constexpr,
    ):
        batch = tl.program_id(1)
        index = tl.program_id(0) * block + tl.arange(0, block)
        valid = index < length
        offset = batch * length + index
        column = index % width
        value = tl.load(X + offset, valid, 0.0)
        scale = tl.load(Scale + batch * scale_stride + column)
        if residual:
            addend = tl.load(Base + offset, valid, 0.0)
        else:
            scale = (scale.to(tl.float32) + 1.0).to(value.dtype)
            addend = tl.load(Base + batch * base_stride + column)
        # note (0xtoward): Match eager BF16 and FP16 rounding between the multiply and the add.
        product = (value.to(tl.float32) * scale.to(tl.float32)).to(value.dtype)
        tl.store(Output + offset, product.to(tl.float32) + addend.to(tl.float32), valid)

    return modulate_kernel


def scale_and_add(
    value: torch.Tensor, scale: torch.Tensor, base: torch.Tensor
) -> torch.Tensor:
    """Apply a per-channel shift after scaling, or add a full residual."""
    batch, tokens, width = value.shape
    length = tokens * width
    residual = base.ndim == 3
    assert value.dtype == scale.dtype == base.dtype
    assert scale.shape == (batch, width) and scale.stride(1) == 1
    assert base.shape == (value.shape if residual else scale.shape)
    assert base.stride(-1) == 1
    block = 512
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    pointwise_kernel()[((length + block - 1) // block, batch)](
        value.contiguous(),
        scale,
        base.contiguous() if residual else base,
        output,
        length,
        scale.stride(0),
        base.stride(0),
        width,
        residual,
        block,
        enable_fp_fusion=False,
    )
    return output


def run_modulated_blocks(
    dit: nn.Module,
    *,
    x: torch.Tensor,
    all_mods: torch.Tensor,
    attention: BlockAttention,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    block_mods, final_mods = dit.split_mods(all_mods)
    x = dit.input_layer(x)
    for layer, (block, mods) in enumerate(zip(dit.blocks, block_mods, strict=True)):
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = mods.chunk(
            6, dim=1
        )
        attn_input = scale_and_add(block.norm1(x), scale_attn, shift_attn)
        x = scale_and_add(attention(layer, block, attn_input), gate_attn, x)
        ffn_input = scale_and_add(block.norm2(x), scale_ffn, shift_ffn)
        x = scale_and_add(block.ffn(ffn_input), gate_ffn, x)
    return x, final_mods
