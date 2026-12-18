# SPDX-License-Identifier: Apache-2.0
"""Rotary embedding of the Cohere ASR v2 encoder's query and key in one launch, bit-identical to the eager ops."""

from __future__ import annotations

import torch

# note (zhaochenyang20): Triton is missing on some hosts that import this model; the encoder then rotates with eager ops.
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

# A product of two bfloat16 values is exact in float32, so its bfloat16 rounding is the only rounding step.
ROTARY_KERNEL_DTYPE = torch.bfloat16
HEAD_ROWS_PER_PROGRAM = 16

if HAS_TRITON:

    @triton.jit
    def round_to_bfloat16(float32_values: tl.tensor) -> tl.tensor:
        """Float32 values rounded to the nearest even bfloat16, as torch rounds a bfloat16 result."""
        # note (zhaochenyang20): integer ops, because the compiler folds a float32 to bfloat16 to float32 round trip away and the products would skip their own rounding.
        bits = float32_values.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        # The carry would turn a NaN into another number, so a NaN stays as it is.
        return tl.where(
            float32_values == float32_values,
            bits.to(tl.float32, bitcast=True),
            float32_values,
        )

    @triton.jit
    def rotate_head_rows(
        input_pointer: tl.tensor,
        output_pointer: tl.tensor,
        first_half_offsets: tl.tensor,
        cos_first_half: tl.tensor,
        cos_second_half: tl.tensor,
        sin_first_half: tl.tensor,
        sin_second_half: tl.tensor,
        in_bounds: tl.tensor,
        HALF_DIM: tl.constexpr,
    ) -> None:
        """x * cos + rotate_half(x) * sin, rounding each product and the sum to bfloat16 as the eager ops do."""
        first_half = tl.load(input_pointer + first_half_offsets, mask=in_bounds).to(
            tl.float32
        )
        second_half = tl.load(
            input_pointer + first_half_offsets + HALF_DIM, mask=in_bounds
        ).to(tl.float32)
        rotated_first_half = round_to_bfloat16(
            first_half * cos_first_half
        ) + round_to_bfloat16(-second_half * sin_first_half)
        rotated_second_half = round_to_bfloat16(
            second_half * cos_second_half
        ) + round_to_bfloat16(first_half * sin_second_half)
        tl.store(
            output_pointer + first_half_offsets,
            rotated_first_half.to(tl.bfloat16),
            mask=in_bounds,
        )
        tl.store(
            output_pointer + first_half_offsets + HALF_DIM,
            rotated_second_half.to(tl.bfloat16),
            mask=in_bounds,
        )

    @triton.jit(do_not_specialize=["num_head_rows", "num_frames"])
    def rotary_query_key_kernel(
        query_pointer: tl.tensor,
        key_pointer: tl.tensor,
        cos_pointer: tl.tensor,
        sin_pointer: tl.tensor,
        rotated_query_pointer: tl.tensor,
        rotated_key_pointer: tl.tensor,
        num_head_rows: tl.tensor,
        num_frames: tl.tensor,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        HALF_BLOCK: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
    ) -> None:
        head_rows = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM + tl.arange(
            0, ROWS_PER_PROGRAM
        )
        columns = tl.arange(0, HALF_BLOCK)
        in_bounds = (head_rows[:, None] < num_head_rows) & (columns[None, :] < HALF_DIM)
        # Head rows run over [batch, frames, heads], so a frame's heads share one table row.
        frames = (head_rows // NUM_HEADS) % num_frames
        table_offsets = frames[:, None] * HEAD_DIM + columns[None, :]
        cos_first_half = tl.load(cos_pointer + table_offsets, mask=in_bounds).to(
            tl.float32
        )
        cos_second_half = tl.load(
            cos_pointer + table_offsets + HALF_DIM, mask=in_bounds
        ).to(tl.float32)
        sin_first_half = tl.load(sin_pointer + table_offsets, mask=in_bounds).to(
            tl.float32
        )
        sin_second_half = tl.load(
            sin_pointer + table_offsets + HALF_DIM, mask=in_bounds
        ).to(tl.float32)
        first_half_offsets = head_rows[:, None] * HEAD_DIM + columns[None, :]
        rotate_head_rows(
            query_pointer,
            rotated_query_pointer,
            first_half_offsets,
            cos_first_half,
            cos_second_half,
            sin_first_half,
            sin_second_half,
            in_bounds,
            HALF_DIM,
        )
        rotate_head_rows(
            key_pointer,
            rotated_key_pointer,
            first_half_offsets,
            cos_first_half,
            cos_second_half,
            sin_first_half,
            sin_second_half,
            in_bounds,
            HALF_DIM,
        )

else:
    pass


def rotate_query_and_key(
    query: torch.Tensor,
    key: torch.Tensor,
    rotary_cos: torch.Tensor,
    rotary_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate contiguous [batch, frames, heads, head_dim] query and key by [frames, head_dim] tables.

    Returns [batch, heads, frames, head_dim] views with the strides the eager rotary ops give, so attention sees the same layout and picks the same kernel.
    """
    batch_size, num_frames, num_heads, head_dim = query.shape
    assert key.shape == query.shape and head_dim % 2 == 0, (key.shape, query.shape)
    assert query.is_contiguous() and key.is_contiguous()
    assert rotary_cos.shape == rotary_sin.shape == (num_frames, head_dim)
    assert rotary_cos.is_contiguous() and rotary_sin.is_contiguous()
    assert query.dtype == ROTARY_KERNEL_DTYPE, query.dtype
    assert query.dtype == key.dtype == rotary_cos.dtype == rotary_sin.dtype
    rotated_query = torch.empty_like(query)
    rotated_key = torch.empty_like(key)
    num_head_rows = batch_size * num_frames * num_heads
    half_dim = head_dim // 2
    rotary_query_key_kernel[(triton.cdiv(num_head_rows, HEAD_ROWS_PER_PROGRAM),)](
        query,
        key,
        rotary_cos,
        rotary_sin,
        rotated_query,
        rotated_key,
        num_head_rows,
        num_frames,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        HALF_BLOCK=triton.next_power_of_2(half_dim),
        ROWS_PER_PROGRAM=HEAD_ROWS_PER_PROGRAM,
    )
    return rotated_query.transpose(1, 2), rotated_key.transpose(1, 2)
