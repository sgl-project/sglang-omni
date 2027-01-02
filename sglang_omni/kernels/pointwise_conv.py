# SPDX-License-Identifier: Apache-2.0
"""Square pointwise convolution over contiguous (batch, time, channels) audio."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length"])
def pointwise_conv_kernel(
    inputs,
    weight,
    bias,
    output,
    length,
    CHANNELS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    BLOCK_REDUCTION: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    row_offsets = (batch * length + rows) * CHANNELS
    partials = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), tl.float32)
    for step in range(CHANNELS // BLOCK_REDUCTION):
        channels = step * BLOCK_REDUCTION + tl.arange(0, BLOCK_REDUCTION)
        input_tile = tl.load(
            inputs + row_offsets[:, None] + channels[None, :],
            mask=rows[:, None] < length,
            other=0.0,
        )
        weight_tile = tl.load(
            weight + columns[:, None] * CHANNELS + channels[None, :],
            mask=columns[:, None] < CHANNELS,
            other=0.0,
        )
        partials = tl.dot(input_tile, tl.trans(weight_tile), partials)
    # note (BBuf): cuDNN rounds the convolution to BF16 before the separate bias add.
    rounded = partials.to(tl.bfloat16).to(tl.float32)
    channel_bias = tl.load(bias + columns, mask=columns < CHANNELS, other=0.0)
    tl.store(
        output + row_offsets[:, None] + columns[None, :],
        (rounded + channel_bias[None, :].to(tl.float32)).to(tl.bfloat16),
        mask=(rows[:, None] < length) & (columns[None, :] < CHANNELS),
    )


def pointwise_conv(
    hidden_states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Apply a BF16 pointwise convolution and bias to contiguous time-major rows."""
    batch_size, length, channels = hidden_states.shape
    output = torch.empty_like(hidden_states)
    block_rows = 64 if length < 512 else 128
    block_columns = 64 if channels <= 128 or length < 256 else 128
    grid = (
        triton.cdiv(length, block_rows),
        triton.cdiv(channels, block_columns),
        batch_size,
    )
    with torch.cuda.device(hidden_states.device):
        pointwise_conv_kernel[grid](
            hidden_states,
            weight,
            bias,
            output,
            length,
            channels,
            block_rows,
            block_columns,
            64 if channels % 64 == 0 else 32,
            num_warps=4,
            num_stages=3,
        )
    return output
