# SPDX-License-Identifier: Apache-2.0
"""Fixed-order BF16 attention for VoxCPM2 prompts and acoustic features."""

import math

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length"])
def tiled_kernel(
    query,
    keys,
    values,
    output,
    length,
    HEADS_PER_GROUP: tl.constexpr,
    CAUSAL: tl.constexpr,
    SCALE: tl.constexpr,
    LOG2_E: tl.constexpr,
):
    batch_head = tl.program_id(0)
    key_head = batch_head // HEADS_PER_GROUP
    rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    channels = tl.arange(0, 128)
    target = (batch_head * length + rows[:, None]) * 128 + channels[None, :]
    q = tl.load(query + target, rows[:, None] < length, other=0)
    peak = tl.full((16,), -float("inf"), tl.float32)
    numerator = tl.full((16, 128), 0.0, tl.float32)
    mass = tl.full((16, 4), 0.0, tl.float32)
    if CAUSAL:
        limit = tl.minimum((tl.program_id(1) + 1) * 16, length)
    else:
        limit = length
    for block in range(tl.cdiv(limit, 64)):
        tokens = block * 64 + tl.arange(0, 64)
        offsets = (key_head * length + tokens[:, None]) * 128 + channels[None, :]
        k = tl.load(keys + offsets, tokens[:, None] < length, other=0)
        v = tl.load(values + offsets, tokens[:, None] < length, other=0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        valid = tokens[None, :] < length
        if CAUSAL:
            valid = valid & (tokens[None, :] <= rows[:, None])
        else:
            pass
        scaled = tl.where(valid, scores * LOG2_E, -float("inf"))
        next_peak = tl.maximum(peak, tl.max(scaled, axis=1))
        weights = tl.exp2(scaled - next_peak[:, None])
        scale = tl.exp2(peak - next_peak)
        # Summing adjacent pairs in four lanes preserves the BF16 rounding boundary.
        block_mass = tl.full((16, 4), 0.0, tl.float32)
        for i in tl.static_range(16):
            lanes = tl.arange(0, 4) * 2 + (i // 2) * 8 + i % 2
            block_mass += tl.gather(
                weights, tl.broadcast_to(lanes[None, :], (16, 4)), axis=1
            )
        numerator = tl.dot(weights.to(tl.bfloat16), v, acc=numerator * scale[:, None])
        mass = tl.fma(mass, scale[:, None], block_mass)
        peak = next_peak
    denominator = tl.sum(tl.sum(tl.reshape(mass, (16, 2, 2)), axis=2), axis=1)
    tl.store(output + target, numerator / denominator[:, None], rows[:, None] < length)


def tiled_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    is_causal: bool,
) -> torch.Tensor:
    """Evaluate contiguous grouped-query self-attention without materializing repeated KV."""
    batch_size, heads, length, width = query.shape
    assert width == 128 and heads % keys.size(1) == 0
    assert keys.shape == values.shape == (batch_size, keys.size(1), length, width)
    assert query.is_cuda and all(
        tensor.device == query.device
        and tensor.is_contiguous()
        and tensor.dtype == torch.bfloat16
        for tensor in (query, keys, values)
    )
    output = torch.empty_like(query)
    tiled_kernel[(batch_size * heads, triton.cdiv(length, 16))](
        query,
        keys,
        values,
        output,
        length,
        heads // keys.size(1),
        is_causal,
        width**-0.5,
        math.log2(math.e),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
