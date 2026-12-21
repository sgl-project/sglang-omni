# SPDX-License-Identifier: Apache-2.0
"""Ordered split attention for VoxCPM single-token decoding."""

import torch
import triton
import triton.language as tl

V1_SPLIT_TOKENS = 128
V15_SPLIT_TOKENS = 256
MAX_STRIPED_SPLITS = 64


@triton.jit
def partial_kernel(
    query,
    keys,
    values,
    lengths,
    maxima,
    sums,
    numerators,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    CHANNELS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    STRIPED: tl.constexpr,
    ROTATE_MASS_PANELS: tl.constexpr,
):
    row_group = tl.program_id(0)
    split = tl.program_id(1)
    request = row_group // KV_HEADS
    heads_per_group: tl.constexpr = QUERY_HEADS // KV_HEADS
    # Each tile shares one KV head but normalizes its query heads independently.
    lanes = tl.program_id(2) * 16 + tl.arange(0, 16)
    active = lanes < heads_per_group
    row_heads = row_group * heads_per_group + lanes
    length = tl.load(lengths + request)
    if split * BLOCK_TOKENS >= length:
        return
    else:
        pass
    if STRIPED:
        previous_peak = tl.full((16,), -float("inf"), tl.float32)
        even_first = tl.full((16, CHANNELS), 0.0, tl.float32)
        even_second = even_first
        odd_first = even_first
        odd_second = even_first
        running_lane_mass = tl.full((16, 4), 0.0, tl.float32)
        for stripe in range(
            split, tl.cdiv(tl.minimum(length, CAPACITY), BLOCK_TOKENS), SPLITS
        ):
            tokens = stripe * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
            channels = tl.arange(0, CHANNELS)
            valid = (tokens < length) & (tokens < CAPACITY)
            q = tl.load(
                query + row_heads[:, None] * WIDTH + channels[None, :],
                active[:, None],
                other=0,
            )
            offsets = (row_group * CAPACITY + tokens[:, None]) * WIDTH + channels[
                None, :
            ]
            k = tl.load(keys + offsets, valid[:, None], other=0)
            v = tl.load(values + offsets, valid[:, None], other=0)
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
            scores = tl.where(valid[None, :], scores, float("-inf"))
            scaled = scores * 1.4426950408889634
            peak = tl.maximum(tl.max(scaled, axis=1), previous_peak)
            probabilities = tl.exp2(scaled - peak[:, None])
            scale = tl.exp2(previous_peak - peak)
            # Each lane sums adjacent pairs spaced eight positions apart before merging panels.
            stripe_mass = tl.full((16, 4), 0.0, tl.float32)
            for panel in tl.static_range(4):
                mass_panel = (panel + 2) % 4 if ROTATE_MASS_PANELS else panel
                partial_mass = tl.full((16, 4), 0.0, tl.float32)
                for i in tl.static_range(8):
                    indices = (
                        mass_panel * 32 + tl.arange(0, 4) * 2 + (i // 2) * 8 + (i % 2)
                    )
                    partial_mass += tl.gather(
                        probabilities,
                        tl.broadcast_to(indices[None, :], (16, 4)),
                        axis=1,
                    )
                stripe_mass += partial_mass
            for panel in tl.static_range(4):
                indices = panel * 32 + tl.arange(0, 32)
                weights = tl.gather(
                    probabilities, tl.broadcast_to(indices[None, :], (16, 32)), axis=1
                )
                panel_values = tl.gather(
                    v, tl.broadcast_to(indices[:, None], (32, CHANNELS)), axis=0
                )
                if panel == 0:
                    even_first = tl.dot(
                        weights.to(tl.bfloat16),
                        panel_values,
                        acc=even_first * scale[:, None],
                    )
                elif panel == 1:
                    odd_first = tl.dot(
                        weights.to(tl.bfloat16),
                        panel_values,
                        acc=odd_first * scale[:, None],
                    )
                elif panel == 2:
                    even_second = tl.dot(
                        weights.to(tl.bfloat16),
                        panel_values,
                        acc=even_second * scale[:, None],
                    )
                else:
                    odd_second = tl.dot(
                        weights.to(tl.bfloat16),
                        panel_values,
                        acc=odd_second * scale[:, None],
                    )
            running_lane_mass = tl.fma(running_lane_mass, scale[:, None], stripe_mass)
            previous_peak = peak
        maximum = previous_peak * 0.6931471805599453
        mass = tl.sum(tl.sum(tl.reshape(running_lane_mass, (16, 2, 2)), axis=2), axis=1)
        numerator = (even_first + even_second) + (odd_first + odd_second)
        channels = tl.arange(0, CHANNELS)
    else:
        tokens = split * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        channels = tl.arange(0, CHANNELS)
        valid = (tokens < length) & (tokens < CAPACITY)
        q = tl.load(
            query + row_heads[:, None] * WIDTH + channels[None, :],
            active[:, None],
            other=0,
        )
        offsets = (row_group * CAPACITY + tokens[:, None]) * WIDTH + channels[None, :]
        k = tl.load(keys + offsets, valid[:, None], other=0)
        v = tl.load(values + offsets, valid[:, None], other=0)
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * SCALE
        scores = tl.where(valid[None, :], scores, float("-inf"))
        maximum = tl.max(scores, axis=1)
        log2_e: tl.constexpr = 1.4426950408889634
        offset = maximum * -log2_e
        # Center before conversion if cancellation would round the peak BF16 weight away from one.
        peak = tl.exp2(tl.fma(maximum, log2_e, offset)).to(tl.bfloat16)
        exponent = tl.where(
            peak[:, None] == 1.0,
            tl.fma(scores, log2_e, offset[:, None]),
            (scores - maximum[:, None]) * log2_e,
        )
        probabilities = tl.exp2(exponent)
        panel_mass = tl.sum(
            tl.reshape(probabilities.to(tl.float64), (16, BLOCK_TOKENS // 32, 32)),
            axis=2,
        )
        mass = tl.sum(panel_mass, axis=1).to(tl.float32)
        numerator = tl.dot(
            probabilities.to(query.dtype.element_ty), v, out_dtype=tl.float32
        )
    partial = row_heads * SPLITS + split
    tl.store(maxima + partial, maximum, active)
    tl.store(sums + partial, mass, active)
    tl.store(
        numerators + partial[:, None] * WIDTH + channels[None, :],
        numerator,
        active[:, None],
    )


@triton.jit
def combine_kernel(
    maxima,
    sums,
    numerators,
    output,
    lengths,
    QUERY_HEADS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    CHANNELS: tl.constexpr,
    STRIPED: tl.constexpr,
):
    row_head = tl.program_id(0)
    length = tl.load(lengths + row_head // QUERY_HEADS)
    active_splits = tl.minimum(tl.cdiv(length, BLOCK_TOKENS), SPLITS)
    channels = tl.arange(0, CHANNELS)
    maximum = tl.full((), float("-inf"), tl.float32)
    mass = tl.full((), 0.0, tl.float32)
    numerator = tl.full((CHANNELS,), 0.0, tl.float32)
    for split in range(active_splits):
        partial = row_head * SPLITS + split
        next_maximum = tl.load(maxima + partial)
        next_mass = tl.load(sums + partial)
        next_numerator = tl.load(
            numerators + partial * WIDTH + channels, channels < WIDTH, other=0
        )
        live = next_mass > 0
        merged_maximum = tl.where(live, tl.maximum(maximum, next_maximum), maximum)
        safe_maximum = tl.where((mass > 0) | live, merged_maximum, 0.0)
        old_scale = tl.where(
            mass > 0, tl.exp2((maximum - safe_maximum) * 1.4426950408889634), 0.0
        )
        new_scale = tl.where(
            live, tl.exp2((next_maximum - safe_maximum) * 1.4426950408889634), 0.0
        )
        if STRIPED:
            numerator = tl.fma(numerator, old_scale, next_numerator * new_scale)
            mass = tl.fma(mass, old_scale, next_mass * new_scale)
        else:
            numerator = numerator * old_scale + next_numerator * new_scale
            mass = mass * old_scale + next_mass * new_scale
        maximum = merged_maximum
    result = tl.where(mass > 0, numerator / tl.where(mass > 0, mass, 1.0), 0.0)
    tl.store(output + row_head * WIDTH + channels, result, channels < WIDTH)


def fixed_order_decode(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    *,
    split_tokens: int = V15_SPLIT_TOKENS,
    use_striped_decode: bool = False,
    rotate_mass_panels: bool = False,
) -> torch.Tensor:
    """Reduce contiguous KV prefixes in token order with graph-owned scratch space."""
    batch_size, query_heads, query_length, head_width = query.shape
    key_value_heads, capacity = keys.shape[1:3]
    assert query_length == 1
    assert not rotate_mass_panels or use_striped_decode
    if use_striped_decode:
        assert head_width in (64, 128) and split_tokens == V1_SPLIT_TOKENS
    else:
        assert head_width == 64
    assert (
        keys.shape
        == values.shape
        == (batch_size, key_value_heads, capacity, head_width)
    )
    assert query_heads % key_value_heads == 0 and lengths.shape == (batch_size,)
    assert query.is_cuda and query.dtype == keys.dtype == values.dtype == torch.bfloat16
    assert lengths.dtype in (torch.int32, torch.int64)
    assert all(
        t.device == query.device and t.is_contiguous()
        for t in (query, keys, values, lengths)
    )
    torch._assert_async(  # noqa: leading-underscore  # Validate device lengths without synchronizing during graph capture.
        ((lengths >= 0) & (lengths <= capacity)).all(),
        "Invalid attention history length",
    )
    row_heads = batch_size * query_heads
    assert split_tokens in (V1_SPLIT_TOKENS, V15_SPLIT_TOKENS)
    splits = triton.cdiv(capacity, split_tokens)
    if use_striped_decode:
        splits = min(splits, MAX_STRIPED_SPLITS)
    else:
        pass
    maxima = torch.empty((row_heads, splits), device=query.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    numerators = maxima.new_empty((row_heads, splits, head_width))
    output = torch.empty_like(query)
    head_tiles = triton.cdiv(query_heads // key_value_heads, 16)
    partial_kernel[(batch_size * key_value_heads, splits, head_tiles)](
        query,
        keys,
        values,
        lengths,
        maxima,
        sums,
        numerators,
        query_heads,
        key_value_heads,
        capacity,
        head_width,
        splits,
        head_width,
        head_width**-0.5,
        split_tokens,
        use_striped_decode,
        rotate_mass_panels,
        num_warps=4,
        enable_fp_fusion=False,
    )
    combine_kernel[(row_heads,)](
        maxima,
        sums,
        numerators,
        output,
        lengths,
        query_heads,
        split_tokens,
        head_width,
        splits,
        head_width,
        use_striped_decode,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
