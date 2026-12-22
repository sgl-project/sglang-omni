# SPDX-License-Identifier: Apache-2.0
"""Single-query MHA for the Ascend MiniCPM-o Talker decode graph."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice


@triton.jit
def talker_fused_attention_kernel(
    query,
    keys,
    values,
    lengths,
    page_table,
    output,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
):
    # note (GitWJW): Keep the two page partitions of the 24-Cube MTP kernel
    # but combine them within one head, without spilling padded rows to HBM.
    head = tl.program_id(0)
    channels = tl.arange(0, HEAD_DIM)
    positions = tl.arange(0, PAGE_SIZE)
    query_head = tl.load(query + head * HEAD_DIM + channels)
    # note (GitWJW): Replicate the query for the Cube tile, then retain only row zero.
    tile = tl.broadcast_to(query_head[None, :], (16, HEAD_DIM))
    length = tl.load(lengths)
    page_count = tl.cdiv(length, PAGE_SIZE)
    pages_per_partition = tl.cdiv(page_count, 2)
    for partition in tl.static_range(2):
        begin = partition * pages_per_partition
        end = tl.minimum(begin + pages_per_partition, page_count)
        numerator = tl.full((HEAD_DIM,), 0.0, tl.float32)
        denominator = tl.full((1,), 0.0, tl.float32)
        maximum = tl.full((1,), -float("inf"), tl.float32)
        for index in range(begin, end):
            page = tl.load(page_table + index)
            offset = page * (PAGE_SIZE * KV_WIDTH) + head * HEAD_DIM
            count = tl.minimum(length - index * PAGE_SIZE, PAGE_SIZE)
            key_page = tl.make_block_ptr(
                keys + offset,
                shape=(count, HEAD_DIM),
                strides=(KV_WIDTH, 1),
                offsets=(0, 0),
                block_shape=(PAGE_SIZE, HEAD_DIM),
                order=(1, 0),
            )
            value_page = tl.make_block_ptr(
                values + offset,
                shape=(count, HEAD_DIM),
                strides=(KV_WIDTH, 1),
                offsets=(0, 0),
                block_shape=(PAGE_SIZE, HEAD_DIM),
                order=(1, 0),
            )
            key = tl.load(key_page, boundary_check=(0,), padding_option="zero")
            value = tl.load(value_page, boundary_check=(0,), padding_option="zero")
            # note (GitWJW): Keep both BF16 Cube products. A vector reduction
            # changes the accumulation order and can change sampled codes.
            qk = tl.dot(tile, tl.trans(key))
            scores = tl.reshape(
                extract_slice(qk, (0, 0), (1, PAGE_SIZE), (1, 1)), (PAGE_SIZE,)
            )
            scores = tl.where(positions < count, scores * SCALE, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(scores, axis=0))
            correction = tl.exp(maximum - next_maximum)
            probabilities = tl.exp(scores - next_maximum)
            denominator = denominator * correction + tl.sum(probabilities, axis=0)
            weights = tl.broadcast_to(
                probabilities.to(tl.bfloat16)[None, :], (16, PAGE_SIZE)
            )
            pv = tl.dot(weights, value)
            prod = tl.reshape(
                extract_slice(pv, (0, 0), (1, HEAD_DIM), (1, 1)), (HEAD_DIM,)
            )
            numerator = numerator * correction + prod
            maximum = next_maximum
        # note (GitWJW): Empty partitions contribute zero even for a padded query.
        safe_denominator = tl.where(denominator > 0, denominator, 1.0)
        partial = numerator / safe_denominator
        log_normalizer = maximum + tl.log(safe_denominator)
        if partition == 0:
            first_result = partial
            first_normalizer = log_normalizer
        else:
            peak = tl.maximum(first_normalizer, log_normalizer)
            peak = tl.where(length > 0, peak, 0.0)
            left = tl.exp(first_normalizer - peak)
            right = tl.exp(log_normalizer - peak)
            result = (left * first_result + right * partial) / tl.where(
                length > 0, left + right, 1.0
            )
    tl.store(output + head * HEAD_DIM + channels, result)


def fused_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
) -> torch.Tensor:
    """Run one program per head for the checked single-row Talker layout."""
    _, heads, head_dim = query.shape
    result = torch.empty_like(query)
    talker_fused_attention_kernel[(heads,)](
        query,
        keys,
        values,
        lengths,
        page_table,
        result,
        PAGE_SIZE=keys.shape[1],
        HEAD_DIM=head_dim,
        KV_WIDTH=keys.shape[2],
        SCALE=head_dim**-0.5,
    )
    return result
