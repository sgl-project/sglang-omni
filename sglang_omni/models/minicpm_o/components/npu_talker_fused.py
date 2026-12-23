# SPDX-License-Identifier: Apache-2.0
"""Fused single-query MHA for short Ascend MiniCPM-o Talker histories."""

from concurrent.futures import ThreadPoolExecutor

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
    TABLE_STRIDE: tl.constexpr,
    PARTITIONS: tl.constexpr,
    SCALE: tl.constexpr,
):
    # note (GitWJW): Preserve the upstream partition count and fuse the merge within each head.
    task = tl.program_id(0)
    row = task // (KV_WIDTH // HEAD_DIM)
    head = task % (KV_WIDTH // HEAD_DIM)
    channels = tl.arange(0, HEAD_DIM)
    positions = tl.arange(0, PAGE_SIZE)
    query_head = tl.load(query + task * HEAD_DIM + channels)
    # note (GitWJW): Replicate the query for the Cube tile, then retain only row zero.
    tile = tl.broadcast_to(query_head[None, :], (16, HEAD_DIM))
    length = tl.load(lengths + row)
    page_count = tl.cdiv(length, PAGE_SIZE)
    pages_per_partition = tl.cdiv(page_count, PARTITIONS)
    for partition in tl.static_range(PARTITIONS):
        begin = partition * pages_per_partition
        end = tl.minimum(begin + pages_per_partition, page_count)
        numerator = tl.full((HEAD_DIM,), 0.0, tl.float32)
        denominator = tl.full((1,), 0.0, tl.float32)
        maximum = tl.full((1,), -float("inf"), tl.float32)
        for index in range(begin, end):
            page = tl.load(page_table + row * TABLE_STRIDE + index)
            offset = page * (PAGE_SIZE * KV_WIDTH) + head * HEAD_DIM
            count = tl.minimum(length - index * PAGE_SIZE, PAGE_SIZE)
            key_page = tl.make_block_ptr(
                keys + offset,
                shape=(HEAD_DIM, count),
                strides=(1, KV_WIDTH),
                offsets=(0, 0),
                block_shape=(HEAD_DIM, PAGE_SIZE),
                order=(0, 1),
            )
            value_page = tl.make_block_ptr(
                values + offset,
                shape=(count, HEAD_DIM),
                strides=(KV_WIDTH, 1),
                offsets=(0, 0),
                block_shape=(PAGE_SIZE, HEAD_DIM),
                order=(1, 0),
            )
            key = tl.load(key_page, boundary_check=(1,), padding_option="zero")
            value = tl.load(value_page, boundary_check=(0,), padding_option="zero")
            # note (GitWJW): Keep both BF16 Cube products. A vector reduction
            # changes the accumulation order and can change sampled codes.
            qk = tl.dot(tile, key)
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
        if PARTITIONS == 1:
            result = partial
        else:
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
    tl.store(output + task * HEAD_DIM + channels, result)


def warm_up_fused_attention(
    page_size: int,
    head_dim: int,
    kv_width: int,
    table_stride: int,
    partition_counts: tuple[int, ...],
) -> None:
    """Compile the two partition layouts concurrently before graph capture."""
    if not hasattr(triton, "AsyncCompileMode"):
        return
    else:
        pass
    with (
        ThreadPoolExecutor(max_workers=len(partition_counts)) as executor,
        triton.AsyncCompileMode(executor),
    ):
        for partitions in partition_counts:
            talker_fused_attention_kernel.warmup(
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                torch.int32,
                torch.int32,
                torch.bfloat16,
                PAGE_SIZE=page_size,
                HEAD_DIM=head_dim,
                KV_WIDTH=kv_width,
                TABLE_STRIDE=table_stride,
                PARTITIONS=partitions,
                SCALE=head_dim**-0.5,
                grid=(1,),
            )


def fused_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
) -> torch.Tensor:
    """Run one program per query head with the upstream partition count."""
    rows, heads, head_dim = query.shape
    result = torch.empty_like(query)
    talker_fused_attention_kernel[(rows * heads,)](
        query,
        keys,
        values,
        lengths,
        page_table,
        result,
        PAGE_SIZE=keys.shape[1],
        HEAD_DIM=head_dim,
        KV_WIDTH=keys.shape[2],
        TABLE_STRIDE=page_table.stride(0),
        PARTITIONS=2 if rows == 1 else 1,
        SCALE=head_dim**-0.5,
    )
    return result
