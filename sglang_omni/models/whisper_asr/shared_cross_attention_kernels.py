# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for grouped Whisper decode cross-attention over shared encoder K/V."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang_omni.scheduling.types import MAX_BEAM_WIDTH

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

MAX_SHARED_GROUP_WIDTH = MAX_BEAM_WIDTH
METADATA_COLUMN_GROUP_SIZE = 0
METADATA_COLUMN_LEADER_POOL_INDEX = 1
METADATA_COLUMN_ENCODER_LENGTH = 2
METADATA_COLUMN_ROW_INDICES_START = 3
GROUP_METADATA_COLUMNS = METADATA_COLUMN_ROW_INDICES_START + MAX_SHARED_GROUP_WIDTH

SPLIT_KV_SMALL_BATCH_THRESHOLD = 8  # measured on RTX PRO 5000 72GB
SPLIT_KV_MAX_BATCH_SIZE = 16  # measured on RTX PRO 5000 72GB
SPLIT_KV_SMALL_SPLITS = 8  # measured on RTX PRO 5000 72GB
SPLIT_KV_MEDIUM_SPLITS = 4  # measured on RTX PRO 5000 72GB
MEDIUM_NOSPLIT_BATCH_THRESHOLD = 48  # measured on RTX PRO 5000 72GB
COMBINE_KERNEL_NUM_WARPS = 4  # measured on RTX PRO 5000 72GB
LOG2_E = 1.4426950408889634
MIN_NORMALIZER = tl.constexpr(1e-30) if tl is not None else 1e-30
# note (330205812): Triton 3.8 requires globals referenced inside @triton.jit to be tl.constexpr instances.
TRITON_METADATA_COLUMN_GROUP_SIZE = (
    tl.constexpr(METADATA_COLUMN_GROUP_SIZE)
    if tl is not None
    else METADATA_COLUMN_GROUP_SIZE
)
TRITON_METADATA_COLUMN_LEADER_POOL_INDEX = (
    tl.constexpr(METADATA_COLUMN_LEADER_POOL_INDEX)
    if tl is not None
    else METADATA_COLUMN_LEADER_POOL_INDEX
)
TRITON_METADATA_COLUMN_ENCODER_LENGTH = (
    tl.constexpr(METADATA_COLUMN_ENCODER_LENGTH)
    if tl is not None
    else METADATA_COLUMN_ENCODER_LENGTH
)
TRITON_METADATA_COLUMN_ROW_INDICES_START = (
    tl.constexpr(METADATA_COLUMN_ROW_INDICES_START)
    if tl is not None
    else METADATA_COLUMN_ROW_INDICES_START
)


class SharedCrossAttentionSchedule(NamedTuple):
    """Triton launch parameters selected for a decode batch bucket."""

    num_splits: int
    token_block_size: int
    num_warps: int
    num_stages: int


# Measured on RTX PRO 5000 72GB Blackwell (sm_120) for Whisper large-v3 (20 heads, dim 64, 1500 frames).
SMALL_BATCH_SCHEDULE = SharedCrossAttentionSchedule(
    num_splits=SPLIT_KV_SMALL_SPLITS,
    token_block_size=64,
    num_warps=2,
    num_stages=3,
)
MEDIUM_BATCH_SCHEDULE = SharedCrossAttentionSchedule(
    num_splits=SPLIT_KV_MEDIUM_SPLITS,
    token_block_size=64,
    num_warps=2,
    num_stages=4,
)
LARGE_NOSPLIT_SCHEDULE = SharedCrossAttentionSchedule(
    num_splits=1,
    token_block_size=128,
    num_warps=4,
    num_stages=4,
)
XLARGE_NOSPLIT_SCHEDULE = SharedCrossAttentionSchedule(
    num_splits=1,
    token_block_size=64,
    num_warps=4,
    num_stages=2,
)


def has_triton_support() -> bool:
    """Return whether Triton is available for grouped cross-attention kernels."""
    return triton is not None and tl is not None


def select_shared_cross_attention_schedule(
    batch_size: int,
) -> SharedCrossAttentionSchedule:
    """Return the tuned Triton launch schedule for a decode batch size."""
    if batch_size <= SPLIT_KV_SMALL_BATCH_THRESHOLD:
        return SMALL_BATCH_SCHEDULE
    elif batch_size <= SPLIT_KV_MAX_BATCH_SIZE:
        return MEDIUM_BATCH_SCHEDULE
    elif batch_size <= MEDIUM_NOSPLIT_BATCH_THRESHOLD:
        return LARGE_NOSPLIT_SCHEDULE
    else:
        return XLARGE_NOSPLIT_SCHEDULE


def next_power_of_two(value: int) -> int:
    """Return the smallest power of two at least as large as value."""
    if value <= 1:
        return 1
    else:
        return 1 << (value - 1).bit_length()


if triton is not None and tl is not None:

    @triton.jit
    def shared_cross_attention_kernel(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        group_metadata_ptr,
        req_to_token_ptr,
        output_ptr,
        partial_output_ptr,
        partial_logsumexp_ptr,
        softmax_scale_log2,
        stride_query_row,
        stride_query_head,
        stride_query_dim,
        stride_key_slot,
        stride_key_head,
        stride_key_dim,
        stride_value_slot,
        stride_value_head,
        stride_value_dim,
        stride_metadata_group,
        stride_req_to_token_request,
        stride_req_to_token_position,
        stride_output_row,
        stride_output_head,
        stride_output_dim,
        stride_partial_output_group,
        stride_partial_output_head,
        stride_partial_output_split,
        stride_partial_output_beam,
        stride_partial_output_dim,
        stride_partial_logsumexp_group,
        stride_partial_logsumexp_head,
        stride_partial_logsumexp_split,
        stride_partial_logsumexp_beam,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        group_index = tl.program_id(0).to(tl.int64)
        head_index = tl.program_id(1).to(tl.int64)
        split_index = tl.program_id(2).to(tl.int64)

        metadata_base = group_metadata_ptr + group_index * stride_metadata_group
        group_size = tl.load(metadata_base + TRITON_METADATA_COLUMN_GROUP_SIZE)
        if group_size <= 0:
            return
        else:
            pass
        encoder_length = tl.load(metadata_base + TRITON_METADATA_COLUMN_ENCODER_LENGTH)
        if encoder_length <= 0:
            return
        else:
            pass

        if NUM_SPLITS == 1:
            split_start = 0
            split_end = encoder_length
        else:
            tokens_per_split = tl.cdiv(encoder_length, NUM_SPLITS)
            split_start = tl.program_id(2) * tokens_per_split
            split_end = tl.minimum(split_start + tokens_per_split, encoder_length)

        beam_offsets = tl.arange(0, BLOCK_M)
        head_dim_offsets = tl.arange(0, BLOCK_D)
        beam_mask = beam_offsets < group_size
        head_dim_mask = head_dim_offsets < HEAD_DIM

        if NUM_SPLITS > 1:
            partial_logsumexp_offsets = (
                group_index * stride_partial_logsumexp_group
                + head_index * stride_partial_logsumexp_head
                + split_index * stride_partial_logsumexp_split
                + beam_offsets * stride_partial_logsumexp_beam
            )
            partial_output_offsets = (
                group_index * stride_partial_output_group
                + head_index * stride_partial_output_head
                + split_index * stride_partial_output_split
                + beam_offsets[:, None] * stride_partial_output_beam
                + head_dim_offsets[None, :] * stride_partial_output_dim
            )
            if split_start >= split_end:
                tl.store(
                    partial_logsumexp_ptr + partial_logsumexp_offsets,
                    -float("inf"),
                    mask=beam_mask,
                )
                tl.store(
                    partial_output_ptr + partial_output_offsets,
                    tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32),
                    mask=beam_mask[:, None] & head_dim_mask[None, :],
                )
                return
            else:
                pass
        else:
            pass

        leader_request_pool_index = tl.load(
            metadata_base + TRITON_METADATA_COLUMN_LEADER_POOL_INDEX
        ).to(tl.int64)
        row_indices = tl.load(
            metadata_base + TRITON_METADATA_COLUMN_ROW_INDICES_START + beam_offsets,
            mask=beam_mask,
            other=0,
        ).to(tl.int64)
        query = tl.load(
            query_ptr
            + row_indices[:, None] * stride_query_row
            + head_index * stride_query_head
            + head_dim_offsets[None, :] * stride_query_dim,
            mask=beam_mask[:, None] & head_dim_mask[None, :],
            other=0.0,
        )

        running_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        running_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        token_tile_offsets = tl.arange(0, BLOCK_N)

        for token_start in tl.range(split_start, split_end, BLOCK_N):
            token_offsets = token_start + token_tile_offsets
            token_mask = token_offsets < split_end
            kv_slots = tl.load(
                req_to_token_ptr
                + leader_request_pool_index * stride_req_to_token_request
                + token_offsets.to(tl.int64) * stride_req_to_token_position,
                mask=token_mask,
                other=0,
            ).to(tl.int64)
            key_tile = tl.load(
                key_cache_ptr
                + kv_slots[:, None] * stride_key_slot
                + head_index * stride_key_head
                + head_dim_offsets[None, :] * stride_key_dim,
                mask=token_mask[:, None] & head_dim_mask[None, :],
                other=0.0,
            )
            value_tile = tl.load(
                value_cache_ptr
                + kv_slots[:, None] * stride_value_slot
                + head_index * stride_value_head
                + head_dim_offsets[None, :] * stride_value_dim,
                mask=token_mask[:, None] & head_dim_mask[None, :],
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(key_tile))
            scores = tl.where(token_mask[None, :], scores, -float("inf"))
            tile_max = tl.max(scores, axis=1)
            new_max = tl.maximum(running_max, tile_max)
            rescale = tl.exp2((running_max - new_max) * softmax_scale_log2)
            probabilities = tl.exp2((scores - new_max[:, None]) * softmax_scale_log2)
            running_sum = running_sum * rescale + tl.sum(probabilities, axis=1)
            accumulator = accumulator * rescale[:, None] + tl.dot(
                probabilities.to(value_tile.dtype), value_tile
            )
            running_max = new_max

        if NUM_SPLITS == 1:
            normalized = accumulator / tl.maximum(running_sum[:, None], MIN_NORMALIZER)
            output_offsets = (
                row_indices[:, None] * stride_output_row
                + head_index * stride_output_head
                + head_dim_offsets[None, :] * stride_output_dim
            )
            tl.store(
                output_ptr + output_offsets,
                normalized.to(output_ptr.dtype.element_ty),
                mask=beam_mask[:, None] & head_dim_mask[None, :],
            )
        else:
            inverse_normalizer = tl.where(running_sum > 0.0, 1.0 / running_sum, 0.0)
            partial_output_tile = accumulator * inverse_normalizer[:, None]
            partial_logsumexp = running_max * softmax_scale_log2 + tl.log2(
                tl.maximum(running_sum, MIN_NORMALIZER)
            )
            tl.store(
                partial_output_ptr + partial_output_offsets,
                partial_output_tile,
                mask=beam_mask[:, None] & head_dim_mask[None, :],
            )
            tl.store(
                partial_logsumexp_ptr + partial_logsumexp_offsets,
                partial_logsumexp,
                mask=beam_mask,
            )

    @triton.jit
    def shared_cross_attention_combine_kernel(
        partial_output_ptr,
        partial_logsumexp_ptr,
        group_metadata_ptr,
        output_ptr,
        stride_partial_output_group,
        stride_partial_output_head,
        stride_partial_output_split,
        stride_partial_output_beam,
        stride_partial_output_dim,
        stride_partial_logsumexp_group,
        stride_partial_logsumexp_head,
        stride_partial_logsumexp_split,
        stride_partial_logsumexp_beam,
        stride_metadata_group,
        stride_output_row,
        stride_output_head,
        stride_output_dim,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        group_index = tl.program_id(0).to(tl.int64)
        head_index = tl.program_id(1).to(tl.int64)

        metadata_base = group_metadata_ptr + group_index * stride_metadata_group
        group_size = tl.load(metadata_base + TRITON_METADATA_COLUMN_GROUP_SIZE)
        if group_size <= 0:
            return
        else:
            pass
        encoder_length = tl.load(metadata_base + TRITON_METADATA_COLUMN_ENCODER_LENGTH)
        if encoder_length <= 0:
            return
        else:
            pass

        beam_offsets = tl.arange(0, BLOCK_M)
        head_dim_offsets = tl.arange(0, BLOCK_D)
        beam_mask = beam_offsets < group_size
        head_dim_mask = head_dim_offsets < HEAD_DIM
        row_indices = tl.load(
            metadata_base + TRITON_METADATA_COLUMN_ROW_INDICES_START + beam_offsets,
            mask=beam_mask,
            other=0,
        ).to(tl.int64)

        split_offsets = tl.arange(0, NUM_SPLITS)
        logsumexp_offsets = (
            group_index * stride_partial_logsumexp_group
            + head_index * stride_partial_logsumexp_head
            + split_offsets[:, None] * stride_partial_logsumexp_split
            + beam_offsets[None, :] * stride_partial_logsumexp_beam
        )
        all_logsumexps = tl.load(
            partial_logsumexp_ptr + logsumexp_offsets,
            mask=beam_mask[None, :],
            other=-float("inf"),
        )
        max_logsumexp = tl.max(all_logsumexps, axis=0)
        has_valid_logsumexp = max_logsumexp > -float("inf")
        safe_max_logsumexp = tl.where(has_valid_logsumexp, max_logsumexp, 0.0)
        weights = tl.where(
            has_valid_logsumexp[None, :] & (all_logsumexps > -float("inf")),
            tl.exp2(all_logsumexps - safe_max_logsumexp[None, :]),
            0.0,
        )
        weight_sum = tl.sum(weights, axis=0)

        accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        for split_index in tl.static_range(0, NUM_SPLITS):
            split_weight = tl.sum(
                tl.where(split_offsets[:, None] == split_index, weights, 0.0), axis=0
            )
            partial_output_tile = tl.load(
                partial_output_ptr
                + group_index * stride_partial_output_group
                + head_index * stride_partial_output_head
                + split_index * stride_partial_output_split
                + beam_offsets[:, None] * stride_partial_output_beam
                + head_dim_offsets[None, :] * stride_partial_output_dim,
                mask=beam_mask[:, None] & head_dim_mask[None, :],
                other=0.0,
            )
            accumulator += tl.where(
                split_weight[:, None] > 0.0,
                split_weight[:, None] * partial_output_tile,
                0.0,
            )

        normalized = accumulator / tl.maximum(weight_sum[:, None], MIN_NORMALIZER)
        output_offsets = (
            row_indices[:, None] * stride_output_row
            + head_index * stride_output_head
            + head_dim_offsets[None, :] * stride_output_dim
        )
        tl.store(
            output_ptr + output_offsets,
            normalized.to(output_ptr.dtype.element_ty),
            mask=beam_mask[:, None] & head_dim_mask[None, :],
        )

else:
    shared_cross_attention_kernel = None
    shared_cross_attention_combine_kernel = None


def launch_shared_cross_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    group_metadata: torch.Tensor,
    req_to_token: torch.Tensor,
    partial_output: torch.Tensor,
    partial_logsumexp: torch.Tensor,
    *,
    grid_groups: int,
    schedule_batch_size: int,
    scaling: float,
) -> torch.Tensor:
    """Run grouped Triton cross-attention reading each encoder K/V sequence once per group."""
    assert shared_cross_attention_kernel is not None
    assert shared_cross_attention_combine_kernel is not None

    num_heads = int(query.shape[1])
    head_dim = int(query.shape[2])
    assert int(key_cache.shape[1]) == num_heads
    assert int(value_cache.shape[1]) == num_heads
    assert query.dtype == key_cache.dtype == value_cache.dtype
    head_dim_block = next_power_of_two(head_dim)
    schedule = select_shared_cross_attention_schedule(schedule_batch_size)
    num_splits = (
        1 if grid_groups > int(partial_output.shape[0]) else schedule.num_splits
    )
    softmax_scale_log2 = float(scaling) * LOG2_E
    output = torch.zeros_like(query)

    shared_cross_attention_kernel[(grid_groups, num_heads, num_splits)](
        query,
        key_cache,
        value_cache,
        group_metadata,
        req_to_token,
        output,
        partial_output,
        partial_logsumexp,
        softmax_scale_log2,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        group_metadata.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        partial_output.stride(0),
        partial_output.stride(1),
        partial_output.stride(2),
        partial_output.stride(3),
        partial_output.stride(4),
        partial_logsumexp.stride(0),
        partial_logsumexp.stride(1),
        partial_logsumexp.stride(2),
        partial_logsumexp.stride(3),
        NUM_SPLITS=num_splits,
        BLOCK_M=MAX_SHARED_GROUP_WIDTH,
        BLOCK_N=schedule.token_block_size,
        HEAD_DIM=head_dim,
        BLOCK_D=head_dim_block,
        num_warps=schedule.num_warps,
        num_stages=schedule.num_stages,
    )
    if num_splits > 1:
        shared_cross_attention_combine_kernel[(grid_groups, num_heads)](
            partial_output,
            partial_logsumexp,
            group_metadata,
            output,
            partial_output.stride(0),
            partial_output.stride(1),
            partial_output.stride(2),
            partial_output.stride(3),
            partial_output.stride(4),
            partial_logsumexp.stride(0),
            partial_logsumexp.stride(1),
            partial_logsumexp.stride(2),
            partial_logsumexp.stride(3),
            group_metadata.stride(0),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            NUM_SPLITS=num_splits,
            BLOCK_M=MAX_SHARED_GROUP_WIDTH,
            HEAD_DIM=head_dim,
            BLOCK_D=head_dim_block,
            num_warps=COMBINE_KERNEL_NUM_WARPS,
        )
    else:
        pass
    return output


__all__ = [
    "GROUP_METADATA_COLUMNS",
    "MAX_SHARED_GROUP_WIDTH",
    "METADATA_COLUMN_ENCODER_LENGTH",
    "METADATA_COLUMN_GROUP_SIZE",
    "METADATA_COLUMN_LEADER_POOL_INDEX",
    "METADATA_COLUMN_ROW_INDICES_START",
    "SPLIT_KV_MAX_BATCH_SIZE",
    "SPLIT_KV_SMALL_SPLITS",
    "SharedCrossAttentionSchedule",
    "has_triton_support",
    "launch_shared_cross_attention",
    "next_power_of_two",
    "select_shared_cross_attention_schedule",
]
