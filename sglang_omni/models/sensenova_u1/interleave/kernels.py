# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for one batch-1 decode step of the SenseNova-U1 understanding decoder.

A decode step reads every weight once and is bound by memory bandwidth. These kernels replace the cuBLAS M=1 GEMMs and the per-layer elementwise kernels, and they read the KV buffer addresses, the KV length and the position from device memory, so one captured CUDA graph serves every session and context length. They reproduce every bf16 rounding of the eager decoder layer, so the result differs from it only in the summation order of the matrix-vector products.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl


@dataclass(frozen=True, kw_only=True)
class GemvConfig:
    block_rows: int
    block_columns: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True, kw_only=True)
class AttentionConfig:
    """Keys per split program, keys per inner block, and the warps of the split and reduce programs."""

    keys_per_split: int
    keys_per_block: int
    split_warps: int
    splits_per_reduce_step: int
    reduce_warps: int


DEFAULT_GEMV_CONFIG = GemvConfig(
    block_rows=4, block_columns=1024, num_warps=4, num_stages=4
)
# Measured on an A100-SXM4-80GB for the SenseNova-U1-8B shapes, keyed by (rows, columns).
GEMV_CONFIGS: dict[tuple[int, int], GemvConfig] = {
    (6144, 4096): GemvConfig(
        block_rows=8, block_columns=256, num_warps=2, num_stages=2
    ),
    (4096, 4096): GemvConfig(
        block_rows=16, block_columns=256, num_warps=8, num_stages=3
    ),
    (24576, 4096): GemvConfig(
        block_rows=8, block_columns=512, num_warps=4, num_stages=3
    ),
    (4096, 12288): GemvConfig(
        block_rows=8, block_columns=512, num_warps=4, num_stages=3
    ),
    (151936, 4096): GemvConfig(
        block_rows=8, block_columns=512, num_warps=1, num_stages=3
    ),
}
# Measured on an A100-SXM4-80GB at 2k to 8k context.
DEFAULT_ATTENTION_CONFIG = AttentionConfig(
    keys_per_split=64,
    keys_per_block=64,
    split_warps=4,
    splits_per_reduce_step=64,
    reduce_warps=4,
)
# One program holds the query heads of one KV head padded to this many rows, the smallest tl.dot tile.
QUERY_ROWS = 16


@triton.jit
def gemv_kernel(
    weight_ptr,
    vector_ptr,
    output_ptr,
    rows,
    columns,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    STAGES: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = row < rows
    total = tl.zeros([BLOCK_ROWS], dtype=tl.float32)
    for column_start in tl.range(0, columns, BLOCK_COLUMNS, num_stages=STAGES):
        column = column_start + tl.arange(0, BLOCK_COLUMNS)
        vector = tl.load(vector_ptr + column).to(tl.float32)
        weight = tl.load(
            weight_ptr + row[:, None].to(tl.int64) * columns + column[None, :],
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        total += tl.sum(weight * vector[None, :], axis=1)
    tl.store(output_ptr + row, total.to(tl.bfloat16), mask=row_mask)


def gemv(weight: torch.Tensor, vector: torch.Tensor, output: torch.Tensor) -> None:
    """output = weight @ vector for a row-major bf16 weight of shape (rows, columns)."""
    rows, columns = weight.shape
    config = GEMV_CONFIGS.get(
        (rows, columns),
        replace(
            DEFAULT_GEMV_CONFIG,
            block_columns=math.gcd(columns, DEFAULT_GEMV_CONFIG.block_columns),
        ),
    )
    assert columns % config.block_columns == 0, (columns, config.block_columns)
    gemv_kernel[(triton.cdiv(rows, config.block_rows),)](
        weight,
        vector,
        output,
        rows,
        columns,
        BLOCK_ROWS=config.block_rows,
        BLOCK_COLUMNS=config.block_columns,
        STAGES=config.num_stages,
        num_warps=config.num_warps,
    )


@triton.jit
def qk_norm_rope_store_kernel(
    qkv_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    query_ptr,
    kv_address_ptr,
    state_ptr,
    epsilon,
    layer,
    QK_HEADS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Normalizes both halves of one q or k head, rotates the time half, and writes q to its buffer and k and v into the KV cache."""
    head = tl.program_id(0)
    HEAD_DIM: tl.constexpr = 2 * HALF_DIM
    lane = tl.arange(0, HALF_DIM)
    kv_length = tl.load(state_ptr)
    position = tl.load(state_ptr + 1)
    capacity = tl.load(state_ptr + 2)
    head_base = qkv_ptr + head * HEAD_DIM
    if head >= QK_HEADS:
        value_head = head - QK_HEADS
        value_base = tl.load(kv_address_ptr + layer * 2 + 1).to(
            tl.pointer_type(tl.bfloat16)
        )
        destination = value_base + (value_head * capacity + kv_length) * HEAD_DIM
        tl.store(destination + lane, tl.load(head_base + lane))
        tl.store(destination + HALF_DIM + lane, tl.load(head_base + HALF_DIM + lane))
    else:
        time_half = tl.load(head_base + lane).to(tl.float32)
        space_half = tl.load(head_base + HALF_DIM + lane).to(tl.float32)
        weight_base = norm_weight_ptr + head * HEAD_DIM
        time_rstd = tl.rsqrt(tl.sum(time_half * time_half, axis=0) / HALF_DIM + epsilon)
        space_rstd = tl.rsqrt(
            tl.sum(space_half * space_half, axis=0) / HALF_DIM + epsilon
        )
        space_normed = (space_half * space_rstd).to(tl.bfloat16)
        space_out = (
            space_normed.to(tl.float32)
            * tl.load(weight_base + HALF_DIM + lane).to(tl.float32)
        ).to(tl.bfloat16)
        # A text token sits at h = w = 0, where the rotation of the spatial half is the identity.
        rolled_lane = (lane + HALF_DIM - HALF_DIM // 2) % HALF_DIM
        rolled = tl.load(head_base + rolled_lane).to(tl.float32)
        time_normed = (time_half * time_rstd).to(tl.bfloat16)
        time_weighted = (
            time_normed.to(tl.float32) * tl.load(weight_base + lane).to(tl.float32)
        ).to(tl.bfloat16)
        rolled_normed = (rolled * time_rstd).to(tl.bfloat16)
        rolled_weighted = (
            rolled_normed.to(tl.float32)
            * tl.load(weight_base + rolled_lane).to(tl.float32)
        ).to(tl.bfloat16)
        cos = tl.load(cos_ptr + position * HALF_DIM + lane).to(tl.float32)
        sin = tl.load(sin_ptr + position * HALF_DIM + lane).to(tl.float32)
        cos_term = (time_weighted.to(tl.float32) * cos).to(tl.bfloat16)
        sin_term = (rolled_weighted.to(tl.float32) * sin).to(tl.bfloat16)
        time_out = (cos_term.to(tl.float32) + sin_term.to(tl.float32)).to(tl.bfloat16)
        if head < QUERY_HEADS:
            destination = query_ptr + head * HEAD_DIM
        else:
            key_base = tl.load(kv_address_ptr + layer * 2).to(
                tl.pointer_type(tl.bfloat16)
            )
            destination = key_base + ((head - QUERY_HEADS) * capacity + kv_length) * (
                HEAD_DIM
            )
        tl.store(destination + lane, time_out)
        tl.store(destination + HALF_DIM + lane, space_out)


def qk_norm_rope_store(
    qkv: torch.Tensor,
    norm_weight: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    query: torch.Tensor,
    kv_addresses: torch.Tensor,
    state: torch.Tensor,
    epsilon: float,
    layer: int,
    query_heads: int,
    kv_heads: int,
    half_dim: int,
) -> None:
    qk_norm_rope_store_kernel[(query_heads + 2 * kv_heads,)](
        qkv,
        norm_weight,
        cos_table,
        sin_table,
        query,
        kv_addresses,
        state,
        epsilon,
        layer,
        QK_HEADS=query_heads + kv_heads,
        QUERY_HEADS=query_heads,
        HALF_DIM=half_dim,
        num_warps=1,
    )


@triton.jit
def add_rms_norm_kernel(
    residual_ptr,
    delta_ptr,
    weight_ptr,
    residual_out_ptr,
    normed_out_ptr,
    epsilon,
    HIDDEN: tl.constexpr,
    HAS_DELTA: tl.constexpr,
):
    lane = tl.arange(0, HIDDEN)
    residual = tl.load(residual_ptr + lane)
    if HAS_DELTA:
        residual = (
            residual.to(tl.float32) + tl.load(delta_ptr + lane).to(tl.float32)
        ).to(tl.bfloat16)
    else:
        pass
    residual_float = residual.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(residual_float * residual_float, axis=0) / HIDDEN + epsilon)
    normed = (residual_float * rstd).to(tl.bfloat16)
    tl.store(residual_out_ptr + lane, residual)
    tl.store(
        normed_out_ptr + lane,
        (normed.to(tl.float32) * tl.load(weight_ptr + lane).to(tl.float32)).to(
            tl.bfloat16
        ),
    )


def add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    residual_out: torch.Tensor,
    normed_out: torch.Tensor,
    epsilon: float,
) -> None:
    """residual_out = residual + delta and normed_out = rmsnorm(residual_out) * weight; residual_out may alias residual."""
    add_rms_norm_kernel[(1,)](
        residual,
        delta if delta is not None else residual,
        weight,
        residual_out,
        normed_out,
        epsilon,
        HIDDEN=residual.numel(),
        HAS_DELTA=delta is not None,
        num_warps=8,
    )


@triton.jit
def silu_mul_kernel(gate_up_ptr, output_ptr, intermediate, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = lane < intermediate
    gate = tl.load(gate_up_ptr + lane, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + intermediate + lane, mask=mask, other=0.0).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(
        output_ptr + lane, (activated.to(tl.float32) * up).to(tl.bfloat16), mask=mask
    )


def silu_mul(gate_up: torch.Tensor, output: torch.Tensor, intermediate: int) -> None:
    silu_mul_kernel[(triton.cdiv(intermediate, 1024),)](
        gate_up, output, intermediate, BLOCK=1024, num_warps=4
    )


@triton.jit
def attention_split_kernel(
    query_ptr,
    kv_address_ptr,
    state_ptr,
    partial_output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    scale,
    layer,
    MAX_SPLITS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KEYS_PER_SPLIT: tl.constexpr,
    KEYS_PER_BLOCK: tl.constexpr,
    QUERY_ROWS: tl.constexpr,
):
    """Online softmax of the query heads of one KV head over one split of the keys; splits past the KV length exit at once."""
    kv_head = tl.program_id(0)
    split = tl.program_id(1)
    keys = (tl.load(state_ptr) + 1).to(tl.int32)
    start = split * KEYS_PER_SPLIT
    if start < keys:
        capacity = tl.load(state_ptr + 2)
        end = tl.minimum(start + KEYS_PER_SPLIT, keys)
        key_base = (
            tl.load(kv_address_ptr + layer * 2).to(tl.pointer_type(tl.bfloat16))
            + kv_head * capacity * HEAD_DIM
        )
        value_base = (
            tl.load(kv_address_ptr + layer * 2 + 1).to(tl.pointer_type(tl.bfloat16))
            + kv_head * capacity * HEAD_DIM
        )
        query_row = tl.arange(0, QUERY_ROWS)
        dim = tl.arange(0, HEAD_DIM)
        query = tl.load(
            query_ptr
            + (kv_head * GROUP + query_row)[:, None] * HEAD_DIM
            + dim[None, :],
            mask=(query_row < GROUP)[:, None],
            other=0.0,
        )
        running_max = tl.full([QUERY_ROWS], float("-inf"), dtype=tl.float32)
        running_sum = tl.zeros([QUERY_ROWS], dtype=tl.float32)
        accumulator = tl.zeros([QUERY_ROWS, HEAD_DIM], dtype=tl.float32)
        for block_start in range(start, end, KEYS_PER_BLOCK):
            key_index = block_start + tl.arange(0, KEYS_PER_BLOCK)
            key_mask = key_index < end
            key = tl.load(
                key_base + key_index[:, None] * HEAD_DIM + dim[None, :],
                mask=key_mask[:, None],
                other=0.0,
            )
            value = tl.load(
                value_base + key_index[:, None] * HEAD_DIM + dim[None, :],
                mask=key_mask[:, None],
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(key)) * scale
            scores = tl.where(key_mask[None, :], scores, float("-inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            probabilities = tl.exp(scores - new_max[:, None])
            correction = tl.exp(running_max - new_max)
            running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
            accumulator = accumulator * correction[:, None] + tl.dot(
                probabilities.to(tl.bfloat16), value
            )
            running_max = new_max
        row = (kv_head * MAX_SPLITS + split) * GROUP
        tl.store(
            partial_output_ptr + (row + query_row)[:, None] * HEAD_DIM + dim[None, :],
            accumulator,
            mask=(query_row < GROUP)[:, None],
        )
        tl.store(partial_max_ptr + row + query_row, running_max, mask=query_row < GROUP)
        tl.store(partial_sum_ptr + row + query_row, running_sum, mask=query_row < GROUP)
    else:
        pass


@triton.jit
def attention_reduce_kernel(
    partial_output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    state_ptr,
    output_ptr,
    MAX_SPLITS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KEYS_PER_SPLIT: tl.constexpr,
    SPLITS_PER_STEP: tl.constexpr,
):
    program = tl.program_id(0)
    kv_head = program // GROUP
    group_row = program % GROUP
    keys = (tl.load(state_ptr) + 1).to(tl.int32)
    splits = (keys + KEYS_PER_SPLIT - 1) // KEYS_PER_SPLIT
    dim = tl.arange(0, HEAD_DIM)
    running_max = tl.full([1], float("-inf"), dtype=tl.float32)
    running_sum = tl.zeros([1], dtype=tl.float32)
    accumulator = tl.zeros([HEAD_DIM], dtype=tl.float32)
    for step_start in range(0, splits, SPLITS_PER_STEP):
        split = step_start + tl.arange(0, SPLITS_PER_STEP)
        split_mask = split < splits
        row = (kv_head * MAX_SPLITS + split) * GROUP + group_row
        split_max = tl.load(partial_max_ptr + row, mask=split_mask, other=float("-inf"))
        split_sum = tl.load(partial_sum_ptr + row, mask=split_mask, other=0.0)
        split_output = tl.load(
            partial_output_ptr + row[:, None] * HEAD_DIM + dim[None, :],
            mask=split_mask[:, None],
            other=0.0,
        )
        new_max = tl.maximum(running_max, tl.max(split_max, axis=0))
        correction = tl.exp(running_max - new_max)
        weight = tl.exp(split_max - new_max)
        running_sum = running_sum * correction + tl.sum(split_sum * weight, axis=0)
        accumulator = accumulator * correction + tl.sum(
            split_output * weight[:, None], axis=0
        )
        running_max = new_max
    tl.store(
        output_ptr + (kv_head * GROUP + group_row) * HEAD_DIM + dim,
        (accumulator / running_sum).to(tl.bfloat16),
    )


@dataclass(frozen=True, kw_only=True)
class AttentionScratch:
    """Per-split partial results of one decode attention, reused by every layer."""

    partial_output: torch.Tensor
    partial_max: torch.Tensor
    partial_sum: torch.Tensor
    max_splits: int

    @classmethod
    def allocate(
        cls,
        *,
        kv_heads: int,
        group: int,
        head_dim: int,
        max_keys: int,
        config: AttentionConfig,
        device: torch.device,
    ) -> AttentionScratch:
        max_splits = triton.cdiv(max_keys, config.keys_per_split)
        return cls(
            partial_output=torch.zeros(
                kv_heads,
                max_splits,
                group,
                head_dim,
                dtype=torch.float32,
                device=device,
            ),
            partial_max=torch.zeros(
                kv_heads, max_splits, group, dtype=torch.float32, device=device
            ),
            partial_sum=torch.zeros(
                kv_heads, max_splits, group, dtype=torch.float32, device=device
            ),
            max_splits=max_splits,
        )


def decode_attention(
    query: torch.Tensor,
    kv_addresses: torch.Tensor,
    state: torch.Tensor,
    scratch: AttentionScratch,
    output: torch.Tensor,
    scale: float,
    layer: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    config: AttentionConfig,
) -> None:
    """Attention of one query token over the KV cache, split along the keys and reduced in a second kernel."""
    assert group <= QUERY_ROWS, (group, QUERY_ROWS)
    attention_split_kernel[(kv_heads, scratch.max_splits)](
        query,
        kv_addresses,
        state,
        scratch.partial_output,
        scratch.partial_max,
        scratch.partial_sum,
        scale,
        layer,
        MAX_SPLITS=scratch.max_splits,
        GROUP=group,
        HEAD_DIM=head_dim,
        KEYS_PER_SPLIT=config.keys_per_split,
        KEYS_PER_BLOCK=config.keys_per_block,
        QUERY_ROWS=QUERY_ROWS,
        num_warps=config.split_warps,
    )
    attention_reduce_kernel[(kv_heads * group,)](
        scratch.partial_output,
        scratch.partial_max,
        scratch.partial_sum,
        state,
        output,
        MAX_SPLITS=scratch.max_splits,
        GROUP=group,
        HEAD_DIM=head_dim,
        KEYS_PER_SPLIT=config.keys_per_split,
        SPLITS_PER_STEP=config.splits_per_reduce_step,
        num_warps=config.reduce_warps,
    )
