# SPDX-License-Identifier: Apache-2.0
"""Prefix attention, one-token attention and linear projections for the semantic decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from torch import nn

from sglang_omni.models.gpt_sovits.hf_config import GPTSoVITSConfig
from sglang_omni.platforms import current_platform

HEADS = 16
HEAD_DIM = 32
PREFILL_TILE = 64
MAX_GEMV_ROWS = 4
# note (XXXXRT666): beyond 64 rows the H200 projection saves more work by normalizing each input just once.
MAX_FUSED_PROJECTION_ROWS = 64
# note (XXXXRT666): GDC wait/signal helps Hopper Split-K decode up to 64 rows; at 128 rows plain PDL without GDC is slightly faster.
MAX_GDC_ROWS = 64
SPLITK_OUT_SPLITS = 4
SPLITK_DOWN_SPLITS = 8
# note (XXXXRT666): num_warps=4 already runs 128 threads per CTA, so flooring BLOCK at 128 compiles one binary for all batch sizes up to 128.
BURST_BLOCK_MIN = 128


@dataclass(frozen=True, kw_only=True)
class BurstPlan:
    """Lengths of a decode burst in ascending order, each captured as one graph. A longer burst saves host rounds and wastes more steps past EOS."""

    lengths: tuple[int, ...]
    long_burst_min_rows: int

    def steps(self, rows: int, room: int) -> int:
        """The longest length for this many rows that fits in the room for new tokens, or a single step."""
        wanted = self.lengths[-1 if rows >= self.long_burst_min_rows else -2]
        return next(
            (
                length
                for length in reversed(self.lengths)
                if length <= min(wanted, room)
            ),
            1,
        )


TRITON_BURSTS = BurstPlan(lengths=(3, 6), long_burst_min_rows=12)
# note (XXXXRT666): a step on the CuTe DSL kernels takes less than half the time of a Triton one up to 8 rows, so a host round weighs more.
CUTE_BURSTS = BurstPlan(lengths=(3, 6, 12), long_burst_min_rows=4)
# note (XXXXRT666): Buffers cover the largest burst.
DECODE_BURST_STEPS = CUTE_BURSTS.lengths[-1]

if current_platform.is_cuda():
    import triton
    import triton.language as tl
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from triton.language.extra import libdevice

    HAS_TRITON_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(
        tl.extra.cuda, "gdc_launch_dependents"
    )
else:
    HAS_TRITON_GDC = False

if current_platform.is_cuda():

    @triton.jit(do_not_specialize=["slots"])
    def prefix_attention_kernel(
        projected: tl.tensor,
        keys: tl.tensor,
        values: tl.tensor,
        slots: tl.tensor,
        starts: tl.tensor,
        lengths: tl.tensor,
        phones: tl.tensor,
        output: tl.tensor,
        HEAD_COUNT: tl.constexpr,
        WIDTH: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        TILE: tl.constexpr,
    ) -> None:
        row = tl.program_id(1) // HEAD_COUNT
        head = tl.program_id(1) % HEAD_COUNT
        first = tl.program_id(0) * TILE
        length = tl.load(lengths + row)
        if first >= length:
            return
        else:
            pass
        start = tl.load(starts + row)
        phone_count = tl.load(phones + row)
        hidden: tl.constexpr = HEAD_COUNT * WIDTH
        channels = head * WIDTH + tl.arange(0, WIDTH)
        queries = first + tl.arange(0, TILE)
        valid = queries < length
        source = (
            projected + (start + queries[:, None]) * (3 * hidden) + channels[None, :]
        )
        query = tl.load(source, mask=valid[:, None], other=0.0)
        key = tl.load(source + hidden, mask=valid[:, None], other=0.0)
        value = tl.load(source + 2 * hidden, mask=valid[:, None], other=0.0)
        locations = tl.load(slots + start + queries, mask=valid, other=0)
        positions = locations[:, None] * hidden + channels[None, :]
        tl.store(keys + positions, key, mask=valid[:, None])
        tl.store(values + positions, value, mask=valid[:, None])

        # note (XXXXRT666): phone queries see the whole phone prefix. Later semantic queries see only the prefix and their causal history.
        end = tl.minimum(length, tl.maximum(first + TILE, phone_count))
        maximum = tl.full((TILE,), -float("inf"), tl.float32)
        total = tl.full((TILE,), 0.0, tl.float32)
        accumulator = tl.full((TILE, WIDTH), 0.0, tl.float32)
        for block in tl.range(0, end, TILE, num_stages=2):
            columns = block + tl.arange(0, TILE)
            pointer = (
                projected
                + (start + columns[:, None]) * (3 * hidden)
                + channels[None, :]
            )
            k = tl.load(pointer + hidden, mask=columns[:, None] < length, other=0.0)
            v = tl.load(pointer + 2 * hidden, mask=columns[:, None] < length, other=0.0)
            scores = tl.dot(query, tl.trans(k)) * SCALE_LOG2
            allowed = (columns[None, :] < length) & (
                (columns[None, :] < phone_count)
                | (columns[None, :] <= queries[:, None])
            )
            scores = tl.where(allowed, scores, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(scores, 1))
            rescale = tl.exp2(maximum - next_max)
            weights = tl.exp2(scores - next_max[:, None])
            accumulator = tl.dot(
                weights.to(tl.float16), v, accumulator * rescale[:, None]
            )
            total = total * rescale + tl.sum(weights, 1)
            maximum = next_max
        destination = (start + queries[:, None]) * hidden + channels[None, :]
        tl.store(
            output + destination, accumulator / total[:, None], mask=valid[:, None]
        )

    @triton.jit
    def projection_kernel(
        inputs: tl.tensor,
        weight: tl.tensor,
        bias: tl.tensor,
        output: tl.tensor,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        ROWS: tl.constexpr,
        EVICT: tl.constexpr,
    ) -> None:
        rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
        columns = tl.program_id(0) * 2 + tl.arange(0, 2)
        inner = tl.arange(0, IN)
        x = tl.load(inputs + rows[:, None] * IN + inner[None, :])
        w = tl.load(
            weight + columns[:, None] * IN + inner[None, :], eviction_policy=EVICT
        )
        values = tl.sum(x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32), 2)
        values += tl.load(bias + columns)[None, :]
        tl.store(output + rows[:, None] * OUT + columns[None, :], values)

    @triton.jit
    def normalized_projection_kernel(
        residual: tl.tensor,
        update: tl.tensor,
        gain: tl.tensor,
        shift: tl.tensor,
        weight: tl.tensor,
        bias: tl.tensor,
        normalized: tl.tensor,
        output: tl.tensor,
        EPSILON: tl.constexpr,
        INPUTS: tl.constexpr,
        OUTPUTS: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        RELU: tl.constexpr,
    ) -> None:
        tile = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        columns = tile * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        inner = tl.arange(0, INPUTS)
        positions = rows[:, None] * INPUTS + inner[None, :]
        active = rows[:, None] < ROWS
        weights = tl.load(
            weight + columns[:, None] * INPUTS + inner[None, :],
            eviction_policy="evict_first" if BLOCK_ROWS == 1 else "",
        )
        x = tl.load(residual + positions, mask=active, other=0.0)
        y = tl.load(update + positions, mask=active, other=0.0)
        scale = tl.load(gain + inner)
        offset = tl.load(shift + inner)
        # note (XXXXRT666): the residual sum and the input to the projection round separately to FP16.
        values = (x + y).to(tl.float16).to(tl.float32)
        centered = values - (tl.sum(values, 1) / INPUTS)[:, None]
        variance = tl.sum(centered * centered, 1) / INPUTS
        unit = centered * libdevice.rsqrt(variance[:, None] + EPSILON)
        hidden = (unit * scale[None, :] + offset[None, :]).to(tl.float16)
        # note (XXXXRT666): every tile needs these values, but only one writes the residual for the next sublayer.
        tl.store(normalized + positions, hidden, mask=active & (tile == 0))
        if BLOCK_ROWS == 1:
            projected = tl.sum(
                hidden[:, None, :].to(tl.float32) * weights[None, :, :].to(tl.float32),
                2,
            )
        else:
            projected = tl.dot(hidden, tl.trans(weights))
        projected += tl.load(bias + columns)[None, :]
        if RELU:
            projected = tl.maximum(projected, 0.0)
        else:
            pass
        tl.store(
            output + rows[:, None] * OUTPUTS + columns[None, :], projected, mask=active
        )

    @triton.jit
    def embed_decode_kernel(
        tokens: tl.tensor,
        lengths: tl.tensor,
        pool_rows: tl.tensor,
        phone_counts: tl.tensor,
        audio_embedding: tl.tensor,
        position_table: tl.tensor,
        position_alpha: tl.tensor,
        output: tl.tensor,
        offsets_out: tl.tensor,
        MAX_ROW: tl.constexpr,
        REQ_STRIDE: tl.constexpr,
        MAX_POS: tl.constexpr,
        HIDDEN: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        columns = tl.arange(0, HIDDEN)
        alpha = tl.load(position_alpha).to(tl.float32)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        token = tl.load(tokens + row)
        position = tl.load(lengths + row) - 1
        clamped_row = tl.minimum(tl.load(pool_rows + row), MAX_ROW)
        tl.store(offsets_out + row, clamped_row * REQ_STRIDE)
        phone_count = tl.load(phone_counts + clamped_row)
        audio_position = tl.minimum(tl.maximum(position - phone_count, 0), MAX_POS - 1)
        audio_vec = tl.load(audio_embedding + token * HIDDEN + columns)
        pos_vec = tl.load(position_table + audio_position * HIDDEN + columns)
        scaled_pos = (alpha * pos_vec.to(tl.float32)).to(tl.float16)
        tl.store(
            output + row * HIDDEN + columns,
            (audio_vec.to(tl.float32) + scaled_pos.to(tl.float32)).to(tl.float16),
        )
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def decode_attention_kernel(
        projected: tl.tensor,
        keys: tl.tensor,
        values: tl.tensor,
        slots: tl.tensor,
        offsets: tl.tensor,
        lengths: tl.tensor,
        indices: tl.tensor,
        output: tl.tensor,
        HEAD_COUNT: tl.constexpr,
        WIDTH: tl.constexpr,
        SCALE_LOG2: tl.constexpr,
        BLOCK: tl.constexpr,
        GROUP: tl.constexpr,
        STAGES: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        row = tl.program_id(0) // (HEAD_COUNT // GROUP)
        head = tl.program_id(0) % (HEAD_COUNT // GROUP)
        channels = head * (WIDTH * GROUP) + tl.arange(0, WIDTH * GROUP)
        hidden: tl.constexpr = HEAD_COUNT * WIDTH
        slot = tl.load(slots + row)
        result = output + row * hidden + channels
        if slot == 0:
            # note (XXXXRT666): graph padding rows share slot zero and have no committed KV.
            tl.store(result, 0.0)
            if USE_GDC:
                tl.extra.cuda.gdc_launch_dependents()
            else:
                pass
            return
        else:
            pass
        start = tl.load(offsets + row)
        length = tl.load(lengths + row)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        source = projected + row * (3 * hidden) + channels
        query = tl.load(source)
        key = tl.load(source + hidden)
        value = tl.load(source + 2 * hidden)
        # note (XXXXRT666): the scheduler already appended slot to this row's index. Only this program reads and writes the new heads.
        tl.store(keys + slot * hidden + channels, key)
        tl.store(values + slot * hidden + channels, value)
        tl.debug_barrier()
        total = tl.full((GROUP,), 0.0, tl.float32)
        maximum = tl.full((GROUP,), -float("inf"), tl.float32)
        accumulator = tl.full((GROUP, WIDTH), 0.0, tl.float32)
        for first in tl.range(0, length, BLOCK, num_stages=STAGES):
            positions = first + tl.arange(0, BLOCK)
            valid = positions < length
            loc = tl.load(indices + start + positions, mask=valid, other=0)
            addresses = loc[:, None] * hidden + channels[None, :]
            k = tl.load(keys + addresses, mask=valid[:, None], other=0.0)
            v = tl.load(values + addresses, mask=valid[:, None], other=0.0)
            products = tl.reshape(query[None, :] * k, (BLOCK, GROUP, WIDTH))
            scores = tl.sum(products.to(tl.float32), 2) * SCALE_LOG2
            scores = tl.where(valid[:, None], scores, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(scores, 0))
            rescale = tl.exp2(maximum - next_max)
            weights = tl.exp2(scores - next_max[None, :])
            values_by_head = tl.reshape(v, (BLOCK, GROUP, WIDTH))
            accumulator = accumulator * rescale[:, None] + tl.sum(
                weights[:, :, None] * values_by_head, 0
            )
            total = total * rescale + tl.sum(weights, 0)
            maximum = next_max
        tl.store(result, tl.reshape(accumulator / total[:, None], (WIDTH * GROUP,)))
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def splitk_gemm_kernel(
        inputs: tl.tensor,
        weight: tl.tensor,
        partials: tl.tensor,
        M: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLITS: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_m = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        k_per_split: tl.constexpr = K // SPLITS
        k_start = pid_s * k_per_split
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        accumulator = tl.zeros((BM, BN), dtype=tl.float32)
        for ko in tl.range(0, k_per_split, BK, num_stages=3):
            rk = k_start + ko + tl.arange(0, BK)
            a = tl.load(
                inputs + rm[:, None] * K + rk[None, :],
                mask=rm[:, None] < M,
                other=0.0,
            )
            b = tl.load(weight + rn[:, None] * K + rk[None, :])
            accumulator = tl.dot(a, tl.trans(b), accumulator)
        tl.store(
            partials + (pid_s * M + rm[:, None]) * N + rn[None, :],
            accumulator,
            mask=rm[:, None] < M,
        )
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def reduce_residual_norm_kernel(
        residual: tl.tensor,
        partials: tl.tensor,
        bias: tl.tensor,
        gain: tl.tensor,
        shift: tl.tensor,
        normalized: tl.tensor,
        EPSILON: tl.constexpr,
        IN_DIM: tl.constexpr,
        ROWS: tl.constexpr,
        SPLITS: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        inner = tl.arange(0, IN_DIM)
        accumulator = tl.load(bias + inner).to(tl.float32)
        scale = tl.load(gain + inner)
        offset = tl.load(shift + inner)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        for split in tl.static_range(0, SPLITS):
            accumulator += tl.load(partials + (split * ROWS + row) * IN_DIM + inner)
        update = accumulator.to(tl.float16)
        x = tl.load(residual + row * IN_DIM + inner)
        values = (x + update).to(tl.float16).to(tl.float32)
        centered = values - tl.sum(values, 0) / IN_DIM
        inverse_std = libdevice.rsqrt(tl.sum(centered * centered, 0) / IN_DIM + EPSILON)
        hidden = (centered * inverse_std * scale + offset).to(tl.float16)
        tl.store(normalized + row * IN_DIM + inner, hidden)
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()
        else:
            pass

    @triton.jit
    def batched_gemm_kernel(
        inputs: tl.tensor,
        weight: tl.tensor,
        bias: tl.tensor,
        output: tl.tensor,
        M: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        RELU: tl.constexpr,
        USE_GDC: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        bias_values = tl.load(bias + rn)[None, :].to(tl.float32)
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        else:
            pass
        accumulator = tl.zeros((BM, BN), dtype=tl.float32)
        for ko in tl.range(0, K, BK, num_stages=3):
            rk = ko + tl.arange(0, BK)
            a = tl.load(
                inputs + rm[:, None] * K + rk[None, :],
                mask=rm[:, None] < M,
                other=0.0,
            )
            b = tl.load(weight + rn[:, None] * K + rk[None, :])
            accumulator = tl.dot(a, tl.trans(b), accumulator)
        accumulator += bias_values
        if RELU:
            accumulator = tl.maximum(accumulator, 0.0)
        else:
            pass
        tl.store(
            output + rm[:, None] * N + rn[None, :],
            accumulator.to(tl.float16),
            mask=rm[:, None] < M,
        )
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()
        else:
            pass

    @triton.jit(
        do_not_specialize=[
            "burst_slots",
            "count",
            "burst_steps",
            "req_to_token_stride",
        ]
    )
    def write_burst_slots_kernel(
        req_to_token: tl.tensor,
        req_pool_indices: tl.tensor,
        seq_lens: tl.tensor,
        burst_slots: tl.tensor,
        count: tl.tensor,
        burst_steps: tl.tensor,
        req_to_token_stride: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.arange(0, BLOCK)
        valid = row < count
        pool_row = tl.load(req_pool_indices + row, mask=valid, other=0).to(tl.int64)
        base_length = tl.load(seq_lens + row, mask=valid, other=0).to(tl.int64)
        for step in range(0, burst_steps):
            slot = tl.load(
                burst_slots + row * burst_steps + step, mask=valid, other=0
            ).to(tl.int32)
            tl.store(
                req_to_token + pool_row * req_to_token_stride + base_length + step,
                slot,
                mask=valid,
            )

    @triton.jit(
        do_not_specialize=[
            "burst_slots",
            "count",
            "capacity",
            "burst_steps",
            "decode_inputs_stride",
            "scratch_pool_row",
            "eos_token_id",
        ]
    )
    def prepare_burst_decode_kernel(
        req_pool_indices: tl.tensor,
        input_ids: tl.tensor,
        seq_lens: tl.tensor,
        burst_slots: tl.tensor,
        row_finished: tl.tensor,
        generated_counts: tl.tensor,
        max_new_tokens: tl.tensor,
        decode_inputs: tl.tensor,
        count: tl.tensor,
        capacity: tl.tensor,
        burst_steps: tl.tensor,
        decode_inputs_stride: tl.tensor,
        scratch_pool_row: tl.tensor,
        eos_token_id: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.arange(0, BLOCK)
        in_capacity = row < capacity
        in_batch = row < count
        pool_row = tl.load(req_pool_indices + row, mask=in_batch, other=0).to(tl.int64)
        finished = (
            tl.load(row_finished + pool_row, mask=in_batch, other=1).to(tl.int32) != 0
        )
        generated = tl.load(generated_counts + pool_row, mask=in_batch, other=0)
        limit = tl.load(max_new_tokens + pool_row, mask=in_batch, other=0)
        token_id = tl.load(input_ids + row, mask=in_batch, other=0).to(tl.int64)
        # note (XXXXRT666): An asynchronous prefill can emit EOS before the host retires its row.
        active = (
            in_batch & (~finished) & (generated < limit) & (token_id != eos_token_id)
        )
        # note (XXXXRT666): seq_lens was already incremented by burst_steps before launch, so step 0 attends over seq_lens - burst_steps + 1 positions.
        step_length = (
            tl.load(seq_lens + row, mask=in_batch, other=burst_steps).to(tl.int64)
            - burst_steps
            + 1
        )
        slot0 = tl.load(burst_slots + row * burst_steps, mask=in_batch, other=0).to(
            tl.int64
        )
        tl.store(
            decode_inputs + row,
            tl.where(active, pool_row, scratch_pool_row),
            mask=in_capacity,
        )
        tl.store(
            decode_inputs + decode_inputs_stride + row,
            tl.where(active, token_id, 0),
            mask=in_capacity,
        )
        tl.store(
            decode_inputs + 2 * decode_inputs_stride + row,
            tl.where(active, step_length, 1),
            mask=in_capacity,
        )
        tl.store(
            decode_inputs + 3 * decode_inputs_stride + row,
            tl.where(active, slot0, 0),
            mask=in_capacity,
        )

    @triton.jit(
        do_not_specialize=[
            "burst_slots",
            "count",
            "step",
            "burst_steps",
            "decode_inputs_stride",
            "scratch_pool_row",
            "eos_token_id",
        ]
    )
    def advance_burst_decode_kernel(
        decode_inputs: tl.tensor,
        next_token_ids: tl.tensor,
        burst_slots: tl.tensor,
        burst_tokens: tl.tensor,
        last_tokens: tl.tensor,
        row_finished: tl.tensor,
        generated_counts: tl.tensor,
        max_new_tokens: tl.tensor,
        count: tl.tensor,
        step: tl.tensor,
        burst_steps: tl.tensor,
        decode_inputs_stride: tl.tensor,
        scratch_pool_row: tl.tensor,
        eos_token_id: tl.tensor,
        BLOCK: tl.constexpr,
    ) -> None:
        row = tl.arange(0, BLOCK)
        in_batch = row < count
        pool_row = tl.load(
            decode_inputs + row, mask=in_batch, other=scratch_pool_row
        ).to(tl.int64)
        active = in_batch & (pool_row != scratch_pool_row)
        token_id = tl.load(next_token_ids + row, mask=in_batch, other=0).to(tl.int64)
        tl.store(
            burst_tokens + row * burst_steps + step,
            tl.where(active, token_id, -1),
            mask=in_batch,
        )
        tl.store(last_tokens + row, token_id, mask=active)
        generated = tl.load(generated_counts + pool_row, mask=active, other=0)
        limit = tl.load(max_new_tokens + pool_row, mask=active, other=0)
        finished_now = active & ((token_id == eos_token_id) | (generated >= limit))
        tl.store(row_finished + pool_row, 1, mask=finished_now)
        if step + 1 < burst_steps:
            next_length = (
                tl.load(
                    decode_inputs + 2 * decode_inputs_stride + row,
                    mask=active,
                    other=1,
                ).to(tl.int64)
                + 1
            )
            next_slot = tl.load(
                burst_slots + row * burst_steps + (step + 1), mask=active, other=0
            ).to(tl.int64)
            still_active = active & (~finished_now)
            tl.store(
                decode_inputs + row,
                tl.where(still_active, pool_row, scratch_pool_row),
                mask=active,
            )
            tl.store(
                decode_inputs + decode_inputs_stride + row,
                tl.where(still_active, token_id, 0),
                mask=active,
            )
            tl.store(
                decode_inputs + 2 * decode_inputs_stride + row,
                tl.where(still_active, next_length, 1),
                mask=active,
            )
            tl.store(
                decode_inputs + 3 * decode_inputs_stride + row,
                tl.where(still_active, next_slot, 0),
                mask=active,
            )
        else:
            pass

else:
    pass


def supports_fused_attention(
    config: GPTSoVITSConfig, backend: AttentionBackend
) -> bool:
    """Require one slot per token in the standard multi-head attention pool."""
    return (
        current_platform.is_cuda()
        and isinstance(backend, TritonAttnBackend)
        and not backend.enable_deterministic
        and backend.page_size == 1
        and config.hidden_size == HEADS * HEAD_DIM
        and config.intermediate_size == 2048
        and config.num_attention_heads == config.num_key_value_heads == HEADS
        and config.head_dim == HEAD_DIM
    )


def write_prefix_attention(
    projected: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    phones: torch.Tensor,
    output: torch.Tensor,
    capacity: int,
) -> None:
    """Write valid outputs and KV for packed or graph-padded prompts with independent row starts."""
    grid = (triton.cdiv(capacity, PREFILL_TILE), lengths.numel() * HEADS)
    prefix_attention_kernel[grid](
        projected,
        keys,
        values,
        slots,
        starts,
        lengths,
        phones,
        output,
        HEADS,
        HEAD_DIM,
        HEAD_DIM**-0.5 * math.log2(math.e),
        PREFILL_TILE,
        num_warps=2,
    )


def supports_pdl(device: torch.device) -> bool:
    """True on Hopper SM90+ NVIDIA GPUs where Triton supports programmatic dependent launch."""
    return (
        device.type == "cuda"
        and current_platform.is_cuda()
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


def embed_decode_fused(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    pool_rows: torch.Tensor,
    phone_counts: torch.Tensor,
    audio_embedding: torch.Tensor,
    position_table: torch.Tensor,
    position_alpha: torch.Tensor,
    *,
    max_row: int,
    req_stride: int,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute decode embeddings and request KV table offsets in one launch."""
    rows = tokens.shape[0]
    hidden_size = audio_embedding.shape[1]
    output = audio_embedding.new_empty((rows, hidden_size))
    offsets = torch.empty((rows,), dtype=torch.int64, device=tokens.device)
    if launch_pdl:
        embed_decode_kernel[(rows,)](
            tokens,
            lengths,
            pool_rows,
            phone_counts,
            audio_embedding,
            position_table,
            position_alpha,
            output,
            offsets,
            max_row,
            req_stride,
            position_table.shape[0],
            hidden_size,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        embed_decode_kernel[(rows,)](
            tokens,
            lengths,
            pool_rows,
            phone_counts,
            audio_embedding,
            position_table,
            position_alpha,
            output,
            offsets,
            max_row,
            req_stride,
            position_table.shape[0],
            hidden_size,
            False,
            num_warps=4,
        )
    return output, offsets


def decode_projection(
    inputs: torch.Tensor,
    layer: nn.Linear,
    *,
    launch_pdl: bool = False,
) -> torch.Tensor:
    """Use GEMV for small decode batches and the regular linear layer for larger matrices."""
    rows = inputs.shape[0]
    if rows > MAX_GEMV_ROWS:
        return layer(inputs)
    else:
        pass
    # note (XXXXRT666): for four rows on H200, reusing each weight for two inputs beat streaming it four times.
    tile = 2 if rows == MAX_GEMV_ROWS else 1
    output = inputs.new_empty(rows, layer.out_features)
    evict = "evict_first" if tile == 1 else ""
    if launch_pdl:
        projection_kernel[(layer.out_features // 2, rows // tile)](
            inputs,
            layer.weight,
            layer.bias,
            output,
            layer.in_features,
            layer.out_features,
            tile,
            evict,
            num_warps=2,
            launch_pdl=True,
        )
    else:
        projection_kernel[(layer.out_features // 2, rows // tile)](
            inputs,
            layer.weight,
            layer.bias,
            output,
            layer.in_features,
            layer.out_features,
            tile,
            evict,
            num_warps=2,
        )
    return output


def batched_decode_projection(
    inputs: torch.Tensor,
    layer: nn.Linear,
    *,
    relu: bool = False,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Tile-tuned FP16 Triton GEMM for batched AR decode projections."""
    rows, in_features = inputs.shape
    out_features = layer.out_features
    block_m = 16
    block_n = 32 if rows <= 32 else 64
    block_k = 128
    output = inputs.new_empty((rows, out_features))
    grid = (out_features // block_n, triton.cdiv(rows, block_m))
    if launch_pdl:
        batched_gemm_kernel[grid](
            inputs,
            layer.weight,
            layer.bias,
            output,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            relu,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        batched_gemm_kernel[grid](
            inputs,
            layer.weight,
            layer.bias,
            output,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            relu,
            False,
            num_warps=4,
        )
    return output


def splitk_residual_norm(
    residual: torch.Tensor,
    inputs: torch.Tensor,
    layer: nn.Linear,
    norm: nn.LayerNorm,
    partials: torch.Tensor,
    *,
    splits: int,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Deterministic Split-K projection followed by fused partial reduction, residual add, and LayerNorm."""
    rows, in_features = inputs.shape
    out_features = layer.out_features
    block_m = 16
    block_n = 32
    block_k = 128
    normalized = residual.new_empty((rows, out_features))
    split_grid = (out_features // block_n, splits, triton.cdiv(rows, block_m))
    if launch_pdl:
        splitk_gemm_kernel[split_grid](
            inputs,
            layer.weight,
            partials,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            splits,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
        reduce_residual_norm_kernel[(rows,)](
            residual,
            partials,
            layer.bias,
            norm.weight,
            norm.bias,
            normalized,
            norm.eps,
            out_features,
            rows,
            splits,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        splitk_gemm_kernel[split_grid](
            inputs,
            layer.weight,
            partials,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            splits,
            False,
            num_warps=4,
        )
        reduce_residual_norm_kernel[(rows,)](
            residual,
            partials,
            layer.bias,
            norm.weight,
            norm.bias,
            normalized,
            norm.eps,
            out_features,
            rows,
            splits,
            False,
            num_warps=4,
        )
    return normalized


def normalized_projection(
    residual: torch.Tensor,
    update: torch.Tensor,
    norm: nn.LayerNorm,
    projection: nn.Linear,
    *,
    relu: bool = False,
    launch_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next residual and projection together for captured one-token decode."""
    rows, inputs = residual.shape
    if rows == 1:
        block_rows, block_columns, warps = 1, 2, 2
    elif rows <= MAX_GEMV_ROWS:
        block_rows, block_columns, warps = 1, 4, 2
    elif rows <= 16:
        block_rows, block_columns, warps = 16, 16, 4
    elif rows <= 32:
        block_rows, block_columns, warps = 16, 32, 4
    else:
        block_rows, block_columns, warps = 16, 64, 4
    outputs = projection.out_features
    normalized = torch.empty_like(residual)
    projected = residual.new_empty((rows, outputs))
    grid = (outputs // block_columns, triton.cdiv(rows, block_rows))
    if launch_pdl:
        normalized_projection_kernel[grid](
            residual,
            update,
            norm.weight,
            norm.bias,
            projection.weight,
            projection.bias,
            normalized,
            projected,
            norm.eps,
            inputs,
            outputs,
            rows,
            block_rows,
            block_columns,
            relu,
            num_warps=warps,
            launch_pdl=True,
        )
    else:
        normalized_projection_kernel[grid](
            residual,
            update,
            norm.weight,
            norm.bias,
            projection.weight,
            projection.bias,
            normalized,
            projected,
            norm.eps,
            inputs,
            outputs,
            rows,
            block_rows,
            block_columns,
            relu,
            num_warps=warps,
        )
    return normalized, projected


def decode_attention(
    projected: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    *,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Attend once over each independent row and append its new key and value to the NHD pool."""
    rows = projected.shape[0]
    output = projected.new_empty(rows, HEADS * HEAD_DIM)
    # note (XXXXRT666): on H200 pairing two 64-byte heads aligns each KV read to a 128-byte cache line from 16 rows onward.
    if rows < 16:
        block, group, stages, warps = 512, 1, 2, 8
    else:
        block, group, stages, warps = 128, 2, 3, 4
    grid = (rows * HEADS // group,)
    if launch_pdl:
        decode_attention_kernel[grid](
            projected,
            keys,
            values,
            slots,
            offsets,
            lengths,
            indices,
            output,
            HEADS,
            HEAD_DIM,
            HEAD_DIM**-0.5 * math.log2(math.e),
            block,
            group,
            stages,
            use_gdc,
            num_warps=warps,
            launch_pdl=True,
        )
    else:
        decode_attention_kernel[grid](
            projected,
            keys,
            values,
            slots,
            offsets,
            lengths,
            indices,
            output,
            HEADS,
            HEAD_DIM,
            HEAD_DIM**-0.5 * math.log2(math.e),
            block,
            group,
            stages,
            False,
            num_warps=warps,
        )
    return output


def burst_block_size(rows: int) -> int:
    """Single-CTA block size for burst metadata kernels."""
    return max(BURST_BLOCK_MIN, triton.next_power_of_2(max(1, rows)))


def write_burst_slots(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    burst_slots: torch.Tensor,
) -> None:
    """Write burst_steps allocated KV slots per row into req_to_token in one launch."""
    count, burst_steps = burst_slots.shape
    block = burst_block_size(count)
    write_burst_slots_kernel[(1,)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        burst_slots,
        count,
        burst_steps,
        req_to_token.stride(0),
        block,
        num_warps=4,
    )


def prepare_burst_decode(
    req_pool_indices: torch.Tensor,
    input_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    burst_slots: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    decode_inputs: torch.Tensor,
    capacity: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Initialize graph decode_inputs for step 0 of a multi-step burst, masking already-finished and padded rows."""
    count, burst_steps = burst_slots.shape
    block = burst_block_size(capacity)
    prepare_burst_decode_kernel[(1,)](
        req_pool_indices,
        input_ids,
        seq_lens,
        burst_slots,
        row_finished,
        generated_counts,
        max_new_tokens,
        decode_inputs,
        count,
        capacity,
        burst_steps,
        decode_inputs.stride(0),
        scratch_pool_row,
        eos_token_id,
        block,
        num_warps=4,
    )


def advance_burst_decode(
    decode_inputs: torch.Tensor,
    next_token_ids: torch.Tensor,
    burst_slots: torch.Tensor,
    burst_tokens: torch.Tensor,
    last_tokens: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    count: int,
    step: int,
    burst_steps: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Record the drawn token, retire EOS or capped rows on-device, and advance decode_inputs to the next burst step."""
    block = burst_block_size(count)
    advance_burst_decode_kernel[(1,)](
        decode_inputs,
        next_token_ids,
        burst_slots,
        burst_tokens,
        last_tokens,
        row_finished,
        generated_counts,
        max_new_tokens,
        count,
        step,
        burst_steps,
        decode_inputs.stride(0),
        scratch_pool_row,
        eos_token_id,
        block,
        num_warps=4,
    )


def warm_burst_decode_kernels(
    req_to_token: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    decode_inputs: torch.Tensor,
    next_token_ids: torch.Tensor,
    burst_tokens: torch.Tensor,
    last_tokens: torch.Tensor,
    *,
    max_batch_size: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Compile the out-of-graph burst-decode Triton kernels for every reachable block size without writing state."""
    if not current_platform.is_cuda() or decode_inputs.device.type != "cuda":
        return
    else:
        pass
    device = decode_inputs.device
    dummy_indices = torch.zeros((1,), dtype=torch.int64, device=device)
    dummy_burst_slots = torch.zeros(
        (1, DECODE_BURST_STEPS), dtype=torch.int64, device=device
    )
    block = BURST_BLOCK_MIN
    limit = burst_block_size(max_batch_size)
    while block <= limit:
        write_burst_slots_kernel[(1,)](
            req_to_token,
            dummy_indices,
            dummy_indices,
            dummy_burst_slots,
            0,
            DECODE_BURST_STEPS,
            req_to_token.stride(0),
            block,
            num_warps=4,
        )
        prepare_burst_decode_kernel[(1,)](
            dummy_indices,
            dummy_indices,
            dummy_indices,
            dummy_burst_slots,
            row_finished,
            generated_counts,
            max_new_tokens,
            decode_inputs,
            0,
            0,
            DECODE_BURST_STEPS,
            decode_inputs.stride(0),
            scratch_pool_row,
            eos_token_id,
            block,
            num_warps=4,
        )
        advance_burst_decode_kernel[(1,)](
            decode_inputs,
            next_token_ids,
            dummy_burst_slots,
            burst_tokens,
            last_tokens,
            row_finished,
            generated_counts,
            max_new_tokens,
            0,
            0,
            DECODE_BURST_STEPS,
            decode_inputs.stride(0),
            scratch_pool_row,
            eos_token_id,
            block,
            num_warps=4,
        )
        block *= 2
