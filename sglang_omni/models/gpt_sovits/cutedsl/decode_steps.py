# SPDX-License-Identifier: Apache-2.0
"""Compiled launches of the text-to-semantic decode step."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
import tvm_ffi
from cutlass import cute
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

from sglang_omni.models.gpt_sovits.cutedsl.compiler import (
    compile_host,
    current_stream,
    fake_tensor,
    fake_view,
)
from sglang_omni.models.gpt_sovits.cutedsl.decode import (
    CLEAR_TILE,
    FEED_FORWARD,
    GROUP_ROWS,
    HEAD_DIM,
    HEADS,
    LOGIT_TILE,
    THREADS,
    WIDTH,
    attention_bytes,
    attention_kernel,
    embed_kernel,
    feed_forward_kernel,
    logits_bytes,
    logits_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.decode_prefetch import (
    LINE_HEAD,
    embed_and_list_kernel,
    prefetching_feed_forward_kernel,
    streamed_attention_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.primitives import pack_fragments
from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    BlockLimits,
    KernelTarget,
    block_limits,
    kernel_target,
)
from sglang_omni.models.gpt_sovits.cutedsl.sampling import VOCABULARY, sample_kernel
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel

EMBED, LAYER, LOGITS, SAMPLE = range(4)
BLOCK = (THREADS, 1, 1)
PADDED_LOGITS = cute.round_up(VOCABULARY, LOGIT_TILE)
# note (XXXXRT666): the hidden units of a feed-forward block, and the blocks that a group of eight rows then takes.
UNITS = 64
FEED_FORWARD_BLOCKS = FEED_FORWARD // UNITS
# note (XXXXRT666): the cached tokens a row that an attention block of one, two or four rows holds at a time. The first of each was the fastest on the H200. The second is what 99 KB of shared memory have room for.
WINDOWS = {1: (512,), 2: (512, 256), 4: (320, 128)}


@dataclass(frozen=True)
class Layout:
    """How a batch size is cut into blocks. head_rows rows of heads heads share an attention block that holds window cached tokens of each at a time, or none if they go straight to registers. groups groups of eight rows share a feed-forward block of units hidden units, and norm_rows is the row count of a batch smaller than one group."""

    head_rows: int
    window: int
    groups: int
    norm_rows: int
    units: int
    heads: int = 1


def layout(rows: int, target: KernelTarget, limits: BlockLimits) -> Layout:
    """Cut a batch into about as many blocks as there are SMs, or fewer where blocks that share more of their reads were faster. Measured at about 300 cached tokens a row on an H200, a 4090, a 4060 Ti, a 5090 and a 5060 Ti. Other GPUs follow the same rules."""
    row_groups = math.ceil(rows / GROUP_ROWS)
    norm_rows = min(1 << (rows - 1).bit_length(), GROUP_ROWS)
    has_long_windows = attention_bytes(2, WINDOWS[2][0]) <= limits.shared_memory
    if target.dependent_launches and not has_long_windows:
        # note (XXXXRT666): on a 5090 larger blocks are up to 6% faster as soon as small ones keep about two thirds of the SMs busy (8 and 32 rows).
        crowd = limits.processors * 2 // 3
    else:
        crowd = limits.processors
    groups = 1
    while (
        groups < min(row_groups, 4)
        and math.ceil(row_groups / groups) * FEED_FORWARD_BLOCKS > crowd
        and logits_bytes(2 * groups) <= limits.shared_memory
    ):
        groups *= 2
    # note (XXXXRT666): on a 4090 a block for every other SM was the fastest up to 32 rows.
    most_blocks = limits.processors // (1 if target.dependent_launches else 2)
    if rows > 4 and HEADS * math.ceil(rows / 4) > most_blocks:
        # note (XXXXRT666): reading the KV cache is most of a step now. Straight to registers it is faster than through windows, and two heads a block, whose tokens share cache lines, take less time than one on an H200 and a 4090, but more on a 5090. A 5060 Ti, whose 36 SMs have more than three blocks of one head each from 32 rows on, takes 7% to 9% less with two.
        blocks = HEADS // 2 * math.ceil(rows / 4)
        prefers_one_head = target.dependent_launches and not has_long_windows
        heads = 1 if prefers_one_head and 4 * blocks <= 7 * limits.processors else 2
        shares_rows = heads == 2 and blocks >= limits.processors
        return Layout(8 if shares_rows else 4, 0, groups, norm_rows, UNITS, heads)
    else:
        pass
    if target.dependent_launches:
        units = UNITS
        if has_long_windows:
            # note (XXXXRT666): two rows with full windows a block beat one row on the H200 as soon as one row a block keeps more than half of the SMs busy.
            shares_head = rows > 1 and HEADS * rows > limits.processors // 2
        else:
            # note (XXXXRT666): sharing a block costs two rows 10% on a 5060 Ti, which has an SM for each head of both.
            shares_head = 2 < rows <= GROUP_ROWS and HEADS * rows > crowd
        head_rows = 2 if shares_head else 1
    else:
        # note (XXXXRT666): blocks of half the hidden units were faster for one group of rows on the H200 without dependent launches.
        spreads = row_groups == 1 and 2 * FEED_FORWARD_BLOCKS <= limits.processors
        units = UNITS // 2 if spreads else UNITS
        head_rows = 1
    while (
        head_rows < min(rows, 4) and HEADS * math.ceil(rows / head_rows) > most_blocks
    ):
        head_rows *= 2
    if target.dependent_launches:
        window = next(
            window
            for window in WINDOWS[head_rows]
            if attention_bytes(head_rows, window) <= limits.shared_memory
        )
    else:
        window = 0
    return Layout(head_rows, window, groups, norm_rows, units)


@cute.jit
def decode_host(
    kind: cutlass.Int32,
    layer: cutlass.Int32,
    inputs: cute.Tensor,
    phone_counts: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    position_alpha: cute.Tensor,
    residual: cute.Tensor,
    kept: cute.Tensor,
    settled: cute.Tensor,
    previous_sums: cute.Tensor,
    previous_norm: cute.Tensor,
    attention_sums: cute.Tensor,
    attention_cleared: cute.Tensor,
    attention_norm: cute.Tensor,
    feed_forward_sums: cute.Tensor,
    qkv_weight: cute.Tensor,
    qkv_bias: cute.Tensor,
    output_weight: cute.Tensor,
    up_weight: cute.Tensor,
    up_bias: cute.Tensor,
    down_weight: cute.Tensor,
    following_weight: cute.Tensor,
    keys: cute.Tensor,
    values: cute.Tensor,
    slot_table: cute.Tensor,
    lines: cute.Tensor,
    logits_weight: cute.Tensor,
    logits: cute.Tensor,
    seen: cute.Tensor,
    knobs: cute.Tensor,
    top_ks: cute.Tensor,
    seeds: cute.Tensor,
    seeded: cute.Tensor,
    counts: cute.Tensor,
    rng_counter: cute.Tensor,
    output: cute.Tensor,
    eos: cutlass.Int32,
    stream: cuda.CUstream,
    head_rows: cutlass.Constexpr,
    window: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    norm_rows: cutlass.Constexpr,
    units: cutlass.Constexpr,
    heads: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """One launch, or the two of a layer. A step is one module, because a launch that follows a kernel of another module costs about 0.45 us more on an H200."""
    rows = inputs.shape[1]
    pool_rows, tokens, lengths, slots = (inputs[index, None] for index in range(4))
    is_dependent = kernel_target().dependent_launches
    if kind == EMBED:
        words = 4 * cute.round_up(rows, GROUP_ROWS) * WIDTH
        grid = (cute.math.max(rows, cute.ceil_div(words, CLEAR_TILE)), 1, 1)
        if cutlass.const_expr(is_dependent):
            embed_kernel(
                tokens,
                lengths,
                pool_rows,
                phone_counts,
                audio_embedding,
                position_table,
                position_alpha,
                residual,
                attention_sums,
                cutlass.Int32(words),
            ).launch(grid=grid, block=BLOCK, stream=stream, use_pdl=True)
        else:
            embed_and_list_kernel(
                tokens,
                lengths,
                pool_rows,
                slots,
                phone_counts,
                audio_embedding,
                position_table,
                position_alpha,
                residual,
                attention_sums,
                cutlass.Int32(words),
                slot_table,
                lines,
            ).launch(grid=grid, block=BLOCK, stream=stream)
    elif kind == LAYER:
        heads_grid = (HEADS // heads, cute.ceil_div(rows, head_rows), 1)
        units_grid = (
            FEED_FORWARD // units,
            cute.ceil_div(rows, GROUP_ROWS * groups),
            1,
        )
        if cutlass.const_expr(window > 0):
            attention_kernel(
                residual,
                previous_sums,
                previous_norm,
                kept,
                attention_cleared,
                qkv_weight,
                qkv_bias,
                output_weight,
                attention_sums,
                keys,
                values,
                slots,
                pool_rows,
                lengths,
                slot_table,
                layer,
                head_rows,
                window,
                epsilon,
            ).launch(grid=heads_grid, block=BLOCK, stream=stream, use_pdl=True)
        else:
            streamed_attention_kernel(
                residual,
                previous_sums,
                previous_norm,
                kept,
                attention_cleared,
                qkv_weight,
                qkv_bias,
                output_weight,
                attention_sums,
                keys,
                values,
                slots,
                pool_rows,
                lengths,
                slot_table,
                lines,
                up_weight,
                layer,
                head_rows,
                heads,
                epsilon,
            ).launch(grid=heads_grid, block=BLOCK, stream=stream, use_pdl=is_dependent)
        if cutlass.const_expr(is_dependent):
            feed_forward_kernel(
                kept,
                attention_sums,
                attention_norm,
                settled,
                previous_sums,
                up_weight,
                up_bias,
                down_weight,
                feed_forward_sums,
                units,
                norm_rows,
                groups,
                epsilon,
            ).launch(grid=units_grid, block=BLOCK, stream=stream, use_pdl=True)
        else:
            prefetching_feed_forward_kernel(
                kept,
                attention_sums,
                attention_norm,
                settled,
                previous_sums,
                up_weight,
                up_bias,
                down_weight,
                feed_forward_sums,
                following_weight,
                units,
                norm_rows,
                groups,
                epsilon,
            ).launch(grid=units_grid, block=BLOCK, stream=stream)
    elif kind == LOGITS:
        logits_kernel(
            residual,
            previous_sums,
            previous_norm,
            attention_cleared,
            logits_weight,
            logits,
            norm_rows,
            groups,
            epsilon,
        ).launch(
            grid=(
                PADDED_LOGITS // LOGIT_TILE,
                cute.ceil_div(rows, GROUP_ROWS * groups),
                1,
            ),
            block=BLOCK,
            stream=stream,
            use_pdl=is_dependent,
        )
    else:
        sample_kernel(
            logits,
            pool_rows,
            seen,
            knobs,
            top_ks,
            seeds,
            seeded,
            counts,
            rng_counter,
            output,
            eos,
        ).launch(grid=(rows, 1, 1), block=BLOCK, stream=stream, use_pdl=is_dependent)


@cache
def compile_decode(cut: Layout, epsilon: float) -> tvm_ffi.Function:
    rows, pool_rows, table_rows = (cutlass.sym_int64() for _ in range(3))
    half, integer, word = cutlass.Float16, cutlass.Int64, cutlass.Int32
    hidden = fake_tensor(half, rows, WIDTH)
    sums = fake_tensor(word, rows, WIDTH)
    norm = fake_tensor(half, 3, WIDTH)
    kv = fake_tensor(half, cutlass.sym_int64(), HEADS, HEAD_DIM)

    def weight(outputs: int, inputs: int) -> cute.Tensor:
        return fake_tensor(half, outputs // 16, inputs // 16, 32, 8)

    return compile_host(
        decode_host,
        cutlass.Int32(0),
        cutlass.Int32(0),
        fake_view(integer, 4, rows, alignment=8),
        fake_tensor(integer, table_rows),
        fake_tensor(half, cutlass.sym_int64(), WIDTH),
        fake_tensor(half, cutlass.sym_int64(), WIDTH),
        fake_tensor(half, 1),
        hidden,
        hidden,
        hidden,
        sums,
        norm,
        sums,
        sums,
        norm,
        sums,
        weight(3 * WIDTH, WIDTH),
        fake_tensor(half, 3 * WIDTH),
        weight(WIDTH, WIDTH),
        weight(FEED_FORWARD, WIDTH),
        fake_tensor(half, FEED_FORWARD),
        weight(WIDTH, FEED_FORWARD),
        fake_tensor(half, cutlass.sym_int64(), WIDTH // 16, 32, 8),
        kv,
        kv,
        fake_view(word, cutlass.sym_int64(), cutlass.sym_int64(), alignment=8),
        fake_tensor(word, rows, cutlass.sym_int64()),
        weight(PADDED_LOGITS, WIDTH),
        fake_tensor(cutlass.Float32, rows, VOCABULARY),
        fake_tensor(cutlass.Uint8, pool_rows, VOCABULARY),
        fake_tensor(cutlass.Float32, 3, pool_rows),
        fake_tensor(integer, pool_rows),
        fake_tensor(integer, pool_rows),
        fake_tensor(cutlass.Uint8, pool_rows),
        fake_tensor(integer, pool_rows),
        fake_tensor(integer, 1),
        fake_tensor(integer, rows),
        cutlass.Int32(0),
        constants=(
            cut.head_rows,
            cut.window,
            cut.groups,
            cut.norm_rows,
            cut.units,
            cut.heads,
            epsilon,
        ),
    )


@dataclass(frozen=True)
class SamplerState:
    """The per-pool-row state of the draws, whose last row belongs to the padding rows of a batch."""

    seen: torch.Tensor
    knobs: torch.Tensor
    top_ks: torch.Tensor
    seeds: torch.Tensor
    seeded: torch.Tensor
    counts: torch.Tensor
    rng_counter: torch.Tensor


@dataclass(frozen=True)
class LayerWeights:
    """One layer's packed projections. Each norm [3, width] is the bias of the projection before it, its gain and its shift."""

    qkv: torch.Tensor
    qkv_bias: torch.Tensor
    output: torch.Tensor
    attention_norm: torch.Tensor
    up: torch.Tensor
    up_bias: torch.Tensor
    down: torch.Tensor
    feed_forward_norm: torch.Tensor


class DecodeSteps:
    """The packed weights of one model and the launches of a decode step."""

    def __init__(
        self, model: GPTSoVITSTextToSemanticModel, sampler: SamplerState
    ) -> None:
        self.model = model
        self.sampler = sampler
        self.layers = [
            LayerWeights(
                qkv=pack_fragments(layer.qkv_projection.weight, 3 * WIDTH),
                qkv_bias=layer.qkv_projection.bias,
                output=pack_fragments(layer.output_projection.weight, WIDTH),
                attention_norm=torch.stack(
                    (
                        layer.output_projection.bias,
                        layer.attention_norm.weight,
                        layer.attention_norm.bias,
                    )
                ),
                up=pack_fragments(layer.up_projection.weight, FEED_FORWARD),
                up_bias=layer.up_projection.bias,
                down=pack_fragments(layer.down_projection.weight, WIDTH),
                feed_forward_norm=torch.stack(
                    (
                        layer.down_projection.bias,
                        layer.feed_forward_norm.weight,
                        layer.feed_forward_norm.bias,
                    )
                ),
            )
            for layer in model.layers
        ]
        self.head = pack_fragments(model.semantic_head.weight, PADDED_LOGITS)
        self.epsilon = model.layers[0].attention_norm.eps

    def launch(
        self,
        inputs: torch.Tensor,
        kv_pool: MHATokenToKVPool,
        slot_table: torch.Tensor,
        logits: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Logits [rows, vocab] and the next ids [rows] of inputs [4, rows]: pool rows, tokens, lengths that count the new token, and the KV slots its keys and values go to. Slot zero marks a padding row."""
        model, sampler = self.model, self.sampler
        rows = inputs.shape[1]
        target = kernel_target()
        compiled = compile_decode(layout(rows, target, block_limits()), self.epsilon)
        stream = current_stream()
        padded = cute.round_up(rows, GROUP_ROWS)
        device = inputs.device
        # note (XXXXRT666): the updates of the last attention and feed-forward block as fixed-point sums, for even and odd layers.
        sums = torch.empty((4, padded, WIDTH), dtype=torch.int32, device=device)
        attention_sums, feed_forward_sums = sums[:2, :rows], sums[2:, :rows]
        hidden = torch.empty((5, rows, WIDTH), dtype=torch.float16, device=device)
        listed = 0 if target.dependent_launches else slot_table.shape[1]
        lines = torch.empty(
            (rows, LINE_HEAD + listed), dtype=torch.int32, device=device
        )

        def run(kind: int, index: int) -> None:
            now, before = index % 2, (index + 1) % 2
            last = len(self.layers) - 1
            layer = self.layers[min(index, last)]
            following = self.layers[index + 1].qkv if index < last else self.head
            compiled(
                kind,
                index,
                inputs,
                model.request_phone_counts,
                model.audio_embedding.weight,
                model.position_table,
                model.audio_position_alpha.view(1),
                hidden[4] if index == 0 else hidden[2 + before],
                hidden[now],
                hidden[2 + now],
                feed_forward_sums[before],
                self.layers[max(index - 1, 0)].feed_forward_norm,
                attention_sums[now],
                attention_sums[before],
                layer.attention_norm,
                feed_forward_sums[now],
                layer.qkv,
                layer.qkv_bias,
                layer.output,
                layer.up,
                layer.up_bias,
                layer.down,
                following,
                kv_pool.get_key_buffer(min(index, last)),
                kv_pool.get_value_buffer(min(index, last)),
                slot_table,
                lines,
                self.head,
                logits,
                sampler.seen.view(torch.uint8),
                sampler.knobs,
                sampler.top_ks,
                sampler.seeds,
                sampler.seeded.view(torch.uint8),
                sampler.counts,
                sampler.rng_counter,
                output,
                model.config.eos_token_id,
                stream,
            )

        run(EMBED, 0)
        for index in range(len(self.layers)):
            run(LAYER, index)
        run(LOGITS, len(self.layers))
        run(SAMPLE, len(self.layers))
