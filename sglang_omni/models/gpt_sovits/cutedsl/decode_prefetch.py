# SPDX-License-Identifier: Apache-2.0
"""The attention of large batches, which reads the KV cache straight to registers, and the decode kernels of GPUs without dependent launches.

There a kernel cannot start before the one ahead of it ends, so each asks for the weights of the next one, which reach the L2 cache while it runs, and the embedding kernel leaves a table of the cached slots of every row.
"""

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.decode import (
    GROUP_ROWS,
    HEAD_DIM,
    HIDDEN_STRIDE,
    LOWEST,
    QKV_WIDTH,
    SCORE_SCALE,
    SLOT_STRIDE,
    THREADS,
    WARPS,
    WIDTH,
    embed_row,
    feed_forward_block,
    finish_norm_spread,
    load_biases,
    load_output_fragments,
    load_qkv_fragments,
    project_attended,
    project_attention_inputs,
)
from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    Fragment,
    halves,
    load_words,
    load_words_or_zero,
    multiply_add,
    pointer,
    recast,
    release_next,
    shared_array,
    warp_max,
    warp_sum,
)
from sglang_omni.models.gpt_sovits.cutedsl.runtime import kernel_target

# note (XXXXRT666): a line of the table is the number of cached tokens and the slot of the new one, then from here on the slots of the cached ones.
LINE_HEAD = 8
CACHE_LINE_BYTES = 128
# note (XXXXRT666): the weights of every kernel are larger. All of them took up to 3% longer on an H200, and the L2 cache of the RTX 30 series has 2 to 6 MB.
PREFETCH_BYTES = 1 << 20
# note (XXXXRT666): the tokens of a row that a warp and a lane take at a time, divided by the heads of a block.
WARP_TOKENS, LANE_TOKENS = 64, 8


@cute.jit
def prefetch(weight: cute.Tensor) -> None:
    """A block's share of the start of the next kernel's weights."""
    thread, _, _ = cute.arch.thread_idx()
    column, row, _ = cute.arch.block_idx()
    columns, rows, _ = cute.arch.grid_dim()
    first = (row * columns + column) * THREADS + thread
    start = pointer(weight, cutlass.Uint8).toint()
    for line in range(
        first, PREFETCH_BYTES // CACHE_LINE_BYTES, rows * columns * THREADS
    ):
        cute.arch.inline_ptx(
            "prefetch.global.L2 [{$r0}];",
            read_only_args=[start + cutlass.Int64(line) * CACHE_LINE_BYTES],
        )


@cute.kernel
def embed_and_list_kernel(
    tokens: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: cute.Tensor,
    slots: cute.Tensor,
    phone_counts: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    position_alpha: cute.Tensor,
    residual: cute.Tensor,
    sums: cute.Tensor,
    sum_words: cutlass.Int32,
    slot_table: cute.Tensor,
    lines: cute.Tensor,
) -> None:
    """embed_kernel, and the line of each row in the table of cached slots."""
    embed_row(
        tokens,
        lengths,
        pool_rows,
        phone_counts,
        audio_embedding,
        position_table,
        position_alpha,
        residual,
        sums,
        sum_words,
    )
    row, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    if row < tokens.shape[0]:
        pool_row = cute.math.min(
            cutlass.Int32(pool_rows[row]), cutlass.Int32(slot_table.shape[0] - 1)
        )
        cached = cutlass.Int32(lengths[row]) - 1
        source = (
            pointer(slot_table, cutlass.Int32)
            + cutlass.Int64(pool_row) * slot_table.stride[0]
        )
        line = pointer(lines, cutlass.Int32) + cutlass.Int64(row) * lines.stride[0]
        if thread == 0:
            line.store(cached)
            (line + 1).store(cutlass.Int32(slots[row]))
        else:
            pass
        for token in range(thread, cached, THREADS):
            (line + LINE_HEAD + token).store((source + token).load())
    else:
        pass


@cute.jit
def load_slots(
    slots: cutlass.Array,
    row_slots: cutlass.Pointer,
    token: cutlass.Int32,
    cached: cutlass.Int32,
    heads: cutlass.Constexpr,
) -> None:
    """The slots of a lane's tokens, eight apart from token on."""
    for index in cutlass.range_constexpr(LANE_TOKENS // heads):
        slot = cutlass.Int32(0)
        if token + index * 8 < cached:
            slot = (row_slots + token + index * 8).load()
        else:
            pass
        slots[index] = slot


@cute.jit
def load_tokens(
    fragments: cutlass.Array,
    source: cutlass.Pointer,
    slots: cutlass.Array,
    token: cutlass.Int32,
    cached: cutlass.Int32,
    heads: cutlass.Constexpr,
) -> None:
    """16 bytes of each of those tokens for every head, zero past the cached ones."""
    tokens = LANE_TOKENS // heads
    for index in cutlass.range_constexpr(tokens):
        for own in cutlass.range_constexpr(heads):
            words = load_words_or_zero(
                source
                + cutlass.Int64(slots[index]) * (WIDTH // 2)
                + own * (HEAD_DIM // 2),
                token + index * 8 < cached,
            )
            for word in cutlass.range_constexpr(4):
                fragments[(own * tokens + index) * 4 + word] = words[word]


@cute.jit
def attend_cached(
    sums: cutlass.Array,
    maxima: cutlass.Array,
    masses: cutlass.Array,
    queries: list[Fragment],
    keys: cutlass.Pointer,
    values: cutlass.Pointer,
    row_slots: cutlass.Pointer,
    cached: cutlass.Int32,
    key_fragments: cutlass.Array,
    value_fragments: cutlass.Array,
    slots: cutlass.Array,
    part: cutlass.Int32,
    warps_per_row: cutlass.Constexpr,
    heads: cutlass.Constexpr,
) -> None:
    """Add a warp's share of a row's cached tokens to what the new one gave. The softmax runs along: every weight is relative to the largest score so far, and what was summed before decays when that rises."""
    thread, _, _ = cute.arch.thread_idx()
    group = (thread & 31) >> 2
    head_tokens = LANE_TOKENS // heads
    warp_tokens = WARP_TOKENS // heads
    step = warps_per_row * warp_tokens
    for token in range(part * warp_tokens + group, cached + group, step):
        tokens = [
            tuple(key_fragments[index * 4 + word] for word in range(4))
            for index in range(LANE_TOKENS)
        ]
        # note (XXXXRT666): every column of the second operand is the query, so each lane gets the scores of the tokens whose values it holds.
        tile_queries = [queries[tile * heads // 4] for tile in range(4)]
        tiles = [
            multiply_add(
                (cutlass.Float32(0),) * 4,
                (first[0], second[0], first[1], second[1]),
                query[:2],
            )
            for first, second, query in zip(
                tokens[::2], tokens[1::2], tile_queries, strict=True
            )
        ]
        tiles = [
            multiply_add(total, (first[2], second[2], first[3], second[3]), query[2:])
            for total, first, second, query in zip(
                tiles, tokens[::2], tokens[1::2], tile_queries, strict=True
            )
        ]
        token_values = [
            halves([value_fragments[index * 4 + word] for word in range(4)])
            for index in range(LANE_TOKENS)
        ]
        following = token + step
        if following - group < cached:
            load_tokens(key_fragments, keys, slots, following, cached, heads)
            load_tokens(value_fragments, values, slots, following, cached, heads)
            load_slots(slots, row_slots, following + step, cached, heads)
        else:
            pass
        for own in cutlass.range_constexpr(heads):
            first_token = own * head_tokens
            scores = [
                cutlass.select_(
                    token + index * 8 < cached,
                    tiles[(first_token + index) // 2][index % 2 * 2] * SCORE_SCALE,
                    cutlass.Float32(LOWEST),
                )
                for index in range(head_tokens)
            ]
            top = maxima[own]
            for score in scores:
                top = cute.arch.fmax(top, score)
            top = warp_max(top, (4, 8, 16))
            decay = cute.arch.exp2(maxima[own] - top)
            maxima[own] = top
            mass = masses[own] * decay
            for channel in cutlass.range_constexpr(8):
                sums[own * 8 + channel] = sums[own * 8 + channel] * decay
            for index in cutlass.range_constexpr(head_tokens):
                weight = cute.arch.exp2(scores[index] - top)
                mass = mass + weight
                for channel in cutlass.range_constexpr(8):
                    sums[own * 8 + channel] = (
                        sums[own * 8 + channel]
                        + weight * token_values[first_token + index][channel]
                    )
            masses[own] = mass


@cute.kernel
def streamed_attention_kernel(
    residual: cute.Tensor,
    residual_sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor,
    cleared: cute.Tensor,
    qkv_weight: cute.Tensor,
    qkv_bias: cute.Tensor,
    output_weight: cute.Tensor,
    sums: cute.Tensor,
    keys: cute.Tensor,
    values: cute.Tensor,
    slots_of_new: cute.Tensor,
    pool_rows: cute.Tensor,
    lengths: cute.Tensor,
    slot_table: cute.Tensor,
    lines: cute.Tensor,
    following_weight: cute.Tensor,
    layer: cutlass.Int32,
    head_rows: cutlass.Constexpr,
    heads: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """heads heads of head_rows rows, as attention_kernel does one. Cached keys and values go to registers, 64 tokens of a head a warp at a time and one step ahead of their use, and the first ones before the wait.

    Two heads of a token are one cache line, and blocks that follow each other read neighbouring heads of the same tokens. The table lines saves GPUs without dependent launches one round trip to memory. It is new in every step, so a kernel that starts before the last one ends reads the tables of the pool instead.
    """
    release_next()
    column, block_row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    head = column * heads
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    warps_per_row = WARPS // head_rows
    mine, part = warp // warps_per_row, warp % warps_per_row
    row0 = block_row * head_rows
    rows = cute.math.min(cutlass.Int32(residual.shape[0]), row0 + head_rows)
    width, stride = heads * QKV_WIDTH, heads * HEAD_DIM + SLOT_STRIDE
    hidden = shared_array(cutlass.Uint32, GROUP_ROWS * HIDDEN_STRIDE // 2)
    partials = shared_array(cutlass.Float32, head_rows * WARPS * width)
    projected = shared_array(cutlass.Uint32, head_rows * (width // 2))
    projected_halves = recast(projected, cutlass.Float16)
    weighted = shared_array(cutlass.Float32, WARPS * heads * HEAD_DIM)
    statistics = shared_array(cutlass.Float32, 2 * heads * WARPS)
    attended = shared_array(cutlass.Uint32, GROUP_ROWS * stride // 2)

    is_dependent = kernel_target().dependent_launches
    table = pointer(slot_table if is_dependent else lines, cutlass.Int32)
    table_stride = slot_table.stride[0] if is_dependent else lines.stride[0]
    row_slots = []
    cached, line_row = cutlass.Int32(0), cutlass.Int32(row0 + mine)
    for index in cutlass.range_constexpr(head_rows):
        slot = cutlass.Int32(0)
        if row0 + index < rows:
            if cutlass.const_expr(is_dependent):
                slot = cutlass.Int32(slots_of_new[row0 + index])
                if index == mine:
                    cached = cutlass.Int32(lengths[row0 + index]) - 1
                    line_row = cute.math.min(
                        cutlass.Int32(pool_rows[row0 + index]),
                        cutlass.Int32(slot_table.shape[0] - 1),
                    )
                else:
                    pass
            else:
                line = table + cutlass.Int64(row0 + index) * table_stride
                slot = (line + 1).load()
                if index == mine:
                    cached = line.load()
                else:
                    pass
        else:
            pass
        row_slots.append(slot)
    my_slots = (
        table
        + cutlass.Int64(line_row) * table_stride
        + (0 if is_dependent else LINE_HEAD)
    )
    warp_tokens = WARP_TOKENS // heads
    token = part * warp_tokens + group
    slots = cutlass.Array(cutlass.Int32, LANE_TOKENS // heads)
    load_slots(slots, my_slots, token, cached, heads)
    offset = head * (HEAD_DIM // 2) + quad * 4
    my_keys = pointer(keys, cutlass.Uint32) + offset
    my_values = pointer(values, cutlass.Uint32) + offset
    key_fragments = cutlass.Array(cutlass.Uint32, LANE_TOKENS * 4)
    value_fragments = cutlass.Array(cutlass.Uint32, LANE_TOKENS * 4)
    if cutlass.const_expr(is_dependent):
        load_tokens(key_fragments, my_keys, slots, token, cached, heads)
        load_tokens(value_fragments, my_values, slots, token, cached, heads)
    else:
        pass
    qkv_fragments = load_qkv_fragments(qkv_weight, head)
    biases = cutlass.Array(cutlass.Float32, cute.ceil_div(width * head_rows, THREADS))
    load_biases(biases, qkv_bias, head, head_rows, heads)
    if cutlass.const_expr(not is_dependent):
        prefetch(following_weight)
        load_tokens(key_fragments, my_keys, slots, token, cached, heads)
        load_tokens(value_fragments, my_values, slots, token, cached, heads)
    else:
        pass
    load_slots(slots, my_slots, token + warps_per_row * warp_tokens, cached, heads)
    finish_norm_spread(
        hidden,
        residual,
        residual_sums,
        norm,
        kept,
        cleared,
        row0,
        rows,
        head == 0,
        layer == 0,
        head_rows,
        epsilon,
    )
    p.barrier_cta_sync()
    output_fragments = load_output_fragments(output_weight, head, heads)
    project_attention_inputs(
        partials,
        projected_halves,
        hidden,
        qkv_fragments,
        qkv_weight,
        biases,
        row_slots,
        keys,
        values,
        head,
        head_rows,
        heads,
    )
    p.barrier_cta_sync()

    queries = []
    maxima, masses = (cutlass.Array(cutlass.Float32, heads) for _ in range(2))
    value_sums = cutlass.Array(cutlass.Float32, 8 * heads)
    for own in cutlass.range_constexpr(heads):
        my_projected = projected + (mine * width + own * QKV_WIDTH) // 2 + quad * 4
        queries.append(load_words(my_projected))
        maxima[own], masses[own] = cutlass.Float32(LOWEST), cutlass.Float32(0)
        for channel in cutlass.range_constexpr(8):
            value_sums[own * 8 + channel] = cutlass.Float32(0)
        if part == 0:
            lane_halves = projected_halves + mine * width + own * QKV_WIDTH + lane
            maxima[own] = (
                warp_sum(
                    cutlass.Float32(lane_halves.load())
                    * cutlass.Float32((lane_halves + HEAD_DIM).load())
                )
                * SCORE_SCALE
            )
            if group == 0:
                masses[own] = cutlass.Float32(1)
                own_value = halves(load_words(my_projected + HEAD_DIM))
                for channel in cutlass.range_constexpr(8):
                    value_sums[own * 8 + channel] = own_value[channel]
            else:
                pass
        else:
            pass
    attend_cached(
        value_sums,
        maxima,
        masses,
        queries,
        my_keys,
        my_values,
        my_slots,
        cached,
        key_fragments,
        value_fragments,
        slots,
        part,
        warps_per_row,
        heads,
    )
    for own in cutlass.range_constexpr(heads):
        mass = masses[own]
        for distance in cutlass.range_constexpr(2, 5):
            mass = mass + cute.arch.shuffle_sync_bfly(mass, 1 << distance)
            for channel in cutlass.range_constexpr(8):
                index = own * 8 + channel
                value_sums[index] = value_sums[index] + cute.arch.shuffle_sync_bfly(
                    value_sums[index], 1 << distance
                )
        if group == 0:
            target = weighted + (warp * heads + own) * HEAD_DIM + quad * 8
            for channel in cutlass.range_constexpr(8):
                (target + channel).store(value_sums[own * 8 + channel])
            if quad == 0:
                entry = statistics + (warp * heads + own) * 2
                entry.store(maxima[own])
                (entry + 1).store(mass)
            else:
                pass
        else:
            pass
    p.barrier_cta_sync()
    for own in cutlass.range_constexpr(heads):
        # note (XXXXRT666): rows past head_rows stay zero for the eight columns of a fragment.
        value = cutlass.Float32(0)
        if warp < head_rows:
            slot = row_slots[0]
            for other in cutlass.range_constexpr(1, head_rows):
                slot = cutlass.select_(warp == other, row_slots[other], slot)
            if slot != 0:
                top, total = cutlass.Float32(LOWEST), cutlass.Float32(0)
                for index in cutlass.range_constexpr(warps_per_row):
                    source = (warp * warps_per_row + index) * heads + own
                    top = cute.arch.fmax(top, (statistics + source * 2).load())
                for index in cutlass.range_constexpr(warps_per_row):
                    source = (warp * warps_per_row + index) * heads + own
                    entry = statistics + source * 2
                    decay = cute.arch.exp2(entry.load() - top)
                    total = total + (entry + 1).load() * decay
                    value = value + (weighted + source * HEAD_DIM + lane).load() * decay
                value = value / total
            else:
                pass
        else:
            pass
        target = recast(attended, cutlass.Float16) + warp * stride + own * HEAD_DIM
        (target + lane).store(cutlass.Float16(value))
    p.barrier_cta_sync()
    project_attended(attended, output_fragments, sums, row0, rows, head_rows, stride)


@cute.kernel
def prefetching_feed_forward_kernel(
    residual: cute.Tensor,
    residual_sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor,
    cleared: cute.Tensor,
    up_weight: cute.Tensor,
    up_bias: cute.Tensor,
    down_weight: cute.Tensor,
    sums: cute.Tensor,
    following_weight: cute.Tensor,
    units: cutlass.Constexpr,
    norm_rows: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    prefetch(following_weight)
    feed_forward_block(
        residual,
        residual_sums,
        norm,
        kept,
        cleared,
        up_weight,
        up_bias,
        down_weight,
        sums,
        units,
        norm_rows,
        groups,
        epsilon,
    )
