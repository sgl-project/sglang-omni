# SPDX-License-Identifier: Apache-2.0
"""One text-to-semantic decode step as a chain of dependent launches, two per layer: attention, then the feed-forward block.

Every kernel lets the next one start at once, reads its weights and the committed KV cache, waits for the previous kernel, and only then touches what that kernel wrote. A kernel therefore finishes the previous block itself: it adds the summed update to the residual and normalizes before its own projection. Blocks have eight warps, and weights are packed so that a lane reads its tile fragment with one 16-byte load.
"""

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    FIXED_POINT_SCALE,
    NATURAL_TO_BINARY,
    Fragment,
    add_pair,
    await_previous,
    clear_words,
    halves,
    high_half,
    load_words,
    low_half,
    multiply_add,
    multiply_tiles,
    pack_halves,
    pointer,
    recast,
    release_next,
    round_half,
    shared_array,
    split_pair,
    store_words,
    warp_max,
    warp_sum,
)

THREADS = 256
WARPS = 8
HEADS = 16
HEAD_DIM = 32
WIDTH = 512
FEED_FORWARD = 2048
GROUP_ROWS = 8
LOGIT_TILE = 128
CLEAR_TILE = 1024
# note (XXXXRT666): 16 bytes past a power of two, so that the rows of one fragment lie in different shared memory banks.
HIDDEN_STRIDE = 520
OUTPUT_STRIDE = 40
SLOT_STRIDE = 8
QKV_WIDTH = 3 * HEAD_DIM
LOWEST = -1e30
# note (XXXXRT666): the weights of the softmax are powers of two.
SCORE_SCALE = HEAD_DIM**-0.5 * NATURAL_TO_BINARY
ZERO_WORD = cutlass.Uint32(0)
ZERO_FRAGMENT = (ZERO_WORD,) * 4


def attention_bytes(head_rows: int, window: int) -> int:
    """The shared memory of an attention block with a window of cached tokens a row."""
    row_words = (
        window * HEAD_DIM
        + (window + SLOT_STRIDE)
        + max(WARPS * QKV_WIDTH, window)
        + QKV_WIDTH // 2
    )
    words = GROUP_ROWS * (HIDDEN_STRIDE + OUTPUT_STRIDE) // 2 + WARPS * (HEAD_DIM + 4)
    return 4 * (head_rows * row_words + words)


def logits_bytes(groups: int) -> int:
    """The shared memory of a block of logits for groups of rows, more than a feed-forward block takes."""
    return 4 * groups * GROUP_ROWS * (HIDDEN_STRIDE // 2 + WARPS * LOGIT_TILE)


@cute.jit
def embed_row(
    tokens: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: cute.Tensor,
    phone_counts: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    position_alpha: cute.Tensor,
    residual: cute.Tensor,
    sums: cute.Tensor,
    sum_words: cutlass.Int32,
) -> None:
    """Clear the update sums and embed one row per block."""
    release_next()
    row, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    scale = cutlass.Float32(position_alpha[0])
    await_previous()
    start = row * CLEAR_TILE + thread * 4
    if start < sum_words:
        clear_words(pointer(sums, cutlass.Uint32) + start)
    else:
        pass
    if row < tokens.shape[0]:
        pool_row = cute.math.min(
            cutlass.Int32(pool_rows[row]), cutlass.Int32(phone_counts.shape[0] - 1)
        )
        position = (
            cutlass.Int32(lengths[row]) - 1 - cutlass.Int32(phone_counts[pool_row])
        )
        position = cute.math.min(
            cute.math.max(position, cutlass.Int32(0)),
            cutlass.Int32(position_table.shape[0] - 1),
        )
        word = pointer(audio_embedding, cutlass.Uint32)[
            cutlass.Int64(tokens[row]) * (WIDTH // 2) + thread
        ]
        encoding = pointer(position_table, cutlass.Uint32)[
            cutlass.Int64(position) * (WIDTH // 2) + thread
        ]
        (pointer(residual, cutlass.Uint32) + row * (WIDTH // 2) + thread).store(
            pack_halves(
                low_half(word) + round_half(scale * low_half(encoding)),
                high_half(word) + round_half(scale * high_half(encoding)),
            )
        )
    else:
        pass


@cute.kernel
def embed_kernel(
    tokens: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: cute.Tensor,
    phone_counts: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    position_alpha: cute.Tensor,
    residual: cute.Tensor,
    sums: cute.Tensor,
    sum_words: cutlass.Int32,
) -> None:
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


@cute.jit
def finish_norm(
    hidden: cutlass.Pointer,
    residual: cute.Tensor,
    sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor | None,
    cleared: cute.Tensor,
    first_row: cutlass.Int32,
    rows: cutlass.Int32,
    stores: cutlass.Boolean,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """hidden = norm(residual + update), with one warp per row and group of eight rows and 16 channels per lane."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    channel = lane * 16
    constants = pointer(norm, cutlass.Uint32)
    bias, gain, shift = [], [], []
    for part in cutlass.range_constexpr(2):
        for index, target in enumerate((bias, gain, shift)):
            target.extend(
                halves(
                    load_words(constants + index * (WIDTH // 2) + lane * 8 + part * 4)
                )
            )
    await_previous()
    for group in cutlass.range_constexpr(groups):
        row = first_row + group * GROUP_ROWS + warp
        target = hidden + (group * GROUP_ROWS + warp) * (HIDDEN_STRIDE // 2) + lane * 8
        if row >= rows:
            clear_words(target)
            clear_words(target + 4)
        else:
            values = []
            for part in cutlass.range_constexpr(2):
                values.extend(
                    halves(
                        load_words(
                            pointer(residual, cutlass.Uint32)
                            + row * (WIDTH // 2)
                            + lane * 8
                            + part * 4
                        )
                    )
                )
            updates = []
            for part in cutlass.range_constexpr(4):
                updates.extend(
                    load_words(
                        pointer(sums, cutlass.Uint32) + row * WIDTH + channel + part * 4
                    )
                )
            mean, square = cutlass.Float32(0), cutlass.Float32(0)
            for index in cutlass.range_constexpr(16):
                pair = index % 8 * 2
                if cutlass.const_expr(index < 8):
                    update = cutlass.Int32(updates[pair])
                else:
                    update = split_pair(updates[pair], updates[pair + 1])
                value = round_half(
                    values[index]
                    + round_half(
                        cutlass.Float32(update) * (1.0 / FIXED_POINT_SCALE)
                        + bias[index]
                    )
                )
                values[index] = value
                mean = mean + value
                square = square + value * value
            mean = warp_sum(mean) * (1.0 / WIDTH)
            square = warp_sum(square) * (1.0 / WIDTH)
            factor = cute.math.rsqrt(square - mean * mean + epsilon)
            words = []
            for index in cutlass.range_constexpr(8):
                first, second = index * 2, index * 2 + 1
                words.append(
                    pack_halves(
                        (values[first] - mean) * factor * gain[first] + shift[first],
                        (values[second] - mean) * factor * gain[second] + shift[second],
                    )
                )
            store_words(target, tuple(words[:4]))
            store_words(target + 4, tuple(words[4:]))
            if stores:
                if cutlass.const_expr(kept is not None):
                    keep = pointer(kept, cutlass.Uint32) + row * (WIDTH // 2) + lane * 8
                    store_words(keep, tuple(words[:4]))
                    store_words(keep + 4, tuple(words[4:]))
                else:
                    pass
                for part in cutlass.range_constexpr(4):
                    clear_words(
                        pointer(cleared, cutlass.Uint32)
                        + row * WIDTH
                        + channel
                        + part * 4
                    )
            else:
                pass


@cute.jit
def finish_norm_spread(
    hidden: cutlass.Pointer,
    residual: cute.Tensor,
    sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor | None,
    cleared: cute.Tensor,
    first_row: cutlass.Int32,
    rows: cutlass.Int32,
    stores: cutlass.Boolean,
    is_input: cutlass.Boolean,
    block_rows: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """finish_norm for a block of up to four rows, each spread over several warps.

    A lane takes channels c, c + 1, c + 8 and c + 9, which one 16-byte load of the paired sums covers. is_input marks hidden states that come from the embedding and are used as they are.
    """
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    spread = 4 if block_rows == 1 else WARPS // block_rows
    quads = 4 // spread
    mine, part = warp // spread, warp % spread
    row = first_row + mine
    live = (warp < block_rows * spread) & (row < rows)
    statistics = shared_array(cutlass.Float32, 2 * WARPS)
    constants = pointer(norm, cutlass.Uint32)
    words, bias, gain, shift = [], [], [], []
    for index in cutlass.range_constexpr(quads):
        quad = (part * 32 + lane) * quads + index
        words.append((quad >> 2) * 8 + (quad & 3))
        for half in cutlass.range_constexpr(2):
            for offset, target in enumerate((bias, gain, shift)):
                target.append(
                    (constants + offset * (WIDTH // 2) + words[index] + half * 4).load()
                )
    for index in cutlass.range_constexpr(GROUP_ROWS * (WIDTH // 4) // THREADS):
        cell = thread + index * THREADS
        empty_row = cell >> 7
        if (empty_row >= block_rows) | (first_row + empty_row >= rows):
            address = hidden + empty_row * (HIDDEN_STRIDE // 2) + (cell & 127) * 2
            address.store(ZERO_WORD)
            (address + 1).store(ZERO_WORD)
        else:
            pass
    await_previous()
    values = cutlass.Array(cutlass.Float32, 4 * quads)
    mean, square = cutlass.Float32(0), cutlass.Float32(0)
    if live:
        residuals, updates = [], []
        for index in cutlass.range_constexpr(quads):
            source = pointer(residual, cutlass.Uint32) + row * (WIDTH // 2)
            residuals.append((source + words[index]).load())
            residuals.append((source + words[index] + 4).load())
            updates.append(
                load_words(
                    pointer(sums, cutlass.Uint32)
                    + row * WIDTH
                    + (words[index] >> 3) * 16
                    + (words[index] & 3) * 4
                )
            )
        for index in cutlass.range_constexpr(quads):
            total = updates[index]
            added = (
                cutlass.Int32(total[0]),
                cutlass.Int32(total[2]),
                split_pair(total[0], total[1]),
                split_pair(total[2], total[3]),
            )
            before = halves(tuple(residuals[index * 2 : index * 2 + 2]))
            biases = halves(tuple(bias[index * 2 : index * 2 + 2]))
            for channel in cutlass.range_constexpr(4):
                value = round_half(
                    before[channel]
                    + round_half(
                        cutlass.Float32(added[channel]) * (1.0 / FIXED_POINT_SCALE)
                        + biases[channel]
                    )
                )
                value = cutlass.select_(is_input, before[channel], value)
                values[index * 4 + channel] = value
                mean = mean + value
                square = square + value * value
        mean = warp_sum(mean)
        square = warp_sum(square)
        if lane == 0:
            (statistics + warp * 2).store(mean)
            (statistics + warp * 2 + 1).store(square)
        else:
            pass
    else:
        pass
    p.barrier_cta_sync()
    if live:
        mean, square = cutlass.Float32(0), cutlass.Float32(0)
        for index in cutlass.range_constexpr(spread):
            entry = statistics + (mine * spread + index) * 2
            mean = mean + entry.load()
            square = square + (entry + 1).load()
        mean = mean * (1.0 / WIDTH)
        factor = cute.math.rsqrt(square * (1.0 / WIDTH) - mean * mean + epsilon)
        for index in cutlass.range_constexpr(quads):
            gains = halves(tuple(gain[index * 2 : index * 2 + 2]))
            shifts = halves(tuple(shift[index * 2 : index * 2 + 2]))
            finished = []
            for channel in cutlass.range_constexpr(4):
                value = values[index * 4 + channel]
                finished.append(
                    cutlass.select_(
                        is_input,
                        value,
                        (value - mean) * factor * gains[channel] + shifts[channel],
                    )
                )
            for half in cutlass.range_constexpr(2):
                word = pack_halves(finished[half * 2], finished[half * 2 + 1])
                (hidden + mine * (HIDDEN_STRIDE // 2) + words[index] + half * 4).store(
                    word
                )
                if cutlass.const_expr(kept is not None):
                    if stores:
                        (
                            pointer(kept, cutlass.Uint32)
                            + row * (WIDTH // 2)
                            + words[index]
                            + half * 4
                        ).store(word)
                    else:
                        pass
                else:
                    pass
            if stores:
                clear_words(
                    pointer(cleared, cutlass.Uint32)
                    + row * WIDTH
                    + (words[index] >> 3) * 16
                    + (words[index] & 3) * 4
                )
            else:
                pass
    else:
        pass


@cute.jit
def load_window(
    key_window: cutlass.Pointer,
    value_window: cutlass.Pointer,
    window_slots: cutlass.Pointer,
    keys: cute.Tensor,
    values: cute.Tensor,
    head: cutlass.Int32,
    part: cutlass.Int32,
    count: cutlass.Int32,
    warps_per_row: cutlass.Constexpr,
) -> None:
    """Start the copy of this row's cached keys and values for the tokens in window_slots."""
    thread, _, _ = cute.arch.thread_idx()
    group, quad = (thread & 31) >> 2, thread & 3
    source = head * (HEAD_DIM // 2) + quad * 4
    for start in range(part * 64 + group, count + group, warps_per_row * 64):
        for index in cutlass.range_constexpr(8):
            token = start + index * 8
            key = key_window + token * (HEAD_DIM // 2) + quad * 4
            value = value_window + token * (HEAD_DIM // 2) + quad * 4
            if token < count:
                offset = (
                    cutlass.Int64((window_slots + token).load()) * (WIDTH // 2) + source
                )
                p.cp_async_shared_global(
                    key, pointer(keys, cutlass.Uint32) + offset, 16, "cg"
                )
                p.cp_async_shared_global(
                    value, pointer(values, cutlass.Uint32) + offset, 16, "cg"
                )
            else:
                clear_words(key)
                clear_words(value)
    cute.arch.cp_async_commit_group()


@cute.jit
def load_slots(
    window_slots: cutlass.Pointer,
    slot_table: cutlass.Pointer,
    part: cutlass.Int32,
    count: cutlass.Int32,
    warps_per_row: cutlass.Constexpr,
) -> None:
    """Start the copy of the KV slots of this row's next tokens."""
    thread, _, _ = cute.arch.thread_idx()
    for token in range(part * 32 + (thread & 31), count, warps_per_row * 32):
        p.cp_async_shared_global(window_slots + token, slot_table + token, 4, "ca")
    cute.arch.cp_async_commit_group()


def load_output_fragments(
    weight: cute.Tensor, head: cutlass.Int32, heads: int
) -> list[Fragment]:
    """64 outputs a warp of the 32 channels of each of heads heads from head on."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    return [
        load_words(
            pointer(weight, cutlass.Uint32)
            + (((warp * 4 + tile) * 32 + head * 2 + unit) * 32 + lane) * 4
        )
        for tile in range(4)
        for unit in range(2 * heads)
    ]


def load_qkv_fragments(weight: cute.Tensor, head: cutlass.Int32) -> list[Fragment]:
    """The query, key and value of one head over 64 inputs a warp."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    return [
        load_words(
            pointer(weight, cutlass.Uint32)
            + (
                ((tile // 2 * 32 + head * 2 + tile % 2) * 32 + warp * 4 + unit) * 32
                + lane
            )
            * 4
        )
        for tile in range(6)
        for unit in range(4)
    ]


def split_channel(
    channel: cutlass.Int32, heads: int
) -> tuple[int | cutlass.Int32, cutlass.Int32]:
    """Which head of a block a channel of the projected queries, keys and values belongs to, and where it is there."""
    return (0, channel) if heads == 1 else (channel // QKV_WIDTH, channel % QKV_WIDTH)


@cute.jit
def load_biases(
    biases: cutlass.Array,
    qkv_bias: cute.Tensor,
    head: cutlass.Int32,
    head_rows: cutlass.Constexpr,
    heads: cutlass.Constexpr,
) -> None:
    """The biases of the cells [channel, row] that a thread adds up."""
    thread, _, _ = cute.arch.thread_idx()
    cells = heads * QKV_WIDTH * head_rows
    for index in cutlass.range_constexpr(cute.ceil_div(cells, THREADS)):
        cell = thread + index * THREADS
        biases[index] = cutlass.Float32(0)
        if cell < cells:
            own, channel = split_channel(cell // head_rows, heads)
            biases[index] = cutlass.Float32(
                qkv_bias[
                    (channel >> 5) * WIDTH + (head + own) * HEAD_DIM + (channel & 31)
                ]
            )
        else:
            pass


@cute.jit
def project_attention_inputs(
    partials: cutlass.Pointer,
    projected_halves: cutlass.Pointer,
    hidden: cutlass.Pointer,
    fragments: list[Fragment],
    qkv_weight: cute.Tensor,
    biases: cutlass.Array,
    row_slots: list[cutlass.Int32],
    keys: cute.Tensor,
    values: cute.Tensor,
    head: cutlass.Int32,
    head_rows: cutlass.Constexpr,
    heads: cutlass.Constexpr,
) -> None:
    """The query, key and value of the new tokens, to shared memory and the KV cache. fragments are the weights of the first of heads heads; those of the others take their registers in turn."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    width = heads * QKV_WIDTH
    cells = width * head_rows
    for own in cutlass.range_constexpr(heads):
        totals = multiply_tiles(
            fragments if own == 0 else load_qkv_fragments(qkv_weight, head + own),
            hidden + group * (HIDDEN_STRIDE // 2),
            warp * 4,
            quad,
            tiles=6,
        )
        target = partials + (warp * width + own * QKV_WIDTH) * head_rows
        if quad * 2 < head_rows:
            for tile in cutlass.range_constexpr(6):
                for half in cutlass.range_constexpr(2):
                    partial = (
                        target + (tile * 16 + group + half * 8) * head_rows + quad * 2
                    )
                    partial.store(totals[tile][half * 2])
                    if cutlass.const_expr(head_rows > 1):
                        (partial + 1).store(totals[tile][half * 2 + 1])
                    else:
                        pass
        else:
            pass
    p.barrier_cta_sync()
    for index in cutlass.range_constexpr(cute.ceil_div(cells, THREADS)):
        cell = thread + index * THREADS
        if cell < cells:
            column, row = cell // head_rows, cell % head_rows
            own, channel = split_channel(column, heads)
            value = biases[index]
            for source_warp in cutlass.range_constexpr(WARPS):
                value = (
                    value
                    + (
                        partials + (source_warp * width + column) * head_rows + row
                    ).load()
                )
            half = cutlass.Float16(value)
            (projected_halves + row * width + column).store(half)
            slot = row_slots[0]
            for other in cutlass.range_constexpr(1, head_rows):
                slot = cutlass.select_(row == other, row_slots[other], slot)
            offset = (
                cutlass.Int64(slot) * WIDTH + (head + own) * HEAD_DIM + (channel & 31)
            )
            if (slot != 0) & (channel >= HEAD_DIM):
                if channel < 2 * HEAD_DIM:
                    (pointer(keys, cutlass.Float16) + offset).store(half)
                else:
                    (pointer(values, cutlass.Float16) + offset).store(half)
            else:
                pass
        else:
            pass


@cute.jit
def project_attended(
    attended: cutlass.Pointer,
    fragments: list[Fragment],
    sums: cute.Tensor,
    row0: cutlass.Int32,
    rows: cutlass.Int32,
    head_rows: cutlass.Constexpr,
    stride: cutlass.Constexpr,
) -> None:
    """Add the block's share of the attention output to the update sums."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    totals = multiply_tiles(
        fragments, attended + group * (stride // 2), 0, quad, tiles=4
    )
    for half in cutlass.range_constexpr(2):
        row = quad * 2 + half
        if (row < head_rows) & (row0 + row < rows):
            row_sums = pointer(sums, cutlass.Int64) + (row0 + row) * (WIDTH // 2)
            for tile in cutlass.range_constexpr(4):
                add_pair(
                    row_sums,
                    warp * 4 + tile,
                    group,
                    totals[tile][half],
                    totals[tile][2 + half],
                )
        else:
            pass


@cute.kernel
def attention_kernel(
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
    slots: cute.Tensor,
    pool_rows: cute.Tensor,
    lengths: cute.Tensor,
    slot_table: cute.Tensor,
    layer: cutlass.Int32,
    head_rows: cutlass.Constexpr,
    window: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """One head of head_rows rows: finish the previous feed-forward block, project q, k and v, attend and project out.

    Cached keys and values go straight to shared memory, window tokens a row at a time, and the first window is read before the wait.
    """
    release_next()
    head, block_row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    warps_per_row = WARPS // head_rows
    mine, part = warp // warps_per_row, warp % warps_per_row
    row0 = block_row * head_rows
    rows = cute.math.min(cutlass.Int32(slots.shape[0]), row0 + head_rows)
    window_words = HEAD_DIM // 2 * window
    hidden = shared_array(cutlass.Uint32, GROUP_ROWS * HIDDEN_STRIDE // 2)
    window_slots = shared_array(cutlass.Int32, head_rows * (window + SLOT_STRIDE))
    key_window = shared_array(cutlass.Uint32, head_rows * window_words)
    value_window = shared_array(cutlass.Uint32, head_rows * window_words)
    # note (XXXXRT666): the partial projections are read before the scores overwrite them.
    partials = shared_array(cutlass.Float32, head_rows * max(WARPS * QKV_WIDTH, window))
    scores = partials + mine * window
    projected = shared_array(cutlass.Uint32, head_rows * (QKV_WIDTH // 2))
    projected_halves = recast(projected, cutlass.Float16)
    maxima = shared_array(cutlass.Float32, WARPS)
    weighted = shared_array(cutlass.Float32, WARPS * HEAD_DIM)
    masses = shared_array(cutlass.Float32, WARPS)
    attended = shared_array(cutlass.Uint32, GROUP_ROWS * OUTPUT_STRIDE // 2)
    my_slots = window_slots + mine * (window + SLOT_STRIDE)
    my_keys = key_window + mine * window_words
    my_values = value_window + mine * window_words

    row_slots = []
    longest, past = cutlass.Int32(0), cutlass.Int32(0)
    row_table = pointer(slot_table, cutlass.Int32)
    for index in cutlass.range_constexpr(head_rows):
        slot = cutlass.Int32(0)
        if row0 + index < rows:
            slot = cutlass.Int32(slots[row0 + index])
            cached = cutlass.Int32(lengths[row0 + index]) - 1
            longest = cute.math.max(longest, cached)
            if index == mine:
                pool_row = cute.math.min(
                    cutlass.Int32(pool_rows[row0 + index]),
                    cutlass.Int32(slot_table.shape[0] - 1),
                )
                row_table = row_table + cutlass.Int64(pool_row) * slot_table.stride[0]
                past = cached
            else:
                pass
        else:
            pass
        row_slots.append(slot)
    count = cute.math.min(past, cutlass.Int32(window))
    load_slots(my_slots, row_table, part, count, warps_per_row)
    output_fragments = load_output_fragments(output_weight, head, 1)
    qkv_fragments = load_qkv_fragments(qkv_weight, head)
    biases = cutlass.Array(
        cutlass.Float32, cute.ceil_div(QKV_WIDTH * head_rows, THREADS)
    )
    load_biases(biases, qkv_bias, head, head_rows, 1)
    cute.arch.cp_async_wait_group(0)
    p.barrier_cta_sync()
    load_window(
        my_keys, my_values, my_slots, keys, values, head, part, count, warps_per_row
    )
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
    cute.arch.cp_async_wait_group(0)
    p.barrier_cta_sync()

    zero = cutlass.Float32(0)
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
        1,
    )
    p.barrier_cta_sync()

    # note (XXXXRT666): a lane's 16 bytes of one token are two fragments of a 16 x 16 tile, with the query's channels in the same order.
    my_projected = projected + mine * (QKV_WIDTH // 2) + quad * 4
    query = load_words(my_projected)
    own_value = halves(load_words(my_projected + HEAD_DIM))
    query = tuple(
        cutlass.select_(group == 0, query[index], ZERO_WORD) for index in range(4)
    )
    maximum, own, mass = cutlass.Float32(LOWEST), zero, zero
    sums_of_values = cutlass.Array(cutlass.Float32, 8)
    for channel in cutlass.range_constexpr(8):
        sums_of_values[channel] = zero
    if part == 0:
        lane_halves = projected_halves + mine * QKV_WIDTH + lane
        own = (
            warp_sum(
                cutlass.Float32(lane_halves.load())
                * cutlass.Float32((lane_halves + HEAD_DIM).load())
            )
            * SCORE_SCALE
        )
        maximum = own
    else:
        pass
    for start in range(0, cute.math.max(longest, cutlass.Int32(1)), window):
        if start > 0:
            count = cute.math.min(
                cute.math.max(past - start, cutlass.Int32(0)), cutlass.Int32(window)
            )
            load_slots(my_slots, row_table + start, part, count, warps_per_row)
            cute.arch.cp_async_wait_group(0)
            p.barrier_cta_sync()
            load_window(
                my_keys,
                my_values,
                my_slots,
                keys,
                values,
                head,
                part,
                count,
                warps_per_row,
            )
            cute.arch.cp_async_wait_group(0)
            p.barrier_cta_sync()
        else:
            pass
        previous_maximum = maximum
        for token0 in range(part * 64, count, warps_per_row * 64):
            tokens = [
                load_words(
                    my_keys + (token0 + index * 8 + group) * (HEAD_DIM // 2) + quad * 4
                )
                for index in range(8)
            ]
            tiles = [
                multiply_add(
                    (zero,) * 4,
                    (first[0], second[0], first[1], second[1]),
                    query[:2],
                )
                for first, second in zip(tokens[::2], tokens[1::2])
            ]
            tiles = [
                multiply_add(
                    total, (first[2], second[2], first[3], second[3]), query[2:]
                )
                for total, first, second in zip(tiles, tokens[::2], tokens[1::2])
            ]
            if quad == 0:
                for index in cutlass.range_constexpr(8):
                    token = token0 + index * 8 + group
                    score = cutlass.select_(
                        token < count,
                        tiles[index // 2][index % 2 * 2] * SCORE_SCALE,
                        cutlass.Float32(LOWEST),
                    )
                    (scores + token).store(score)
                    maximum = cute.arch.fmax(maximum, score)
            else:
                pass
        maximum = warp_max(maximum, (4, 8, 16, 1))
        if lane == 0:
            (maxima + warp).store(maximum)
        else:
            pass
        p.barrier_cta_sync()
        maximum = (maxima + mine * warps_per_row).load()
        for index in cutlass.range_constexpr(1, warps_per_row):
            maximum = cute.arch.fmax(
                maximum, (maxima + mine * warps_per_row + index).load()
            )
        if start > 0:
            factor = cute.arch.exp2(previous_maximum - maximum)
            mass = mass * factor
            for channel in cutlass.range_constexpr(8):
                sums_of_values[channel] = sums_of_values[channel] * factor
        else:
            if (part == 0) & (group == 0):
                mass = cute.arch.exp2(own - maximum)
                for channel in cutlass.range_constexpr(8):
                    sums_of_values[channel] = mass * own_value[channel]
            else:
                pass
        for token0 in range(part * 64 + group, count + group, warps_per_row * 64):
            for index in cutlass.range_constexpr(8):
                token = token0 + index * 8
                weight = cute.arch.exp2((scores + token).load() - maximum)
                mass = mass + weight
                cached_value = halves(
                    load_words(my_values + token * (HEAD_DIM // 2) + quad * 4)
                )
                for channel in cutlass.range_constexpr(8):
                    sums_of_values[channel] = (
                        sums_of_values[channel] + weight * cached_value[channel]
                    )
        if start + window < longest:
            p.barrier_cta_sync()
        else:
            pass
    for distance in cutlass.range_constexpr(2, 5):
        mass = mass + cute.arch.shuffle_sync_bfly(mass, 1 << distance)
        for channel in cutlass.range_constexpr(8):
            sums_of_values[channel] = sums_of_values[
                channel
            ] + cute.arch.shuffle_sync_bfly(sums_of_values[channel], 1 << distance)
    if group == 0:
        for channel in cutlass.range_constexpr(8):
            (weighted + warp * HEAD_DIM + quad * 8 + channel).store(
                sums_of_values[channel]
            )
        if quad == 0:
            (masses + warp).store(mass)
        else:
            pass
    else:
        pass
    p.barrier_cta_sync()
    # note (XXXXRT666): rows past head_rows stay zero for the eight columns of a fragment.
    value = zero
    if warp < head_rows:
        slot = row_slots[0]
        for other in cutlass.range_constexpr(1, head_rows):
            slot = cutlass.select_(warp == other, row_slots[other], slot)
        if slot != 0:
            total = zero
            for index in cutlass.range_constexpr(warps_per_row):
                source_warp = warp * warps_per_row + index
                total = total + (masses + source_warp).load()
                value = value + (weighted + source_warp * HEAD_DIM + lane).load()
            value = value / total
        else:
            pass
    else:
        pass
    (recast(attended, cutlass.Float16) + warp * OUTPUT_STRIDE + lane).store(
        cutlass.Float16(value)
    )
    p.barrier_cta_sync()
    project_attended(
        attended, output_fragments, sums, row0, rows, head_rows, OUTPUT_STRIDE
    )


@cute.jit
def finish_rows(
    hidden: cutlass.Pointer,
    residual: cute.Tensor,
    sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor | None,
    cleared: cute.Tensor,
    first_row: cutlass.Int32,
    rows: cutlass.Int32,
    stores: cutlass.Boolean,
    norm_rows: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(norm_rows < GROUP_ROWS):
        finish_norm_spread(
            hidden,
            residual,
            sums,
            norm,
            kept,
            cleared,
            first_row,
            rows,
            stores,
            cutlass.Boolean(False),
            norm_rows,
            epsilon,
        )
    else:
        finish_norm(
            hidden,
            residual,
            sums,
            norm,
            kept,
            cleared,
            first_row,
            rows,
            stores,
            groups,
            epsilon,
        )


@cute.jit
def project_rows(
    partials: cutlass.Pointer,
    hidden: cutlass.Pointer,
    fragments: list[Fragment],
    tiles: cutlass.Constexpr,
    groups: cutlass.Constexpr,
) -> None:
    """Each warp's share of hidden @ weight, 16 outputs a tile, for groups of eight rows."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group_lane, quad = lane >> 2, lane & 3
    for group in cutlass.range_constexpr(groups):
        totals = multiply_tiles(
            fragments,
            hidden + (group * GROUP_ROWS + group_lane) * (HIDDEN_STRIDE // 2),
            warp * 4,
            quad,
            tiles=tiles,
        )
        target = partials + (warp * groups + group) * tiles * 16 * GROUP_ROWS
        for tile in cutlass.range_constexpr(tiles):
            for half in cutlass.range_constexpr(2):
                cell = target + (tile * 16 + group_lane + half * 8) * GROUP_ROWS
                (cell + quad * 2).store(totals[tile][half * 2])
                (cell + quad * 2 + 1).store(totals[tile][half * 2 + 1])


@cute.jit
def feed_forward_block(
    residual: cute.Tensor,
    residual_sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor,
    cleared: cute.Tensor,
    up_weight: cute.Tensor,
    up_bias: cute.Tensor,
    down_weight: cute.Tensor,
    sums: cute.Tensor,
    units: cutlass.Constexpr,
    norm_rows: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """Some hidden units of the feed-forward block, after finishing the attention block."""
    release_next()
    block, block_row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group_lane, quad = lane >> 2, lane & 3
    row0 = block_row * GROUP_ROWS * groups
    rows = cutlass.Int32(residual.shape[0])
    tiles = units // 16
    # note (XXXXRT666): 16 bytes past a power of two, as in HIDDEN_STRIDE.
    stride = units + 8
    hidden = shared_array(cutlass.Uint32, groups * GROUP_ROWS * HIDDEN_STRIDE // 2)
    partials = shared_array(cutlass.Float32, WARPS * groups * units * GROUP_ROWS)
    activations = shared_array(cutlass.Uint32, groups * GROUP_ROWS * stride // 2)
    up_fragments, down_fragments = [], []
    for tile in cutlass.range_constexpr(4):
        for column in cutlass.range_constexpr(4):
            if cutlass.const_expr(tile < tiles):
                up_fragments.append(
                    load_words(
                        pointer(up_weight, cutlass.Uint32)
                        + (
                            ((block * tiles + tile) * 32 + warp * 4 + column) * 32
                            + lane
                        )
                        * 4
                    )
                )
            else:
                pass
            if cutlass.const_expr(column < tiles):
                down_fragments.append(
                    load_words(
                        pointer(down_weight, cutlass.Uint32)
                        + (
                            ((warp * 4 + tile) * 128 + block * tiles + column) * 32
                            + lane
                        )
                        * 4
                    )
                )
            else:
                pass
    # note (XXXXRT666): the threads that share a unit take its eight rows, one or two each.
    sharing = THREADS // units
    count = GROUP_ROWS // sharing
    unit = thread >> (sharing.bit_length() - 1)
    first_row = (thread & (sharing - 1)) * count
    bias = cutlass.Float32(up_bias[block * units + unit])
    finish_rows(
        hidden,
        residual,
        residual_sums,
        norm,
        kept,
        cleared,
        row0,
        rows,
        block == 0,
        norm_rows,
        groups,
        epsilon,
    )
    p.barrier_cta_sync()
    project_rows(partials, hidden, up_fragments, tiles, groups)
    p.barrier_cta_sync()
    for group in cutlass.range_constexpr(groups):
        values = [bias] * count
        for source_warp in cutlass.range_constexpr(WARPS):
            cell = (
                partials
                + ((source_warp * groups + group) * units + unit) * GROUP_ROWS
                + first_row
            )
            for index in cutlass.range_constexpr(count):
                values[index] = values[index] + (cell + index).load()
        target = (
            recast(activations, cutlass.Float16)
            + (group * GROUP_ROWS + first_row) * stride
            + unit
        )
        for index in cutlass.range_constexpr(count):
            (target + index * stride).store(
                cutlass.Float16(cute.arch.fmax(values[index], cutlass.Float32(0)))
            )
    p.barrier_cta_sync()
    for group in cutlass.range_constexpr(groups):
        totals = multiply_tiles(
            down_fragments,
            activations + (group * GROUP_ROWS + group_lane) * (stride // 2),
            0,
            quad,
            tiles=4,
        )
        for half in cutlass.range_constexpr(2):
            row = row0 + group * GROUP_ROWS + quad * 2 + half
            if row < rows:
                row_sums = pointer(sums, cutlass.Int64) + row * (WIDTH // 2)
                for tile in cutlass.range_constexpr(4):
                    add_pair(
                        row_sums,
                        warp * 4 + tile,
                        group_lane,
                        totals[tile][half],
                        totals[tile][2 + half],
                    )
            else:
                pass


@cute.kernel
def feed_forward_kernel(
    residual: cute.Tensor,
    residual_sums: cute.Tensor,
    norm: cute.Tensor,
    kept: cute.Tensor,
    cleared: cute.Tensor,
    up_weight: cute.Tensor,
    up_bias: cute.Tensor,
    down_weight: cute.Tensor,
    sums: cute.Tensor,
    units: cutlass.Constexpr,
    norm_rows: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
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


@cute.kernel
def logits_kernel(
    residual: cute.Tensor,
    residual_sums: cute.Tensor,
    norm: cute.Tensor,
    cleared: cute.Tensor,
    weight: cute.Tensor,
    logits: cute.Tensor,
    norm_rows: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    epsilon: cutlass.Constexpr,
) -> None:
    """128 logits per block, after finishing the last feed-forward block."""
    release_next()
    block, block_row, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    row0 = block_row * GROUP_ROWS * groups
    rows = cutlass.Int32(residual.shape[0])
    hidden = shared_array(cutlass.Uint32, groups * GROUP_ROWS * HIDDEN_STRIDE // 2)
    partials = shared_array(cutlass.Float32, WARPS * groups * LOGIT_TILE * GROUP_ROWS)
    fragments = []
    for tile in cutlass.range_constexpr(8):
        for column in cutlass.range_constexpr(4):
            fragments.append(
                load_words(
                    pointer(weight, cutlass.Uint32)
                    + (((block * 8 + tile) * 32 + warp * 4 + column) * 32 + lane) * 4
                )
            )
    finish_rows(
        hidden,
        residual,
        residual_sums,
        norm,
        None,
        cleared,
        row0,
        rows,
        block == 0,
        norm_rows,
        groups,
        epsilon,
    )
    p.barrier_cta_sync()
    project_rows(partials, hidden, fragments, 8, groups)
    p.barrier_cta_sync()
    unit = thread & 127
    column = block * LOGIT_TILE + unit
    for group in cutlass.range_constexpr(groups):
        for index in cutlass.range_constexpr(4):
            row = (thread >> 7) * 4 + index
            value = cutlass.Float32(0)
            for source_warp in cutlass.range_constexpr(WARPS):
                value = (
                    value
                    + (
                        partials
                        + ((source_warp * groups + group) * LOGIT_TILE + unit)
                        * GROUP_ROWS
                        + row
                    ).load()
                )
            output_row = row0 + group * GROUP_ROWS + row
            if (output_row < rows) & (column < logits.shape[1]):
                logits[output_row, column] = value
            else:
                pass
