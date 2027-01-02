# SPDX-License-Identifier: Apache-2.0
"""What a step of the V5 flow does besides the transformer: the Euler step, and the block cache.

With the cache the front blocks run on every step. While what they add has hardly changed since a row last ran the others, the row takes what those added then: compare measures the change, choose lists the tiles of the rows that run on, and settle stores or adds the last addition. Buffers are laid out as in transformer.py.
"""

import cutlass
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    await_previous,
    halves,
    load_words,
    pointer,
    release_next,
    round_words,
    shared_array,
    store_words,
    warp_sum,
)
from sglang_omni.models.gpt_sovits.cutedsl.transformer import (
    ROW_WORDS,
    STRIP_CHANNELS,
    STRIP_WORDS,
    TILE_TOKENS,
    WIDTH,
    WORDS,
    RowField,
    row_field,
    tile_words,
)

STEP_THREADS = 256
# note (XXXXRT666): the mel goes through products of 128 channels, whose strips after the 13th are zeros.
PADDED_MEL = 128
MEL_STRIPS = 13
SETTLED_STRIPS = 16
THREAD_STRIPS = 4
SETTLED_SLICES = WIDTH // STRIP_CHANNELS // SETTLED_STRIPS
CHANGE_EPSILON = 1e-6


@cute.kernel
def integrate_kernel(
    velocity: cute.Tensor,
    mel: cute.Tensor,
    noisy: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    apart: cutlass.Int32,
    step_size: cutlass.Float32,
    guidance_rate: cutlass.Float32,
) -> None:
    """mel += velocity * step_size in FP32, and its FP16 copy for the next step. With guidance the row apart rows further on holds the velocity without the prompt, and apart is 0 without guidance."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        row = tile // row_tiles
        if (apart == 0) | (row < apart):
            still = row_field(rows, row, RowField.STILL)
            tokens = row_field(rows, row, RowField.TOKENS)
            tile_values = TILE_TOKENS * PADDED_MEL
            speeds = pointer(velocity, cutlass.Float16) + tile * tile_values
            state = pointer(mel, cutlass.Float32) + tile * tile_values
            copy = pointer(noisy, cutlass.Float16) + tile * tile_values
            other = apart * row_tiles * tile_values
            for index in range(
                thread, MEL_STRIPS * TILE_TOKENS * STRIP_CHANNELS, STEP_THREADS
            ):
                frame = (tile % row_tiles - 1) * TILE_TOKENS + (
                    index // STRIP_CHANNELS % TILE_TOKENS
                )
                speed = cutlass.Float32((speeds + index).load())
                if apart > 0:
                    free = cutlass.Float32((speeds + other + index).load())
                    speed = free + (speed - free) * (1.0 + guidance_rate)
                else:
                    pass
                value = cutlass.select_(
                    (frame < still) | (frame >= tokens),
                    cutlass.Float32(0.0),
                    (state + index).load() + speed * step_size,
                )
                (state + index).store(value)
                (copy + index).store(cutlass.Float16(value))
                if apart > 0:
                    (copy + other + index).store(cutlass.Float16(value))
                else:
                    pass
        else:
            pass
    else:
        pass


@cute.kernel
def compare_kernel(
    entered: cute.Tensor,
    front: cute.Tensor,
    front_added: cute.Tensor,
    change: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    stride: cutlass.Int32,
) -> None:
    """The sums of |front - entered - front_added| and |front_added| of a tile over every stride-th token of its row."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    warps = STEP_THREADS // 32
    warp_sums = shared_array(cutlass.Float32, warps * 2)
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        first = (tile % row_tiles - 1) * TILE_TOKENS
        tokens = row_field(rows, tile // row_tiles, RowField.TOKENS)
        # note (XXXXRT666): the first sampled token of the tile, which lies past its end in some tiles of a stride above 64.
        offset = (stride - first % stride) % stride
        picked = (TILE_TOKENS + stride - 1 - offset) // stride
        moved, size = cutlass.Float32(0.0), cutlass.Float32(0.0)
        for index in range(thread, WIDTH // STRIP_CHANNELS * picked, STEP_THREADS):
            token = offset + index % picked * stride
            if first + token < tokens:
                place = tile * tile_words(WIDTH) + (
                    (index // picked * TILE_TOKENS + token) * WORDS
                )
                before, after, last = [
                    halves(load_words(pointer(states, cutlass.Uint32) + place))
                    for states in (entered, front, front_added)
                ]
                for channel in cutlass.range_constexpr(STRIP_CHANNELS):
                    moved = moved + cute.math.abs(
                        after[channel] - before[channel] - last[channel]
                    )
                    size = size + cute.math.abs(last[channel])
            else:
                pass
        moved, size = warp_sum(moved), warp_sum(size)
        if thread & 31 == 0:
            (warp_sums + (thread >> 5) * 2).store(moved)
            (warp_sums + (thread >> 5) * 2 + 1).store(size)
        else:
            pass
        cute.arch.sync_threads()
        if thread < 2:
            total = cutlass.Float32(0.0)
            for warp in cutlass.range_constexpr(warps):
                total = total + (warp_sums + warp * 2 + thread).load()
            (pointer(change, cutlass.Float32) + tile * 2 + thread).store(total)
        else:
            pass
    else:
        pass


@cute.kernel
def choose_kernel(
    change: cute.Tensor,
    rows: cute.Tensor,
    work: cute.Tensor,
    row_count: cutlass.Int32,
    row_tiles: cutlass.Int32,
    runs_all: cutlass.Int32,
    threshold: cutlass.Float32,
) -> None:
    """List the tiles of the rows that changed enough, one thread a row."""
    release_next()
    row, _, _ = cute.arch.thread_idx()
    chosen = shared_array(cutlass.Int32, STEP_THREADS)
    await_previous()
    if row < row_count:
        own = cute.ceil_div(row_field(rows, row, RowField.TOKENS), TILE_TOKENS)
        moved, size = cutlass.Float32(0.0), cutlass.Float32(CHANGE_EPSILON)
        changes = pointer(change, cutlass.Float32) + (row * row_tiles + 1) * 2
        for tile in range(own):
            moved = moved + (changes + tile * 2).load()
            size = size + (changes + tile * 2 + 1).load()
        reuses = (runs_all == 0) & (moved < threshold * size)
        (pointer(rows, cutlass.Int32) + row * ROW_WORDS + int(RowField.REUSE)).store(
            cutlass.select_(reuses, cutlass.Int32(1), cutlass.Int32(0))
        )
        (chosen + row).store(cutlass.select_(reuses, cutlass.Int32(0), own))
    else:
        pass
    cute.arch.sync_threads()
    before, total = cutlass.Int32(0), cutlass.Int32(0)
    for index in range(row_count):
        count = (chosen + index).load()
        before = before + cutlass.select_(index < row, count, cutlass.Int32(0))
        total = total + count
    listed = pointer(work, cutlass.Int32)
    if row < row_count:
        for tile in range((chosen + row).load()):
            (listed + 1 + before + tile).store(row * row_tiles + 1 + tile)
    else:
        pass
    if row == 0:
        listed.store(total)
    else:
        pass


@cute.kernel
def settle_kernel(
    entered: cute.Tensor,
    front: cute.Tensor,
    hidden: cute.Tensor,
    middle_added: cute.Tensor,
    front_added: cute.Tensor,
    sums: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    stride: cutlass.Int32,
) -> None:
    """16 strips of a tile a block, four of them a thread, and the sums of each token for the next layer norm."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, part, _ = cute.arch.block_idx()
    token, share = thread % TILE_TOKENS, thread // TILE_TOKENS
    shares = STEP_THREADS // TILE_TOKENS
    token_sums = shared_array(cutlass.Float32, STEP_THREADS * 2)
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        reuses = row_field(rows, tile // row_tiles, RowField.REUSE) != 0
        sampled = ((tile % row_tiles - 1) * TILE_TOKENS + token) % stride == 0
        place = tile * tile_words(WIDTH) + (
            ((part * shares + share) * THREAD_STRIPS * TILE_TOKENS + token) * WORDS
        )
        before, after, output, added, last = [
            pointer(states, cutlass.Uint32) + place
            for states in (entered, front, hidden, middle_added, front_added)
        ]
        total, squares = cutlass.Float32(0.0), cutlass.Float32(0.0)
        for strip in cutlass.range_constexpr(THREAD_STRIPS):
            offset = strip * STRIP_WORDS
            start = halves(load_words(after + offset))
            values = [cutlass.Float32(0.0) for _ in range(STRIP_CHANNELS)]
            if reuses:
                addition = halves(load_words(added + offset))
                values = [a + b for a, b in zip(start, addition, strict=True)]
                store_words(output + offset, round_words(values))
            else:
                values = halves(load_words(output + offset))
                store_words(
                    added + offset,
                    round_words([a - b for a, b in zip(values, start, strict=True)]),
                )
                if sampled:
                    inputs = halves(load_words(before + offset))
                    store_words(
                        last + offset,
                        round_words(
                            [a - b for a, b in zip(start, inputs, strict=True)]
                        ),
                    )
                else:
                    pass
            for value in values:
                total = total + value
                squares = squares + value * value
        pair = token_sums + thread * 2
        pair.store(total)
        (pair + 1).store(squares)
        cute.arch.sync_threads()
        if share < 2:
            total = cutlass.Float32(0.0)
            for index in cutlass.range_constexpr(shares):
                total = (
                    total
                    + (token_sums + (index * TILE_TOKENS + token) * 2 + share).load()
                )
            (
                pointer(sums, cutlass.Float32)
                + ((tile * SETTLED_SLICES + part) * TILE_TOKENS + token) * 2
                + share
            ).store(total)
        else:
            pass
    else:
        pass
