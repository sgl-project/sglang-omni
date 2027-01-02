# SPDX-License-Identifier: Apache-2.0
"""Attention over the whole rows of an encoder, and embedding lookups, on channels-last FP16 states."""

from dataclasses import dataclass

import cutlass
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    Total,
    await_copies,
    clear_words,
    copy_words_async,
    exponential,
    halves,
    load_words,
    multiply_add,
    pointer,
    recast,
    round_words,
    shared_array,
    store_words,
    warp_max,
    warp_sum,
)
from sglang_omni.models.gpt_sovits.cutedsl.runtime import BlockLimits
from sglang_omni.models.gpt_sovits.cutedsl.strips import (
    STRIP_CHANNELS,
    UNIT_CHANNELS,
    WORDS,
)

THREADS = 256
QUERIES = 32
EMBED_PIECES = 256
OUTPUT_CHANNELS = 32
# note (XXXXRT666): offsets -4..4, padded to the 16 columns that a multiply takes.
RELATIVE_OFFSETS = 9
RELATIVE_ROWS = 16
LOWEST = -1e30
# note (XXXXRT666): a gap between the rows of the shared values spreads the transposed loads over the memory banks.
VALUE_GAP_WORDS = 4
KEY_TILES_AT_ONCE = 3
# note (XXXXRT666): the keys at a time for GPUs with little shared memory, a multiple of 16. Heads of 128 channels take 67 KB with them.
WINDOW_KEYS = 112


@dataclass(frozen=True)
class AttentionShape:
    """Channels of a head, the keys that shared memory holds, and whether learned relative keys and values are added. Those keys are the longest memory or, if windowed, a part of it."""

    channels: int
    keys: int
    relative: bool
    windowed: bool = False

    @property
    def words(self) -> int:
        return self.channels // 2

    @property
    def strips(self) -> int:
        return self.channels // STRIP_CHANNELS

    @property
    def weight_pitch(self) -> int:
        """The distance between two queries of the FP16 weights, whose rows are those of the FP32 scores."""
        return 2 * self.keys

    @property
    def value_words(self) -> int:
        """The distance between two frames of the shared values."""
        return self.words + VALUE_GAP_WORDS

    @property
    def shared_bytes(self) -> int:
        words = (
            self.keys * (self.value_words + QUERIES)
            + QUERIES * self.channels
            + RELATIVE_ROWS * self.words
            + 9 * QUERIES
        )
        if self.windowed:
            words += QUERIES * RELATIVE_ROWS
        else:
            pass
        return 4 * words


def fit_attention(
    channels: int, keys: int, relative: bool, limits: BlockLimits
) -> AttentionShape:
    """Whole memories if shared memory has room for them, as on the H200, otherwise windows of them."""
    shape = AttentionShape(channels, keys, relative)
    if shape.shared_bytes <= limits.shared_memory:
        return shape
    else:
        return AttentionShape(channels, WINDOW_KEYS, relative, windowed=True)


@cute.jit
def load_pair_or_zero(
    address: cutlass.Pointer, present: cutlass.Boolean
) -> list[cutlass.Uint32]:
    words = [cutlass.Uint32(0)] * 2
    if present:
        pair = address.load(count=2, alignment=8)
        words = [pair[0], pair[1]]
    else:
        pass
    return words


def load_transposed(address: cutlass.Pointer) -> tuple[cutlass.Uint32, cutlass.Uint32]:
    """The second operand of a multiply from 16 rows of 8 channels, one row a lane."""
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[cutlass.Uint32, cutlass.Uint32],
        read_only_args=[address.toint()],
    )


@cute.jit
def start_values(
    shared: cutlass.Pointer,
    values: cutlass.Pointer,
    pitch: cutlass.Int64,
    keys: cutlass.Int32,
    padded: cutlass.Int32,
    shape: AttentionShape,
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    for piece in range(thread, padded * shape.strips, THREADS):
        frame, place = piece // shape.strips, (piece % shape.strips) * WORDS
        target = shared + frame * shape.value_words + place
        if frame < keys:
            copy_words_async(target, (values + frame * pitch + place).toint())
        else:
            clear_words(target)


@cute.jit
def score_keys(
    queries: list[list[tuple[cutlass.Uint32, ...]]],
    keys: cutlass.Pointer,
    pitch: cutlass.Int64,
    scores: cutlass.Pointer,
    relative_scores: cutlass.Pointer,
    first_query: cutlass.Int32,
    count: cutlass.Int32,
    scale: cutlass.Float32,
    shape: AttentionShape,
) -> list[cutlass.Float32]:
    """Write the scores of the 32 queries and return the largest of the four rows a lane holds."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    units = shape.channels // UNIT_CHANNELS
    peaks = [cutlass.Float32(LOWEST) for _ in range(4)]
    for tile in range(warp, cute.ceil_div(count, 8), 8 * KEY_TILES_AT_ONCE):
        columns = []
        for index in cutlass.range_constexpr(KEY_TILES_AT_ONCE):
            frame = (tile + index * 8) * 8 + group
            columns.append(
                [
                    load_pair_or_zero(
                        keys + frame * pitch + unit * 8 + quad * 2, frame < count
                    )
                    for unit in range(units)
                ]
            )
        for index in cutlass.range_constexpr(KEY_TILES_AT_ONCE):
            first_key = (tile + index * 8) * 8
            if first_key < count:
                largest = []
                for half in cutlass.range_constexpr(2):
                    total = (cutlass.Float32(0.0),) * 4
                    for unit in cutlass.range_constexpr(units):
                        total = multiply_add(
                            total, queries[half][unit], columns[index][unit]
                        )
                    for part in cutlass.range_constexpr(2):
                        row = half * 16 + part * 8 + group
                        peak = peaks[half * 2 + part]
                        for column in cutlass.range_constexpr(2):
                            key = first_key + quad * 2 + column
                            score = total[part * 2 + column]
                            if cutlass.const_expr(shape.relative):
                                offset = key - (first_query + row) + 4
                                is_near = (offset >= 0) & (offset < RELATIVE_OFFSETS)
                                cell = cutlass.select_(
                                    is_near, offset, RELATIVE_ROWS - 1
                                )
                                near = (
                                    relative_scores + row * RELATIVE_ROWS + cell
                                ).load()
                                score = score + cutlass.select_(is_near, near, 0.0)
                            else:
                                pass
                            score = score * scale
                            if key < count:
                                (scores + row * shape.keys + key).store(score)
                            else:
                                pass
                            peak = cute.arch.fmax(
                                peak, cutlass.select_(key < count, score, LOWEST)
                            )
                        largest.append(peak)
                peaks = largest
            else:
                pass
    return peaks


@cute.jit
def score_offsets(
    queries: list[list[tuple[cutlass.Uint32, ...]]],
    offsets: list[list[cutlass.Uint32]],
    relative_scores: cutlass.Pointer,
) -> None:
    """The products of the queries and the relative keys, for which two warps hold 8 offsets each."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    if warp < 2:
        for half in cutlass.range_constexpr(2):
            total = (cutlass.Float32(0.0),) * 4
            for fragment, column in zip(queries[half], offsets, strict=True):
                total = multiply_add(total, fragment, column)
            for index in cutlass.range_constexpr(4):
                row = half * 16 + (index // 2) * 8 + group
                column = warp * 8 + quad * 2 + index % 2
                (relative_scores + row * RELATIVE_ROWS + column).store(total[index])
    else:
        pass


@cute.jit
def normalize_scores(
    scores: cutlass.Pointer,
    weights: cutlass.Pointer,
    tops: cutlass.Pointer,
    inverses: cutlass.Pointer,
    count: cutlass.Int32,
    padded: cutlass.Int32,
    shape: AttentionShape,
) -> None:
    """Weights relative to the largest score of each query, and the inverse of their sum, which multiplies the output at the end."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    totals = weigh_scores(scores, weights, load_peaks(tops), count, padded, shape)
    for row in cutlass.range_constexpr(4):
        total = warp_sum(totals[row])
        if lane == row:
            (inverses + row * 8 + warp).store(1.0 / total)
        else:
            pass


def load_peaks(tops: cutlass.Pointer) -> list[cutlass.Float32]:
    """The largest scores of the four queries of a warp. Lanes 0..7 read what each warp found."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    return [
        warp_max(
            cutlass.select_(
                lane < 8, (tops + (lane & 7) * QUERIES + row * 8 + warp).load(), LOWEST
            )
        )
        for row in range(4)
    ]


@cute.jit
def weigh_scores(
    scores: cutlass.Pointer,
    weights: cutlass.Pointer,
    peaks: list[cutlass.Float32],
    count: cutlass.Int32,
    padded: cutlass.Int32,
    shape: AttentionShape,
) -> list[cutlass.Float32]:
    """Replace the scores of a warp's four queries by FP16 weights exp(score - peak) <= 1, and return each lane's part of their sums."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    totals = [cutlass.Float32(0.0) for _ in range(4)]
    for first_key in range(0, padded, 32):
        key = first_key + lane
        present = key < count
        place = cutlass.select_(present, key, 0)
        shares = []
        for row in cutlass.range_constexpr(4):
            score = (scores + (row * 8 + warp) * shape.keys + place).load()
            shares.append(
                cutlass.select_(present, exponential(score - peaks[row]), 0.0)
            )
        totals = [total + share for total, share in zip(totals, shares, strict=True)]
        # note (XXXXRT666): the weights of 32 keys lie over the scores of the first of them, or of keys already read.
        cute.arch.sync_warp()
        for row in cutlass.range_constexpr(4):
            (weights + (row * 8 + warp) * shape.weight_pitch + key).store(
                cutlass.Float16(shares[row])
            )
    return totals


@cute.jit
def mix_values(
    totals: list[Total],
    shared_values: cutlass.Pointer,
    weights: cutlass.Pointer,
    count: cutlass.Int32,
    shape: AttentionShape,
) -> list[Total]:
    """Add weights @ values of the 32 queries. A warp takes 16 queries and a quarter of the channels."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    half = warp >> 2
    tiles = shape.channels // OUTPUT_CHANNELS
    first_tile = (warp & 3) * tiles
    words = recast(weights, cutlass.Uint32) + ((half * 16 + group) * shape.keys + quad)
    for key in range(0, count, UNIT_CHANNELS):
        row = words + key // 2
        lower = row + 8 * shape.keys
        fragment = (row.load(), lower.load(), (row + 4).load(), (lower + 4).load())
        source = shared_values + (key + (lane & 15)) * shape.value_words
        totals = [
            multiply_add(
                total, fragment, load_transposed(source + (first_tile + tile) * WORDS)
            )
            for tile, total in enumerate(totals)
        ]
    return totals


@cute.jit
def store_mixed(
    totals: list[Total], sums: cutlass.Pointer, shape: AttentionShape
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    half = warp >> 2
    tiles = shape.channels // OUTPUT_CHANNELS
    first_tile = (warp & 3) * tiles
    for tile in cutlass.range_constexpr(tiles):
        for index in cutlass.range_constexpr(4):
            row = half * 16 + (index // 2) * 8 + group
            channel = (first_tile + tile) * STRIP_CHANNELS + quad * 2 + index % 2
            (sums + row * shape.channels + channel).store(totals[tile][index])


@cute.jit
def attend_in_windows(
    fragments: list[list[tuple[cutlass.Uint32, ...]]],
    key: cutlass.Pointer,
    value: cutlass.Pointer,
    pitch: cutlass.Int64,
    first_query: cutlass.Int32,
    count: cutlass.Int32,
    scale: cutlass.Float32,
    shared_values: cutlass.Pointer,
    scores: cutlass.Pointer,
    weights: cutlass.Pointer,
    relative_scores: cutlass.Pointer,
    tops: cutlass.Pointer,
    inverses: cutlass.Pointer,
    sums: cutlass.Pointer,
    near_weights: cutlass.Pointer,
    shape: AttentionShape,
) -> None:
    """The mixed values of a memory that shared memory holds shape.keys keys of at a time. The weights are relative to the largest score so far, and what was summed before decays when that rises."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group = lane >> 2
    first_row = (warp >> 2) * 16 + group
    peaks = [cutlass.Float32(LOWEST) for _ in range(4)]
    totals = [cutlass.Float32(0.0) for _ in range(4)]
    near = [cutlass.Float32(0.0) for _ in range(4)]
    mixed = [
        (cutlass.Float32(0.0),) * 4 for _ in range(shape.channels // OUTPUT_CHANNELS)
    ]
    for start in range(0, count, shape.keys):
        held = cute.math.min(cutlass.Int32(shape.keys), count - start)
        padded = cute.round_up(held, UNIT_CHANNELS)
        offset = cutlass.Int64(start) * pitch
        start_values(shared_values, value + offset, pitch, held, padded, shape)
        store_peaks(
            score_keys(
                fragments,
                key + offset,
                pitch,
                scores,
                relative_scores,
                first_query - start,
                held,
                scale,
                shape,
            ),
            tops,
            warp,
        )
        await_copies()
        cute.arch.sync_threads()
        highest = [
            cute.arch.fmax(peak, other)
            for peak, other in zip(peaks, load_peaks(tops), strict=True)
        ]
        decays = [
            exponential(peak - top) for peak, top in zip(peaks, highest, strict=True)
        ]
        peaks = highest
        shares = weigh_scores(scores, weights, peaks, held, padded, shape)
        totals = [
            total * decay + share
            for total, decay, share in zip(totals, decays, shares, strict=True)
        ]
        cute.arch.sync_warp()
        weighed = []
        for row in cutlass.range_constexpr(4):
            query = row * 8 + warp
            position = first_query + query + lane - 4 - start
            present = (lane < RELATIVE_OFFSETS) & (position >= 0) & (position < held)
            place = cutlass.select_(present, position, 0)
            share = cutlass.Float32(
                (weights + query * shape.weight_pitch + place).load()
            )
            weighed.append(cutlass.select_(present, share, near[row] * decays[row]))
            # note (XXXXRT666): lanes 0..7 have read the largest scores, so the decays can take their place.
            if lane == row:
                (tops + query).store(decays[row])
            else:
                pass
        near = weighed
        cute.arch.sync_threads()
        upper = (tops + first_row).load()
        lower = (tops + first_row + 8).load()
        mixed = [
            (total[0] * upper, total[1] * upper, total[2] * lower, total[3] * lower)
            for total in mixed
        ]
        mixed = mix_values(mixed, shared_values, weights, held, shape)
        cute.arch.sync_threads()
    for row in cutlass.range_constexpr(4):
        total = warp_sum(totals[row])
        if lane == row:
            (inverses + row * 8 + warp).store(1.0 / total)
        else:
            pass
        if lane < RELATIVE_OFFSETS:
            (near_weights + (row * 8 + warp) * RELATIVE_ROWS + lane).store(near[row])
        else:
            pass
    store_mixed(mixed, sums, shape)


@cute.jit
def store_attention(
    out: cutlass.Pointer,
    pitch: cutlass.Int64,
    sums: cutlass.Pointer,
    weights: cutlass.Pointer,
    near_weights: cutlass.Pointer,
    relative_values: cutlass.Pointer,
    inverses: cutlass.Pointer,
    first_query: cutlass.Int32,
    queries: cutlass.Int32,
    count: cutlass.Int32,
    shape: AttentionShape,
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    for piece in range(thread, QUERIES * shape.strips, THREADS):
        row, strip = piece // shape.strips, piece % shape.strips
        if first_query + row < queries:
            cell = sums + row * shape.channels + strip * STRIP_CHANNELS
            values = [(cell + index).load() for index in range(STRIP_CHANNELS)]
            if cutlass.const_expr(shape.relative):
                for offset in cutlass.range_constexpr(RELATIVE_OFFSETS):
                    if cutlass.const_expr(shape.windowed):
                        share = (near_weights + row * RELATIVE_ROWS + offset).load()
                    else:
                        key = first_query + row + offset - 4
                        present = (key >= 0) & (key < count)
                        near = cutlass.select_(present, key, 0)
                        share = cutlass.Float32(
                            (weights + row * shape.weight_pitch + near).load()
                        )
                        share = cutlass.select_(present, share, 0.0)
                    learned = halves(
                        load_words(
                            relative_values + offset * shape.words + strip * WORDS
                        )
                    )
                    values = [
                        value + share * each
                        for value, each in zip(values, learned, strict=True)
                    ]
            else:
                pass
            inverse = (inverses + row).load()
            store_words(
                out + (first_query + row) * pitch + strip * WORDS,
                round_words([value * inverse for value in values]),
            )
        else:
            pass


@cute.jit
def store_peaks(
    peaks: list[cutlass.Float32], tops: cutlass.Pointer, warp: cutlass.Int32
) -> None:
    """The largest score that a warp found for each query."""
    lane = cute.arch.thread_idx()[0] & 31
    for index in cutlass.range_constexpr(4):
        peak = warp_max(peaks[index], (1, 2))
        if lane & 3 == 0:
            (tops + warp * QUERIES + index * 8 + (lane >> 2)).store(peak)
        else:
            pass


@cute.jit
def attend(
    query: cutlass.Pointer,
    key: cutlass.Pointer,
    value: cutlass.Pointer,
    relative_offsets: list[list[cutlass.Uint32]],
    relative_values: cutlass.Pointer,
    out: cutlass.Pointer,
    query_pitch: cutlass.Int64,
    memory_pitch: cutlass.Int64,
    out_pitch: cutlass.Int64,
    first_query: cutlass.Int32,
    queries: cutlass.Int32,
    count: cutlass.Int32,
    scale: cutlass.Float32,
    shared_values: cutlass.Pointer,
    scores: cutlass.Pointer,
    weights: cutlass.Pointer,
    relative_scores: cutlass.Pointer,
    tops: cutlass.Pointer,
    inverses: cutlass.Pointer,
    sums: cutlass.Pointer,
    near_weights: cutlass.Pointer,
    shape: AttentionShape,
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    group, quad = lane >> 2, lane & 3
    padded = cute.round_up(count, UNIT_CHANNELS)
    if cutlass.const_expr(not shape.windowed):
        start_values(shared_values, value, memory_pitch, count, padded, shape)
    else:
        pass
    fragments = []
    for half in cutlass.range_constexpr(2):
        row = first_query + half * 16 + group
        units = []
        for unit in cutlass.range_constexpr(shape.channels // UNIT_CHANNELS):
            place = unit * 8 + quad * 2
            upper = load_pair_or_zero(query + row * query_pitch + place, row < queries)
            lower = load_pair_or_zero(
                query + (row + 8) * query_pitch + place, row + 8 < queries
            )
            units.append((upper[0], lower[0], upper[1], lower[1]))
        fragments.append(units)
    if cutlass.const_expr(shape.relative):
        score_offsets(fragments, relative_offsets, relative_scores)
        cute.arch.sync_threads()
    else:
        pass
    if cutlass.const_expr(shape.windowed):
        attend_in_windows(
            fragments,
            key,
            value,
            memory_pitch,
            first_query,
            count,
            scale,
            shared_values,
            scores,
            weights,
            relative_scores,
            tops,
            inverses,
            sums,
            near_weights,
            shape,
        )
    else:
        peaks = score_keys(
            fragments,
            key,
            memory_pitch,
            scores,
            relative_scores,
            first_query,
            count,
            scale,
            shape,
        )
        store_peaks(peaks, tops, warp)
        await_copies()
        cute.arch.sync_threads()
        normalize_scores(scores, weights, tops, inverses, count, padded, shape)
        cute.arch.sync_threads()
        mixed = [
            (cutlass.Float32(0.0),) * 4
            for _ in range(shape.channels // OUTPUT_CHANNELS)
        ]
        mixed = mix_values(mixed, shared_values, weights, count, shape)
        store_mixed(mixed, sums, shape)
    cute.arch.sync_threads()
    store_attention(
        out,
        out_pitch,
        sums,
        weights,
        near_weights,
        relative_values,
        inverses,
        first_query,
        queries,
        count,
        shape,
    )


@cute.kernel
def attention_kernel(
    query: cute.Tensor,
    key: cute.Tensor,
    value: cute.Tensor,
    relative_keys: cute.Tensor,
    relative_values: cute.Tensor,
    out: cute.Tensor,
    query_lengths: cute.Tensor,
    key_lengths: cute.Tensor,
    scale: cutlass.Float32,
    shape: cutlass.Constexpr,
) -> None:
    """32 queries of one head over every key of a row. States are [rows, frames, heads * channels] views, relative keys and values [16, channels]."""
    thread, _, _ = cute.arch.thread_idx()
    query_block, head, row = cute.arch.block_idx()
    lane, warp = thread & 31, thread >> 5
    shared_values = shared_array(cutlass.Uint32, shape.keys * shape.value_words)
    scores = shared_array(cutlass.Float32, QUERIES * shape.keys)
    weights = recast(scores, cutlass.Float16)
    sums = shared_array(cutlass.Float32, QUERIES * shape.channels)
    near_values = shared_array(cutlass.Uint32, RELATIVE_ROWS * shape.words)
    # note (XXXXRT666): the products with the relative keys are done with before the first sum.
    relative_scores = sums
    tops = shared_array(cutlass.Float32, 8 * QUERIES)
    inverses = shared_array(cutlass.Float32, QUERIES)
    if cutlass.const_expr(shape.windowed):
        near_weights = shared_array(cutlass.Float32, QUERIES * RELATIVE_ROWS)
    else:
        near_weights = sums
    offsets = []
    if cutlass.const_expr(shape.relative):
        place = pointer(relative_keys, cutlass.Uint32) + (
            ((warp & 1) * 8 + (lane >> 2)) * shape.words + (lane & 3) * 2
        )
        for unit in cutlass.range_constexpr(shape.channels // UNIT_CHANNELS):
            offsets.append(load_pair_or_zero(place + unit * 8, warp < 2))
        for piece in range(thread, RELATIVE_OFFSETS * shape.strips, THREADS):
            store_words(
                near_values + piece * WORDS,
                load_words(pointer(relative_values, cutlass.Uint32) + piece * WORDS),
            )
    else:
        pass
    queries, keys = cutlass.Int32(query.shape[1]), cutlass.Int32(key.shape[1])
    valid = cute.math.min(queries, cutlass.Int32(query_lengths[row]))
    count = cute.math.min(keys, cutlass.Int32(key_lengths[row]))
    first_query = query_block * QUERIES
    if first_query < valid:
        query_pitch, memory_pitch, out_pitch = (
            cutlass.Int64(tensor.stride[1]) // 2 for tensor in (query, key, out)
        )
        channel = head * shape.words
        query_row, memory_row = cutlass.Int64(row) * queries, cutlass.Int64(row) * keys
        attend(
            pointer(query, cutlass.Uint32) + query_row * query_pitch + channel,
            pointer(key, cutlass.Uint32) + memory_row * memory_pitch + channel,
            pointer(value, cutlass.Uint32) + memory_row * memory_pitch + channel,
            offsets,
            near_values,
            pointer(out, cutlass.Uint32) + query_row * out_pitch + channel,
            query_pitch,
            memory_pitch,
            out_pitch,
            first_query,
            queries,
            count,
            scale,
            shared_values,
            scores,
            weights,
            relative_scores,
            tops,
            inverses,
            sums,
            near_weights,
            shape,
        )
    else:
        pass


@cute.kernel
def embed_kernel(
    ids: cute.Tensor, table: cute.Tensor, out: cute.Tensor, repeat: cutlass.Int32
) -> None:
    """Entries of ids [rows, count], each repeated over repeat frames of out [rows, frames, channels]."""
    thread, _, _ = cute.arch.thread_idx()
    block, row, _ = cute.arch.block_idx()
    frames, strips = out.shape[1], out.shape[2] // STRIP_CHANNELS
    piece = block * EMBED_PIECES + thread
    frame, strip = piece // strips, piece % strips
    if frame < cutlass.Int32(frames):
        entry = cutlass.Int64(ids[row, frame // repeat])
        store_words(
            pointer(out, cutlass.Uint32)
            + ((cutlass.Int64(row) * cutlass.Int32(frames) + frame) * strips + strip)
            * WORDS,
            load_words(
                pointer(table, cutlass.Uint32) + (entry * strips + strip) * WORDS
            ),
        )
    else:
        pass
