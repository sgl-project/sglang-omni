# SPDX-License-Identifier: Apache-2.0
"""Channels-last FP16 convolutions, one multiply per tap and pair of input strips.

Shared memory holds the input as strips of 8 channels with 16 bytes a frame, so a tap is only an offset. On Hopper the multiplies are wgmma, and weights pass through a ring of slots that the TMA unit fills. Other GPUs take the tiles of warp_tile.py.
"""

from dataclasses import dataclass
from enum import Enum

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    exponential,
    halves,
    high_half,
    hyperbolic_tangent,
    leaky,
    load_words,
    load_words_or_zero,
    low_half,
    pack_halves,
    pointer,
    round_words,
    shared_array,
    store_words,
    warp_sum,
)
from sglang_omni.models.gpt_sovits.cutedsl.strips import (
    STRIP_CHANNELS,
    WORDS,
    store_sample,
    unit_count,
    unit_strips,
)
from sglang_omni.models.gpt_sovits.cutedsl.warp_tile import (
    WarpSums,
    WarpTile,
    warp_sums,
)
from sglang_omni.models.gpt_sovits.cutedsl.warpgroup import (
    describe,
    multiply_add_async,
    wait_until_loaded,
)

TILE_FRAMES = 64
WARPGROUP_THREADS = 128
WORD_BYTES = 16
LAYER_NORM_EPSILON = 1e-5


class Finish(Enum):
    """What a convolution does with its sums. GATE is the tanh of the first half of the outputs times the sigmoid of the second, SAMPLE the first half plus noise times exp of the second, WAVE the tanh of a single output."""

    PLAIN = "plain"
    GATE = "gate"
    SAMPLE = "sample"
    WAVE = "wave"


@dataclass(frozen=True)
class Tile:
    """How a convolution is cut into blocks: warpgroups along the frames, 64-frame tiles of a warpgroup and 8-channel tiles of a block. Weights come ahead units of 16 input channels at a time, and ring of those chunks stay in shared memory."""

    groups: int
    frame_tiles: int
    channel_tiles: int
    ahead: int
    ring: int

    @property
    def threads(self) -> int:
        return self.groups * WARPGROUP_THREADS

    @property
    def frames(self) -> int:
        return self.groups * self.frame_tiles * TILE_FRAMES

    @property
    def strips(self) -> int:
        return self.channel_tiles

    @property
    def channels(self) -> int:
        return self.channel_tiles * STRIP_CHANNELS

    @property
    def frame_words(self) -> int:
        """The words from one frame of the sums in shared memory to the next."""
        return self.channels // 2


@dataclass(frozen=True)
class Shape:
    """The parts of a convolution that are compiled in. reach is the largest dilation, sources the inputs that are averaged, and normalized takes the layer norm of the sum of two inputs instead."""

    inputs: int
    taps: int
    tile: Tile | WarpTile
    reach: int = 1
    sources: int = 1
    leaky: bool = False
    activated: bool = False
    residual: bool = False
    normalized: bool = False
    finish: Finish = Finish.PLAIN

    @property
    def strips(self) -> int:
        return self.inputs // STRIP_CHANNELS

    @property
    def units(self) -> int:
        return unit_count(self.strips, self.taps, self.tile.ahead)

    @property
    def rows(self) -> int:
        """The frames a strip holds in shared memory."""
        return self.tile.frames + (self.taps - 1) * self.reach

    @property
    def shared_words(self) -> int:
        """The shared memory of the input, whose place the sums take."""
        return max(
            self.strips * self.rows * WORDS, self.tile.frames * self.tile.frame_words
        )


@dataclass(frozen=True)
class WeightRing:
    """Chunks of packed weights on their way through shared memory. One thread starts a copy, which writes the way wgmma reads, and the slot's barrier flips when the bytes have landed."""

    weights: cutlass.Pointer
    arrived: cutlass.Pointer
    ahead: int
    channels: int
    slots: int
    chunks: int

    @property
    def held(self) -> int:
        return min(self.slots, self.chunks)

    @property
    def unit_words(self) -> int:
        return 2 * self.channels * WORDS

    @property
    def chunk_words(self) -> int:
        return self.ahead * self.unit_words

    def copy(
        self,
        slot: int | cutlass.Int32,
        source: cutlass.Pointer,
        chunk: int | cutlass.Int32,
    ) -> None:
        size = self.chunk_words * 4
        p.mbarrier_arrive_expect_tx(self.arrived + slot, size)
        p.cp_async_bulk_shared_cluster_global(
            self.weights + slot * self.chunk_words,
            source + chunk * self.chunk_words,
            self.arrived + slot,
            size,
        )

    @cute.jit
    def start(self, source: cutlass.Pointer) -> None:
        thread, _, _ = cute.arch.thread_idx()
        if thread == 0:
            for slot in cutlass.range_constexpr(self.held):
                p.mbarrier_init(self.arrived + slot, 1)
            p.fence_mbarrier_init()
            for slot in cutlass.range_constexpr(self.held):
                self.copy(slot, source, slot)
        else:
            pass

    @cute.jit
    def drain(self) -> None:
        """For a block with nothing to do: a copy still under way would land in the next block's shared memory."""
        thread, _, _ = cute.arch.thread_idx()
        if thread == 0:
            for slot in cutlass.range_constexpr(self.held):
                wait_until_loaded(self.arrived + slot, cutlass.Int32(0))
        else:
            pass

    def wait(self, chunk: cutlass.Int32) -> None:
        wait_until_loaded(self.arrived + chunk % self.slots, (chunk // self.slots) & 1)

    @cute.jit
    def replace(self, chunk: cutlass.Int32, source: cutlass.Pointer) -> None:
        """Give the slot of a chunk to the next weights once every warpgroup is done with it."""
        thread, _, _ = cute.arch.thread_idx()
        if chunk + self.slots < self.chunks:
            p.barrier_cta_sync()
            if thread == 0:
                self.copy(chunk % self.slots, source, chunk + self.slots)
            else:
                pass
        else:
            pass

    def unit(self, chunk: cutlass.Int32, index: int) -> cutlass.Int64:
        address = (
            self.weights
            + (chunk % self.slots) * self.chunk_words
            + index * self.unit_words
        )
        return describe(address.toint(), self.channels, STRIP_CHANNELS)


@dataclass(frozen=True)
class WarpgroupSums:
    """The sums of a block and the weights on their way to them. Every warpgroup takes frame tiles of 64 frames by all channels, and a warp of it 16 frames of each tile."""

    ring: WeightRing
    source: cutlass.Pointer
    tiles: list[cutlass.Array]

    @property
    def group_row(self) -> cutlass.Int32:
        """The first frame of a warpgroup."""
        thread, _, _ = cute.arch.thread_idx()
        return (thread >> 7) * len(self.tiles) * TILE_FRAMES

    @property
    def tile_row(self) -> cutlass.Int32:
        """The first of the two frames of a tile that a thread holds, eight apart."""
        thread, _, _ = cute.arch.thread_idx()
        return ((thread >> 5) & 3) * 16 + ((thread & 31) >> 2)

    def start(self) -> None:
        self.ring.start(self.source)

    def drain(self) -> None:
        self.ring.drain()

    def publish(self) -> None:
        """Make ordinary writes to shared memory visible to wgmma, which reads it another way."""
        p.fence_proxy("async_shared", space="cta")
        p.barrier_cta_sync()

    @cute.jit
    def clear(self) -> None:
        for tile in self.tiles:
            for index in cutlass.range_constexpr(self.ring.channels // 2):
                tile[index] = cutlass.Float32(0.0)

    @cute.jit
    def set_to(self, biases: cutlass.Pointer) -> None:
        """Start from a bias of each channel."""
        thread, _, _ = cute.arch.thread_idx()
        for strip in cutlass.range_constexpr(self.ring.channels // STRIP_CHANNELS):
            word = (biases + strip * WORDS + (thread & 3)).load()
            values = low_half(word), high_half(word)
            for index in cutlass.range_constexpr(4):
                for tile in cutlass.range_constexpr(len(self.tiles)):
                    self.tiles[tile][strip * 4 + index] = values[index % 2]

    @cute.jit
    def convolve(
        self,
        inputs: cutlass.Pointer,
        first_unit: int,
        units: int,
        strips: int,
        taps: int,
        dilation: cutlass.Int32,
        rows: int,
    ) -> None:
        """Add a convolution, whose weights start at first_unit, over the strips from inputs on, which lie rows frames apart. The last chunk's slot is still to be replaced."""
        ring = self.ring
        address = inputs.toint() + self.group_row * WORD_BYTES
        p.wgmma_fence_aligned()
        for index in range(units // ring.ahead):
            chunk = first_unit // ring.ahead + index
            ring.wait(chunk)
            for unit in cutlass.range_constexpr(ring.ahead):
                first, step = unit_strips(
                    index * ring.ahead + unit, strips, taps, dilation, rows
                )
                weights = ring.unit(chunk, unit)
                for tile in cutlass.range_constexpr(len(self.tiles)):
                    multiply_add_async(
                        self.tiles[tile],
                        describe(
                            address + (first + tile * TILE_FRAMES) * WORD_BYTES,
                            step,
                            STRIP_CHANNELS,
                        ),
                        weights,
                        ring.channels,
                    )
            p.wgmma_commit_group_sync_aligned()
            if index > 0:
                p.wgmma_wait_group_sync_aligned(1)
                ring.replace(chunk - 1, self.source)
            else:
                pass
        p.wgmma_wait_group_sync_aligned(0)

    def request_next(self, first_unit: int, units: int) -> None:
        """After a barrier, give the last slot of a convolution to the weights of a later one."""
        self.ring.replace(
            cutlass.Int32((first_unit + units) // self.ring.ahead - 1), self.source
        )

    @cute.jit
    def store_wave(
        self,
        out: cute.Tensor,
        bias: cute.Tensor,
        first_sample: cutlass.Int64,
        frame0: cutlass.Int32,
        frames: cutlass.Int32,
        valid: cutlass.Int32,
    ) -> None:
        """The tanh of a single output, which the threads of quad zero hold."""
        thread, _, _ = cute.arch.thread_idx()
        block_frame = frame0 + (self.group_row + self.tile_row)
        samples = pointer(out, cutlass.Float16) + first_sample
        offset = cutlass.Float32(bias[0, 0])
        if thread & 3 == 0:
            for tile in cutlass.range_constexpr(len(self.tiles)):
                for half in cutlass.range_constexpr(2):
                    store_sample(
                        samples,
                        self.tiles[tile][half * 2],
                        offset,
                        block_frame + tile * TILE_FRAMES + half * 8,
                        frames,
                        valid,
                    )
        else:
            pass

    @cute.jit
    def store_frames(self, block: cutlass.Pointer) -> None:
        """Once every warp has its sums, put them where their input was, as [frames, channels]."""
        thread, _, _ = cute.arch.thread_idx()
        channels = self.ring.channels
        my_frame = self.group_row + self.tile_row
        p.barrier_cta_sync()
        for tile in cutlass.range_constexpr(len(self.tiles)):
            for half in cutlass.range_constexpr(2):
                frame = my_frame + tile * TILE_FRAMES + half * 8
                for strip in cutlass.range_constexpr(channels // STRIP_CHANNELS):
                    cell = strip * 4 + half * 2
                    (
                        block + frame * (channels // 2) + strip * WORDS + (thread & 3)
                    ).store(
                        pack_halves(self.tiles[tile][cell], self.tiles[tile][cell + 1])
                    )

    @cute.jit
    def store_strips(
        self,
        strips: cutlass.Pointer,
        rows: int,
        first: cutlass.Int32,
        valid: cutlass.Int32,
        slope: cutlass.Float32,
    ) -> None:
        """Activate the sums, whose row zero is frame first, into strips of shared memory. Frames outside the sentence are zero."""
        thread, _, _ = cute.arch.thread_idx()
        group_row = self.group_row
        for tile in cutlass.range_constexpr(len(self.tiles)):
            sums = self.tiles[tile]
            for half in cutlass.range_constexpr(2):
                row = group_row + tile * TILE_FRAMES + self.tile_row + half * 8
                present = (first + row >= 0) & (first + row < valid)
                for strip in cutlass.range_constexpr(
                    self.ring.channels // STRIP_CHANNELS
                ):
                    cell = strip * 4 + half * 2
                    word = pack_halves(
                        leaky(sums[cell], slope), leaky(sums[cell + 1], slope)
                    )
                    (strips + (strip * rows + row) * WORDS + (thread & 3)).store(
                        cutlass.Uint32(
                            cutlass.select_(present, word, cutlass.Uint32(0))
                        )
                    )

    @cute.jit
    def add_strips(
        self,
        strips: cutlass.Pointer,
        rows: int,
        offset: cutlass.Int32,
        steepness: cutlass.Float32,
    ) -> None:
        """Undo the activation of strips, which lie offset rows ahead of the sums, and add them."""
        thread, _, _ = cute.arch.thread_idx()
        group_row = self.group_row + offset
        for tile in cutlass.range_constexpr(len(self.tiles)):
            sums = self.tiles[tile]
            for half in cutlass.range_constexpr(2):
                row = group_row + tile * TILE_FRAMES + self.tile_row + half * 8
                for strip in cutlass.range_constexpr(
                    self.ring.channels // STRIP_CHANNELS
                ):
                    cell = strip * 4 + half * 2
                    word = (strips + (strip * rows + row) * WORDS + (thread & 3)).load()
                    sums[cell] = sums[cell] + leaky(low_half(word), steepness)
                    sums[cell + 1] = sums[cell + 1] + leaky(high_half(word), steepness)


def warpgroup_sums(
    source: cutlass.Pointer,
    *,
    channels: int,
    frame_tiles: int,
    ahead: int,
    slots: int,
    units: int,
) -> WarpgroupSums:
    """The sums of a block whose convolutions have units of weights from source on."""
    ring = WeightRing(
        weights=shared_array(cutlass.Uint32, slots * ahead * 2 * channels * WORDS),
        arrived=shared_array(cutlass.Int64, slots),
        ahead=ahead,
        channels=channels,
        slots=slots,
        chunks=units // ahead,
    )
    return WarpgroupSums(
        ring=ring,
        source=source,
        tiles=[
            cutlass.Array(cutlass.Float32, channels // 2) for _ in range(frame_tiles)
        ],
    )


@cute.jit
def load_frames(
    strips: cutlass.Pointer,
    sources: list[cutlass.Pointer],
    pitch: cutlass.Int64,
    row_frame: cutlass.Int64,
    start: cutlass.Int32,
    valid: cutlass.Int32,
    loaded: cutlass.Int32,
    rows: int,
    scale: cutlass.Float32,
    slope: cutlass.Float32,
    shape: Shape,
) -> None:
    """Copy loaded frames from start on to shared memory, averaged and activated. Frames outside the row are zero."""
    thread, _, _ = cute.arch.thread_idx()
    per_frame, threads = shape.strips, shape.tile.threads
    pieces = loaded * per_frame
    for piece0 in range(thread, pieces, threads * 8):
        words = []
        for index in cutlass.range_constexpr(8):
            piece = piece0 + index * threads
            frame = start + piece // per_frame
            present = (piece < pieces) & (frame >= 0) & (frame < valid)
            offset = (row_frame + frame) * pitch + (piece % per_frame) * WORDS
            words.append(
                [
                    load_words_or_zero(source + offset, present)
                    for source in sources[: shape.sources]
                ]
            )
        for index in cutlass.range_constexpr(8):
            piece = piece0 + index * threads
            if piece < pieces:
                inputs = words[index]
                if cutlass.const_expr(shape.sources > 1):
                    parts = [halves(part) for part in inputs]
                    result = round_words(
                        [
                            leaky((a + b + c) * scale, slope)
                            for a, b, c in zip(*parts, strict=True)
                        ]
                    )
                elif cutlass.const_expr(shape.leaky):
                    result = round_words(
                        [leaky(value * scale, slope) for value in halves(inputs[0])]
                    )
                else:
                    result = inputs[0]
                place = (piece % per_frame) * rows + piece // per_frame
                store_words(strips + place * WORDS, result)
            else:
                pass


@cute.jit
def load_normalized_frames(
    strips: cutlass.Pointer,
    first: cutlass.Pointer,
    second: cutlass.Pointer,
    first_pitch: cutlass.Int64,
    second_pitch: cutlass.Int64,
    kept: cutlass.Pointer,
    kept_pitch: cutlass.Int64,
    keeps: cutlass.Boolean,
    norm: cutlass.Pointer,
    row_frame: cutlass.Int64,
    start: cutlass.Int32,
    valid: cutlass.Int32,
    frames: cutlass.Int32,
    left: cutlass.Int32,
    rows: int,
    shape: Shape,
) -> None:
    """Copy the layer norm of the sum of two inputs to shared memory, one warp a frame. keeps also writes the frames of the block itself to kept."""
    thread, _, _ = cute.arch.thread_idx()
    lane, warp = thread & 31, thread >> 5
    warps, strips_per_frame = shape.tile.threads // 32, shape.strips
    in_frame = lane < strips_per_frame
    gain = halves(load_words_or_zero(norm + lane * WORDS, in_frame))
    shift = halves(
        load_words_or_zero(norm + (strips_per_frame + lane) * WORDS, in_frame)
    )
    for row0 in range(warp, rows, warps * 4):
        parts = []
        for index in cutlass.range_constexpr(4):
            row = row0 + index * warps
            frame = start + row
            present = in_frame & (row < rows) & (frame >= 0) & (frame < valid)
            at = row_frame + frame
            parts.append(
                (
                    load_words_or_zero(
                        first + at * first_pitch + lane * WORDS, present
                    ),
                    load_words_or_zero(
                        second + at * second_pitch + lane * WORDS, present
                    ),
                )
            )
        for index in cutlass.range_constexpr(4):
            row = row0 + index * warps
            frame = start + row
            if row < rows:
                values = [
                    a + b
                    for a, b in zip(
                        halves(parts[index][0]), halves(parts[index][1]), strict=True
                    )
                ]
                total, squares = cutlass.Float32(0.0), cutlass.Float32(0.0)
                for value in values:
                    total = total + value
                    squares = squares + value * value
                mean = warp_sum(total) * (1.0 / shape.inputs)
                variance = warp_sum(squares) * (1.0 / shape.inputs) - mean * mean
                factor = cute.math.rsqrt(variance + LAYER_NORM_EPSILON)
                present = (frame >= 0) & (frame < valid)
                result = [
                    cutlass.select_(
                        present,
                        (value - mean) * factor * weight + offset,
                        cutlass.Float32(0.0),
                    )
                    for value, weight, offset in zip(values, gain, shift, strict=True)
                ]
                if in_frame:
                    packed = round_words(result)
                    store_words(strips + (lane * rows + row) * WORDS, packed)
                    if (
                        keeps
                        & (row >= left)
                        & (row < left + shape.tile.frames)
                        & (frame < frames)
                    ):
                        store_words(
                            kept + (row_frame + frame) * kept_pitch + lane * WORDS,
                            packed,
                        )
                    else:
                        pass
                else:
                    pass
            else:
                pass


@cute.jit
def store_channels(
    out: cute.Tensor,
    bias: cute.Tensor,
    added: cute.Tensor,
    extra: cute.Tensor,
    block: cutlass.Pointer,
    row_frame: cutlass.Int64,
    frame0: cutlass.Int32,
    frames: cutlass.Int32,
    valid: cutlass.Int32,
    slope: cutlass.Float32,
    shape: Shape,
) -> None:
    """Finish the sums [frames, channels] of a block, 8 channels a thread at a time."""
    thread, _, _ = cute.arch.thread_idx()
    _, channel_block, row = cute.arch.block_idx()
    tile = shape.tile
    is_paired = shape.finish in (Finish.GATE, Finish.SAMPLE)
    width = tile.strips // 2 if is_paired else tile.strips
    channel_strips = cutlass.Int32(out.shape[2]) // STRIP_CHANNELS
    out_pitch, added_pitch = (
        cutlass.Int64(tensor.stride[1]) // 2 for tensor in (out, added)
    )
    results, additions, extras = (
        pointer(tensor, cutlass.Uint32) for tensor in (out, added, extra)
    )
    biases = pointer(bias, cutlass.Uint32) + (
        cutlass.Int64(row % cutlass.Int32(bias.shape[0]))
        * (cutlass.Int64(bias.stride[0]) // 2)
    )
    pieces = tile.frames * width
    for piece0 in range(thread, pieces, tile.threads * 4):
        loaded = []
        for index in cutlass.range_constexpr(4):
            piece = piece0 + index * tile.threads
            frame, strip = frame0 + piece // width, piece % width
            place = channel_block * width + strip
            present = (piece < pieces) & (frame < valid) & (place < channel_strips)
            if cutlass.const_expr(is_paired):
                pair = biases + (channel_block * tile.strips + strip) * WORDS
                parts = [
                    load_words_or_zero(pair, present),
                    load_words_or_zero(pair + width * WORDS, present),
                ]
                if cutlass.const_expr(shape.finish == Finish.GATE):
                    # note (XXXXRT666): the conditioning [rows, 2 * channels] does not change over the frames.
                    voice = extras + (
                        cutlass.Int64(row) * (cutlass.Int64(extra.stride[0]) // 2)
                        + place * WORDS
                    )
                    parts.append(load_words_or_zero(voice, present))
                    parts.append(
                        load_words_or_zero(voice + channel_strips * WORDS, present)
                    )
                else:
                    noise = extras + (
                        (row_frame + frame) * (cutlass.Int64(extra.stride[1]) // 2)
                        + place * WORDS
                    )
                    parts.append(load_words_or_zero(noise, present))
            else:
                parts = [load_words_or_zero(biases + place * WORDS, present)]
                if cutlass.const_expr(shape.residual):
                    residual = additions + (
                        (row_frame + frame) * added_pitch + place * WORDS
                    )
                    parts.append(load_words_or_zero(residual, present))
                else:
                    pass
            loaded.append(parts)
        for index in cutlass.range_constexpr(4):
            piece = piece0 + index * tile.threads
            frame, strip = frame0 + piece // width, piece % width
            place = channel_block * width + strip
            if (piece < pieces) & (frame < frames) & (place < channel_strips):
                operands = [halves(part) for part in loaded[index]]
                cell = block + (piece // width) * tile.frame_words + strip * WORDS
                values = add_all(halves(load_words(cell)), operands[0])
                if cutlass.const_expr(is_paired):
                    others = add_all(
                        halves(load_words(cell + width * WORDS)), operands[1]
                    )
                    if cutlass.const_expr(shape.finish == Finish.GATE):
                        values = [
                            hyperbolic_tangent(a) / (1.0 + exponential(-b))
                            for a, b in zip(
                                add_all(values, operands[2]),
                                add_all(others, operands[3]),
                                strict=True,
                            )
                        ]
                    else:
                        values = [
                            a + c * exponential(b)
                            for a, b, c in zip(values, others, operands[2], strict=True)
                        ]
                else:
                    if cutlass.const_expr(shape.activated):
                        values = [leaky(value, slope) for value in values]
                    else:
                        pass
                    if cutlass.const_expr(shape.residual):
                        values = add_all(values, operands[1])
                    else:
                        pass
                values = [
                    cutlass.select_(frame < valid, value, cutlass.Float32(0.0))
                    for value in values
                ]
                store_words(
                    results + (row_frame + frame) * out_pitch + place * WORDS,
                    round_words(values),
                )
            else:
                pass


def add_all(
    first: list[cutlass.Float32], second: list[cutlass.Float32]
) -> list[cutlass.Float32]:
    return [a + b for a, b in zip(first, second, strict=True)]


@cute.jit
def convolve_block(
    first: cute.Tensor,
    second: cute.Tensor,
    third: cute.Tensor,
    added: cute.Tensor,
    extra: cute.Tensor,
    kept: cute.Tensor,
    out: cute.Tensor,
    bias: cute.Tensor,
    norm: cute.Tensor,
    sums: WarpgroupSums | WarpSums,
    strips: cutlass.Pointer,
    valid: cutlass.Int32,
    left: cutlass.Int32,
    dilation: cutlass.Int32,
    keeps: cutlass.Boolean,
    scale: cutlass.Float32,
    slope_in: cutlass.Float32,
    slope_out: cutlass.Float32,
    shape: Shape,
) -> None:
    frame_block, channel_block, row = cute.arch.block_idx()
    tile = shape.tile
    frame0 = frame_block * tile.frames
    frames = cutlass.Int32(first.shape[1])
    # note (XXXXRT666): pitches and offsets are in words of two channels.
    first_pitch = cutlass.Int64(first.stride[1]) // 2
    row_frame = cutlass.Int64(row) * frames
    sources = [pointer(tensor, cutlass.Uint32) for tensor in (first, second, third)]
    if cutlass.const_expr(shape.normalized):
        load_normalized_frames(
            strips,
            sources[0],
            sources[1],
            first_pitch,
            cutlass.Int64(second.stride[1]) // 2,
            pointer(kept, cutlass.Uint32),
            cutlass.Int64(kept.stride[1]) // 2,
            keeps & (channel_block == 0),
            pointer(norm, cutlass.Uint32),
            row_frame,
            frame0 - left,
            valid,
            frames,
            left,
            shape.rows,
            shape,
        )
    else:
        load_frames(
            strips,
            sources,
            first_pitch,
            row_frame,
            frame0 - left,
            valid,
            tile.frames + (shape.taps - 1) * dilation,
            shape.rows,
            scale,
            slope_in,
            shape,
        )
    sums.publish()
    sums.convolve(
        strips, 0, shape.units, shape.strips, shape.taps, dilation, shape.rows
    )
    if cutlass.const_expr(shape.finish == Finish.WAVE):
        sums.store_wave(out, bias, row_frame, frame0, frames, valid)
    else:
        sums.store_frames(strips)
        p.barrier_cta_sync()
        store_channels(
            out,
            bias,
            added,
            extra,
            strips,
            row_frame,
            frame0,
            frames,
            valid,
            slope_out,
            shape,
        )


@cute.kernel
def convolution_kernel(
    first: cute.Tensor,
    second: cute.Tensor,
    third: cute.Tensor,
    added: cute.Tensor,
    extra: cute.Tensor,
    kept: cute.Tensor,
    out: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    norm: cute.Tensor,
    lengths: cute.Tensor,
    rate: cutlass.Int32,
    left: cutlass.Int32,
    dilation: cutlass.Int32,
    keeps: cutlass.Boolean,
    scale: cutlass.Float32,
    slope_in: cutlass.Float32,
    slope_out: cutlass.Float32,
    shape: cutlass.Constexpr,
) -> None:
    """out = finish(activate(convolution of the inputs + bias) + added). A row holds lengths[row] * rate frames: later ones are read as zero, and blocks that lie wholly past them write nothing. All tensors are [rows, frames, channels], bias is [1 or rows, channels], and GATE and SAMPLE blocks hold matching channels of both halves next to each other."""
    frame_block, channel_block, row = cute.arch.block_idx()
    tile = shape.tile
    source = pointer(weight, cutlass.Uint32) + (
        channel_block * (shape.units * tile.channels * 2 * WORDS)
    )
    if cutlass.const_expr(isinstance(tile, WarpTile)):
        sums = warp_sums(source, tile, shape.units)
    else:
        sums = warpgroup_sums(
            source,
            channels=tile.channels,
            frame_tiles=tile.frame_tiles,
            ahead=tile.ahead,
            slots=tile.ring,
            units=shape.units,
        )
    strips = shared_array(cutlass.Uint32, shape.shared_words)
    sums.start()
    sums.clear()
    valid = cute.math.min(
        cutlass.Int32(first.shape[1]), cutlass.Int32(lengths[row]) * rate
    )
    if frame_block * tile.frames < valid:
        convolve_block(
            first,
            second,
            third,
            added,
            extra,
            kept,
            out,
            bias,
            norm,
            sums,
            strips,
            valid,
            left,
            dilation,
            keeps,
            scale,
            slope_in,
            slope_out,
            shape,
        )
    else:
        sums.drain()
