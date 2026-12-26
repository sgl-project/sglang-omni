# SPDX-License-Identifier: Apache-2.0
"""Convolutions for GPUs without wgmma: every warp multiplies tiles of 16 channels by 8 frames (mma.sync), with weights that go from global memory straight to registers."""

import math
from dataclasses import dataclass
from typing import Self

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import leaky, pointer, recast
from sglang_omni.models.gpt_sovits.cutedsl.runtime import KernelTarget
from sglang_omni.models.gpt_sovits.cutedsl.strips import (
    STRIP_CHANNELS,
    UNIT_CHANNELS,
    WORDS,
    store_sample,
    unit_strips,
)
from sglang_omni.models.gpt_sovits.cutedsl.tile_sums import (
    TileSums,
    WeightStream,
    tile_sums,
    weight_stream,
)

TILE_FRAMES = 8
# note (XXXXRT666): FP16 sums take the products of this many chunks before they are added to the FP32 ones. That costs a waveform 1 dB of 40, and FP16 sums all the way 5 to 7.
FOLDED_CHUNKS = 4


@dataclass(frozen=True)
class WarpTile:
    """How a convolution is cut into blocks: warps along the frames and across the channels, then the tiles of 8 frames and of 16 channels that each of them takes. Weights come ahead units of 16 input channels at a time."""

    frame_warps: int
    channel_warps: int
    frame_tiles: int
    channel_tiles: int
    ahead: int

    @classmethod
    def for_shape(cls, outputs: int, inputs: int, target: KernelTarget) -> Self:
        """64 frames or fewer by up to 192 channels, in less than 100 KB of shared memory with the widest reach of the released generators. Blocks of fewer channels were faster on an H200, but they read the weights more often than the L2 cache of a GeForce GPU can serve."""
        tiles = math.ceil(outputs / UNIT_CHANNELS)
        # note (XXXXRT666): the first two are for residual blocks, on a 4090 and a 5090.
        if outputs == inputs and tiles == 24:
            return cls(2, 4, frame_tiles=4, channel_tiles=3, ahead=3)
        elif outputs == inputs and tiles == 16 and target.dependent_launches:
            return cls(4, 2, frame_tiles=4, channel_tiles=2, ahead=4)
        elif tiles <= 3:
            return cls(2, tiles, frame_tiles=8, channel_tiles=1, ahead=4)
        else:
            warps = next((warps for warps in (6, 4, 3) if tiles % (2 * warps) == 0), 2)
            frame_tiles = 2 if inputs > 512 else 4
            return cls(2, warps, frame_tiles, channel_tiles=2, ahead=4)

    @property
    def threads(self) -> int:
        return self.frame_warps * self.channel_warps * 32

    @property
    def frames(self) -> int:
        return self.frame_warps * self.frame_tiles * TILE_FRAMES

    @property
    def tiles(self) -> int:
        return self.channel_warps * self.channel_tiles

    @property
    def channels(self) -> int:
        return self.tiles * UNIT_CHANNELS

    @property
    def strips(self) -> int:
        return self.channels // STRIP_CHANNELS

    @property
    def frame_words(self) -> int:
        """The words from one frame of the sums in shared memory to the next, 16 bytes past a power of two for different banks."""
        return self.channels // 2 + WORDS


@dataclass(frozen=True)
class WarpSums:
    """The sums of a block and the weights on their way to them, with the methods of WarpgroupSums. Sum k of a tile belongs to frame quad * 2 + k % 2 of its eight and to channel group + k // 2 * 8 of its sixteen."""

    tile: WarpTile
    units: int
    weights: WeightStream
    sums: TileSums

    @property
    def first_frame(self) -> cutlass.Int32:
        thread, _, _ = cute.arch.thread_idx()
        warp = thread >> 5
        return warp // self.tile.channel_warps * self.tile.frame_tiles * TILE_FRAMES

    @property
    def first_tile(self) -> cutlass.Int32:
        """The first tile of 16 channels of a warp."""
        thread, _, _ = cute.arch.thread_idx()
        return (thread >> 5) % self.tile.channel_warps * self.tile.channel_tiles

    def start(self) -> None:
        self.weights.load(0)

    def drain(self) -> None:
        pass

    def publish(self) -> None:
        p.barrier_cta_sync()

    def request_next(self, first_unit: int, units: int) -> None:
        pass

    def clear(self) -> None:
        self.sums.clear()

    def set_to(self, biases: cutlass.Pointer) -> None:
        """Start from a bias of each channel."""
        thread, _, _ = cute.arch.thread_idx()
        address = recast(biases, cutlass.Float16) + (
            self.first_tile * UNIT_CHANNELS + ((thread & 31) >> 2)
        )
        for tile in range(self.tile.channel_tiles):
            for half in range(2):
                value = cutlass.Float32(
                    (address + tile * UNIT_CHANNELS + half * STRIP_CHANNELS).load()
                )
                for frame_tile in range(self.tile.frame_tiles):
                    cell = (frame_tile * self.tile.channel_tiles + tile) * 4 + half * 2
                    self.sums.totals[cell] = value
                    self.sums.totals[cell + 1] = value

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
        """Add a convolution, whose weights start at first_unit, over the strips from inputs on, which lie rows frames apart. It ends with the first weights of the next one in registers."""
        thread, _, _ = cute.arch.thread_idx()
        tile = self.tile
        frames = inputs + (
            (self.first_frame + ((thread & 31) >> 2)) * WORDS + (thread & 3)
        )
        chunks = units // tile.ahead
        self.sums.clear_parts()
        for chunk in range(chunks):
            weights = self.weights.held()
            following = first_unit + (chunk + 1) * tile.ahead
            if following < self.units:
                self.weights.load(following)
            else:
                pass
            for unit in cutlass.range_constexpr(tile.ahead):
                first, step = unit_strips(
                    chunk * tile.ahead + unit, strips, taps, dilation, rows
                )
                for frame_tile in cutlass.range_constexpr(tile.frame_tiles):
                    source = frames + (first + frame_tile * TILE_FRAMES) * WORDS
                    operands = (source.load(), (source + step * WORDS).load())
                    for channel_tile in cutlass.range_constexpr(tile.channel_tiles):
                        self.sums.add(
                            frame_tile * tile.channel_tiles + channel_tile,
                            weights[unit][channel_tile],
                            operands,
                        )
            if ((chunk + 1) % FOLDED_CHUNKS == 0) | (chunk + 1 == chunks):
                self.sums.fold()
            else:
                pass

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
        """The tanh of a single output, which the threads of group zero hold."""
        thread, _, _ = cute.arch.thread_idx()
        samples = pointer(out, cutlass.Float16) + first_sample
        offset = cutlass.Float32(bias[0, 0])
        frame = frame0 + self.first_frame + (thread & 3) * 2
        if (thread & 31) >> 2 == 0:
            for frame_tile in cutlass.range_constexpr(self.tile.frame_tiles):
                for half in cutlass.range_constexpr(2):
                    store_sample(
                        samples,
                        self.sums.totals[
                            frame_tile * self.tile.channel_tiles * 4 + half
                        ],
                        offset,
                        frame + frame_tile * TILE_FRAMES + half,
                        frames,
                        valid,
                    )
        else:
            pass

    def store_frames(self, block: cutlass.Pointer) -> None:
        """Once every warp has its sums, put them where their input was, as [frames, channels]."""
        thread, _, _ = cute.arch.thread_idx()
        tile = self.tile
        address = recast(block, cutlass.Float16) + (
            (self.first_frame + (thread & 3) * 2) * (tile.frame_words * 2)
            + self.first_tile * UNIT_CHANNELS
            + ((thread & 31) >> 2)
        )
        cute.arch.sync_threads()
        for index in range(self.sums.tiles * 4):
            cell, part = divmod(index, 4)
            frame_tile, channel_tile = divmod(cell, tile.channel_tiles)
            frame = frame_tile * TILE_FRAMES + part % 2
            channel = channel_tile * UNIT_CHANNELS + part // 2 * STRIP_CHANNELS
            (address + (frame * tile.frame_words * 2 + channel)).store(
                cutlass.Float16(self.sums.totals[index])
            )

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
        tile = self.tile
        row0 = self.first_frame + (thread & 3) * 2
        address = recast(strips, cutlass.Float16) + (
            (self.first_tile * 2 * rows + row0) * STRIP_CHANNELS + ((thread & 31) >> 2)
        )
        for frame_tile in range(tile.frame_tiles):
            for column in range(2):
                row = frame_tile * TILE_FRAMES + column
                frame = first + row0 + row
                present = (frame >= 0) & (frame < valid)
                for strip in range(tile.channel_tiles * 2):
                    channel_tile, half = divmod(strip, 2)
                    cell = frame_tile * tile.channel_tiles + channel_tile
                    value = leaky(self.sums.totals[cell * 4 + half * 2 + column], slope)
                    (address + (strip * rows + row) * STRIP_CHANNELS).store(
                        cutlass.Float16(
                            cutlass.select_(present, value, cutlass.Float32(0.0))
                        )
                    )


def warp_sums(source: cutlass.Pointer, tile: WarpTile, units: int) -> WarpSums:
    """The sums of a block whose convolutions have units of weights from source on."""
    thread, _, _ = cute.arch.thread_idx()
    return WarpSums(
        tile=tile,
        units=units,
        weights=weight_stream(
            source,
            first_tile=(thread >> 5) % tile.channel_warps * tile.channel_tiles,
            unit_tiles=tile.tiles,
            warp_tiles=tile.channel_tiles,
            ahead=tile.ahead,
        ),
        sums=tile_sums(tile.frame_tiles * tile.channel_tiles),
    )
