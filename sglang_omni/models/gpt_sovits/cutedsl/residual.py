# SPDX-License-Identifier: Apache-2.0
"""Pairs of a dilated and a plain convolution of a HiFi-GAN residual block, each closed by its residual, as one launch with all channels in a block."""

from dataclasses import dataclass

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.convolution import (
    TILE_FRAMES,
    WARPGROUP_THREADS,
    WarpgroupSums,
    warpgroup_sums,
)
from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    halves,
    leaky,
    load_words,
    load_words_or_zero,
    pointer,
    round_words,
    shared_array,
    store_words,
)
from sglang_omni.models.gpt_sovits.cutedsl.strips import (
    STRIP_CHANNELS,
    WORDS,
    unit_count,
)
from sglang_omni.models.gpt_sovits.cutedsl.warp_tile import (
    WarpSums,
    WarpTile,
    warp_sums,
)


@dataclass(frozen=True)
class Window:
    """How a residual block is cut along the frames: warpgroups and 64-frame tiles of a warpgroup, with ring chunks of ahead weight units in shared memory. keep holds a pair's input there next to its half step, instead of reading it again."""

    groups: int
    frame_tiles: int
    ahead: int
    ring: int
    keep: bool = False

    @property
    def threads(self) -> int:
        return self.groups * WARPGROUP_THREADS

    @property
    def frames(self) -> int:
        return self.groups * self.frame_tiles * TILE_FRAMES


@dataclass(frozen=True)
class PairShape:
    """The parts of a launch that are compiled in. The first dilation is a launch argument of at most reach; later holds the dilations after it."""

    channels: int
    taps: int
    window: Window | WarpTile
    reach: int
    later: tuple[int, ...] = (1,)

    @property
    def strips(self) -> int:
        return self.channels // STRIP_CHANNELS

    @property
    def sum_strips(self) -> int:
        """The strips of the sums, which warps compute 16 channels at a time."""
        is_warp_tile = isinstance(self.window, WarpTile)
        return self.window.strips if is_warp_tile else self.strips

    @property
    def keeps_input(self) -> bool:
        return isinstance(self.window, Window) and self.window.keep

    @property
    def units(self) -> int:
        """Weight units of one convolution."""
        return unit_count(self.strips, self.taps, self.window.ahead)

    @property
    def frames(self) -> int:
        """The frames a block writes. Every convolution computes the whole window, and each one after the first loses its halo."""
        return self.window.frames - (self.taps - 1) * sum(self.later)

    @property
    def rows(self) -> int:
        """The frames a strip holds in shared memory."""
        return self.window.frames + (self.taps - 1) * max(self.reach, *self.later)

    @property
    def shared_words(self) -> int:
        """The shared memory of the strips."""
        return (1 + self.keeps_input) * self.sum_strips * self.rows * WORDS


@cute.jit
def compute_pairs(
    state: cute.Tensor,
    out: cute.Tensor,
    sums: WarpgroupSums | WarpSums,
    biases: cutlass.Pointer,
    strips: cutlass.Pointer,
    valid: cutlass.Int32,
    dilation: cutlass.Int32,
    slope: cutlass.Float32,
    shape: PairShape,
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    frame_block, row, _ = cute.arch.block_idx()
    window = shape.window
    frame0 = frame_block * shape.frames
    frames = cutlass.Int32(state.shape[1])
    row_words = cutlass.Int64(row) * frames * (shape.strips * WORDS)
    inputs = pointer(state, cutlass.Uint32) + row_words
    dilations = (dilation, *shape.later)
    halos = [(shape.taps - 1) * each for each in dilations]
    # note (XXXXRT666): the frame of row zero of the window.
    first = frame0 - sum(halos) // 2
    pieces = (window.frames + halos[0]) * shape.strips
    for piece0 in range(thread, pieces, window.threads * 8):
        loaded = []
        for index in cutlass.range_constexpr(8):
            piece = piece0 + index * window.threads
            frame = first + piece // shape.strips
            loaded.append(
                load_words_or_zero(
                    inputs + (cutlass.Int64(first) * shape.strips + piece) * WORDS,
                    (piece < pieces) & (frame >= 0) & (frame < valid),
                )
            )
        for index in cutlass.range_constexpr(8):
            piece = piece0 + index * window.threads
            if piece < pieces:
                place = (piece % shape.strips) * shape.rows + piece // shape.strips
                store_words(
                    strips + place * WORDS,
                    round_words(
                        [leaky(value, slope) for value in halves(loaded[index])]
                    ),
                )
            else:
                pass
    sums.publish()

    step = strips + (shape.strips * shape.rows * WORDS if shape.keeps_input else 0)
    for index in cutlass.range_constexpr(len(dilations)):
        is_dilated = index % 2 == 0
        first_unit = index * shape.units
        sums.set_to(biases + index * shape.sum_strips * WORDS)
        sums.convolve(
            strips if is_dilated else step,
            first_unit,
            shape.units,
            shape.strips,
            shape.taps,
            cutlass.Int32(dilations[index]),
            shape.rows,
        )
        p.barrier_cta_sync()
        sums.request_next(first_unit, shape.units)
        first = first + halos[index] // 2
        if cutlass.const_expr(is_dilated):
            sums.store_strips(step, shape.rows, first, valid, slope)
            sums.publish()
        else:
            if cutlass.const_expr(shape.keeps_input):
                offset = cutlass.Int32((halos[index - 1] + halos[index]) // 2)
                sums.add_strips(strips, shape.rows, offset, 1.0 / slope)
                p.barrier_cta_sync()
            else:
                pass
            if cutlass.const_expr(index + 1 < len(dilations)):
                sums.store_strips(strips, shape.rows, first, valid, slope)
                sums.publish()
            else:
                pass
    sums.store_strips(step, shape.rows, frame0, valid, cutlass.Float32(1.0))
    p.barrier_cta_sync()
    results = pointer(out, cutlass.Uint32) + row_words
    first_piece = cutlass.Int64(frame0) * shape.strips
    pieces = cute.math.min(cutlass.Int32(shape.frames), frames - frame0) * shape.strips
    for piece0 in range(thread, pieces, window.threads * 4):
        kept = []
        if cutlass.const_expr(not shape.keeps_input):
            for index in cutlass.range_constexpr(4):
                piece = piece0 + index * window.threads
                present = (piece < pieces) & (frame0 + piece // shape.strips < valid)
                kept.append(
                    load_words_or_zero(inputs + (first_piece + piece) * WORDS, present)
                )
        else:
            pass
        for index in cutlass.range_constexpr(4):
            piece = piece0 + index * window.threads
            if piece < pieces:
                place = (piece % shape.strips) * shape.rows + piece // shape.strips
                words = load_words(step + place * WORDS)
                if cutlass.const_expr(not shape.keeps_input):
                    words = round_words(
                        [
                            a + b
                            for a, b in zip(
                                halves(words), halves(kept[index]), strict=True
                            )
                        ]
                    )
                else:
                    pass
                store_words(results + (first_piece + piece) * WORDS, words)
            else:
                pass


@cute.kernel
def residual_kernel(
    state: cute.Tensor,
    out: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    lengths: cute.Tensor,
    rate: cutlass.Int32,
    dilation: cutlass.Int32,
    slope: cutlass.Float32,
    shape: cutlass.Constexpr,
) -> None:
    """out = state after the pairs, both dense [rows, frames, channels]. A row holds lengths[row] * rate frames."""
    thread, _, _ = cute.arch.thread_idx()
    frame_block, row, _ = cute.arch.block_idx()
    window = shape.window
    convolutions = 1 + len(shape.later)
    source = pointer(weight, cutlass.Uint32)
    if cutlass.const_expr(isinstance(window, WarpTile)):
        sums = warp_sums(source, window, shape.units * convolutions)
    else:
        sums = warpgroup_sums(
            source,
            channels=shape.channels,
            frame_tiles=window.frame_tiles,
            ahead=window.ahead,
            slots=window.ring,
            units=shape.units * convolutions,
        )
    strips = shared_array(cutlass.Uint32, shape.shared_words)
    biases = shared_array(cutlass.Uint32, convolutions * shape.sum_strips * WORDS)
    sums.start()
    for piece in range(thread, convolutions * shape.sum_strips, window.threads):
        store_words(
            biases + piece * WORDS,
            load_words(pointer(bias, cutlass.Uint32) + piece * WORDS),
        )
    valid = cute.math.min(
        cutlass.Int32(state.shape[1]), cutlass.Int32(lengths[row]) * rate
    )
    if frame_block * shape.frames < valid:
        compute_pairs(state, out, sums, biases, strips, valid, dilation, slope, shape)
    else:
        sums.drain()
