# SPDX-License-Identifier: Apache-2.0
"""What warps multiply with on GPUs without wgmma: sums of tiles of 16 by 8 (mma.sync), and weights that go from global memory straight to registers."""

from dataclasses import dataclass

import cutlass
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    Fragment,
    halves,
    load_words,
    multiply_add,
    multiply_add_bytes,
    multiply_add_halves,
)
from sglang_omni.models.gpt_sovits.cutedsl.runtime import kernel_target

WORDS = 4
FRAGMENT_WORDS = 32 * WORDS


@dataclass(frozen=True)
class TileSums:
    """A lane's four sums of every tile. The products come in 16 by 16 and 8 at a time, or in 16 by 32 and 8 with FP8. With FP8, and where FP16 sums are fast, they gather in parts until fold adds those to the totals."""

    tiles: int
    totals: cutlass.Array
    parts: cutlass.Array
    fp8: bool

    @property
    def gathers_halves(self) -> bool:
        return self.fp8 or kernel_target().half_sums

    def clear(self) -> None:
        for index in range(self.tiles * 4):
            self.totals[index] = cutlass.Float32(0.0)
        self.clear_parts()

    def clear_parts(self) -> None:
        for index in range(self.tiles * 2):
            self.parts[index] = cutlass.Uint32(0)

    def add(
        self,
        tile: int,
        first: Fragment,
        second: tuple[cutlass.Uint32, cutlass.Uint32],
    ) -> None:
        if self.fp8:
            sums, size, multiply = self.parts, 2, multiply_add_bytes
        elif self.gathers_halves:
            sums, size, multiply = self.parts, 2, multiply_add_halves
        else:
            sums, size, multiply = self.totals, 4, multiply_add
        before = tuple(sums[tile * size + index] for index in range(size))
        for index, value in enumerate(multiply(before, first, second)):
            sums[tile * size + index] = value

    def fold(self) -> None:
        if self.gathers_halves:
            for index in range(self.tiles * 2):
                low, high = halves([self.parts[index]])
                self.totals[index * 2] = self.totals[index * 2] + low
                self.totals[index * 2 + 1] = self.totals[index * 2 + 1] + high
            self.clear_parts()
        else:
            pass


def tile_sums(tiles: int, *, fp8: bool = False) -> TileSums:
    return TileSums(
        tiles=tiles,
        totals=cutlass.Array(cutlass.Float32, tiles * 4),
        parts=cutlass.Array(cutlass.Uint32, tiles * 2),
        fp8=fp8,
    )


@dataclass(frozen=True)
class WeightStream:
    """A lane's fragments of the next ahead units of 16 inputs, or 32 with FP8, warp_tiles of 16 outputs each. A unit has unit_tiles of them in global memory, and source points to the lane's first."""

    source: cutlass.Pointer
    unit_tiles: int
    warp_tiles: int
    ahead: int
    fragments: cutlass.Array

    def load(self, unit: int | cutlass.Int32) -> None:
        for index in range(self.ahead * self.warp_tiles):
            place = (unit + index // self.warp_tiles) * self.unit_tiles
            words = load_words(
                self.source + (place + index % self.warp_tiles) * FRAGMENT_WORDS
            )
            for word in range(WORDS):
                self.fragments[index * WORDS + word] = words[word]

    def held(self) -> list[list[Fragment]]:
        """The fragments by unit and tile."""
        return [
            [
                tuple(
                    self.fragments[((unit * self.warp_tiles) + tile) * WORDS + word]
                    for word in range(WORDS)
                )
                for tile in range(self.warp_tiles)
            ]
            for unit in range(self.ahead)
        ]


def weight_stream(
    source: cutlass.Pointer,
    *,
    first_tile: int | cutlass.Int32,
    unit_tiles: int,
    warp_tiles: int,
    ahead: int,
) -> WeightStream:
    """The weights from source on for a warp that computes the outputs from tile first_tile on."""
    thread, _, _ = cute.arch.thread_idx()
    return WeightStream(
        source=source + (first_tile * 32 + (thread & 31)) * WORDS,
        unit_tiles=unit_tiles,
        warp_tiles=warp_tiles,
        ahead=ahead,
        fragments=cutlass.Array(cutlass.Uint32, ahead * warp_tiles * WORDS),
    )
