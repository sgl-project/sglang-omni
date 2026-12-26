# SPDX-License-Identifier: Apache-2.0
"""What the convolutions with and without wgmma share: inputs in strips of 8 channels, and weights in units of two strips."""

import math

import cutlass
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.primitives import hyperbolic_tangent

STRIP_CHANNELS = 8
UNIT_CHANNELS = 16
# note (XXXXRT666): a frame of a strip is 16 bytes, four words of two channels.
WORDS = 4


def unit_count(strips: int, taps: int, ahead: int) -> int:
    """Pairs of strips of a convolution, padded to whole chunks of ahead."""
    return math.ceil((taps * strips + 1) // 2 / ahead) * ahead


def unit_strips(
    unit: cutlass.Int32, strips: int, taps: int, dilation: cutlass.Int32, rows: int
) -> tuple[cutlass.Int32, cutlass.Int32]:
    """The two strips of a unit as offsets of 16 bytes from strip 0 at tap 0. Strips pair up inside a tap; the odd strips of an odd count pair up across neighbouring taps, and padding units read strip 0."""
    pairs = strips // 2
    zero = cutlass.Int32(0)
    if pairs:
        tap = unit // pairs
        first = tap * dilation + (unit - tap * pairs) * 2 * rows
    else:
        first = zero
    odd_tap = (unit - taps * pairs) * 2
    is_odd = (odd_tap < taps) & (strips % 2 == 1)
    odd_first = cutlass.select_(is_odd, odd_tap * dilation + (strips - 1) * rows, zero)
    odd_step = cutlass.select_(is_odd & (odd_tap + 1 < taps), dilation, zero)
    paired = unit < taps * pairs
    return (
        cutlass.select_(paired, first, odd_first),
        cutlass.select_(paired, cutlass.Int32(rows), odd_step),
    )


@cute.jit
def store_sample(
    samples: cutlass.Pointer,
    total: cutlass.Float32,
    offset: cutlass.Float32,
    frame: cutlass.Int32,
    frames: cutlass.Int32,
    valid: cutlass.Int32,
) -> None:
    """The tanh of a sum and its bias, or zero from frame valid on. Nothing is written past frames."""
    if frame < frames:
        sample = cutlass.select_(
            frame < valid, hyperbolic_tangent(total + offset), cutlass.Float32(0.0)
        )
        (samples + frame).store(cutlass.Float16(sample))
    else:
        pass
