# SPDX-License-Identifier: Apache-2.0
"""FP16 fragments, fixed-point sums and launch order shared by the GPT-SoVITS kernels."""

from collections.abc import Sequence

import cutlass
import torch
import torch.nn.functional as F
from cutlass import cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op

from sglang_omni.models.gpt_sovits.cutedsl.runtime import kernel_target

# note (XXXXRT666): sums over blocks are added as integers of this scale, so a result does not depend on the order in which the blocks run.
FIXED_POINT_SCALE = 262144.0
NATURAL_TO_BINARY = 1.4426950408889634

Fragment = tuple[cutlass.Uint32, ...]
Total = tuple[cutlass.Float32, ...]
HalfTotal = tuple[cutlass.Uint32, ...]


def pointer(tensor: cute.Tensor, dtype: type[cutlass.Numeric]) -> cutlass.Pointer:
    """The start of a tensor, read as another element type."""
    return cutlass.Pointer(tensor.iterator, dtype=dtype)


def release_next() -> None:
    """Let the next kernel start, on the GPUs that can. Until await_previous this one may only read what no running kernel writes."""
    if kernel_target().dependent_launches:
        cute.arch.griddepcontrol_launch_dependents()
    else:
        pass


def await_previous() -> None:
    if kernel_target().dependent_launches:
        cute.arch.griddepcontrol_wait()
    else:
        pass


def recast(address: cutlass.Pointer, dtype: type[cutlass.Numeric]) -> cutlass.Pointer:
    return cutlass.Pointer(address, dtype=dtype)


def shared_array(
    dtype: type[cutlass.Numeric], count: int, alignment: int = 16
) -> cutlass.Pointer:
    array = cutlass.Array(
        dtype, count, space=cutlass.AddressSpace.smem, alignment=alignment
    )
    return cutlass.Pointer(array.data_ptr(), dtype=dtype)


def load_words(address: cutlass.Pointer) -> Fragment:
    """16 aligned bytes as four words."""
    words = address.load(count=4, alignment=16)
    return tuple(words[index] for index in range(4))


@cute.jit
def load_words_or_zero(
    address: cutlass.Pointer, present: cutlass.Boolean
) -> list[cutlass.Uint32]:
    words = [cutlass.Uint32(0)] * 4
    if present:
        words = list(load_words(address))
    else:
        pass
    return words


def low_half(word: cutlass.Uint32) -> cutlass.Float32:
    return cutlass.Float32(cutlass.Uint16(word).bitcast(cutlass.Float16))


def high_half(word: cutlass.Uint32) -> cutlass.Float32:
    return low_half(word >> 16)


def halves(words: Sequence[cutlass.Uint32]) -> list[cutlass.Float32]:
    return [half(word) for word in words for half in (low_half, high_half)]


def round_half(value: cutlass.Float32) -> cutlass.Float32:
    """The value after a round trip through FP16."""
    return cutlass.Float32(cutlass.Float16(value))


def pack_halves(low: cutlass.Float32, high: cutlass.Float32) -> cutlass.Uint32:
    return cute.arch.inline_ptx(
        "cvt.rn.f16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[high, low],
    )


def round_words(values: list[cutlass.Float32]) -> list[cutlass.Uint32]:
    """Pairs of values as words of two FP16 channels."""
    return [
        pack_halves(low, high)
        for low, high in zip(values[::2], values[1::2], strict=True)
    ]


def leaky(value: cutlass.Float32, slope: cutlass.Float32) -> cutlass.Float32:
    return cutlass.select_(value < 0.0, value * slope, value)


def exponential(value: cutlass.Float32) -> cutlass.Float32:
    return cute.arch.exp2(value * NATURAL_TO_BINARY)


def hyperbolic_tangent(value: cutlass.Float32) -> cutlass.Float32:
    bounded = cute.arch.fmax(
        cute.arch.fmin(value, cutlass.Float32(20.0)), cutlass.Float32(-20.0)
    )
    power = exponential(2.0 * bounded)
    return (power - 1.0) / (power + 1.0)


def store_words(address: cutlass.Pointer, words: Sequence[cutlass.Uint32]) -> None:
    address.store(
        cutlass.Vector.from_elements(tuple(words), dtype=cutlass.Uint32), alignment=16
    )


def clear_words(address: cutlass.Pointer) -> None:
    store_words(address, (cutlass.Uint32(0),) * 4)


def copy_words_async(target: cutlass.Pointer, source: cutlass.Int64) -> None:
    """Start a copy of 16 bytes from a global address to shared memory."""
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 16;",
        read_only_args=[target.toint(), source],
    )


def await_copies() -> None:
    """Wait for all copies that this thread started."""
    cute.arch.inline_ptx("cp.async.wait_all;")


@dsl_user_op
def multiply_add(
    total: Total,
    first: Fragment,
    second: tuple[cutlass.Uint32, cutlass.Uint32],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Total:
    """total + first @ second on one 16 x 8 x 16 tile of FP16 fragments (mma.sync)."""
    pair = ir.Type.parse("vector<2xf16>")
    scalar = cutlass.Float32.mlir_type

    def operand(word: cutlass.Uint32) -> ir.Value:
        return llvm.bitcast(pair, word.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

    result = nvvm.mma_sync(
        ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        ir.Attribute.parse("#nvvm.shape<m = 16, n = 8, k = 16>"),
        nvvm.MMALayout.row,
        nvvm.MMALayout.col,
        [operand(word) for word in first],
        [operand(word) for word in second],
        [value.ir_value(loc=loc, ip=ip) for value in total],
        multiplicand_a_ptx_type=nvvm.MMATypes.f16,
        multiplicand_b_ptx_type=nvvm.MMATypes.f16,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(scalar, result, [index], loc=loc, ip=ip))
        for index in range(4)
    )


@dsl_user_op
def multiply_add_halves(
    total: HalfTotal,
    first: Fragment,
    second: tuple[cutlass.Uint32, cutlass.Uint32],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> HalfTotal:
    """multiply_add with FP16 sums, two to a word."""
    word = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word] * 2),
        [value.ir_value(loc=loc, ip=ip) for value in (*first, *second, *total)],
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{$0, $1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $9};",
        ",".join(["=r"] * 2 + ["r"] * 8),
        # note (XXXXRT666): the lanes of a warp have to run it together, which side effects keep the compiler from changing.
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(word, result, [index], loc=loc, ip=ip))
        for index in range(2)
    )


@dsl_user_op
def multiply_add_bytes(
    total: HalfTotal,
    first: Fragment,
    second: tuple[cutlass.Uint32, cutlass.Uint32],
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> HalfTotal:
    """total + first @ second on one 16 x 8 x 32 tile of E4M3 fragments, with FP16 sums."""
    word = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word] * 2),
        [value.ir_value(loc=loc, ip=ip) for value in (*first, *second, *total)],
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{$0, $1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $9};",
        ",".join(["=r"] * 2 + ["r"] * 8),
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(word, result, [index], loc=loc, ip=ip))
        for index in range(2)
    )


def multiply_tiles(
    fragments: list[Fragment],
    row: cutlass.Pointer,
    first_unit: int | cutlass.Int32,
    quad: cutlass.Int32,
    *,
    tiles: int,
) -> list[Total]:
    """Eight rows times each of the tiles of 16 outputs, over the units of 16 inputs from first_unit on that the fragments [tile * units + unit] cover. They are few enough for FP16 sums."""
    units = len(fragments) // tiles
    has_half_sums = kernel_target().half_sums
    zero = cutlass.Uint32(0) if has_half_sums else cutlass.Float32(0)
    totals = [(zero,) * (2 if has_half_sums else 4) for _ in range(tiles)]
    multiply = multiply_add_halves if has_half_sums else multiply_add
    for unit in range(units):
        source = row + (first_unit + unit) * 8 + quad
        operands = (source.load(), (source + 4).load())
        for tile in range(tiles):
            totals[tile] = multiply(
                totals[tile], fragments[tile * units + unit], operands
            )
    return [tuple(halves(total)) for total in totals] if has_half_sums else totals


def round_to_int(value: cutlass.Float32) -> cutlass.Int32:
    return cute.arch.inline_ptx(
        "cvt.rni.s32.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Int32],
        read_only_args=[value],
    )


def add_pair(
    row_sums: cutlass.Pointer,
    tile: cutlass.Int32,
    group: cutlass.Int32,
    low: cutlass.Float32,
    high: cutlass.Float32,
) -> None:
    """Add outputs c and c + 8 of a 16-wide tile, which lie side by side, with one 64-bit atomic."""
    total = (cutlass.Int64(round_to_int(high * FIXED_POINT_SCALE)) << 32) + (
        cutlass.Int64(round_to_int(low * FIXED_POINT_SCALE))
    )
    cute.arch.atomic_add(row_sums + tile * 8 + group, total)


def split_pair(low: cutlass.Uint32, high: cutlass.Uint32) -> cutlass.Int32:
    """The upper sum of a pair, without the borrow of a negative lower one."""
    return cutlass.Int32(high) - (cutlass.Int32(low) >> 31)


def warp_sum(value: cutlass.Float32) -> cutlass.Float32:
    for distance in (1, 2, 4, 8, 16):
        value = value + cute.arch.shuffle_sync_bfly(value, distance)
    return value


def warp_max(
    value: cutlass.Float32, distances: tuple[int, ...] = (1, 2, 4, 8, 16)
) -> cutlass.Float32:
    # note (XXXXRT666): one instruction where cute.math.max, which also passes a NaN on, takes four.
    for distance in distances:
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, distance))
    return value


def pack_fragments(weight: torch.Tensor, outputs: int) -> torch.Tensor:
    """[outputs, inputs] FP16 to [outputs / 16, inputs / 16, 32, 8]: each lane reads its tile fragment with one 16-byte load. Missing outputs are zero."""
    inputs = weight.shape[1]
    weight = F.pad(weight, (0, 0, 0, outputs - weight.shape[0]))
    tiles = (
        weight.view(-1, 16, inputs // 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(-1, inputs // 16, 256)
    )
    lane = torch.arange(32, device=weight.device)
    group, quad = lane >> 2, lane & 3
    order = [
        (group + row) * 16 + quad * 2 + column
        for start in (0, 8)
        for row in (0, 8)
        for column in (start, start + 1)
    ]
    return (
        tiles[:, :, torch.stack(order, 1).flatten()]
        .view(-1, inputs // 16, 32, 8)
        .contiguous()
    )
