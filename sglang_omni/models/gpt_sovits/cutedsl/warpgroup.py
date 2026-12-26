# SPDX-License-Identifier: Apache-2.0
"""Warpgroup multiplies (wgmma) of 64 rows, and the TMA copies and barriers that feed them from shared memory."""

import cutlass
from cutlass import cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import Fragment

MULTIPLY_ROWS = 64
HELD_CHANNELS = 64


@dsl_user_op
def multiply_add_async(
    sums: cutlass.Array,
    first: cutlass.Int64,
    second: cutlass.Int64,
    channels: int,
    *,
    fp8: bool = False,
    replaces: bool = False,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Start sums += first @ second for 64 rows, channels outputs and 16 FP16 or 32 E4M3 inputs, whose operands are descriptors of shared memory. With replaces the old sums do not count."""
    count = channels // 2
    scalar = cutlass.Float32.mlir_type
    kind = llvm.StructType.get_literal([scalar] * count)
    value = llvm.mlir_undef(kind, loc=loc, ip=ip)
    if replaces:
        scale = nvvm.WGMMAScaleOut.zero
    else:
        scale = nvvm.WGMMAScaleOut.one
        for index in range(count):
            value = llvm.insertvalue(
                value, sums[index].ir_value(loc=loc, ip=ip), [index], loc=loc, ip=ip
            )
    operand = nvvm.WGMMATypes.e4m3 if fp8 else nvvm.WGMMATypes.f16
    value = nvvm.wgmma_mma_async(
        kind,
        value,
        first.ir_value(loc=loc, ip=ip),
        second.ir_value(loc=loc, ip=ip),
        ir.Attribute.parse(
            f"#nvvm.shape<m = {MULTIPLY_ROWS}, n = {channels}, k = {32 if fp8 else 16}>"
        ),
        operand,
        operand,
        nvvm.WGMMATypes.f32,
        scale,
        nvvm.WGMMAScaleIn.one,
        nvvm.WGMMAScaleIn.one,
        nvvm.MMALayout.row,
        nvvm.MMALayout.col,
        loc=loc,
        ip=ip,
    )
    for index in range(count):
        sums[index] = cutlass.Float32(
            llvm.extractvalue(scalar, value, [index], loc=loc, ip=ip)
        )


@dsl_user_op
def multiply_held_async(
    sums: cutlass.Array,
    first: Fragment,
    second: cutlass.Int64,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Start sums += first @ second for 64 rows, 64 outputs and 16 FP16 inputs, the first operand in registers and the second in shared memory by columns."""
    count = HELD_CHANNELS // 2
    scalar = cutlass.Float32.mlir_type
    results = ", ".join(f"${index}" for index in range(count))
    held = ", ".join(f"${count + index}" for index in range(len(first)))
    inputs = [*first, second, *(sums[index] for index in range(count))]
    values = llvm.inline_asm(
        llvm.StructType.get_literal([scalar] * count),
        [value.ir_value(loc=loc, ip=ip) for value in inputs],
        f"wgmma.mma_async.sync.aligned.m{MULTIPLY_ROWS}n{HELD_CHANNELS}k16.f32.f16.f16 "
        f"{{{results}}}, {{{held}}}, ${count + len(first)}, 1, 1, 1, 1;",
        ",".join(
            ["=f"] * count + ["r"] * len(first) + ["l"] + list(map(str, range(count)))
        ),
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    for index in range(count):
        sums[index] = cutlass.Float32(
            llvm.extractvalue(scalar, values, [index], loc=loc, ip=ip)
        )


def describe(
    address: cutlass.Int32, leading: int | cutlass.Int32, stride: int
) -> cutlass.Int64:
    """The descriptor of an operand at a byte address of shared memory, whose strides are in units of 16 bytes."""
    return (
        cutlass.Int64((address & 0x3FFFF) >> 4)
        | (cutlass.Int64(leading) << 16)
        | (cutlass.Int64(stride) << 32)
    )


@cute.jit
def wait_until_loaded(arrived: cutlass.Pointer, parity: cutlass.Int32) -> None:
    while not p.mbarrier_try_wait_parity(arrived, parity):
        pass


def copy_bulk(
    target: cutlass.Pointer, source: cutlass.Int64, size: int, arrived: cutlass.Pointer
) -> None:
    """Start a TMA copy from a global address to shared memory, which writes the way wgmma reads. The barrier has to expect its bytes."""
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[
            target.toint(),
            source,
            cutlass.Int32(size),
            arrived.toint(),
        ],
    )
