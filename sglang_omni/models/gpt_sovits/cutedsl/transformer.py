# SPDX-License-Identifier: Apache-2.0
"""The V5 diffusion transformer over FP16 tokens in tiles.

A tile is 64 tokens of a row as [strips of 8 channels, 64 tokens, 8 channels], which is how wgmma reads an operand, so it moves in whole pieces. A row owns row_tiles tiles in every buffer: the first holds the frames of the voice just before the target, for the position convolutions, and its tokens start at the second. The list of tiles that a launch works on has its length first, and blocks past its end return at once.
"""

from dataclasses import dataclass
from enum import Enum, IntEnum

import cutlass
from cutlass import cute
from cutlass.experimental import primitives as p

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    NATURAL_TO_BINARY,
    Fragment,
    exponential,
    high_half,
    load_words,
    low_half,
    pack_halves,
    pointer,
    shared_array,
    store_words,
    warp_max,
)
from sglang_omni.models.gpt_sovits.cutedsl.runtime import kernel_target
from sglang_omni.models.gpt_sovits.cutedsl.warpgroup import (
    copy_bulk,
    describe,
    multiply_add_async,
    multiply_held_async,
    wait_until_loaded,
)

TILE_TOKENS = 64
STRIP_CHANNELS = 8
CHUNK_CHANNELS = 64
# note (XXXXRT666): a head has 64 channels.
HEAD_STRIPS = 8
WORDS = 4
WARPGROUP_THREADS = 128
# note (XXXXRT666): 64 tokens of 8 channels, and of 64 channels.
STRIP_WORDS = TILE_TOKENS * WORDS
PIECE_WORDS = CHUNK_CHANNELS // STRIP_CHANNELS * STRIP_WORDS
WORD_BYTES = 4
LAYER_NORM_EPSILON = 1e-6
WIDTH = 1024
HEADS = 16
KEY_SLOTS = 2
KEY_TILES = 2
LOWEST = -1e30
SCORE_SCALE = NATURAL_TO_BINARY / 8.0
POSITION_GROUPS = 16
POSITION_TAPS = 32
WINDOW_TOKENS = TILE_TOKENS + POSITION_TAPS
MISH_LIMIT = 20.0


class RowField(IntEnum):
    """The words of a row: tokens of the target, tokens of the voice before them, tokens at the start whose mel is given, whether this step reuses the middle blocks' last residual, and the address of the voice's keys and values."""

    TOKENS = 0
    PREFIX = 1
    STILL = 2
    REUSE = 3
    VOICE = 4


ROW_WORDS = 6


class Ending(Enum):
    """What a product does with its sums y: GATED writes hidden + gate * y and its sums, ROTARY turns the first head of queries and keys by their positions, ADDED writes hidden + y."""

    PLAIN = "plain"
    GELU = "gelu"
    GATED = "gated"
    ROTARY = "rotary"
    ADDED = "added"


@dataclass(frozen=True)
class Product:
    """y = x W + b. normalized takes the layer norm of x first, from the sums that the kernel which wrote x left behind, then scales and shifts it."""

    inputs: int
    outputs: int
    ending: Ending
    normalized: bool = False
    fp8: bool = False

    @property
    def chunks(self) -> int:
        return self.inputs // CHUNK_CHANNELS

    @property
    def operand_channels(self) -> int:
        """The channels in 16 bytes of an operand."""
        return 16 if self.fp8 else 8

    @property
    def operand_strips(self) -> int:
        return CHUNK_CHANNELS // self.operand_channels


@dataclass(frozen=True)
class Layout:
    """How a launch divides a product: outputs a block, warpgroups of a tile each, the slots of 64 inputs in shared memory, and how far ahead of the layer norm they fill."""

    outputs: int
    groups: int
    slots: int
    ahead: int = 0

    @property
    def strips(self) -> int:
        return self.outputs // STRIP_CHANNELS

    @property
    def part_outputs(self) -> int:
        """The outputs in a part of the sums for the next layer norm."""
        return self.outputs

    def threads(self, product: Product) -> int:
        """The warpgroups that multiply, then 64 threads a tile for the layer norm or a warp that copies."""
        feeding = TILE_TOKENS * self.groups if product.normalized else 32
        return self.groups * WARPGROUP_THREADS + feeding


@dataclass(frozen=True)
class PositionLayout:
    """Warpgroups of a tile each, the slots of weights and the taps in one."""

    groups: int
    slots: int
    taps: int


def tile_words(channels: int) -> int:
    return channels // STRIP_CHANNELS * STRIP_WORDS


def row_field(rows: cute.Tensor, row: cutlass.Int32, field: RowField) -> cutlass.Int32:
    return (pointer(rows, cutlass.Int32) + row * ROW_WORDS + int(field)).load()


def multiply_halves(
    first: cutlass.Uint32, second: cutlass.Uint32, added: cutlass.Uint32
) -> cutlass.Uint32:
    """first * second + added on two FP16 halves at once."""
    return cute.arch.inline_ptx(
        "fma.rn.f16x2 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[first, second, added],
    )


def round_to_bytes(low: cutlass.Uint32, high: cutlass.Uint32) -> cutlass.Uint32:
    """Two pairs of FP16 halves as four E4M3 bytes."""
    pairs = [
        cute.arch.inline_ptx(
            "cvt.rn.satfinite.e4m3x2.f16x2 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[word],
        )
        for word in (low, high)
    ]
    return cutlass.Uint32(pairs[0]) | (cutlass.Uint32(pairs[1]) << 16)


def gelu(value: cutlass.Float32) -> cutlass.Float32:
    """The GELU with the tanh approximation."""
    tangent = cute.arch.inline_ptx(
        "tanh.approx.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Float32],
        read_only_args=[
            0.7978845608028654 * (value + 0.044715 * value * value * value)
        ],
    )
    return 0.5 * value * (1.0 + tangent)


def mish(value: cutlass.Float32) -> cutlass.Float32:
    power = exponential(cute.arch.fmin(value, MISH_LIMIT))
    softened = power * (power + 2.0)
    return value * (softened / (softened + 2.0))


def quad_sum(value: cutlass.Float32) -> cutlass.Float32:
    for distance in (1, 2):
        value = value + cute.arch.shuffle_sync_bfly(value, distance)
    return value


def token_place() -> tuple[cutlass.Int32, cutlass.Int32]:
    """The first of the two tokens of a tile whose sums a thread holds, eight apart, and its place among the four threads that share them."""
    thread, _, _ = cute.arch.thread_idx()
    return ((thread >> 5) & 3) * 16 + ((thread & 31) >> 2), thread & 3


def listed_tile(tiles: cutlass.Pointer, index: cutlass.Int32) -> cutlass.Int32:
    """A tile of the list, or its last one past the end."""
    return (tiles + 1 + cute.math.min(index, tiles.load() - 1)).load()


@dataclass(frozen=True)
class ProductSlots:
    """Chunks of 64 inputs and their weights on their way through shared memory. One thread copies them; with a layer norm, 64 threads a tile then take it in place. arrived says that a chunk is there, ready that it is normalized, and empty that every warp is done with it."""

    inputs: cutlass.Pointer
    weights: cutlass.Pointer
    arrived: cutlass.Pointer
    ready: cutlass.Pointer
    empty: cutlass.Pointer
    product: Product
    layout: Layout

    @property
    def filled(self) -> cutlass.Pointer:
        """The barriers that wait for two arrivals: of a chunk's weights and of its inputs."""
        return self.arrived if self.product.normalized else self.ready

    @property
    def held(self) -> int:
        return min(self.layout.slots, self.product.chunks)

    @property
    def weight_words(self) -> int:
        """The words of a chunk's weights."""
        return self.product.operand_strips * self.layout.outputs * WORDS

    def input_piece(
        self, slot: int | cutlass.Int32, group: int | cutlass.Int32
    ) -> cutlass.Pointer:
        return self.inputs + (slot * self.layout.groups + group) * PIECE_WORDS

    def copy_weights(
        self,
        slot: int | cutlass.Int32,
        source: cutlass.Pointer,
        chunk: int | cutlass.Int32,
    ) -> None:
        size = self.weight_words * WORD_BYTES
        p.mbarrier_arrive_expect_tx(self.filled + slot, size)
        copy_bulk(
            self.weights + slot * self.weight_words,
            (source + chunk * self.weight_words).toint(),
            size,
            self.filled + slot,
        )

    def copy_inputs(
        self,
        slot: int | cutlass.Int32,
        sources: list[cutlass.Pointer],
        chunk: int | cutlass.Int32,
    ) -> None:
        size = PIECE_WORDS * WORD_BYTES
        p.mbarrier_arrive_expect_tx(self.filled + slot, size * len(sources))
        for group, source in enumerate(sources):
            copy_bulk(
                self.input_piece(slot, group),
                (source + chunk * PIECE_WORDS).toint(),
                size,
                self.filled + slot,
            )

    def start(self, source: cutlass.Pointer) -> None:
        for slot in range(self.layout.slots):
            p.mbarrier_init(self.filled + slot, 2)
            if self.product.normalized:
                p.mbarrier_init(self.ready + slot, TILE_TOKENS * self.layout.groups)
            else:
                pass
            p.mbarrier_init(self.empty + slot, WORDS * self.layout.groups)
        p.fence_mbarrier_init()
        for slot in range(self.held):
            self.copy_weights(slot, source, slot)

    def drain(self) -> None:
        """For a block with nothing to do: a copy still under way would land in the next block's shared memory."""
        for slot in range(self.held):
            p.mbarrier_arrive(self.filled + slot)
            wait_until_loaded(self.filled + slot, cutlass.Int32(0))

    def refill(
        self,
        chunk: cutlass.Int32,
        weights: cutlass.Pointer,
        sources: list[cutlass.Pointer],
    ) -> None:
        slot = chunk % self.layout.slots
        wait_until_loaded(self.empty + slot, (chunk // self.layout.slots - 1) & 1)
        self.copy_weights(slot, weights, chunk)
        self.copy_inputs(slot, sources, chunk)


@cute.jit
def token_norm(
    sums: cutlass.Pointer, parts: cutlass.Int32, channels: int
) -> tuple[cutlass.Uint32, cutlass.Uint32]:
    """What the layer norm multiplies a token by and adds to it, each on two halves, from the sums and square sums of its parts."""
    total, squares = cutlass.Float32(0.0), cutlass.Float32(0.0)
    for part in range(0, parts, 4):
        pairs = [
            (sums + (part + index) * TILE_TOKENS * 2).load(count=2, alignment=8)
            for index in range(4)
        ]
        for index in cutlass.range_constexpr(4):
            total = total + pairs[index][0]
            squares = squares + pairs[index][1]
    mean = total * (1.0 / channels)
    inverse = cute.math.rsqrt(
        squares * (1.0 / channels) - mean * mean + LAYER_NORM_EPSILON
    )
    offset = -mean * inverse
    return pack_halves(inverse, inverse), pack_halves(offset, offset)


@cute.jit
def normalize_chunks(
    slots: ProductSlots,
    weights: cutlass.Pointer,
    sources: list[cutlass.Pointer],
    sums: cutlass.Pointer,
    parts: cutlass.Int32,
    tile: cutlass.Int32,
    group: cutlass.Int32,
    token: cutlass.Int32,
    affine: cutlass.Pointer,
    copies: cutlass.Boolean,
) -> None:
    """One token of a tile, through every chunk. The thread that copies stays layout.ahead chunks ahead of its own."""
    product, layout = slots.product, slots.layout
    inverse, offset = token_norm(
        sums + (tile * parts * TILE_TOKENS + token) * 2, parts, product.inputs
    )
    pieces = product.operand_channels // STRIP_CHANNELS
    for chunk in range(product.chunks):
        slot = chunk % layout.slots
        coming = chunk + layout.ahead
        if copies & (coming >= layout.slots) & (coming < product.chunks):
            slots.refill(coming, weights, sources)
        else:
            pass
        wait_until_loaded(slots.arrived + slot, (chunk // layout.slots) & 1)
        piece = slots.input_piece(slot, group) + token * WORDS
        for index in cutlass.range_constexpr(product.operand_strips):
            # note (XXXXRT666): the bytes of FP8 land where this thread has read already.
            values = []
            for part in cutlass.range_constexpr(pieces):
                strip = index * pieces + part
                place = (chunk * STRIP_CHANNELS + strip) * WORDS
                loaded = load_words(piece + strip * STRIP_WORDS)
                scales = load_words(affine + place)
                shifts = load_words(affine + product.inputs // 2 + place)
                values.extend(
                    multiply_halves(
                        multiply_halves(loaded[word], inverse, offset),
                        scales[word],
                        shifts[word],
                    )
                    for word in range(WORDS)
                )
            if cutlass.const_expr(product.fp8):
                values = [
                    round_to_bytes(values[word * 2], values[word * 2 + 1])
                    for word in range(WORDS)
                ]
            else:
                pass
            store_words(piece + index * STRIP_WORDS, values)
        p.fence_proxy("async_shared", space="cta")
        p.mbarrier_arrive(slots.ready + slot)


@cute.jit
def multiply_chunks(sums: cutlass.Array, slots: ProductSlots) -> None:
    """A warpgroup's tile times the weights of the block. The last multiplies are still under way at the end."""
    thread, _, _ = cute.arch.thread_idx()
    group = thread >> 7
    product, layout = slots.product, slots.layout
    for chunk in range(product.chunks):
        slot = chunk % layout.slots
        wait_until_loaded(slots.ready + slot, (chunk // layout.slots) & 1)
        rows = slots.input_piece(slot, group).toint()
        columns = (slots.weights + slot * slots.weight_words).toint()
        p.wgmma_fence_aligned()
        for strip in cutlass.range_constexpr(0, product.operand_strips, 2):
            multiply_add_async(
                sums,
                describe(rows + strip * STRIP_WORDS * WORD_BYTES, TILE_TOKENS, 8),
                describe(
                    columns + strip * layout.outputs * WORDS * WORD_BYTES,
                    layout.outputs,
                    8,
                ),
                layout.outputs,
                fp8=product.fp8,
            )
        p.wgmma_commit_group_sync_aligned()
        if chunk > 0:
            p.wgmma_wait_group_sync_aligned(1)
            if thread & 31 == 0:
                p.mbarrier_arrive(slots.empty + (chunk - 1) % layout.slots)
            else:
                pass
        else:
            pass


def load_strips(
    tokens: cutlass.Pointer, first: int, count: int
) -> list[list[cutlass.Uint32]]:
    """A thread's channels of its two tokens in count strips."""
    return [
        [
            (tokens + ((first + strip) * TILE_TOKENS + half * 8) * WORDS).load()
            for half in range(2)
        ]
        for strip in range(count)
    ]


@cute.jit
def load_turns(
    phases: cutlass.Pointer, turns: cutlass.Boolean, strips: int
) -> list[tuple[cutlass.Float32, cutlass.Float32]]:
    """Cosine and sine of some strips of a head for both tokens, whose frames are eight apart."""
    pairs = [(cutlass.Float32(1.0), cutlass.Float32(0.0)) for _ in range(2 * strips)]
    if turns:
        loaded = [
            (phases + (half * 8 * CHUNK_CHANNELS // 2 + strip * 4) * 2).load(
                count=2, alignment=8
            )
            for strip in range(strips)
            for half in range(2)
        ]
        pairs = [(pair[0], pair[1]) for pair in loaded]
    else:
        pass
    return pairs


@cute.jit
def finish_product(
    sums: cutlass.Array,
    first_sum: int,
    late: cutlass.Pointer,
    hidden: cute.Tensor,
    out: cute.Tensor,
    new_sums: cute.Tensor,
    rows: cute.Tensor,
    phases: cute.Tensor,
    tile: cutlass.Int32,
    row_tiles: cutlass.Int32,
    weight_scale: cutlass.Float32,
    present: cutlass.Boolean,
    token: cutlass.Int32,
    part: cutlass.Int32,
    strips: int,
    product: Product,
) -> None:
    """Write a thread's sums from first_sum on, of the tokens token and token + 8 and of two channels in each of the strips that make up a part of the outputs. late holds what these meet here: the gate, or the bias of FP8."""
    thread, _, _ = cute.arch.thread_idx()
    quad = thread & 3
    place = (
        tile * tile_words(product.outputs)
        + part * strips * STRIP_WORDS
        + token * WORDS
        + quad
    )
    is_gated, is_rotary = (
        product.ending == Ending.GATED,
        product.ending == Ending.ROTARY,
    )
    reads_hidden = is_gated or product.ending == Ending.ADDED
    # note (XXXXRT666): 256 outputs have registers for a quarter of the old values at a time, since nine warps fit on an SM with at most 168 registers each.
    at_once = 8 if strips > 16 else strips
    turned = min(strips, HEAD_STRIPS)
    kept = []
    if cutlass.const_expr(reads_hidden):
        kept = load_strips(pointer(hidden, cutlass.Uint32) + place, 0, at_once)
    else:
        pass
    if cutlass.const_expr(kernel_target().warpgroup_multiply):
        p.wgmma_wait_group_sync_aligned(0)
    else:
        pass
    if present:
        target = pointer(out, cutlass.Uint32) + place
        totals = [cutlass.Float32(0.0) for _ in range(2)]
        squares = [cutlass.Float32(0.0) for _ in range(2)]
        turns = []
        for index in cutlass.range_constexpr(strips):
            # note (XXXXRT666): the channels that turn go last, when the others have left registers free.
            strip = strips - 1 - index if is_rotary else index
            if cutlass.const_expr(is_rotary and strip == turned - 1):
                third = product.outputs // 3 // STRIP_CHANNELS
                first = part * strips
                frame = (
                    row_field(rows, tile // row_tiles, RowField.PREFIX)
                    + (tile % row_tiles - 1) * TILE_TOKENS
                    + token
                )
                place_in_frame = frame * (CHUNK_CHANNELS // 2) + quad
                # note (XXXXRT666): the first head starts a part, or takes several narrow ones.
                if cutlass.const_expr(turned == HEAD_STRIPS):
                    is_first_head = first % third == 0
                else:
                    is_first_head = first % third < HEAD_STRIPS
                    place_in_frame = place_in_frame + first % third * 4
                turns = load_turns(
                    pointer(phases, cutlass.Float32) + place_in_frame * 2,
                    (first < 2 * third) & is_first_head,
                    turned,
                )
            else:
                pass
            if cutlass.const_expr(reads_hidden and strip > 0 and strip % at_once == 0):
                kept = load_strips(
                    pointer(hidden, cutlass.Uint32) + place, strip, at_once
                )
            else:
                pass
            for half in cutlass.range_constexpr(2):
                cell = first_sum + strip * 4 + half * 2
                low, high = sums[cell], sums[cell + 1]
                if cutlass.const_expr(product.fp8 or is_gated):
                    word = (late + strip * WORDS + quad).load()
                else:
                    word = cutlass.Uint32(0)
                if cutlass.const_expr(product.fp8):
                    low = low * weight_scale + low_half(word)
                    high = high * weight_scale + high_half(word)
                else:
                    pass
                if cutlass.const_expr(product.ending == Ending.GELU):
                    low, high = gelu(low), gelu(high)
                elif cutlass.const_expr(is_rotary and strip < turned):
                    cosine, sine = turns[strip * 2 + half]
                    low, high = low * cosine - high * sine, low * sine + high * cosine
                elif cutlass.const_expr(product.ending == Ending.ADDED):
                    old = kept[strip % at_once][half]
                    low, high = low_half(old) + low, high_half(old) + high
                elif cutlass.const_expr(is_gated):
                    old = kept[strip % at_once][half]
                    low = low_half(old) + low_half(word) * low
                    high = high_half(old) + high_half(word) * high
                    totals[half] = totals[half] + (low + high)
                    squares[half] = squares[half] + (low * low + high * high)
                else:
                    pass
                (target + (strip * TILE_TOKENS + half * 8) * WORDS).store(
                    pack_halves(low, high)
                )
        if cutlass.const_expr(is_gated):
            parts = product.outputs // (strips * STRIP_CHANNELS)
            for half in cutlass.range_constexpr(2):
                total, square = quad_sum(totals[half]), quad_sum(squares[half])
                if quad == 0:
                    pair = pointer(new_sums, cutlass.Float32) + (
                        ((tile * parts + part) * TILE_TOKENS + token + half * 8) * 2
                    )
                    pair.store(total)
                    (pair + 1).store(square)
                else:
                    pass
        else:
            pass
    else:
        pass


@cute.jit
def feed_product(
    slots: ProductSlots,
    source: cute.Tensor,
    weights: cutlass.Pointer,
    sums: cute.Tensor,
    parts: cutlass.Int32,
    tiles: cutlass.Pointer,
    affine: cutlass.Pointer,
) -> None:
    """The threads after the multiplying ones: 64 for each tile with a layer norm, else one that copies."""
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    product, layout = slots.product, slots.layout
    me = thread - layout.groups * WARPGROUP_THREADS
    sources = [
        pointer(source, cutlass.Uint32)
        + listed_tile(tiles, block * layout.groups + group) * tile_words(product.inputs)
        for group in range(layout.groups)
    ]
    if me == 0:
        for slot in cutlass.range_constexpr(slots.held):
            slots.copy_inputs(slot, sources, slot)
    else:
        pass
    if cutlass.const_expr(product.normalized):
        group = me >> 6
        normalize_chunks(
            slots,
            weights,
            sources,
            pointer(sums, cutlass.Float32),
            parts,
            listed_tile(tiles, block * layout.groups + group),
            group,
            me & 63,
            affine,
            me == 0,
        )
    else:
        if me == 0:
            for chunk in range(slots.held, product.chunks):
                slots.refill(chunk, weights, sources)
        else:
            pass


@cute.jit
def load_late(
    late: cutlass.Pointer, values: cute.Tensor, part: cutlass.Int32, strips: int
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    if thread < strips:
        store_words(
            late + thread * WORDS,
            load_words(
                pointer(values, cutlass.Uint32) + (part * strips + thread) * WORDS
            ),
        )
    else:
        pass


@cute.jit
def load_affine(
    affine: cutlass.Pointer, scale: cute.Tensor, shift: cute.Tensor, inputs: int
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    if thread < inputs // STRIP_CHANNELS:
        for index, values in enumerate((scale, shift)):
            store_words(
                affine + index * (inputs // 2) + thread * WORDS,
                load_words(pointer(values, cutlass.Uint32) + thread * WORDS),
            )
    else:
        pass


@cute.kernel
def product_kernel(
    source: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    hidden: cute.Tensor,
    gate: cute.Tensor,
    sums: cute.Tensor,
    scale: cute.Tensor,
    shift: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    phases: cute.Tensor,
    parts: cutlass.Int32,
    row_tiles: cutlass.Int32,
    weight_scale: cutlass.Float32,
    product: cutlass.Constexpr,
    layout: cutlass.Constexpr,
) -> None:
    """layout.groups tiles of [tiles, inputs / 8, 64, 8] by layout.outputs channels of a product. sums holds the parts of the layer norm of source and receives those of out."""
    cute.arch.griddepcontrol_launch_dependents()
    thread, _, _ = cute.arch.thread_idx()
    block, part, _ = cute.arch.block_idx()
    lane = thread & 31
    multiplying = layout.groups * WARPGROUP_THREADS
    slots = ProductSlots(
        inputs=shared_array(cutlass.Uint32, layout.slots * layout.groups * PIECE_WORDS),
        weights=shared_array(
            cutlass.Uint32,
            layout.slots * product.operand_strips * layout.outputs * WORDS,
        ),
        arrived=shared_array(cutlass.Int64, layout.slots),
        ready=shared_array(cutlass.Int64, layout.slots),
        empty=shared_array(cutlass.Int64, layout.slots),
        product=product,
        layout=layout,
    )
    late = shared_array(cutlass.Uint32, layout.outputs // 2)
    affine = shared_array(
        cutlass.Uint32, product.inputs if product.normalized else WORDS
    )
    weights = pointer(weight, cutlass.Uint32) + (
        part * product.chunks * slots.weight_words
    )
    if thread == multiplying:
        slots.start(weights)
    else:
        pass
    totals = cutlass.Array(cutlass.Float32, layout.outputs // 2)
    for strip in cutlass.range_constexpr(layout.strips):
        if cutlass.const_expr(product.fp8):
            pair = (cutlass.Float32(0.0), cutlass.Float32(0.0))
        else:
            word = (
                pointer(bias, cutlass.Uint32)
                + (part * layout.strips + strip) * WORDS
                + (lane & 3)
            ).load()
            pair = (low_half(word), high_half(word))
        for index in cutlass.range_constexpr(4):
            totals[strip * 4 + index] = pair[index % 2]
    if cutlass.const_expr(product.fp8):
        load_late(late, bias, part, layout.strips)
    elif cutlass.const_expr(product.ending == Ending.GATED):
        load_late(late, gate, part, layout.strips)
    else:
        pass
    if cutlass.const_expr(product.normalized):
        load_affine(affine, scale, shift, product.inputs)
    else:
        pass
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_wait()
    listed = pointer(tiles, cutlass.Int32)
    count = listed.load()
    if block * layout.groups < count:
        if thread >= multiplying:
            feed_product(slots, source, weights, sums, parts, listed, affine)
        else:
            multiply_chunks(totals, slots)
            index = block * layout.groups + (thread >> 7)
            finish_product(
                totals,
                0,
                late,
                hidden,
                out,
                sums,
                rows,
                phases,
                listed_tile(listed, index),
                row_tiles,
                weight_scale,
                index < count,
                token_place()[0],
                part,
                layout.strips,
                product,
            )
    else:
        if thread == multiplying:
            slots.drain()
        else:
            pass


@dataclass(frozen=True)
class RowKeys:
    """Where the keys of a head are: whole tiles of the voice, then of the target, as addresses. The values lie 16 pieces after them."""

    before: cutlass.Int32
    blocks: cutlass.Int32
    prefix: cutlass.Int32
    tokens: cutlass.Int32
    voice: cutlass.Int64
    target: cutlass.Int64

    def address(self, tile: cutlass.Int32) -> cutlass.Int64:
        return cutlass.select_(
            tile < self.before,
            self.voice + cutlass.Int64(tile) * (tile_words(2 * WIDTH) * WORD_BYTES),
            self.target
            + cutlass.Int64(tile - self.before) * (tile_words(3 * WIDTH) * WORD_BYTES),
        )

    def valid(self, tile: cutlass.Int32) -> cutlass.Int32:
        """How many keys of a tile there are; none if not positive."""
        return cutlass.select_(
            tile < self.before,
            self.prefix - tile * TILE_TOKENS,
            self.tokens - (tile - self.before) * TILE_TOKENS,
        )


def row_keys(
    projected: cute.Tensor,
    rows: cute.Tensor,
    row: cutlass.Int32,
    head: cutlass.Int32,
    row_tiles: cutlass.Int32,
    voice_offset: cutlass.Int64,
) -> RowKeys:
    prefix = row_field(rows, row, RowField.PREFIX)
    tokens = row_field(rows, row, RowField.TOKENS)
    before = cute.ceil_div(prefix, TILE_TOKENS)
    address = (
        pointer(rows, cutlass.Int64) + (row * ROW_WORDS + int(RowField.VOICE)) // 2
    )
    first = pointer(projected, cutlass.Uint32) + (
        (row * row_tiles + 1) * tile_words(3 * WIDTH) + (HEADS + head) * PIECE_WORDS
    )
    return RowKeys(
        before=before,
        blocks=before + cute.ceil_div(tokens, TILE_TOKENS),
        prefix=prefix,
        tokens=tokens,
        voice=address.load()
        + voice_offset
        + cutlass.Int64(head) * (PIECE_WORDS * WORD_BYTES),
        target=first.toint(),
    )


@cute.jit
def hide_keys(scores: cutlass.Array, valid: cutlass.Int32) -> None:
    thread, _, _ = cute.arch.thread_idx()
    if valid < TILE_TOKENS:
        for cell in cutlass.range_constexpr(TILE_TOKENS // 2):
            key = cell // 4 * 8 + (thread & 3) * 2 + cell % 2
            scores[cell] = cutlass.select_(key < valid, scores[cell], LOWEST)
    else:
        pass


def weigh_keys(
    scores: list[cutlass.Array],
    sums: cutlass.Array,
    peaks: list[cutlass.Float32],
    totals: list[cutlass.Float32],
) -> tuple[list[Fragment], list[cutlass.Float32], list[cutlass.Float32]]:
    """Scores of tiles of 64 keys to weights 2 ^ (score - peak) with the highest score so far.

    They stay unnormalized: when these keys raise the peak, what the keys before summed decays, and the totals divide the output at the end.
    """
    words = [[cutlass.Uint32(0)] * WORDS for _ in range(4 * len(scores))]
    new_peaks, new_totals = [], []
    for half in range(2):
        cells = [
            (tile, strip, scores[tile][strip * 4 + half * 2 + index])
            for tile in range(len(scores))
            for strip in range(8)
            for index in range(2)
        ]
        top = cells[0][2]
        for _, _, score in cells[1:]:
            top = cute.arch.fmax(top, score)
        top = cute.arch.fmax(warp_max(top, (1, 2)) * SCORE_SCALE, peaks[half])
        decay = cute.arch.exp2(peaks[half] - top)
        lowered = -top
        shares = [
            cute.arch.exp2(score * SCORE_SCALE + lowered) for _, _, score in cells
        ]
        total = shares[0]
        for share in shares[1:]:
            total = total + share
        for index in range(len(cells) // 2):
            words[index // 2][index % 2 * 2 + half] = pack_halves(
                shares[index * 2], shares[index * 2 + 1]
            )
        for strip in range(8):
            for index in range(2):
                cell = strip * 4 + half * 2 + index
                sums[cell] = sums[cell] * decay
        new_peaks.append(top)
        new_totals.append(totals[half] * decay + quad_sum(total))
    return [tuple(word) for word in words], new_peaks, new_totals


def multiply_keys(
    scores: list[cutlass.Array], query: cutlass.Pointer, keys: cutlass.Pointer
) -> None:
    """Start the scores of a tile of queries and two of keys."""
    for tile in range(KEY_TILES):
        for unit in range(4):
            place = unit * 2 * STRIP_WORDS
            multiply_add_async(
                scores[tile],
                describe((query + place).toint(), TILE_TOKENS, 8),
                describe((keys + tile * PIECE_WORDS + place).toint(), TILE_TOKENS, 8),
                TILE_TOKENS,
                replaces=unit == 0,
            )


@cute.jit
def copy_attention(
    query: cutlass.Pointer,
    pairs: cutlass.Pointer,
    ready: cutlass.Pointer,
    full: cutlass.Pointer,
    empty: cutlass.Pointer,
    source: cutlass.Pointer,
    keys: RowKeys,
    rounds: cutlass.Int32,
) -> None:
    """Fill the queries once and the slots of keys and values, two tiles each, round after round."""
    size = PIECE_WORDS * WORD_BYTES
    p.mbarrier_arrive_expect_tx(ready, size)
    copy_bulk(query, source.toint(), size, ready)
    for index in range(rounds):
        slot = index % KEY_SLOTS
        if index >= KEY_SLOTS:
            wait_until_loaded(empty + slot, (index // KEY_SLOTS - 1) & 1)
        else:
            pass
        p.mbarrier_arrive_expect_tx(full + slot, 2 * KEY_TILES * size)
        for tile in cutlass.range_constexpr(KEY_TILES):
            # note (XXXXRT666): an odd one out comes twice, and none of its second copy is valid.
            address = keys.address(
                cute.math.min(index * KEY_TILES + tile, keys.blocks - 1)
            )
            for part in cutlass.range_constexpr(2):
                copy_bulk(
                    pairs + ((slot * 2 + part) * KEY_TILES + tile) * PIECE_WORDS,
                    address + part * HEADS * size,
                    size,
                    full + slot,
                )


@cute.jit
def attend_tile(
    query: cutlass.Pointer,
    pairs: cutlass.Pointer,
    ready: cutlass.Pointer,
    full: cutlass.Pointer,
    empty: cutlass.Pointer,
    out: cutlass.Pointer,
    keys: RowKeys,
    rounds: cutlass.Int32,
) -> None:
    """A warpgroup multiplies the values of one round and the keys of the next in one go."""
    thread, _, _ = cute.arch.thread_idx()
    place = token_place()
    scores = [
        cutlass.Array(cutlass.Float32, TILE_TOKENS // 2) for _ in range(KEY_TILES)
    ]
    sums = cutlass.Array(cutlass.Float32, CHUNK_CHANNELS // 2)
    for index in cutlass.range_constexpr(CHUNK_CHANNELS // 2):
        sums[index] = cutlass.Float32(0.0)
    peaks = [cutlass.Float32(LOWEST) for _ in range(2)]
    totals = [cutlass.Float32(0.0) for _ in range(2)]
    wait_until_loaded(ready, cutlass.Int32(0))
    wait_until_loaded(full, cutlass.Int32(0))
    p.wgmma_fence_aligned()
    multiply_keys(scores, query, pairs)
    p.wgmma_commit_group_sync_aligned()
    p.wgmma_wait_group_sync_aligned(0)
    for index in range(rounds):
        slot, following = index % KEY_SLOTS, (index + 1) % KEY_SLOTS
        for tile in cutlass.range_constexpr(KEY_TILES):
            hide_keys(scores[tile], keys.valid(index * KEY_TILES + tile))
        weights, peaks, totals = weigh_keys(scores, sums, peaks, totals)
        if index + 1 < rounds:
            wait_until_loaded(full + following, ((index + 1) // KEY_SLOTS) & 1)
        else:
            pass
        values = pairs + (slot * 2 + 1) * KEY_TILES * PIECE_WORDS
        p.wgmma_fence_aligned()
        for unit in cutlass.range_constexpr(8):
            multiply_held_async(
                sums,
                weights[unit],
                describe(
                    (values + unit // 4 * PIECE_WORDS + unit % 4 * 16 * WORDS).toint(),
                    8,
                    TILE_TOKENS,
                ),
            )
        # note (XXXXRT666): after the last keys too, for nothing: a branch here would make every wgmma wait for the one before.
        multiply_keys(scores, query, pairs + following * 2 * KEY_TILES * PIECE_WORDS)
        p.wgmma_commit_group_sync_aligned()
        p.wgmma_wait_group_sync_aligned(0)
        if thread & 31 == 0:
            p.mbarrier_arrive(empty + slot)
        else:
            pass
    store_attended(sums, totals, place, out)


def store_attended(
    sums: cutlass.Array,
    totals: list[cutlass.Float32],
    place: tuple[cutlass.Int32, cutlass.Int32],
    out: cutlass.Pointer,
) -> None:
    """The sums of a head over the sums of its weights."""
    token, quad = place
    for half in range(2):
        inverse = 1.0 / totals[half]
        for strip in range(8):
            cell = strip * 4 + half * 2
            (out + (strip * TILE_TOKENS + token + half * 8) * WORDS + quad).store(
                pack_halves(sums[cell] * inverse, sums[cell + 1] * inverse)
            )


@cute.kernel
def attention_kernel(
    projected: cute.Tensor,
    out: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    voice_offset: cutlass.Int64,
    row_tiles: cutlass.Int32,
) -> None:
    """One head of a tile of queries over the keys of the voice and then of the row itself. projected is [tiles, 3 * 128, 64, 8] with queries, keys and values, a voice [tiles, 2 * 128, 64, 8]."""
    cute.arch.griddepcontrol_launch_dependents()
    thread, _, _ = cute.arch.thread_idx()
    block, head, _ = cute.arch.block_idx()
    query = shared_array(cutlass.Uint32, PIECE_WORDS)
    pairs = shared_array(cutlass.Uint32, KEY_SLOTS * 2 * KEY_TILES * PIECE_WORDS)
    ready = shared_array(cutlass.Int64, 1)
    full = shared_array(cutlass.Int64, KEY_SLOTS)
    empty = shared_array(cutlass.Int64, KEY_SLOTS)
    if thread == WARPGROUP_THREADS:
        p.mbarrier_init(ready, 1)
        for slot in cutlass.range_constexpr(KEY_SLOTS):
            p.mbarrier_init(full + slot, 1)
            p.mbarrier_init(empty + slot, WARPGROUP_THREADS // 32)
        p.fence_mbarrier_init()
    else:
        pass
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_wait()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        keys = row_keys(
            projected, rows, tile // row_tiles, head, row_tiles, voice_offset
        )
        rounds = cute.ceil_div(keys.blocks, KEY_TILES)
        if thread >= WARPGROUP_THREADS:
            if thread == WARPGROUP_THREADS:
                copy_attention(
                    query,
                    pairs,
                    ready,
                    full,
                    empty,
                    pointer(projected, cutlass.Uint32)
                    + tile * tile_words(3 * WIDTH)
                    + head * PIECE_WORDS,
                    keys,
                    rounds,
                )
            else:
                pass
        else:
            attend_tile(
                query,
                pairs,
                ready,
                full,
                empty,
                pointer(out, cutlass.Uint32)
                + tile * tile_words(WIDTH)
                + head * PIECE_WORDS,
                keys,
                rounds,
            )
    else:
        pass


@cute.jit
def load_window(
    window: cutlass.Pointer,
    source: cute.Tensor,
    rows: cute.Tensor,
    tile: cutlass.Int32,
    row_tiles: cutlass.Int32,
) -> None:
    """The channels of a group in the 96 frames around a tile, zero outside the row and the tile before it."""
    thread, _, _ = cute.arch.thread_idx()
    _, group, _ = cute.arch.block_idx()
    inside = tile % row_tiles
    tokens = row_field(rows, tile // row_tiles, RowField.TOKENS)
    first = (
        pointer(source, cutlass.Uint32) + tile * tile_words(WIDTH) + group * PIECE_WORDS
    )
    for index in cutlass.range_constexpr(
        STRIP_CHANNELS * WINDOW_TOKENS // WARPGROUP_THREADS
    ):
        piece = (thread & (WARPGROUP_THREADS - 1)) + index * WARPGROUP_THREADS
        strip, place = piece // WINDOW_TOKENS, piece % WINDOW_TOKENS
        frame = place - (POSITION_TAPS // 2 - 1)
        step = cutlass.select_(frame < 0, cutlass.Int32(-1), frame // TILE_TOKENS)
        words = [cutlass.Uint32(0)] * WORDS
        if (inside + step >= 0) & ((inside - 1) * TILE_TOKENS + frame < tokens):
            words = list(
                load_words(
                    first
                    + step * tile_words(WIDTH)
                    + (strip * TILE_TOKENS + frame - step * TILE_TOKENS) * WORDS
                )
            )
        else:
            pass
        store_words(window + piece * WORDS, words)


@cute.jit
def finish_position(
    sums: cutlass.Array,
    before: cute.Tensor,
    out: cute.Tensor,
    new_sums: cute.Tensor,
    tile: cutlass.Int32,
    present: cutlass.Boolean,
    closes: bool,
) -> None:
    _, group, _ = cute.arch.block_idx()
    token, quad = token_place()
    place = tile * tile_words(WIDTH) + group * PIECE_WORDS + token * WORDS + quad
    kept = []
    if cutlass.const_expr(closes):
        kept = load_strips(pointer(before, cutlass.Uint32) + place, 0, 8)
    else:
        pass
    if cutlass.const_expr(kernel_target().warpgroup_multiply):
        p.wgmma_wait_group_sync_aligned(0)
    else:
        pass
    if present:
        for half in cutlass.range_constexpr(2):
            total, squares = cutlass.Float32(0.0), cutlass.Float32(0.0)
            for strip in cutlass.range_constexpr(8):
                cell = strip * 4 + half * 2
                low, high = mish(sums[cell]), mish(sums[cell + 1])
                if cutlass.const_expr(closes):
                    low = low + low_half(kept[strip][half])
                    high = high + high_half(kept[strip][half])
                    total = total + (low + high)
                    squares = squares + (low * low + high * high)
                else:
                    pass
                (
                    pointer(out, cutlass.Uint32)
                    + place
                    + (strip * TILE_TOKENS + half * 8) * WORDS
                ).store(pack_halves(low, high))
            if cutlass.const_expr(closes):
                total, squares = quad_sum(total), quad_sum(squares)
                if quad == 0:
                    pair = pointer(new_sums, cutlass.Float32) + (
                        (
                            (tile * POSITION_GROUPS + group) * TILE_TOKENS
                            + token
                            + half * 8
                        )
                        * 2
                    )
                    pair.store(total)
                    (pair + 1).store(squares)
                else:
                    pass
            else:
                pass
    else:
        pass


@cute.kernel
def position_kernel(
    source: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    before: cute.Tensor,
    out: cute.Tensor,
    new_sums: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    closes: cutlass.Constexpr,
    layout: cutlass.Constexpr,
) -> None:
    """One group of a position convolution, 64 channels to 64, then Mish. A window of 64 frames slides one frame a tap over the input, which only moves its address. closes adds what came before both convolutions and leaves the sums of the first layer norm."""
    cute.arch.griddepcontrol_launch_dependents()
    thread, _, _ = cute.arch.thread_idx()
    block, group, _ = cute.arch.block_idx()
    multiplying = layout.groups * WARPGROUP_THREADS
    window_words = STRIP_CHANNELS * WINDOW_TOKENS * WORDS
    chunk_words = layout.taps * PIECE_WORDS
    chunks = POSITION_TAPS // layout.taps
    held = min(layout.slots, chunks)
    windows = shared_array(cutlass.Uint32, layout.groups * window_words)
    held_weights = shared_array(cutlass.Uint32, layout.slots * chunk_words)
    arrived = shared_array(cutlass.Int64, layout.slots)
    empty = shared_array(cutlass.Int64, layout.slots)
    ready = shared_array(cutlass.Int64, 1)
    weights = pointer(weight, cutlass.Uint32) + group * chunks * chunk_words

    if thread == multiplying:
        p.mbarrier_init(ready, multiplying)
        for slot in cutlass.range_constexpr(layout.slots):
            p.mbarrier_init(arrived + slot, 1)
            p.mbarrier_init(empty + slot, WORDS * layout.groups)
        p.fence_mbarrier_init()
        for slot in cutlass.range_constexpr(held):
            p.mbarrier_arrive_expect_tx(arrived + slot, chunk_words * WORD_BYTES)
            copy_bulk(
                held_weights + slot * chunk_words,
                (weights + slot * chunk_words).toint(),
                chunk_words * WORD_BYTES,
                arrived + slot,
            )
    else:
        pass
    sums = cutlass.Array(cutlass.Float32, CHUNK_CHANNELS // 2)
    for strip in cutlass.range_constexpr(8):
        word = (
            pointer(bias, cutlass.Uint32) + (group * 8 + strip) * WORDS + (thread & 3)
        ).load()
        for index in cutlass.range_constexpr(4):
            sums[strip * 4 + index] = (
                low_half(word) if index % 2 == 0 else high_half(word)
            )
    cute.arch.sync_threads()
    cute.arch.griddepcontrol_wait()
    listed = pointer(tiles, cutlass.Int32)
    count = listed.load()
    if block * layout.groups < count:
        if thread >= multiplying:
            if thread == multiplying:
                for chunk in range(held, chunks):
                    slot = chunk % layout.slots
                    wait_until_loaded(empty + slot, (chunk // layout.slots - 1) & 1)
                    p.mbarrier_arrive_expect_tx(
                        arrived + slot, chunk_words * WORD_BYTES
                    )
                    copy_bulk(
                        held_weights + slot * chunk_words,
                        (weights + chunk * chunk_words).toint(),
                        chunk_words * WORD_BYTES,
                        arrived + slot,
                    )
            else:
                pass
        else:
            index = block * layout.groups + (thread >> 7)
            tile = listed_tile(listed, index)
            window = windows + (thread >> 7) * window_words
            load_window(window, source, rows, tile, row_tiles)
            p.fence_proxy("async_shared", space="cta")
            p.mbarrier_arrive(ready)
            wait_until_loaded(ready, cutlass.Int32(0))
            for chunk in range(chunks):
                slot = chunk % layout.slots
                wait_until_loaded(arrived + slot, (chunk // layout.slots) & 1)
                p.wgmma_fence_aligned()
                for tap in cutlass.range_constexpr(layout.taps):
                    for unit in cutlass.range_constexpr(4):
                        frames = (
                            window
                            + (unit * 2 * WINDOW_TOKENS + chunk * layout.taps + tap)
                            * WORDS
                        )
                        columns = (
                            held_weights
                            + slot * chunk_words
                            + tap * PIECE_WORDS
                            + unit * 2 * STRIP_WORDS
                        )
                        multiply_add_async(
                            sums,
                            describe(frames.toint(), WINDOW_TOKENS, 8),
                            describe(columns.toint(), CHUNK_CHANNELS, 8),
                            CHUNK_CHANNELS,
                        )
                p.wgmma_commit_group_sync_aligned()
                if chunk > 0:
                    p.wgmma_wait_group_sync_aligned(1)
                    if thread & 31 == 0:
                        p.mbarrier_arrive(empty + (chunk - 1) % layout.slots)
                    else:
                        pass
                else:
                    pass
            finish_position(sums, before, out, new_sums, tile, index < count, closes)
    else:
        if thread == multiplying:
            for slot in cutlass.range_constexpr(held):
                wait_until_loaded(arrived + slot, cutlass.Int32(0))
        else:
            pass
