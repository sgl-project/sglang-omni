# SPDX-License-Identifier: Apache-2.0
"""The kernels of transformer.py for GPUs without wgmma. A block takes one tile of 64 tokens with four warps. Inputs pass through two slots of shared memory, so that one fills while the other is read."""

from dataclasses import dataclass

import cutlass
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.primitives import (
    Fragment,
    await_copies,
    await_previous,
    copy_words_async,
    high_half,
    load_words,
    low_half,
    pointer,
    release_next,
    shared_array,
    store_words,
)
from sglang_omni.models.gpt_sovits.cutedsl.tile_sums import (
    TileSums,
    WeightStream,
    tile_sums,
    weight_stream,
)
from sglang_omni.models.gpt_sovits.cutedsl.transformer import (
    CHUNK_CHANNELS,
    HEAD_STRIPS,
    HEADS,
    LOWEST,
    PIECE_WORDS,
    POSITION_TAPS,
    STRIP_CHANNELS,
    STRIP_WORDS,
    TILE_TOKENS,
    WIDTH,
    WINDOW_TOKENS,
    WORD_BYTES,
    WORDS,
    Ending,
    Product,
    RowKeys,
    finish_position,
    finish_product,
    hide_keys,
    load_late,
    load_window,
    multiply_halves,
    round_to_bytes,
    row_keys,
    store_attended,
    tile_words,
    token_norm,
    token_place,
    weigh_keys,
)

BLOCK_THREADS = 128
BLOCK_WARPS = 4
SLOTS = 2
UNIT_CHANNELS = 16
CHUNK_UNITS = CHUNK_CHANNELS // UNIT_CHANNELS
WARP_OUTPUTS = 32
BLOCK_OUTPUTS = BLOCK_WARPS * WARP_OUTPUTS
TOKEN_TILES = TILE_TOKENS // 16
# note (XXXXRT666): FP16 sums take the products of eight units before they are added to the FP32 ones.
FOLDED_UNITS = 8


@dataclass(frozen=True)
class WarpLayout:
    """How the four warps of a block divide a tile by 128 outputs. Each takes part_outputs of them, which are also a part of the sums for the next layer norm: 32 of all 64 tokens, or 64 of half the tokens."""

    outputs: int = BLOCK_OUTPUTS
    part_outputs: int = WARP_OUTPUTS

    @property
    def strips(self) -> int:
        return self.part_outputs // STRIP_CHANNELS

    @property
    def columns(self) -> int:
        """The warps that share the outputs of a token."""
        return self.outputs // self.part_outputs

    @property
    def token_tiles(self) -> int:
        """How many times 16 tokens a warp takes."""
        return TOKEN_TILES * self.columns // BLOCK_WARPS


def load_tile(
    address: cutlass.Pointer, strip_pieces: int, *, transposed: bool = False
) -> Fragment:
    """The fragment of 16 tokens of two strips in shared memory, which lie strip_pieces apart. Transposed, words 0 and 1 are the second operand for the first strip, and words 2 and 3 for the second."""
    thread, _, _ = cute.arch.thread_idx()
    lane = thread & 31
    piece = address + ((lane >> 4) * strip_pieces + (lane & 15)) * WORDS
    mode = ".trans" if transposed else ""
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4"
        + mode
        + ".shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[cutlass.Uint32] * WORDS,
        read_only_args=[piece.toint()],
    )


def multiply_strips(
    sums: TileSums, first_tile: int, tokens: Fragment, columns: list[Fragment]
) -> None:
    """Add 16 tokens times two strips of outputs for each fragment of columns, which holds 16 outputs as rows."""
    for index, words in enumerate(columns):
        sums.add(first_tile + index * 2, tokens, (words[0], words[2]))
        sums.add(first_tile + index * 2 + 1, tokens, (words[1], words[3]))


@cute.jit
def copy_piece(
    target: cutlass.Pointer, source: cutlass.Int64, present: cutlass.Boolean
) -> None:
    """Start the copy of 64 tokens by 64 channels."""
    thread, _, _ = cute.arch.thread_idx()
    if present:
        for index in cutlass.range_constexpr(PIECE_WORDS // WORDS // BLOCK_THREADS):
            place = (thread + index * BLOCK_THREADS) * WORDS
            copy_words_async(target + place, source + cutlass.Int64(place * WORD_BYTES))
    else:
        pass


@cute.jit
def load_unit_affine(
    affine: cutlass.Pointer, scale: cute.Tensor, shift: cute.Tensor, inputs: int
) -> None:
    """Scales and shifts by unit of 16 channels and quad: two channels of each of its strips."""
    thread, _, _ = cute.arch.thread_idx()
    for piece in range(thread, inputs // 4, BLOCK_THREADS):
        place = piece // 4 * 8 + piece % 4
        words = []
        for values in (scale, shift):
            address = pointer(values, cutlass.Uint32) + place
            words.extend([address.load(), (address + 4).load()])
        store_words(affine + piece * WORDS, words)


@cute.jit
def share_sums(
    shared: cutlass.Pointer, sums: cutlass.Pointer, parts: cutlass.Int32
) -> None:
    """Add up a tile's parts of the layer norm in four shares."""
    thread, _, _ = cute.arch.thread_idx()
    for index in cutlass.range_constexpr(4 * TILE_TOKENS // BLOCK_THREADS):
        piece = thread + index * BLOCK_THREADS
        share, token = piece // TILE_TOKENS, piece % TILE_TOKENS
        total, squares = cutlass.Float32(0.0), cutlass.Float32(0.0)
        for part in range(share, parts, 4):
            pair = (sums + (part * TILE_TOKENS + token) * 2).load(count=2, alignment=8)
            total = total + pair[0]
            squares = squares + pair[1]
        (shared + piece * 2).store(total)
        (shared + piece * 2 + 1).store(squares)


def normalize(
    tokens: Fragment,
    norms: list[tuple[cutlass.Uint32, cutlass.Uint32]],
    affine: cutlass.Pointer,
) -> Fragment:
    """The layer norm of a fragment, scaled and shifted. norms belong to its two tokens."""
    factors = load_words(affine)
    return tuple(
        multiply_halves(
            multiply_halves(word, *norms[index % 2]),
            factors[index // 2],
            factors[2 + index // 2],
        )
        for index, word in enumerate(tokens)
    )


@cute.jit
def multiply_tile(
    sums: TileSums,
    weights: WeightStream,
    slots: cutlass.Pointer,
    source: cutlass.Pointer,
    norms: list[tuple[cutlass.Uint32, cutlass.Uint32]],
    affine: cutlass.Pointer,
    product: Product,
    layout: WarpLayout,
) -> None:
    """The tokens of a warp times its weights, whose first are in registers. The first chunk is on its way to its slot. With FP8 a tile takes two units of 16 inputs, which are rounded after the layer norm."""
    thread, _, _ = cute.arch.thread_idx()
    first_tile = (thread >> 5) // layout.columns * layout.token_tiles
    joined = 2 if product.fp8 else 1
    for chunk in range(product.chunks):
        await_copies()
        # note (XXXXRT666): after this no warp reads the slot of the chunk before.
        cute.arch.sync_threads()
        copy_piece(
            slots + (chunk + 1) % SLOTS * PIECE_WORDS,
            (source + (chunk + 1) * PIECE_WORDS).toint(),
            chunk + 1 < product.chunks,
        )
        held = weights.held()
        if chunk + 1 < product.chunks:
            weights.load((chunk + 1) * weights.ahead)
        else:
            pass
        slot = slots + chunk % SLOTS * PIECE_WORDS
        for index in cutlass.range_constexpr(weights.ahead):
            for tile in cutlass.range_constexpr(layout.token_tiles):
                operands = []
                for unit in cutlass.range_constexpr(
                    index * joined, (index + 1) * joined
                ):
                    tokens = load_tile(
                        slot
                        + (unit * 2 * TILE_TOKENS + (first_tile + tile) * 16) * WORDS,
                        TILE_TOKENS,
                    )
                    if cutlass.const_expr(product.normalized):
                        tokens = normalize(
                            tokens,
                            norms[tile * 2 : tile * 2 + 2],
                            affine
                            + ((chunk * CHUNK_UNITS + unit) * 4 + (thread & 3)) * WORDS,
                        )
                    else:
                        pass
                    operands.append(tokens)
                if cutlass.const_expr(product.fp8):
                    tokens = tuple(
                        round_to_bytes(low, high)
                        for low, high in zip(*operands, strict=True)
                    )
                else:
                    tokens = operands[0]
                multiply_strips(sums, tile * layout.strips, tokens, held[index])
        if ((chunk + 1) * CHUNK_UNITS % FOLDED_UNITS == 0) | (
            chunk + 1 == product.chunks
        ):
            sums.fold()
        else:
            pass


@cute.kernel
def warp_product_kernel(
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
    """A tile by 128 channels of a product."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, column, _ = cute.arch.block_idx()
    group, quad, warp = (thread & 31) >> 2, thread & 3, thread >> 5
    warp_column = warp % layout.columns
    first_token = warp // layout.columns * layout.token_tiles * 16
    part = column * layout.columns + warp_column
    slots = shared_array(cutlass.Uint32, SLOTS * PIECE_WORDS)
    late = shared_array(cutlass.Uint32, BLOCK_OUTPUTS // 2)
    affine = shared_array(
        cutlass.Uint32, product.inputs if product.normalized else WORDS
    )
    shared_sums = shared_array(
        cutlass.Float32, 4 * TILE_TOKENS * 2 if product.normalized else WORDS
    )
    totals = tile_sums(layout.token_tiles * layout.strips, fp8=product.fp8)
    if cutlass.const_expr(product.fp8):
        # note (XXXXRT666): the sums are scaled at the end, so the bias has to wait.
        totals.clear()
        load_late(late, bias, column, BLOCK_OUTPUTS // STRIP_CHANNELS)
    else:
        totals.clear_parts()
        for strip in cutlass.range_constexpr(layout.strips):
            word = (
                pointer(bias, cutlass.Uint32)
                + (part * layout.strips + strip) * WORDS
                + quad
            ).load()
            pair = (low_half(word), high_half(word))
            for tile in cutlass.range_constexpr(layout.token_tiles):
                for index in cutlass.range_constexpr(4):
                    cell = (tile * layout.strips + strip) * 4 + index
                    totals.totals[cell] = pair[index % 2]
    if cutlass.const_expr(product.ending == Ending.GATED):
        load_late(late, gate, column, BLOCK_OUTPUTS // STRIP_CHANNELS)
    else:
        pass
    if cutlass.const_expr(product.normalized):
        load_unit_affine(affine, scale, shift, product.inputs)
    else:
        pass
    block_words = product.inputs * BLOCK_OUTPUTS // (4 if product.fp8 else 2)
    weights = weight_stream(
        pointer(weight, cutlass.Uint32) + column * block_words,
        first_tile=warp_column * (layout.part_outputs // UNIT_CHANNELS),
        unit_tiles=BLOCK_OUTPUTS // UNIT_CHANNELS,
        warp_tiles=layout.part_outputs // UNIT_CHANNELS,
        ahead=CHUNK_UNITS // 2 if product.fp8 else CHUNK_UNITS,
    )
    weights.load(0)
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        inputs = pointer(source, cutlass.Uint32) + tile * tile_words(product.inputs)
        copy_piece(slots, inputs.toint(), cutlass.Boolean(True))
        norms = []
        if cutlass.const_expr(product.normalized):
            share_sums(
                shared_sums,
                pointer(sums, cutlass.Float32) + tile * parts * TILE_TOKENS * 2,
                parts,
            )
            cute.arch.sync_threads()
            for index in cutlass.range_constexpr(2 * layout.token_tiles):
                norms.append(
                    token_norm(
                        shared_sums + (first_token + index * 8 + group) * 2,
                        cutlass.Int32(4),
                        product.inputs,
                    )
                )
        else:
            pass
        multiply_tile(totals, weights, slots, inputs, norms, affine, product, layout)
        for index in cutlass.range_constexpr(layout.token_tiles):
            finish_product(
                totals.totals,
                index * layout.strips * 4,
                late + warp_column * layout.strips * WORDS,
                hidden,
                out,
                sums,
                rows,
                phases,
                tile,
                row_tiles,
                weight_scale,
                cutlass.Boolean(True),
                first_token + index * 16 + group,
                part,
                layout.strips,
                product,
            )
    else:
        pass


@cute.jit
def copy_keys(slots: cutlass.Pointer, keys: RowKeys, tile: cutlass.Int32) -> None:
    """Start the copies of a tile of keys and its values, if there is one."""
    present = tile < keys.blocks
    slot = slots + tile % SLOTS * 2 * PIECE_WORDS
    address = keys.address(tile)
    copy_piece(slot, address, present)
    copy_piece(slot + PIECE_WORDS, address + HEADS * PIECE_WORDS * WORD_BYTES, present)


@cute.jit
def attend_warp(
    query: list[Fragment],
    slots: cutlass.Pointer,
    out: cutlass.Pointer,
    keys: RowKeys,
) -> None:
    """16 queries over a tile of keys at a time."""
    scores, sums = tile_sums(HEAD_STRIPS), tile_sums(HEAD_STRIPS)
    sums.clear()
    peaks = [cutlass.Float32(LOWEST) for _ in range(2)]
    totals = [cutlass.Float32(0.0) for _ in range(2)]
    for tile in range(keys.blocks):
        await_copies()
        # note (XXXXRT666): after this no warp reads the slot of the tile before.
        cute.arch.sync_threads()
        copy_keys(slots, keys, tile + 1)
        key = slots + tile % SLOTS * 2 * PIECE_WORDS
        scores.clear()
        for unit in cutlass.range_constexpr(CHUNK_UNITS):
            columns = [
                load_tile(
                    key + (unit * 2 * TILE_TOKENS + index * 16) * WORDS, TILE_TOKENS
                )
                for index in range(TOKEN_TILES)
            ]
            multiply_strips(scores, 0, query[unit], columns)
        scores.fold()
        hide_keys(scores.totals, keys.valid(tile))
        weights, peaks, totals = weigh_keys([scores.totals], sums.totals, peaks, totals)
        value = key + PIECE_WORDS
        for unit in cutlass.range_constexpr(TOKEN_TILES):
            for strip in cutlass.range_constexpr(0, HEAD_STRIPS, 2):
                words = load_tile(
                    value + (strip * TILE_TOKENS + unit * 16) * WORDS,
                    TILE_TOKENS,
                    transposed=True,
                )
                sums.add(strip, weights[unit], (words[0], words[1]))
                sums.add(strip + 1, weights[unit], (words[2], words[3]))
        sums.fold()
    store_attended(sums.totals, totals, token_place(), out)


@cute.kernel
def warp_attention_kernel(
    projected: cute.Tensor,
    out: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    voice_offset: cutlass.Int64,
    row_tiles: cutlass.Int32,
) -> None:
    """As attention_kernel, with 16 queries a warp, which stay in registers."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, head, _ = cute.arch.block_idx()
    slots = shared_array(cutlass.Uint32, SLOTS * 2 * PIECE_WORDS)
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        keys = row_keys(
            projected, rows, tile // row_tiles, head, row_tiles, voice_offset
        )
        copy_keys(slots, keys, cutlass.Int32(0))
        first = (
            pointer(projected, cutlass.Uint32)
            + tile * tile_words(3 * WIDTH)
            + head * PIECE_WORDS
            + ((thread >> 5) * 16 + ((thread & 31) >> 2)) * WORDS
            + (thread & 3)
        )
        query = []
        for unit in cutlass.range_constexpr(CHUNK_UNITS):
            words = [
                (first + (unit * 2 + strip) * STRIP_WORDS + half * 8 * WORDS).load()
                for strip in range(2)
                for half in range(2)
            ]
            query.append(tuple(words))
        attend_warp(
            query,
            slots,
            pointer(out, cutlass.Uint32)
            + tile * tile_words(WIDTH)
            + head * PIECE_WORDS,
            keys,
        )
    else:
        pass


@cute.kernel
def warp_position_kernel(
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
    ahead: cutlass.Constexpr,
) -> None:
    """As position_kernel, with the weights ahead units of 16 inputs ahead."""
    release_next()
    thread, _, _ = cute.arch.thread_idx()
    block, group, _ = cute.arch.block_idx()
    units = POSITION_TAPS * CHUNK_UNITS
    window = shared_array(cutlass.Uint32, STRIP_CHANNELS * WINDOW_TOKENS * WORDS)
    sums = tile_sums(HEAD_STRIPS)
    sums.clear_parts()
    for strip in cutlass.range_constexpr(HEAD_STRIPS):
        word = (
            pointer(bias, cutlass.Uint32)
            + (group * HEAD_STRIPS + strip) * WORDS
            + (thread & 3)
        ).load()
        for index in cutlass.range_constexpr(4):
            sums.totals[strip * 4 + index] = (
                low_half(word) if index % 2 == 0 else high_half(word)
            )
    weights = weight_stream(
        pointer(weight, cutlass.Uint32) + group * POSITION_TAPS * PIECE_WORDS,
        first_tile=0,
        unit_tiles=CHUNK_UNITS,
        warp_tiles=CHUNK_UNITS,
        ahead=ahead,
    )
    weights.load(0)
    await_previous()
    listed = pointer(tiles, cutlass.Int32)
    if block < listed.load():
        tile = (listed + 1 + block).load()
        load_window(window, source, rows, tile, row_tiles)
        cute.arch.sync_threads()
        first = window + (thread >> 5) * 16 * WORDS
        for unit0 in range(0, units, ahead):
            held = weights.held()
            if unit0 + ahead < units:
                weights.load(unit0 + ahead)
            else:
                pass
            for index in cutlass.range_constexpr(ahead):
                unit = unit0 + index
                tokens = load_tile(
                    first
                    + (unit % CHUNK_UNITS * 2 * WINDOW_TOKENS + unit // CHUNK_UNITS)
                    * WORDS,
                    WINDOW_TOKENS,
                )
                multiply_strips(sums, 0, tokens, held[index])
            if ((unit0 + ahead) % FOLDED_UNITS == 0) | (unit0 + ahead >= units):
                sums.fold()
            else:
                pass
        finish_position(
            sums.totals,
            before,
            out,
            new_sums,
            tile,
            cutlass.Boolean(True),
            closes,
        )
    else:
        pass
