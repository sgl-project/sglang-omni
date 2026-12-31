# SPDX-License-Identifier: Apache-2.0
"""The V5 flow sampler on CuTe DSL kernels.

A voice is prepared once: the transformer runs over the reference and its own noised copy, and keeps the keys and values of the reference. A sentence then runs its target frames alone and attends to them.
"""

import struct
from dataclasses import dataclass, field
from functools import cache, lru_cache, partial

import cuda.bindings.driver as cuda
import cutlass
import torch
import torch.nn.functional as F
import tvm_ffi
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.compiler import (
    compile_host,
    current_stream,
    fake_tensor,
)
from sglang_omni.models.gpt_sovits.cutedsl.flow_step import (
    PADDED_MEL,
    SETTLED_SLICES,
    STEP_THREADS,
    choose_kernel,
    compare_kernel,
    integrate_kernel,
    settle_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.primitives import pack_fragments
from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    BlockLimits,
    block_limits,
    kernel_target,
)
from sglang_omni.models.gpt_sovits.cutedsl.transformer import (
    CHUNK_CHANNELS,
    HEADS,
    POSITION_GROUPS,
    POSITION_TAPS,
    ROW_WORDS,
    STRIP_CHANNELS,
    TILE_TOKENS,
    WARPGROUP_THREADS,
    WIDTH,
    Ending,
    Layout,
    PositionLayout,
    Product,
    attention_kernel,
    position_kernel,
    product_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.warp_transformer import (
    BLOCK_OUTPUTS,
    BLOCK_THREADS,
    CHUNK_UNITS,
    FOLDED_UNITS,
    UNIT_CHANNELS,
    WARP_OUTPUTS,
    WarpLayout,
    warp_attention_kernel,
    warp_position_kernel,
    warp_product_kernel,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import sample_noise
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from sglang_omni.models.gpt_sovits.sovits_v5.cfm import MIN_GUIDANCE_RATE
from sglang_omni.models.gpt_sovits.sovits_v5.chunking import NOISE_TEMPERATURE
from sglang_omni.models.gpt_sovits.sovits_v5.dit import (
    BLOCK_COUNT,
    FP8_DTYPE,
    FP8_MAX,
    TEXT_CHANNELS,
    DiffusionTransformer,
    compute_rotary_phases,
)
from sglang_omni.models.gpt_sovits.sovits_v5.dit_embeddings import (
    CONVNEXT_KERNEL_SIZE,
    GLOBAL_RESPONSE_NORM_EPSILON,
    POSITION_KERNEL_SIZE,
    TEXT_MAX_POSITIONS,
    TextEmbedding,
)
from sglang_omni.models.gpt_sovits.sovits_v5.mel import MEL_CHANNELS

REFERENCE_FRAMES = 500
CHUNK_FRAMES = 640
TAIL_FRAMES = 32
WIDTH_STRIPS = WIDTH // STRIP_CHANNELS
# note (XXXXRT666): a row is the tile before the target, then its tail of the last chunk and up to 640 new frames.
ROW_TILES = 1 + (CHUNK_FRAMES + TAIL_FRAMES + TILE_TOKENS - 1) // TILE_TOKENS
VOICE_TILES = (REFERENCE_FRAMES + TILE_TOKENS - 1) // TILE_TOKENS
VOICE_ROW_TILES = 1 + (2 * REFERENCE_FRAMES + TILE_TOKENS - 1) // TILE_TOKENS
# note (XXXXRT666): four neighbouring steps share the keys and values that the third of them has, which costs no quality and a quarter of the memory.
STEPS_PER_VOICE_SET = 4
# note (XXXXRT666): longer schedules spread their steps over these, so that a voice never takes more memory than with the 16 steps of V5dev.
MAX_VOICE_SETS = 4
# note (XXXXRT666): the modulations take 0.3 MiB a step.
MAX_SCHEDULES = 8
ROW_FORMAT = "<iiiiQ"
NEAR_FRAMES = POSITION_KERNEL_SIZE - 1
TEXT_REACH = CONVNEXT_KERNEL_SIZE // 2
# note (XXXXRT666): most of them are the largest number of tiles whose blocks have an SM each on a GPU with 132.
CAPACITIES = (5, 8, 11, 16, 22, 33, 44, 66, 88, 132, 176)
ANY_TILES = 1 << 30
# note (XXXXRT666): the SMs of an H200, for which the limits of the layouts below are written.
MEASURED_PROCESSORS = 132
# note (XXXXRT666): the attention inputs of V5turbo and V5dev stay below 118 over 1 to 128 steps.
FP8_INPUT_BOUND = 128
HALF_SUMMED_INPUTS = FOLDED_UNITS * UNIT_CHANNELS
LayoutChoice = Layout | WarpLayout | PositionLayout | int


def pick_layout(
    layouts: tuple[tuple[int, LayoutChoice], ...], tiles: int, limits: BlockLimits
) -> LayoutChoice:
    """The first layout whose limit holds these tiles. Most limits are the largest number of tiles whose blocks have an SM each, so they scale with the SMs of the GPU. They were measured with 132 SMs."""
    return next(
        layout
        for limit, layout in layouts
        if tiles * MEASURED_PROCESSORS <= limit * limits.processors
    )


@dataclass(frozen=True)
class ProductChoice:
    """A product and its layouts with wgmma, each with the most tiles it is good for on an H200."""

    product: Product
    warpgroup_layouts: tuple[tuple[int, Layout], ...]

    @property
    def layouts(self) -> tuple[tuple[int, Layout | WarpLayout], ...]:
        if kernel_target().warpgroup_multiply:
            return self.warpgroup_layouts
        else:
            # note (XXXXRT666): FP8 weights take half the registers, so a warp holds those of twice the outputs. That is 10% faster on a 4090 and 3% on a 5090.
            part_outputs = 2 * WARP_OUTPUTS if self.product.fp8 else WARP_OUTPUTS
            return ((ANY_TILES, WarpLayout(part_outputs=part_outputs)),)

    def layout(self, tiles: int) -> Layout | WarpLayout:
        return pick_layout(self.layouts, tiles, block_limits())


QUERY_KEY_VALUE = ProductChoice(
    Product(WIDTH, 3 * WIDTH, Ending.ROTARY, normalized=True),
    ((11, Layout(256, 1, 4, 1)), (ANY_TILES, Layout(256, 2, 4, 1))),
)
QUERY_KEY_VALUE_FP8 = ProductChoice(
    Product(WIDTH, 3 * WIDTH, Ending.ROTARY, normalized=True, fp8=True),
    ((11, Layout(256, 1, 6, 2)), (ANY_TILES, Layout(256, 1, 4, 1))),
)
GATED_LAYOUTS = (
    (16, Layout(128, 1, 8)),
    (33, Layout(256, 1, 5)),
    (66, Layout(256, 2, 4)),
    (88, Layout(128, 1, 4)),
    (ANY_TILES, Layout(256, 2, 4)),
)
ATTENTION_OUT = ProductChoice(Product(WIDTH, WIDTH, Ending.GATED), GATED_LAYOUTS)
EXPAND = ProductChoice(
    Product(WIDTH, 2 * WIDTH, Ending.GELU, normalized=True),
    (
        (8, Layout(128, 1, 6, 2)),
        (16, Layout(256, 1, 4, 1)),
        (ANY_TILES, Layout(256, 2, 4, 1)),
    ),
)
REDUCE = ProductChoice(Product(2 * WIDTH, WIDTH, Ending.GATED), GATED_LAYOUTS)
ENTER = ProductChoice(
    Product(PADDED_MEL, WIDTH, Ending.ADDED), ((ANY_TILES, Layout(128, 1, 2)),)
)
LEAVE = ProductChoice(
    Product(WIDTH, PADDED_MEL, Ending.PLAIN, normalized=True),
    ((ANY_TILES, Layout(128, 1, 6, 2)),),
)
POSITION_LAYOUTS = (
    (36, PositionLayout(groups=1, slots=3, taps=4)),
    (ANY_TILES, PositionLayout(groups=2, slots=3, taps=2)),
)
# note (XXXXRT666): without wgmma, the units of weights that a position convolution has in registers.
WARP_POSITION_AHEAD = ((22, 4), (ANY_TILES, 2))
MOST_PARTS = max(POSITION_GROUPS, SETTLED_SLICES, WIDTH // WARP_OUTPUTS)


def position_layout(tiles: int) -> PositionLayout | int:
    """The layout with wgmma, or the units of weights ahead without."""
    if kernel_target().warpgroup_multiply:
        layouts = POSITION_LAYOUTS
    else:
        layouts = WARP_POSITION_AHEAD
    return pick_layout(layouts, tiles, block_limits())


@cute.jit
def product_host(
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
    capacity: cutlass.Int32,
    weight_scale: cutlass.Float32,
    stream: cuda.CUstream,
    product: cutlass.Constexpr,
    layout: cutlass.Constexpr,
) -> None:
    columns = product.outputs // layout.outputs
    if cutlass.const_expr(isinstance(layout, Layout)):
        product_kernel(
            source,
            weight,
            bias,
            out,
            hidden,
            gate,
            sums,
            scale,
            shift,
            tiles,
            rows,
            phases,
            parts,
            row_tiles,
            weight_scale,
            product,
            layout,
        ).launch(
            grid=(cute.ceil_div(capacity, layout.groups), columns, 1),
            block=(layout.threads(product), 1, 1),
            stream=stream,
            use_pdl=True,
        )
    else:
        warp_product_kernel(
            source,
            weight,
            bias,
            out,
            hidden,
            gate,
            sums,
            scale,
            shift,
            tiles,
            rows,
            phases,
            parts,
            row_tiles,
            weight_scale,
            product,
            layout,
        ).launch(
            grid=(capacity, columns, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            use_pdl=kernel_target().dependent_launches,
        )


@cute.jit
def attention_host(
    projected: cute.Tensor,
    out: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    voice_offset: cutlass.Int64,
    row_tiles: cutlass.Int32,
    capacity: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    if cutlass.const_expr(kernel_target().warpgroup_multiply):
        attention_kernel(projected, out, tiles, rows, voice_offset, row_tiles).launch(
            grid=(capacity, HEADS, 1),
            block=(WARPGROUP_THREADS + 32, 1, 1),
            stream=stream,
            use_pdl=True,
        )
    else:
        warp_attention_kernel(
            projected, out, tiles, rows, voice_offset, row_tiles
        ).launch(
            grid=(capacity, HEADS, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            use_pdl=kernel_target().dependent_launches,
        )


@cute.jit
def position_host(
    source: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    before: cute.Tensor,
    out: cute.Tensor,
    sums: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    capacity: cutlass.Int32,
    stream: cuda.CUstream,
    closes: cutlass.Constexpr,
    layout: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(isinstance(layout, PositionLayout)):
        position_kernel(
            source,
            weight,
            bias,
            before,
            out,
            sums,
            tiles,
            rows,
            row_tiles,
            closes,
            layout,
        ).launch(
            grid=(cute.ceil_div(capacity, layout.groups), POSITION_GROUPS, 1),
            block=(layout.groups * WARPGROUP_THREADS + 32, 1, 1),
            stream=stream,
            use_pdl=True,
        )
    else:
        warp_position_kernel(
            source,
            weight,
            bias,
            before,
            out,
            sums,
            tiles,
            rows,
            row_tiles,
            closes,
            layout,
        ).launch(
            grid=(capacity, POSITION_GROUPS, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            use_pdl=kernel_target().dependent_launches,
        )


@cute.jit
def integrate_host(
    velocity: cute.Tensor,
    mel: cute.Tensor,
    noisy: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    apart: cutlass.Int32,
    capacity: cutlass.Int32,
    step_size: cutlass.Float32,
    guidance_rate: cutlass.Float32,
    stream: cuda.CUstream,
) -> None:
    integrate_kernel(
        velocity, mel, noisy, tiles, rows, row_tiles, apart, step_size, guidance_rate
    ).launch(
        grid=(capacity, 1, 1),
        block=(STEP_THREADS, 1, 1),
        stream=stream,
        use_pdl=kernel_target().dependent_launches,
    )


@cute.jit
def choose_host(
    entered: cute.Tensor,
    front: cute.Tensor,
    front_added: cute.Tensor,
    change: cute.Tensor,
    work: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_count: cutlass.Int32,
    row_tiles: cutlass.Int32,
    capacity: cutlass.Int32,
    stride: cutlass.Int32,
    runs_all: cutlass.Int32,
    threshold: cutlass.Float32,
    stream: cuda.CUstream,
) -> None:
    block, is_dependent = (STEP_THREADS, 1, 1), kernel_target().dependent_launches
    compare_kernel(
        entered, front, front_added, change, tiles, rows, row_tiles, stride
    ).launch(grid=(capacity, 1, 1), block=block, stream=stream, use_pdl=is_dependent)
    choose_kernel(change, rows, work, row_count, row_tiles, runs_all, threshold).launch(
        grid=(1, 1, 1), block=block, stream=stream, use_pdl=is_dependent
    )


@cute.jit
def settle_host(
    entered: cute.Tensor,
    front: cute.Tensor,
    hidden: cute.Tensor,
    middle_added: cute.Tensor,
    front_added: cute.Tensor,
    sums: cute.Tensor,
    tiles: cute.Tensor,
    rows: cute.Tensor,
    row_tiles: cutlass.Int32,
    capacity: cutlass.Int32,
    stride: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    settle_kernel(
        entered,
        front,
        hidden,
        middle_added,
        front_added,
        sums,
        tiles,
        rows,
        row_tiles,
        stride,
    ).launch(
        grid=(capacity, SETTLED_SLICES, 1),
        block=(STEP_THREADS, 1, 1),
        stream=stream,
        use_pdl=kernel_target().dependent_launches,
    )


def fake_states(channels: int) -> cute.Tensor:
    return fake_tensor(
        cutlass.Float16,
        cutlass.sym_int64(),
        channels // STRIP_CHANNELS,
        TILE_TOKENS,
        STRIP_CHANNELS,
    )


def fake_vector(dtype: type[cutlass.Numeric] = cutlass.Float16) -> cute.Tensor:
    return fake_tensor(dtype, cutlass.sym_int64())


def fake_sums() -> cute.Tensor:
    return fake_tensor(cutlass.Float32, cutlass.sym_int64(), MOST_PARTS, TILE_TOKENS, 2)


@cache
def compile_product(product: Product, layout: Layout | WarpLayout) -> tvm_ffi.Function:
    one = cutlass.Int32(1)
    if isinstance(layout, Layout):
        # note (XXXXRT666): the bytes of FP8 weights go as pairs too.
        chunk = product.operand_strips, layout.outputs, STRIP_CHANNELS
    else:
        units = CHUNK_UNITS // 2 if product.fp8 else CHUNK_UNITS
        chunk = units, layout.outputs // UNIT_CHANNELS, 32, STRIP_CHANNELS
    return compile_host(
        product_host,
        fake_states(product.inputs),
        fake_tensor(
            cutlass.Float16, product.outputs // layout.outputs, product.chunks, *chunk
        ),
        fake_vector(),
        fake_states(product.outputs),
        fake_states(product.outputs),
        fake_vector(),
        fake_sums(),
        fake_vector(),
        fake_vector(),
        fake_vector(cutlass.Int32),
        fake_vector(cutlass.Int32),
        fake_tensor(cutlass.Float32, cutlass.sym_int64(), CHUNK_CHANNELS // 2, 2),
        one,
        one,
        one,
        cutlass.Float32(1.0),
        constants=(product, layout),
    )


@cache
def compile_attention() -> tvm_ffi.Function:
    return compile_host(
        attention_host,
        fake_states(3 * WIDTH),
        fake_states(WIDTH),
        fake_vector(cutlass.Int32),
        fake_vector(cutlass.Int32),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        constants=(),
    )


@cache
def compile_position(closes: bool, layout: PositionLayout | int) -> tvm_ffi.Function:
    if isinstance(layout, PositionLayout):
        tap = CHUNK_CHANNELS // STRIP_CHANNELS, CHUNK_CHANNELS, STRIP_CHANNELS
    else:
        tap = CHUNK_UNITS, CHUNK_UNITS, 32, STRIP_CHANNELS
    return compile_host(
        position_host,
        fake_states(WIDTH),
        fake_tensor(cutlass.Float16, POSITION_GROUPS, POSITION_TAPS, *tap),
        fake_vector(),
        fake_states(WIDTH),
        fake_states(WIDTH),
        fake_sums(),
        fake_vector(cutlass.Int32),
        fake_vector(cutlass.Int32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        constants=(closes, layout),
    )


@cache
def compile_integrate() -> tvm_ffi.Function:
    one = cutlass.Int32(1)
    return compile_host(
        integrate_host,
        fake_states(PADDED_MEL),
        fake_tensor(
            cutlass.Float32,
            cutlass.sym_int64(),
            PADDED_MEL // STRIP_CHANNELS,
            TILE_TOKENS,
            STRIP_CHANNELS,
        ),
        fake_states(PADDED_MEL),
        fake_vector(cutlass.Int32),
        fake_vector(cutlass.Int32),
        one,
        one,
        one,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        constants=(),
    )


@cache
def compile_choose() -> tvm_ffi.Function:
    return compile_host(
        choose_host,
        *(fake_states(WIDTH) for _ in range(3)),
        fake_tensor(cutlass.Float32, cutlass.sym_int64(), 2),
        *(fake_vector(cutlass.Int32) for _ in range(3)),
        *(cutlass.Int32(1) for _ in range(5)),
        cutlass.Float32(1.0),
        constants=(),
    )


@cache
def compile_settle() -> tvm_ffi.Function:
    return compile_host(
        settle_host,
        *(fake_states(WIDTH) for _ in range(5)),
        fake_sums(),
        *(fake_vector(cutlass.Int32) for _ in range(2)),
        *(cutlass.Int32(1) for _ in range(3)),
        constants=(),
    )


def pack_chunks(weight: torch.Tensor, outputs: int) -> torch.Tensor:
    """The fragments of [blocks * outputs, inputs] as [blocks, chunks of 64 inputs, units of 16, tiles of 16 outputs, 32, 8]. FP8 weights have units of 32, whose bytes go as pairs."""
    chunks = weight.shape[1] // CHUNK_CHANNELS
    if weight.dtype == FP8_DTYPE:
        fragments = pack_fragments(weight.view(torch.uint8), weight.shape[0])
        # note (XXXXRT666): a word holds two bytes of 16 inputs and two of the next 16, as round_to_bytes makes the other operand.
        halves = fragments.unflatten(1, (-1, 2)).unflatten(4, (4, 2))
        fragments = halves.permute(0, 1, 3, 4, 2, 5).flatten(3).contiguous()
        fragments = fragments.view(torch.float16)
    else:
        fragments = pack_fragments(weight, weight.shape[0])
    blocks = fragments.unflatten(0, (-1, outputs // UNIT_CHANNELS)).transpose(1, 2)
    return blocks.unflatten(1, (chunks, -1)).contiguous()


class PackedProduct:
    """One weight matrix, packed once for every width that a block of its layouts has."""

    def __init__(
        self,
        choice: ProductChoice,
        weight: torch.Tensor,
        bias: torch.Tensor,
        scale: float = 1.0,
    ) -> None:
        outputs, inputs = weight.shape
        product = choice.product
        padding = product.outputs - outputs
        weight = F.pad(weight, (0, product.inputs - inputs, 0, padding))
        self.choice, self.scale = choice, scale
        self.bias = F.pad(bias, (0, padding))
        if kernel_target().warpgroup_multiply:
            self.weights = {
                width: weight.view(
                    -1,
                    width,
                    product.chunks,
                    product.operand_strips,
                    product.operand_channels,
                )
                .permute(0, 2, 3, 1, 4)
                .contiguous()
                .view(torch.float16)
                for width in {layout.outputs for _, layout in choice.layouts}
            }
        else:
            self.weights = {BLOCK_OUTPUTS: pack_chunks(weight, BLOCK_OUTPUTS)}


@dataclass(frozen=True)
class TileList:
    """What a launch works on: at most capacity tiles, listed in tiles, of the rows in rows."""

    capacity: int
    row_tiles: int
    rows: torch.Tensor
    tiles: torch.Tensor


@dataclass(frozen=True, eq=False)
class Schedule:
    """One way to integrate: the modulations of its steps, the row distance between a sentence and its copy without guidance (0 when unguided), how many sets of keys and values a voice needs, how many blocks run on every step, and the captured graphs: of the steps by their number of tiles, and of what comes before them by the number of sentences."""

    flow_steps: int
    guidance_rate: float
    branches: int
    apart: int
    voice_sets: int
    block_modulations: list[list[list[torch.Tensor]]]
    final_modulations: list[list[torch.Tensor]]
    front_blocks: int
    graphs: dict[int, torch.cuda.CUDAGraph] = field(default_factory=dict)
    start_graphs: dict[int, torch.cuda.CUDAGraph] = field(default_factory=dict)


@dataclass(frozen=True)
class TextContext:
    """What every block of the text embedding needs of the frames before: the last inputs of its convolution [blocks, 3, 512] and the squared norms so far [blocks, 1024]. A batch puts its rows first."""

    states: torch.Tensor
    squares: torch.Tensor


@dataclass(frozen=True)
class VoiceContext:
    """What the first frames of a voice leave to the frames after them, with the last inputs of the position convolutions [branches, 30, 1024]."""

    frames: int
    text: TextContext
    near: torch.Tensor


@dataclass(frozen=True)
class Voice:
    """Keys and values [branches, sets, blocks, tiles, strips, 64, 8] and the contexts of a first and of a later chunk."""

    keys: torch.Tensor
    first: VoiceContext
    later: VoiceContext

    @property
    def size_bytes(self) -> int:
        contexts = [
            tensor
            for context in (self.first, self.later)
            for tensor in (context.near, context.text.states, context.text.squares)
        ]
        return sum(tensor.nbytes for tensor in (self.keys, *contexts))


@dataclass(frozen=True)
class RowEntry:
    """A row of the table that the kernels read, in the order of RowField."""

    row: int
    tokens: int
    prefix: int = 0
    still: int = 0
    voice: int = 0


@dataclass(frozen=True)
class ChunkEnd:
    """The features and the mel of a chunk's last frames, which the next one goes on from."""

    features: torch.Tensor
    mel: torch.Tensor


def to_tiles(states: torch.Tensor, tiles: int) -> torch.Tensor:
    """[rows, frames, channels] to [rows, tiles, channels / 8, 64, 8]."""
    rows, frames, channels = states.shape
    states = F.pad(states, (0, 0, 0, tiles * TILE_TOKENS - frames))
    return states.view(
        rows, tiles, TILE_TOKENS, channels // STRIP_CHANNELS, STRIP_CHANNELS
    ).transpose(2, 3)


def embed_text(
    embedding: TextEmbedding,
    conditioning: torch.Tensor,
    valid_mask: torch.Tensor | None,
    starts: torch.Tensor,
    context: TextContext | None,
    kept_frames: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[int, TextContext]]:
    """Text embedding of [rows, frames, channels], of which each row follows starts frames seen before. kept_frames asks for the contexts after that many frames."""
    rows, frames, channels = conditioning.shape
    positions = starts[:, None] + torch.arange(frames, device=conditioning.device)
    positions = positions.clamp(max=TEXT_MAX_POSITIONS - 1)
    states = conditioning + embedding.sinusoidal_positions[positions].to(
        conditioning.dtype
    )
    kept: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {
        count: [] for count in kept_frames
    }
    empty = states.new_zeros(rows, TEXT_REACH, channels)
    for index, block in enumerate(embedding.text_blocks):
        if valid_mask is not None:
            states = states * valid_mask
        else:
            pass
        left = context.states[:, index] if context is not None else empty
        mixed = F.conv1d(
            torch.cat((left, states, empty), 1).transpose(1, 2),
            block.dwconv.weight,
            block.dwconv.bias,
            groups=channels,
        ).transpose(1, 2)
        mixed = F.gelu(block.pwconv1(block.norm(mixed)))
        if valid_mask is not None:
            mixed = mixed * valid_mask
        else:
            pass
        squares = mixed.float().square()
        for count, parts in kept.items():
            before = torch.cat((empty, states[:, :count]), 1)[:, -TEXT_REACH:]
            parts.append((before, squares[:, :count].sum(1)))
        total = squares.sum(1, keepdim=True)
        if context is not None:
            total = total + context.squares[:, index, None]
        else:
            pass
        norms = total.sqrt()
        relative = norms / (norms.mean(-1, keepdim=True) + GLOBAL_RESPONSE_NORM_EPSILON)
        mixed = (
            block.grn.gamma * (mixed * relative.to(mixed.dtype))
            + block.grn.beta
            + mixed
        )
        states = states + block.pwconv2(mixed)
    contexts = {
        count: TextContext(*(torch.stack(part, 1) for part in zip(*parts, strict=True)))
        for count, parts in kept.items()
    }
    return states, contexts


class FlowSampler:
    """The packed weights and the buffers of the transformer. A captured schedule runs all its steps in one CUDA graph."""

    @torch.inference_mode()
    def __init__(
        self,
        estimator: DiffusionTransformer,
        *,
        max_rows: int,
        block_cache: BlockCacheConfig,
    ) -> None:
        """max_rows counts a guided sentence twice."""
        self.estimator = estimator
        self.block_cache = block_cache
        # note (XXXXRT666): guidance needs two rows, whatever the batch size.
        self.max_rows = rows = max(2, max_rows)
        weight = estimator.proj_out.weight
        self.device, self.dtype = weight.device, weight.dtype
        self.captured: dict[tuple[int, float], Schedule] = {}
        self.recent_schedule = lru_cache(maxsize=MAX_SCHEDULES)(self.build_schedule)
        self.pack_weights()
        tiles = max(rows * ROW_TILES, 2 * VOICE_ROW_TILES)
        states = partial(self.allocate_states, tiles)
        self.condition = states(WIDTH)
        self.entered = states(WIDTH)
        self.convolved = states(WIDTH)
        self.hidden = states(WIDTH)
        self.projected = states(3 * WIDTH)
        self.attended = states(WIDTH)
        self.expanded = states(2 * WIDTH)
        self.velocity = states(PADDED_MEL)
        self.noisy = states(PADDED_MEL)
        self.mel = states(PADDED_MEL).float()
        frames = (ROW_TILES - 1) * TILE_TOKENS
        blocks = estimator.text_embed.text_blocks
        zeros = partial(torch.zeros, device=self.device)
        self.features = zeros(rows, frames, TEXT_CHANNELS, dtype=torch.float16)
        self.tail_mel = zeros(rows, TAIL_FRAMES, MEL_CHANNELS, dtype=torch.float16)
        self.noise = zeros(rows, MEL_CHANNELS, frames)
        self.text_context = TextContext(
            zeros(rows, len(blocks), TEXT_REACH, TEXT_CHANNELS, dtype=torch.float16),
            zeros(rows, len(blocks), blocks[0].pwconv1.out_features),
        )
        self.near = zeros(rows, 2, NEAR_FRAMES, WIDTH, dtype=torch.float16)
        self.sums = torch.zeros(tiles, MOST_PARTS, TILE_TOKENS, 2, device=self.device)
        if block_cache.mode != "off":
            self.front, self.middle_added, self.front_added = (
                states(WIDTH) for _ in range(3)
            )
            self.change = torch.zeros(tiles, 2, device=self.device)
            self.work_list = torch.zeros(
                1 + tiles, dtype=torch.int32, device=self.device
            )
        else:
            pass
        self.phases = torch.view_as_real(
            compute_rotary_phases(
                REFERENCE_FRAMES + ROW_TILES * TILE_TOKENS, self.device
            )
        ).contiguous()
        # note (XXXXRT666): the rows, the tiles, and the tiles with the one before each target, for the first convolution.
        self.control = torch.zeros(
            ROW_WORDS * rows + 2 * (1 + tiles), dtype=torch.int32, device=self.device
        )
        self.row_table, self.tile_list, self.near_list = self.control.split(
            (ROW_WORDS * rows, 1 + tiles, 1 + tiles)
        )

    def allocate_states(self, tiles: int, channels: int) -> torch.Tensor:
        return torch.zeros(
            tiles,
            channels // STRIP_CHANNELS,
            TILE_TOKENS,
            STRIP_CHANNELS,
            dtype=torch.float16,
            device=self.device,
        )

    def schedule(self, flow_steps: int, guidance_rate: float) -> Schedule:
        key = flow_steps, guidance_rate
        return self.captured.get(key) or self.recent_schedule(*key)

    @torch.inference_mode()
    def build_schedule(self, flow_steps: int, guidance_rate: float) -> Schedule:
        modulations = self.estimator.step_modulations(flow_steps, self.device)
        branches = 2 if guidance_rate > MIN_GUIDANCE_RATE else 1
        return Schedule(
            flow_steps=flow_steps,
            guidance_rate=guidance_rate,
            branches=branches,
            # note (XXXXRT666): the same for every batch, since the graphs hold it.
            apart=self.max_rows // 2 if branches == 2 else 0,
            voice_sets=min(MAX_VOICE_SETS, -(-flow_steps // STEPS_PER_VOICE_SET)),
            block_modulations=[
                [list(block) for block in step]
                for step in modulations.blocks.contiguous()
            ],
            final_modulations=[list(step) for step in modulations.final.contiguous()],
            front_blocks=self.block_cache.front_block_count(flow_steps),
        )

    def pack_weights(self) -> None:
        estimator = self.estimator
        mel_weight = estimator.input_embed.proj.weight[:, :MEL_CHANNELS]
        self.enter = PackedProduct(ENTER, mel_weight, mel_weight.new_zeros(WIDTH))
        self.leave = PackedProduct(
            LEAVE, estimator.proj_out.weight, estimator.proj_out.bias
        )
        self.blocks: list[
            tuple[PackedProduct, PackedProduct, PackedProduct, PackedProduct]
        ] = []
        for block in estimator.transformer_blocks:
            assert block.attn.fused_projection is not None
            weight, bias = block.attn.fused_projection
            if block.attn.fp8_projection and kernel_target().byte_multiply:
                if kernel_target().warpgroup_multiply:
                    transposed, _, scale = block.attn.fp8_projection
                    quantized = transposed.t()
                else:
                    # note (XXXXRT666): mma.sync adds FP8 products in FP16, and no sum overflows with this scale. The weights of V5turbo and V5dev still span enough of E4M3 to lose no more than with the largest scale (2.6%).
                    sums = weight.float().abs().unflatten(1, (-1, HALF_SUMMED_INPUTS))
                    most = sums.sum(2).amax()
                    scale = most * FP8_INPUT_BOUND / torch.finfo(torch.float16).max
                    quantized = (weight.float() / scale).clamp_(-FP8_MAX, FP8_MAX)
                    quantized = quantized.to(FP8_DTYPE)
                projection = PackedProduct(
                    QUERY_KEY_VALUE_FP8, quantized, bias, float(scale)
                )
            else:
                projection = PackedProduct(QUERY_KEY_VALUE, weight, bias)
            (up, _), _, down = block.ff.ff
            out = block.attn.to_out[0]
            self.blocks.append(
                (
                    projection,
                    PackedProduct(ATTENTION_OUT, out.weight, out.bias),
                    PackedProduct(EXPAND, up.weight, up.bias),
                    PackedProduct(REDUCE, down.weight, down.bias),
                )
            )
        self.convolutions = []
        for index in (0, 2):
            convolution = estimator.input_embed.conv_pos_embed.conv1d[index]
            # note (XXXXRT666): 31 taps and one of zeros, an even number for the kernel.
            weight = F.pad(
                convolution.weight, (0, POSITION_TAPS - POSITION_KERNEL_SIZE)
            )
            if kernel_target().warpgroup_multiply:
                weight = weight.view(
                    POSITION_GROUPS,
                    CHUNK_CHANNELS,
                    CHUNK_CHANNELS // STRIP_CHANNELS,
                    STRIP_CHANNELS,
                    POSITION_TAPS,
                )
                weight = weight.permute(0, 4, 2, 1, 3).contiguous()
            else:
                weight = weight.transpose(1, 2).flatten(1)
                weight = pack_chunks(weight, CHUNK_CHANNELS)
            self.convolutions.append((weight, convolution.bias))

    def project(
        self,
        packed: PackedProduct,
        work: TileList,
        source: torch.Tensor,
        out: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        parts: int = 0,
    ) -> int:
        """Returns the number of parts in which the sums of each token were left for the next layer norm."""
        product = packed.choice.product
        layout = packed.choice.layout(work.capacity)
        compile_product(product, layout)(
            source,
            packed.weights[layout.outputs],
            packed.bias,
            out,
            out if hidden is None else hidden,
            packed.bias if gate is None else gate,
            self.sums,
            packed.bias if scale is None else scale,
            packed.bias if shift is None else shift,
            work.tiles,
            work.rows,
            self.phases,
            parts,
            work.row_tiles,
            work.capacity,
            packed.scale,
            current_stream(),
        )
        return product.outputs // layout.part_outputs

    def embed(self, work: TileList, near: TileList) -> int:
        """Noisy mel and condition through the position convolutions into self.entered."""
        self.project(self.enter, work, self.noisy, self.entered, hidden=self.condition)
        for index, (source, out, where) in enumerate(
            (
                (self.entered, self.convolved, near),
                (self.convolved, self.entered, work),
            )
        ):
            weight, bias = self.convolutions[index]
            compile_position(index == 1, position_layout(where.capacity))(
                source,
                weight,
                bias,
                self.entered,
                out,
                self.sums,
                where.tiles,
                where.rows,
                where.row_tiles,
                where.capacity,
                current_stream(),
            )
        return POSITION_GROUPS

    def run_block(
        self,
        schedule: Schedule,
        work: TileList,
        step: int,
        index: int,
        parts: int,
        source: torch.Tensor,
        out: torch.Tensor,
        keys: torch.Tensor | None = None,
    ) -> int:
        """One block from source to out, which may be the same. keys [rows, tiles, strips, 64, 8] receives the keys and values of a voice."""
        shift, scale, gate, late_shift, late_scale, late_gate = (
            schedule.block_modulations[step][index]
        )
        projection, attention_out, up, down = self.blocks[index]
        self.project(
            projection,
            work,
            source,
            self.projected,
            scale=scale,
            shift=shift,
            parts=parts,
        )
        if keys is not None:
            rows, tiles = keys.shape[:2]
            projected = self.projected[: rows * work.row_tiles].unflatten(0, (rows, -1))
            keys.copy_(projected[:, 1 : 1 + tiles, WIDTH_STRIPS:])
        else:
            pass
        voice_set = step * schedule.voice_sets // schedule.flow_steps
        block_bytes = VOICE_TILES * TILE_TOKENS * 2 * WIDTH * self.projected.itemsize
        compile_attention()(
            self.projected,
            self.attended,
            work.tiles,
            work.rows,
            (voice_set * BLOCK_COUNT + index) * block_bytes,
            work.row_tiles,
            work.capacity,
            current_stream(),
        )
        parts = self.project(
            attention_out, work, self.attended, out, hidden=source, gate=gate
        )
        self.project(
            up,
            work,
            out,
            self.expanded,
            scale=late_scale,
            shift=late_shift,
            parts=parts,
        )
        return self.project(down, work, self.expanded, out, hidden=out, gate=late_gate)

    def run_blocks(
        self, schedule: Schedule, every: TileList, step: int, parts: int
    ) -> int:
        """All blocks from self.entered to self.hidden, or what they added last time for the rows whose front blocks add almost the same."""
        source, work = self.entered, every
        front_blocks = schedule.front_blocks
        # note (XXXXRT666): the kernels take the sampled frames of each tile, and a longer stride would leave none to compare.
        stride = min(self.block_cache.downsample, TILE_TOKENS)
        # note (XXXXRT666): the buffers still hold what an earlier chunk left, so the first step fills them whatever the setting.
        full_steps = max(1, self.block_cache.warmup_steps)
        for index in range(BLOCK_COUNT):
            if index == front_blocks > 0:
                compile_choose()(
                    self.entered,
                    self.front,
                    self.front_added,
                    self.change,
                    self.work_list,
                    every.tiles,
                    every.rows,
                    self.max_rows,
                    every.row_tiles,
                    every.capacity,
                    stride,
                    int(step < full_steps),
                    self.block_cache.threshold,
                    current_stream(),
                )
                work = TileList(
                    every.capacity, every.row_tiles, every.rows, self.work_list
                )
            else:
                pass
            out = self.front if index < front_blocks else self.hidden
            parts = self.run_block(schedule, work, step, index, parts, source, out)
            source = out
        if front_blocks > 0:
            compile_settle()(
                self.entered,
                self.front,
                self.hidden,
                self.middle_added,
                self.front_added,
                self.sums,
                every.tiles,
                every.rows,
                every.row_tiles,
                every.capacity,
                stride,
                current_stream(),
            )
            return SETTLED_SLICES
        else:
            return parts

    def start(self, schedule: Schedule, rows: int) -> None:
        """Condition, noise and the frames before the target, out of what sample() uploaded for the first rows sentences."""
        estimator = self.estimator
        frames = self.features.shape[1]
        # note (XXXXRT666): the first columns of RowField.
        tokens, prefix, still = self.row_table.view(-1, ROW_WORDS)[:rows, :3].unbind(1)
        index = torch.arange(frames, device=self.device)
        going_on = (index < still[:, None])[..., None]
        text, _ = embed_text(
            estimator.text_embed,
            self.features[:rows],
            (index < tokens[:, None])[..., None],
            prefix,
            TextContext(
                self.text_context.states[:rows], self.text_context.squares[:rows]
            ),
        )
        prompt = self.tail_mel[:rows] * going_on[:, :TAIL_FRAMES]
        prompt = F.pad(prompt, (0, 0, 0, frames - TAIL_FRAMES))
        noise = self.noise[:rows].transpose(1, 2) * NOISE_TEMPERATURE * ~going_on
        noise = to_tiles(F.pad(noise, (0, PADDED_MEL - MEL_CHANNELS)), ROW_TILES - 1)
        near = F.pad(self.near[:rows], (0, 0, TILE_TOKENS - NEAR_FRAMES, 0))
        prompts = (prompt, torch.zeros_like(prompt))[: schedule.branches]
        for branch, branch_prompt in enumerate(prompts):
            first = branch * schedule.apart * ROW_TILES
            condition, entered, noisy = (
                buffer[first : first + rows * ROW_TILES].unflatten(0, (rows, -1))
                for buffer in (self.condition, self.entered, self.noisy)
            )
            states = estimator.input_embed.project_condition(branch_prompt, text)
            condition[:, 1:] = to_tiles(states, ROW_TILES - 1)
            entered[:, :1] = to_tiles(near[:, branch], 1)
            noisy[:, 1:] = noise.to(self.dtype)
        self.mel[: rows * ROW_TILES].unflatten(0, (rows, -1))[:, 1:] = noise

    def run_steps(self, schedule: Schedule, capacity: int) -> None:
        every = TileList(capacity, ROW_TILES, self.row_table, self.tile_list)
        near = TileList(
            capacity + min(capacity, self.max_rows),
            ROW_TILES,
            self.row_table,
            self.near_list,
        )
        for step in range(schedule.flow_steps):
            parts = self.run_blocks(schedule, every, step, self.embed(every, near))
            scale, shift = schedule.final_modulations[step]
            self.project(
                self.leave,
                every,
                self.hidden,
                self.velocity,
                scale=scale,
                shift=shift,
                parts=parts,
            )
            compile_integrate()(
                self.velocity,
                self.mel,
                self.noisy,
                every.tiles,
                every.rows,
                every.row_tiles,
                schedule.apart,
                every.capacity,
                1 / schedule.flow_steps,
                schedule.guidance_rate,
                current_stream(),
            )

    @torch.inference_mode()
    def capture(self, flow_steps: int, guidance_rate: float) -> None:
        """One graph for every number of tiles in CAPACITIES that a batch can reach, and one to start each power of two of sentences."""
        schedule = self.build_schedule(flow_steps, guidance_rate)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        pool = torch.cuda.graph_pool_handle()
        record = partial(
            torch.cuda.graph,
            stream=stream,
            pool=pool,
            capture_error_mode="thread_local",
        )
        most = self.max_rows * (ROW_TILES - 1)
        for capacity in (*(size for size in CAPACITIES if size < most), most):
            graph = torch.cuda.CUDAGraph()
            with record(graph):
                self.run_steps(schedule, capacity)
            schedule.graphs[capacity] = graph
        sentences = self.max_rows // schedule.branches
        powers = (1 << power for power in range((sentences - 1).bit_length()))
        for rows in (*powers, sentences):
            # note (XXXXRT666): the libraries behind PyTorch's operators set themselves up on their first call, which a capture does not allow.
            self.start(schedule, rows)
            graph = torch.cuda.CUDAGraph()
            with record(graph):
                self.start(schedule, rows)
            schedule.start_graphs[rows] = graph
        self.captured[flow_steps, guidance_rate] = schedule

    def upload_rows(self, entries: list[RowEntry], row_tiles: int) -> int:
        """Upload the table of rows and the lists of their tiles, and return the number of tiles."""
        table = bytearray(self.row_table.nbytes)
        tiles, near = [], []
        for entry in entries:
            struct.pack_into(
                ROW_FORMAT,
                table,
                entry.row * struct.calcsize(ROW_FORMAT),
                entry.tokens,
                entry.prefix,
                entry.still,
                0,
                entry.voice,
            )
            before = entry.row * row_tiles
            own = range(before + 1, before + 1 - (-entry.tokens // TILE_TOKENS))
            tiles.extend(own)
            near.extend((before, *own))
        padded = [
            [len(listed), *listed] + [0] * (self.tile_list.numel() - 1 - len(listed))
            for listed in (tiles, near)
        ]
        self.control.copy_(
            torch.cat(
                (
                    torch.frombuffer(table, dtype=torch.int32),
                    torch.tensor(padded, dtype=torch.int32).flatten(),
                )
            ),
            non_blocking=True,
        )
        return len(tiles)

    @torch.inference_mode()
    def prepare_voice(
        self, schedule: Schedule, features: torch.Tensor, mel: torch.Tensor
    ) -> Voice:
        """features [1, 512, frames] and normalized mel [1, 100, frames] of a reference of at most 500 frames."""
        estimator = self.estimator
        branches = schedule.branches
        frames = mel.shape[-1]
        assert 0 < frames <= REFERENCE_FRAMES, frames
        # note (XXXXRT666): the reference is followed by a noised copy of itself, since its keys and values differ when nothing is left to generate. Without the copy V5dev loses 0.005 of speaker similarity.
        conditioning = features.transpose(1, 2).to(self.dtype).repeat(1, 2, 1)
        clean = mel.transpose(1, 2)
        prompt = torch.cat((clean, torch.zeros_like(clean)), 1).to(self.dtype)
        kept_frames = frames, max(0, frames - TAIL_FRAMES)
        start = torch.zeros(1, dtype=torch.long, device=self.device)
        text, contexts = embed_text(
            estimator.text_embed, conditioning, None, start, None, kept_frames
        )
        states = torch.cat(
            [
                estimator.input_embed.project_condition(branch_prompt, text)
                for branch_prompt in (prompt, torch.zeros_like(prompt))[:branches]
            ]
        )
        used_tiles = self.upload_rows(
            [RowEntry(row, tokens=2 * frames) for row in range(branches)],
            VOICE_ROW_TILES,
        )
        work = TileList(used_tiles, VOICE_ROW_TILES, self.row_table, self.tile_list)
        used = branches * VOICE_ROW_TILES
        for buffer in (self.condition, self.entered, self.convolved):
            buffer[:used].zero_()
        self.condition[:used].unflatten(0, (branches, -1))[:, 1:] = to_tiles(
            states, VOICE_ROW_TILES - 1
        )
        noise = torch.randn(
            clean.shape,
            device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(0),
        )
        sets, steps = schedule.voice_sets, schedule.flow_steps
        keys = torch.zeros(
            branches,
            sets,
            BLOCK_COUNT,
            VOICE_TILES,
            2 * WIDTH_STRIPS,
            TILE_TOKENS,
            STRIP_CHANNELS,
            dtype=torch.float16,
            device=self.device,
        )
        for index in range(sets):
            step = (2 * index + 1) * steps // (2 * sets)
            time = step / steps
            noisy = torch.zeros(1, 2 * frames, PADDED_MEL, device=self.device)
            noisy[:, frames:, :MEL_CHANNELS] = (
                1 - time
            ) * NOISE_TEMPERATURE * noise + time * clean
            self.noisy[:used].unflatten(0, (branches, -1))[:, 1:] = to_tiles(
                noisy.to(self.dtype), VOICE_ROW_TILES - 1
            )
            parts = self.embed(work, work)
            source = self.entered
            for block in range(BLOCK_COUNT):
                parts = self.run_block(
                    schedule,
                    work,
                    step,
                    block,
                    parts,
                    source,
                    self.hidden,
                    keys[:, index, block],
                )
                source = self.hidden
        padded = F.pad(states, (0, 0, NEAR_FRAMES, 0))
        first, later = (
            VoiceContext(
                count,
                TextContext(contexts[count].states[0], contexts[count].squares[0]),
                padded[:, count : count + NEAR_FRAMES].clone(),
            )
            for count in kept_frames
        )
        return Voice(keys, first, later)

    @torch.inference_mode()
    def sample(
        self,
        schedule: Schedule,
        voices: list[Voice],
        features: torch.Tensor,
        lengths: list[int],
        generators: list[torch.Generator | None],
        previous: ChunkEnd | None,
    ) -> torch.Tensor:
        """Mel [rows, 100, frames] of target features [rows, 512, frames]."""
        rows, _, frames = features.shape
        tail = 0 if previous is None else previous.features.shape[-1]
        contexts = [
            voice.first if previous is None else voice.later for voice in voices
        ]
        self.features[:rows, tail : tail + frames].copy_(features.transpose(1, 2))
        if previous is not None:
            self.features[:rows, :tail].copy_(previous.features.transpose(1, 2))
            self.tail_mel[:rows].copy_(previous.mel.transpose(1, 2))
        else:
            pass
        texts = [context.text for context in contexts]
        text_context = self.text_context
        torch.stack([text.states for text in texts], out=text_context.states[:rows])
        torch.stack([text.squares for text in texts], out=text_context.squares[:rows])
        torch.stack(
            [context.near for context in contexts],
            out=self.near[:rows, : schedule.branches],
        )
        tokens = [tail + length for length in lengths]
        noise = sample_noise(MEL_CHANNELS, tokens, generators, self.device)
        self.noise[:rows, :, : noise.shape[-1]].copy_(noise)
        used_tiles = self.upload_rows(
            [
                RowEntry(
                    branch * schedule.apart + row,
                    tokens=tokens[row],
                    prefix=contexts[row].frames,
                    still=tail,
                    voice=voice.keys[branch].data_ptr(),
                )
                for branch in range(schedule.branches)
                for row, voice in enumerate(voices)
            ],
            ROW_TILES,
        )
        if schedule.graphs:
            for graphs, needed in (
                (schedule.start_graphs, rows),
                (schedule.graphs, used_tiles),
            ):
                next(
                    graph for capacity, graph in graphs.items() if capacity >= needed
                ).replay()
        else:
            self.start(schedule, rows)
            self.run_steps(schedule, used_tiles)
        mel = self.mel[: rows * ROW_TILES].unflatten(0, (rows, -1))[:, 1:]
        mel = mel.transpose(2, 3).reshape(rows, -1, PADDED_MEL)
        return mel[:, tail : tail + frames, :MEL_CHANNELS].transpose(1, 2)

    def synthesize(
        self,
        schedule: Schedule,
        voices: list[Voice],
        features: torch.Tensor,
        *,
        lengths: list[int],
        generators: list[torch.Generator | None],
    ) -> torch.Tensor:
        """Normalized mel [rows, 100, frames] of target features [rows, 512, frames], sorted longest first."""
        rows, channels, frames = features.shape
        assert channels == TEXT_CHANNELS, channels
        assert rows * schedule.branches <= self.max_rows, rows
        mel = torch.zeros(rows, MEL_CHANNELS, frames, device=self.device)
        previous: ChunkEnd | None = None
        for start in range(0, frames, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, frames)
            counts = [min(length, end) - start for length in lengths if length > start]
            active = len(counts)
            chunk = features[:active, :, start:end]
            if previous is not None:
                previous = ChunkEnd(previous.features[:active], previous.mel[:active])
            else:
                pass
            made = self.sample(
                schedule,
                voices[:active],
                chunk,
                counts,
                generators[:active],
                previous,
            )
            mel[:active, :, start:end] = made
            # note (XXXXRT666): later chunks go on from this chunk's last frames, which take the place of the reference's.
            previous = ChunkEnd(chunk[..., -TAIL_FRAMES:], made[..., -TAIL_FRAMES:])
        return mel
