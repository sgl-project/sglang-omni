# SPDX-License-Identifier: Apache-2.0
"""The HiFi-GAN generator as one chain of launches over channels-last FP16 activations."""

from dataclasses import dataclass, replace
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
import torch.nn.functional as F
import tvm_ffi
from cutlass import cute
from torch import nn

from sglang_omni.models.gpt_sovits.cutedsl.compiler import (
    compile_host,
    current_stream,
    fake_tensor,
    fake_view,
)
from sglang_omni.models.gpt_sovits.cutedsl.convolution import (
    Finish,
    Shape,
    Tile,
    convolution_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.primitives import pack_fragments
from sglang_omni.models.gpt_sovits.cutedsl.residual import (
    PairShape,
    Window,
    residual_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    RESIDUAL_BRANCHES,
    KernelTarget,
    kernel_target,
)
from sglang_omni.models.gpt_sovits.cutedsl.strips import STRIP_CHANNELS, UNIT_CHANNELS
from sglang_omni.models.gpt_sovits.cutedsl.warp_tile import WarpTile

# note (XXXXRT666): unlike in the decode step, no launch of the vocoder starts before the previous one ends. On an H200 that gave V2 Pro and ProPlus 1 to 4% more throughput from 8 concurrent requests on, when they share the GPU with the decoder.


@cute.jit
def convolution_host(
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
    stream: cuda.CUstream,
    shape: cutlass.Constexpr,
) -> None:
    convolution_kernel(
        first,
        second,
        third,
        added,
        extra,
        kept,
        out,
        weight,
        bias,
        norm,
        lengths,
        rate,
        left,
        dilation,
        keeps,
        scale,
        slope_in,
        slope_out,
        shape,
    ).launch(
        grid=(
            cute.ceil_div(cutlass.Int32(first.shape[1]), shape.tile.frames),
            weight.shape[0],
            cutlass.Int32(first.shape[0]),
        ),
        block=(shape.tile.threads, 1, 1),
        stream=stream,
    )


@cute.jit
def residual_host(
    state: cute.Tensor,
    out: cute.Tensor,
    weight: cute.Tensor,
    bias: cute.Tensor,
    lengths: cute.Tensor,
    rate: cutlass.Int32,
    dilation: cutlass.Int32,
    slope: cutlass.Float32,
    stream: cuda.CUstream,
    shape: cutlass.Constexpr,
) -> None:
    residual_kernel(
        state, out, weight, bias, lengths, rate, dilation, slope, shape
    ).launch(
        grid=(
            cute.ceil_div(cutlass.Int32(state.shape[1]), shape.frames),
            cutlass.Int32(state.shape[0]),
            1,
        ),
        block=(shape.window.threads, 1, 1),
        stream=stream,
    )


def unit_shape(tile: Tile | Window | WarpTile, channels: int) -> tuple[int, ...]:
    """The packed weights of 16 input channels: two strips for wgmma, or the fragments of each tile of 16 outputs."""
    if isinstance(tile, WarpTile):
        return tile.tiles, 32, STRIP_CHANNELS
    else:
        return 2, channels, STRIP_CHANNELS


@cache
def compile_convolution(shape: Shape) -> tvm_ffi.Function:
    half, size = cutlass.Float16, cutlass.sym_int64

    def state(channels: int | cute.SymInt) -> cute.Tensor:
        return fake_view(half, size(), size(), channels)

    # note (XXXXRT666): a fake tensor that stood for two arguments would ask for equal strides of both.
    return compile_host(
        convolution_host,
        *(state(shape.inputs) for _ in range(3)),
        state(size()),
        (
            fake_view(half, size(), size())
            if shape.finish == Finish.GATE
            else state(size())
        ),
        state(size()),
        fake_view(half, size(), size(), size(), alignment=2),
        fake_tensor(
            half, size(), shape.units, *unit_shape(shape.tile, shape.tile.channels)
        ),
        fake_view(half, size(), size()),
        fake_tensor(half, size()),
        fake_tensor(cutlass.Int32, size()),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Boolean(False),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        constants=(shape,),
    )


@cache
def compile_pairs(shape: PairShape) -> tvm_ffi.Function:
    half, rows, frames = cutlass.Float16, cutlass.sym_int64(), cutlass.sym_int64()
    convolutions = 1 + len(shape.later)
    state = fake_tensor(half, rows, frames, shape.channels)
    channels = shape.sum_strips * STRIP_CHANNELS
    return compile_host(
        residual_host,
        state,
        state,
        fake_tensor(
            half, convolutions, shape.units, *unit_shape(shape.window, channels)
        ),
        fake_tensor(half, convolutions, channels),
        fake_tensor(cutlass.Int32, rows),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        constants=(shape,),
    )


def pack_weight(weight: torch.Tensor, *, channels: int, ahead: int) -> torch.Tensor:
    """[outputs, inputs, taps] to FP16 [block, unit, 2 strips, channels, 8 inputs] in the order of unit_strips, the units padded to whole chunks of ahead."""
    outputs, inputs, taps = weight.shape
    strips = weight.permute(0, 2, 1).reshape(
        outputs, taps, inputs // STRIP_CHANNELS, STRIP_CHANNELS
    )
    pairs = inputs // UNIT_CHANNELS
    units = strips[:, :, : pairs * 2].reshape(outputs, taps * pairs, 2, STRIP_CHANNELS)
    if strips.shape[2] % 2:
        odd = F.pad(strips[:, :, -1], (0, 0, 0, taps % 2))
        units = torch.cat([units, odd.reshape(outputs, -1, 2, STRIP_CHANNELS)], 1)
    else:
        pass
    units = F.pad(
        units, (0, 0, 0, 0, 0, -units.shape[1] % ahead, 0, -outputs % channels)
    )
    return (
        units.unflatten(0, (-1, channels))
        .permute(0, 2, 3, 1, 4)
        .to(torch.float16)
        .contiguous()
    )


def pack_tiles(weight: torch.Tensor, *, channels: int, ahead: int) -> torch.Tensor:
    """pack_weight for warps: [block, unit, tile of 16 channels, 32 lanes, 8]."""
    packed = pack_weight(weight, channels=channels, ahead=ahead)
    blocks, units = packed.shape[:2]
    rows = packed.transpose(2, 3).reshape(-1, UNIT_CHANNELS)
    return pack_fragments(rows, rows.shape[0]).view(
        blocks, units, -1, 32, STRIP_CHANNELS
    )


class Convolution:
    """The packed weights of one convolution and its launch. shape takes its input and tap counts from the weight [outputs, inputs, taps], and left is the number of frames read before the current one. tile is for GPUs with wgmma; the others derive theirs from the shape."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        tile: Tile,
        left: int = 0,
        dilation: int = 1,
        reach: int = 1,
        sources: int = 1,
        leaky: bool = False,
        activated: bool = False,
        residual: bool = False,
        finish: Finish = Finish.PLAIN,
        norm: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.outputs, inputs, taps = weight.shape
        self.left, self.dilation = left, dilation
        if kernel_target().warpgroup_multiply:
            pack = pack_weight
        else:
            tile = WarpTile.for_shape(self.outputs, inputs, kernel_target())
            pack = pack_tiles
        self.shape = Shape(
            inputs=inputs,
            taps=taps,
            tile=tile,
            reach=reach,
            sources=sources,
            leaky=leaky,
            activated=activated,
            residual=residual,
            normalized=norm is not None,
            finish=finish,
        )
        bias = weight.new_zeros(self.outputs) if bias is None else bias
        if finish in (Finish.GATE, Finish.SAMPLE):
            # note (XXXXRT666): a block takes matching channels of both halves.
            order = torch.arange(self.outputs, device=weight.device)
            order = order.view(2, -1, tile.channels // 2).transpose(0, 1).flatten()
            weight, bias = weight[order], bias[order]
        else:
            pass
        self.weight = pack(weight, channels=tile.channels, ahead=tile.ahead)
        padding = self.weight.shape[0] * tile.channels - self.outputs
        self.bias = F.pad(bias, (0, padding)).to(torch.float16)[None]
        self.norm = self.bias[0] if norm is None else torch.cat(norm).to(torch.float16)
        self.launch = compile_convolution(self.shape)

    def __call__(
        self,
        sources: list[torch.Tensor],
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        rate: int = 1,
        residual: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
        kept: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        scale: float = 1.0,
        slope_in: float = 1.0,
        slope_out: float = 1.0,
    ) -> None:
        """Tensors are [rows, frames, channels] views, and a row holds lengths[row] * rate frames. extra is the conditioning of GATE or the noise of SAMPLE, kept receives the normalized input, and bias [rows, outputs] replaces the layer's."""
        self.launch(
            sources[0],
            sources[1 % len(sources)],
            sources[-1],
            out if residual is None else residual,
            out if extra is None else extra,
            out if kept is None else kept,
            out,
            self.weight,
            self.bias if bias is None else bias,
            self.norm,
            lengths,
            rate,
            self.left,
            self.dilation,
            kept is not None,
            scale,
            slope_in,
            slope_out,
            current_stream(),
        )


class ResidualPairs:
    """Consecutive pairs of a residual block, each a dilated and a plain convolution, in one launch."""

    def __init__(self, layers: list[nn.Conv1d], shape: PairShape) -> None:
        self.dilation = layers[0].dilation[0]
        channels, ahead = shape.sum_strips * STRIP_CHANNELS, shape.window.ahead
        pack = pack_tiles if isinstance(shape.window, WarpTile) else pack_weight
        self.weight = torch.cat(
            [pack(layer.weight, channels=channels, ahead=ahead) for layer in layers]
        )
        biases = torch.stack([layer.bias for layer in layers]).to(torch.float16)
        self.bias = F.pad(biases, (0, channels - shape.channels))
        self.launch = compile_pairs(shape)

    def __call__(
        self,
        state: torch.Tensor,
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        rate: int,
        slope: float,
    ) -> None:
        self.launch(
            state,
            out,
            self.weight,
            self.bias,
            lengths,
            rate,
            self.dilation,
            slope,
            current_stream(),
        )


class SeparatePair:
    """A dilated convolution and the one after it as two launches."""

    def __init__(self, layers: list[nn.Conv1d], reach: int) -> None:
        dilated, plain = layers
        tile = convolution_tile(dilated.out_channels, dilated.in_channels)
        self.dilated = Convolution(
            dilated.weight,
            dilated.bias,
            tile=tile,
            left=dilated.padding[0],
            dilation=dilated.dilation[0],
            reach=reach,
            leaky=True,
            activated=True,
        )
        self.plain = Convolution(
            plain.weight, plain.bias, tile=tile, left=plain.padding[0], residual=True
        )

    def __call__(
        self,
        state: torch.Tensor,
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        rate: int,
        slope: float,
    ) -> None:
        half = torch.empty_like(state)
        self.dilated([state], half, lengths, rate=rate, slope_in=slope, slope_out=slope)
        self.plain([half], out, lengths, rate=rate, residual=state)


def convolution_tile(outputs: int, inputs: int) -> Tile:
    """The fastest block of each shape in the released generators (H200)."""
    wide = 24 if outputs % 192 == 0 else 16
    if inputs >= 512:
        return Tile(groups=1, frame_tiles=1, channel_tiles=wide, ahead=4, ring=3)
    elif inputs >= 256 and outputs > inputs:
        return Tile(groups=2, frame_tiles=1, channel_tiles=wide, ahead=4, ring=3)
    elif inputs >= 256:
        return Tile(groups=1, frame_tiles=2, channel_tiles=16, ahead=6, ring=3)
    elif inputs >= 128:
        return Tile(
            groups=2,
            frame_tiles=1,
            channel_tiles=16 if outputs % 96 else 12,
            ahead=4,
            ring=3,
        )
    else:
        channel_tiles = outputs // STRIP_CHANNELS
        if inputs >= 64:
            return Tile(1, 2, channel_tiles=channel_tiles, ahead=4, ring=3)
        else:
            return Tile(2, 2, channel_tiles=channel_tiles, ahead=4, ring=3)


@dataclass(frozen=True)
class PairChoice:
    """The window of a fused residual block and the pairs it takes at once."""

    window: Window | WarpTile
    pairs: int = 1


def warp_window(channels: int, target: KernelTarget) -> WarpTile:
    """The window of a residual block of up to 255 channels on GPUs without wgmma: the fastest on a 5090, or on a 4090 without dependent launches."""
    if channels >= 192:
        return WarpTile(2, 6, frame_tiles=8, channel_tiles=2, ahead=3)
    elif channels >= 128:
        return WarpTile(4, 4, frame_tiles=4, channel_tiles=2, ahead=4)
    elif channels >= 96:
        return WarpTile(4, 3, frame_tiles=8, channel_tiles=2, ahead=3)
    elif channels >= 64 and target.dependent_launches:
        return WarpTile(4, 2, frame_tiles=4, channel_tiles=2, ahead=4)
    elif channels >= 64:
        return WarpTile(2, 2, frame_tiles=8, channel_tiles=2, ahead=3)
    elif channels >= 48:
        return WarpTile(4, 1, frame_tiles=4, channel_tiles=3, ahead=3)
    elif channels > UNIT_CHANNELS:
        return WarpTile(4, 1, frame_tiles=8, channel_tiles=2, ahead=3)
    else:
        return WarpTile(4, 1, frame_tiles=8, channel_tiles=1, ahead=4)


def fused_pairs(channels: int, taps: int) -> PairChoice | None:
    """The fastest choice on an H200. From 256 channels on, one convolution a launch is faster."""
    if channels >= 256:
        return None
    elif not kernel_target().warpgroup_multiply:
        return PairChoice(warp_window(channels, kernel_target()))
    elif channels >= 128:
        return PairChoice(Window(groups=2, frame_tiles=1, ahead=4, ring=3))
    elif channels >= 64:
        return PairChoice(Window(groups=2, frame_tiles=2, ahead=6, ring=3))
    elif channels >= 32:
        frame_tiles = 4 if taps > 3 else 2
        return PairChoice(Window(groups=2, frame_tiles=frame_tiles, ahead=9, ring=3))
    else:
        window = Window(groups=2, frame_tiles=4, ahead=6, ring=6, keep=True)
        if taps > 7:
            window = replace(window, ahead=9, ring=2)
        elif taps <= 3:
            window = replace(window, groups=1, ring=4)
        else:
            pass
        return PairChoice(window, pairs=3)


def split_every(length: int, count: int) -> list[slice]:
    """Runs of count items, the last with what is left. itertools.batched needs Python 3.12."""
    return [slice(first, first + count) for first in range(0, length, count)]


def residual_steps(layers: list[nn.Conv1d]) -> list[SeparatePair | ResidualPairs]:
    """The launches of a residual block, whose layers alternate between dilated and plain convolutions."""
    channels, taps = layers[0].out_channels, layers[0].kernel_size[0]
    choice = fused_pairs(channels, taps)
    reach = max(layer.dilation[0] for layer in layers)
    if choice is None:
        return [SeparatePair(layers[run], reach) for run in split_every(len(layers), 2)]
    else:
        steps = []
        for run in split_every(len(layers), 2 * choice.pairs):
            group = layers[run]
            dilations = tuple(layer.dilation[0] for layer in group)
            # note (XXXXRT666): blocks that take one pair share a kernel for all dilations.
            shape = PairShape(
                channels=channels,
                taps=taps,
                window=choice.window,
                reach=reach if choice.pairs == 1 else dilations[0],
                later=dilations[1:],
            )
            steps.append(ResidualPairs(group, shape))
        return steps


def upsampling_weight(layer: nn.ConvTranspose1d) -> tuple[torch.Tensor, int]:
    """A transposed convolution as an ordinary one whose outputs are the stride new frames of each input frame: its weight [stride * outputs, inputs, taps] and the frames it reads before the current one."""
    weight = layer.weight  # [inputs, outputs, kernel]
    inputs, outputs, size = weight.shape
    stride, padding = layer.stride[0], layer.padding[0]
    last, first = (size - 1 - padding) // stride, -((stride - 1 + padding) // stride)
    result = weight.new_zeros(stride, outputs, inputs, last - first + 1)
    for phase in range(stride):
        for tap in range(last - first + 1):
            position = stride * (last - tap) + phase + padding
            if 0 <= position < size:
                result[phase, :, :, tap] = weight[:, :, position].T
            else:
                pass
    return result.flatten(0, 1), last


class UpsamplingStage:
    """An upsampling convolution over the mean of the blocks before it, then the residual blocks that share its output."""

    def __init__(
        self,
        upsample: nn.ConvTranspose1d,
        blocks: list[list[nn.Conv1d]],
        sources: int,
    ) -> None:
        weight, left = upsampling_weight(upsample)
        self.stride = upsample.stride[0]
        self.upsample = Convolution(
            weight,
            None if upsample.bias is None else upsample.bias.repeat(self.stride),
            tile=convolution_tile(*weight.shape[:2]),
            left=left,
            sources=sources,
            leaky=True,
        )
        self.scale = 1 / sources
        self.blocks = [residual_steps(block) for block in blocks]

    def __call__(
        self,
        sources: list[torch.Tensor],
        lengths: torch.Tensor,
        *,
        rate: int,
        slope: float,
    ) -> list[torch.Tensor]:
        rows, frames, _ = sources[0].shape
        wide = sources[0].new_empty(rows, frames, self.upsample.outputs)
        self.upsample(
            sources, wide, lengths, rate=rate, scale=self.scale, slope_in=slope
        )
        hidden = wide.view(rows, frames * self.stride, -1)
        outputs = []
        for steps in self.blocks:
            state = hidden
            for step in steps:
                following = torch.empty_like(hidden)
                step(state, following, lengths, rate=rate * self.stride, slope=slope)
                state = following
            outputs.append(state)
        return outputs


class WaveformChain:
    """The generator as launches that only pass on residual states and activated half steps. Each upsampling is followed by RESIDUAL_BRANCHES residual blocks, given as their layers in order."""

    def __init__(
        self,
        pre: nn.Conv1d,
        upsamples: list[nn.ConvTranspose1d],
        blocks: list[list[nn.Conv1d]],
        post: nn.Conv1d,
        *,
        slope: float,
        final_slope: float,
    ) -> None:
        self.slope, self.final_slope = slope, final_slope
        self.pre = Convolution(
            F.pad(pre.weight, (0, 0, 0, -pre.in_channels % STRIP_CHANNELS)),
            pre.bias,
            tile=Tile(
                groups=1,
                frame_tiles=1,
                channel_tiles=16 if pre.out_channels % 96 else 12,
                ahead=4,
                ring=3,
            ),
            left=pre.padding[0],
        )
        self.stages = [
            UpsamplingStage(
                upsample, blocks[run], sources=RESIDUAL_BRANCHES if index else 1
            )
            for index, (upsample, run) in enumerate(
                zip(upsamples, split_every(len(blocks), RESIDUAL_BRANCHES), strict=True)
            )
        ]
        self.post = Convolution(
            post.weight,
            post.bias,
            tile=Tile(groups=2, frame_tiles=2, channel_tiles=1, ahead=4, ring=3),
            left=post.padding[0],
            sources=RESIDUAL_BRANCHES,
            leaky=True,
            finish=Finish.WAVE,
        )

    def __call__(
        self,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Latent [rows, frames, channels] and timbre bias [rows, channels, 1] to waveform [rows, 1, samples]; nothing is written past lengths [rows]."""
        rows, frames, _ = latent.shape
        hidden = latent.new_empty(rows, frames, self.pre.outputs)
        if timbre_bias is None:
            bias = self.pre.bias
        else:
            bias = self.pre.bias[:, : self.pre.outputs] + timbre_bias[:, :, 0]
        self.pre([latent], hidden, lengths, bias=bias)
        sources, rate = [hidden], 1
        for stage in self.stages:
            sources = stage(sources, lengths, rate=rate, slope=self.slope)
            rate *= stage.stride
        waveform = latent.new_empty(rows, frames * rate, 1)
        self.post(
            sources,
            waveform,
            lengths,
            rate=rate,
            scale=1 / RESIDUAL_BRANCHES,
            slope_in=self.final_slope,
        )
        return waveform.transpose(1, 2)
