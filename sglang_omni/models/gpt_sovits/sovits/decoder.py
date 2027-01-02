# SPDX-License-Identifier: Apache-2.0
"""Latent decoder: inverse coupling flow from the prior sample, then the HiFi-GAN generator."""

from __future__ import annotations

from itertools import product
from math import prod

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    RESIDUAL_BRANCHES,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.sovits.waveform import (
    WaveformGraph,
    fused_conv_post_tanh,
    fused_residual_block,
    mask_and_activate,
    pack_conv_post_weight,
    pack_narrow_weight,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.channels_last_conv import (
    channels_last_conv1d,
    channels_last_conv_transpose1d,
    channels_last_weight,
)

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.generator import WaveformChain
else:
    pass

FLOW_COUNT = 4
FLOW_KERNEL_SIZE = 5
FLOW_WAVENET_LAYERS = 4
GENERATOR_LEAKY_SLOPE = 0.1
GENERATOR_FINAL_LEAKY_SLOPE = 0.01
GENERATOR_EDGE_KERNEL_SIZE = 7
# note (XXXXRT666): 16 latent frames are 0.32 s at 32 kHz; every length in a bucket shares the cuDNN plans of the channels-last generator
GENERATOR_FRAME_BUCKET = 16
# note (XXXXRT666): Bound the graph pool to the small V2 batches with high host launch cost.
MAX_WAVEFORM_GRAPH_ROWS = 8
CHAIN_ROW_CAPACITIES = (1, 2, 4, 8, 16)


def padded_lengths(lengths: list[int], device: torch.device) -> torch.Tensor | None:
    """Only a padded batch needs device-side lengths for masking."""
    if min(lengths) == max(lengths):
        return None
    else:
        return torch.tensor(lengths, device="cpu", dtype=torch.int32).to(
            device, non_blocking=True
        )


def frame_mask(frame_lengths: torch.Tensor | None, width: int) -> torch.Tensor | None:
    """Valid positions [batch, 1, width], or None for a dense batch."""
    if frame_lengths is None:
        return None
    else:
        return (
            torch.arange(width, device=frame_lengths.device)
            < frame_lengths[:, None, None]
        )


def mask_padding(
    hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
) -> torch.Tensor:
    return hidden_states if valid_mask is None else hidden_states * valid_mask


class WaveNet(nn.Module):
    """Non-causal gated convolution stack conditioned on the timbre vector."""

    def __init__(
        self, *, hidden_channels: int, timbre_channels: int, layer_count: int
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.layer_count = layer_count
        self.cond_layer = nn.Conv1d(
            timbre_channels, 2 * hidden_channels * layer_count, 1
        )
        self.in_layers = nn.ModuleList(
            nn.Conv1d(
                hidden_channels,
                2 * hidden_channels,
                FLOW_KERNEL_SIZE,
                padding=FLOW_KERNEL_SIZE // 2,
            )
            for _ in range(layer_count)
        )
        self.res_skip_layers = nn.ModuleList(
            nn.Conv1d(
                hidden_channels,
                (2 * hidden_channels if index < layer_count - 1 else hidden_channels),
                1,
            )
            for index in range(layer_count)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        channels = self.hidden_channels
        output = torch.zeros_like(hidden_states)
        for index, (in_layer, res_skip_layer) in enumerate(
            zip(self.in_layers, self.res_skip_layers)
        ):
            gate_input = (
                in_layer(mask_padding(hidden_states, valid_mask))
                + conditioning[:, 2 * channels * index : 2 * channels * (index + 1)]
            )
            activations = torch.tanh(gate_input[:, :channels]) * torch.sigmoid(
                gate_input[:, channels:]
            )
            residual_and_skip = res_skip_layer(activations)
            if index < self.layer_count - 1:
                hidden_states = hidden_states + residual_and_skip[:, :channels]
                output = output + residual_and_skip[:, channels:]
            else:
                output = output + residual_and_skip
        return output


class ResidualCouplingLayer(nn.Module):
    """Mean-only coupling; the inverse shifts the second channel half by a function of the first."""

    def __init__(
        self, *, channels: int, hidden_channels: int, timbre_channels: int
    ) -> None:
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WaveNet(
            hidden_channels=hidden_channels,
            timbre_channels=timbre_channels,
            layer_count=FLOW_WAVENET_LAYERS,
        )
        self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)

    def forward(
        self,
        latent: torch.Tensor,
        conditioning: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        first_half, second_half = torch.split(latent, self.half_channels, dim=1)
        shift = self.post(self.enc(self.pre(first_half), conditioning, valid_mask))
        return torch.cat([first_half, second_half - shift], dim=1)


class ResidualCouplingBlock(nn.Module):
    """Inverse of the trained flow: channel flip then coupling, in reverse order."""

    def __init__(
        self, *, channels: int, hidden_channels: int, timbre_channels: int
    ) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(FLOW_COUNT):
            self.flows.append(
                ResidualCouplingLayer(
                    channels=channels,
                    hidden_channels=hidden_channels,
                    timbre_channels=timbre_channels,
                )
            )
            # note (XXXXRT666): identity slot for the parameter-free channel flip, keeping checkpoint indices
            self.flows.append(nn.Identity())

    def condition(self, timbre: torch.Tensor) -> torch.Tensor:
        """One projection per coupling, computed before voices are batched."""
        return torch.stack(
            [coupling.enc.cond_layer(timbre) for coupling in reversed(self.flows[::2])],
            dim=1,
        )

    def forward(
        self,
        latent: torch.Tensor,
        conditioning: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        for coupling, bias in zip(
            reversed(self.flows[::2]), conditioning.unbind(1), strict=True
        ):
            latent = coupling(torch.flip(latent, [1]), bias, valid_mask)
        return latent


class ResidualBlock(nn.Module):
    """Three dilated convolution pairs with leaky-ReLU pre-activations and residuals."""

    def __init__(self, channels: int, kernel_size: int, dilations: list[int]) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
                padding=dilation * (kernel_size - 1) // 2,
            )
            for dilation in dilations
        )
        self.convs2 = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2)
            for _ in dilations
        )
        self.packed_narrow_weights: dict[int, torch.Tensor | None] = {}

    def ordered_layers(self) -> list[nn.Conv1d]:
        """The convolutions in the order they run, each dilated one before its plain one."""
        return [
            layer
            for pair in zip(self.convs1, self.convs2, strict=True)
            for layer in pair
        ]

    def pack_narrow_weights(self) -> None:
        self.packed_narrow_weights = {
            id(convolution): pack_narrow_weight(convolution)
            for convolution in (*self.convs1, *self.convs2)
        }

    def forward(
        self, hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        for dilated_convolution, convolution in zip(self.convs1, self.convs2):
            update = dilated_convolution(
                F.leaky_relu(hidden_states, GENERATOR_LEAKY_SLOPE)
            )
            update = convolution(
                F.leaky_relu(mask_padding(update, valid_mask), GENERATOR_LEAKY_SLOPE)
            )
            if valid_mask is not None and valid_mask.dtype == update.dtype:
                hidden_states = torch.addcmul(hidden_states, update, valid_mask)
            else:
                hidden_states = mask_padding(update, valid_mask) + hidden_states
        return hidden_states

    def forward_channels_last(
        self,
        hidden_states: torch.Tensor,
        valid_mask: torch.Tensor | None,
        activated_input: torch.Tensor | None,
        accumulated: torch.Tensor | None = None,
        *,
        valid_lengths: torch.Tensor | None = None,
        output_scale: float = 1.0,
        output_leaky_slope: float = 0.0,
    ) -> torch.Tensor:
        """Residual block over [batch, frames, channels] with a [batch, frames, 1] mask or [batch] valid lengths."""
        if activated_input is not None:
            return fused_residual_block(
                hidden_states,
                activated_input,
                valid_mask,
                self.convs1,
                self.convs2,
                GENERATOR_LEAKY_SLOPE,
                accumulated,
                valid_lengths=valid_lengths,
                packed_weights=self.packed_narrow_weights or None,
                output_scale=output_scale,
                output_leaky_slope=output_leaky_slope,
            )
        else:
            pass
        assert valid_mask is not None
        frames = hidden_states.shape[1]
        for dilated_convolution, convolution in zip(self.convs1, self.convs2):
            update = hidden_states
            for layer in (dilated_convolution, convolution):
                activated = F.leaky_relu(update, GENERATOR_LEAKY_SLOPE)
                padding = layer.padding[0]
                dilation = layer.dilation[0]
                if dilation == 1:
                    update = (
                        F.conv2d(
                            activated.transpose(1, 2).unsqueeze(2),
                            layer.weight.unsqueeze(2),
                            layer.bias,
                            padding=(0, padding),
                        )
                        .squeeze(2)
                        .transpose(1, 2)
                    )
                else:
                    # note (XXXXRT666): the dilated conv runs over the input's dilation phases, so its rows are padded to a multiple of the dilation
                    end_padding = padding + (-(frames + 2 * padding)) % dilation
                    update = channels_last_conv1d(
                        F.pad(activated, (0, 0, padding, end_padding)),
                        layer,
                        layer.weight,
                        layer.bias,
                        frames,
                    )
                if layer is dilated_convolution:
                    # note (XXXXRT666): zero rows past the end stand in for the conv's zero padding, which the bias would otherwise fill
                    update = update * valid_mask
                else:
                    pass
            hidden_states = torch.addcmul(hidden_states, update, valid_mask)
        return hidden_states if accumulated is None else accumulated + hidden_states


class Generator(nn.Module):
    """HiFi-GAN generator: latent [batch, channels, frames] to waveform [batch, 1, samples].

    timbre_channels 0 builds an unconditioned generator, as the V5 mel vocoder is.
    """

    def __init__(
        self,
        *,
        initial_channels: int,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        timbre_channels: int,
        has_output_bias: bool,
    ) -> None:
        super().__init__()
        self.blocks_per_upsample = len(resblock_kernel_sizes)
        self.conv_pre = nn.Conv1d(
            initial_channels,
            upsample_initial_channel,
            GENERATOR_EDGE_KERNEL_SIZE,
            padding=GENERATOR_EDGE_KERNEL_SIZE // 2,
        )
        self.cond: nn.Conv1d | None = (
            nn.Conv1d(timbre_channels, upsample_initial_channel, 1)
            if timbre_channels > 0
            else None
        )
        self.ups = nn.ModuleList(
            nn.ConvTranspose1d(
                upsample_initial_channel // (2**index),
                upsample_initial_channel // (2 ** (index + 1)),
                kernel_size,
                rate,
                padding=(kernel_size - rate) // 2,
            )
            for index, (rate, kernel_size) in enumerate(
                zip(upsample_rates, upsample_kernel_sizes)
            )
        )
        self.resblocks = nn.ModuleList(
            ResidualBlock(
                upsample_initial_channel // (2 ** (index + 1)), kernel_size, dilations
            )
            for index in range(len(upsample_rates))
            for kernel_size, dilations in zip(
                resblock_kernel_sizes, resblock_dilation_sizes
            )
        )
        self.conv_post = nn.Conv1d(
            upsample_initial_channel // (2 ** len(upsample_rates)),
            1,
            GENERATOR_EDGE_KERNEL_SIZE,
            padding=GENERATOR_EDGE_KERNEL_SIZE // 2,
            bias=has_output_bias,
        )
        self.uses_channels_last = False
        self.fuse_activations = False
        self.packed_conv_post_weight: torch.Tensor | None = None
        # note (XXXXRT666): the graphs read the packed weights of the chain, so it has to outlive them.
        self.waveform_chain: WaveformChain | None = None
        self.waveform_graphs: list[WaveformGraph] = []

    def use_channels_last(self) -> None:
        """Runs the upsampling and residual convs over [batch, samples, channels] activations from here on: cuDNN's NHWC engines without a layout transpose around every conv."""
        for upsample in self.ups:
            upsample.weight.data = channels_last_weight(upsample)
        for block in self.resblocks:
            for convolution in (*block.convs1, *block.convs2):
                convolution.weight.data = channels_last_weight(convolution)
            block.pack_narrow_weights()
        self.conv_post.weight.data = channels_last_weight(self.conv_post)
        self.packed_conv_post_weight = pack_conv_post_weight(self.conv_post)
        self.uses_channels_last = True

    @torch.no_grad()
    def capture_waveforms(
        self, frame_capacities: tuple[int, ...], *, max_batch_size: int = 1
    ) -> None:
        """Share a graph pool across short waveforms of up to max_batch_size rows, in ascending capacity."""
        device = self.conv_pre.weight.device
        self.fuse_activations = all(
            block.convs1[0].dilation[0] == 1 for block in self.resblocks
        )
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        stream.wait_stream(torch.cuda.current_stream(device))
        # note (XXXXRT666): Capture the largest activations first so smaller shapes reuse their blocks in the shared pool.
        if (
            supports_cute_dsl(device)
            and self.conv_pre.weight.dtype == torch.float16
            and self.blocks_per_upsample == RESIDUAL_BRANCHES
        ):
            chain = WaveformChain(
                self.conv_pre,
                list(self.ups),
                [block.ordered_layers() for block in self.resblocks],
                self.conv_post,
                slope=GENERATOR_LEAKY_SLOPE,
                final_slope=GENERATOR_FINAL_LEAKY_SLOPE,
            )
            # note (XXXXRT666): the kernels return at once for rows of length zero, so a graph can have a few unused rows.
            rows = [rows for rows in CHAIN_ROW_CAPACITIES if rows < 2 * max_batch_size]
            shapes = sorted(product(rows, frame_capacities), key=prod, reverse=True)
            self.waveform_graphs = [
                self.capture_chain(chain, *shape, stream, pool) for shape in shapes
            ]
            self.waveform_chain = chain
        else:
            rows = range(1, min(max_batch_size, MAX_WAVEFORM_GRAPH_ROWS) + 1)
            shapes = sorted(product(rows, frame_capacities), key=prod, reverse=True)
            self.waveform_graphs = [
                self.capture_waveform(*shape, stream, pool) for shape in shapes
            ]
        self.waveform_graphs.sort(
            key=lambda graph: (graph.latent.shape[0], graph.latent.shape[2])
        )

    def blank_timbre_bias(self, rows: int) -> torch.Tensor | None:
        weight = self.conv_pre.weight
        return None if self.cond is None else weight.new_zeros(rows, len(weight), 1)

    def capture_chain(
        self,
        chain: WaveformChain,
        rows: int,
        frames: int,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> WaveformGraph:
        weight = self.conv_pre.weight
        # note (XXXXRT666): the kernels read [rows, frames, channels].
        hidden_states = weight.new_zeros(rows, frames, chain.pre.shape.inputs)
        bias = self.blank_timbre_bias(rows)
        lengths = torch.zeros(rows, dtype=torch.int32, device=weight.device)
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.stream(stream),
            torch.cuda.graph(
                graph, stream=stream, pool=pool, capture_error_mode="thread_local"
            ),
        ):
            waveform = chain(hidden_states, bias, lengths)
        return WaveformGraph(
            graph=graph,
            latent=hidden_states.transpose(1, 2),
            timbre_bias=bias,
            lengths=lengths,
            waveform=waveform,
        )

    def launch_chain(
        self,
        chain: WaveformChain,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        frame_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        """The kernels of the graphs, launched one by one for a shape that no graph holds."""
        rows, channels, frames = latent.shape
        weight = self.conv_pre.weight
        hidden_states = weight.new_zeros(rows, frames, chain.pre.shape.inputs)
        hidden_states[:, :, :channels] = latent.transpose(1, 2)
        if frame_lengths is None:
            frame_lengths = torch.full(
                (rows,), frames, dtype=torch.int32, device=weight.device
            )
        else:
            pass
        return chain(hidden_states, timbre_bias, frame_lengths)

    def capture_waveform(
        self,
        rows: int,
        frames: int,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> WaveformGraph:
        weight = self.conv_pre.weight
        latent = weight.new_zeros(rows, self.conv_pre.in_channels, frames)
        bias = self.blank_timbre_bias(rows)
        lengths = torch.full((rows,), frames, dtype=torch.int32, device=weight.device)
        with torch.cuda.stream(stream):
            self.forward_channels_last(latent, bias, None, frame_lengths=lengths)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=stream, pool=pool, capture_error_mode="thread_local"
            ):
                # note (XXXXRT666): The inverse flow can leave nonzero padding inside a shorter row. Mask it before the first convolution.
                valid_mask = frame_mask(lengths, frames) if rows > 1 else None
                waveform = self.forward_channels_last(
                    mask_padding(latent, valid_mask),
                    bias,
                    valid_mask,
                    frame_lengths=lengths,
                )
        return WaveformGraph(
            graph=graph,
            latent=latent,
            timbre_bias=bias,
            lengths=lengths,
            waveform=waveform,
        )

    def forward(
        self,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        frame_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cond is not None:
            assert (
                timbre_bias is not None
            ), "a conditioned generator needs a timbre bias"
        else:
            assert (
                timbre_bias is None
            ), "an unconditioned generator takes no timbre bias"
        # note (XXXXRT666): keep very short clipped tails on their native convolution shape.
        if latent.shape[-1] >= 2 * GENERATOR_FRAME_BUCKET and (
            latent.shape[0] > 1 or frame_lengths is None
        ):
            for graph in self.waveform_graphs:
                rows, _, frames = graph.latent.shape
                if latent.shape[0] <= rows and latent.shape[-1] <= frames:
                    return graph.replay(latent, timbre_bias, frame_lengths)
                else:
                    pass
        else:
            pass
        if self.waveform_chain is not None:
            return self.launch_chain(
                self.waveform_chain, latent, timbre_bias, frame_lengths
            )
        else:
            pass
        valid_mask = frame_mask(frame_lengths, latent.shape[-1])
        latent = mask_padding(latent.to(self.conv_pre.weight.dtype), valid_mask)
        if self.uses_channels_last:
            return self.forward_channels_last(
                latent, timbre_bias, valid_mask, frame_lengths=frame_lengths
            )
        elif valid_mask is not None and latent.is_cuda and torch.version.hip is None:
            # note (XXXXRT666): reuse one floating mask across all residual convolutions and combine masking with the residual add.
            valid_mask = valid_mask.to(latent.dtype)
        else:
            pass
        hidden_states = self.conv_pre(latent)
        if timbre_bias is not None:
            hidden_states = hidden_states + timbre_bias
        else:
            pass
        hidden_states = mask_padding(hidden_states, valid_mask)
        for index, upsample in enumerate(self.ups):
            hidden_states = upsample(F.leaky_relu(hidden_states, GENERATOR_LEAKY_SLOPE))
            if valid_mask is not None:
                valid_mask = valid_mask.repeat_interleave(upsample.stride[0], dim=-1)
                hidden_states = hidden_states * valid_mask
            else:
                pass
            first_block_index = index * self.blocks_per_upsample
            blocks = self.resblocks[
                first_block_index : first_block_index + self.blocks_per_upsample
            ]
            summed = blocks[0](hidden_states, valid_mask)
            for block in blocks[1:]:
                summed = summed + block(hidden_states, valid_mask)
            hidden_states = summed / self.blocks_per_upsample
        # note (XXXXRT666): the last activation uses the default 0.01 slope, as trained
        waveform = torch.tanh(self.conv_post(F.leaky_relu(hidden_states)))
        return mask_padding(waveform, valid_mask)

    def forward_channels_last(
        self,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        *,
        frame_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """forward over [batch, samples, channels] activations, with the latent zero padded to whole buckets of frames so cuDNN builds its plans once per bucket rather than once per length."""
        batch, _, frames = latent.shape
        bucket_padding = (-frames) % GENERATOR_FRAME_BUCKET
        hidden_states = self.conv_pre(F.pad(latent, (0, bucket_padding)))
        if timbre_bias is not None:
            hidden_states = hidden_states + timbre_bias
        else:
            pass
        if self.fuse_activations and latent.is_cuda and current_platform.is_cuda():
            valid_lengths = (
                frame_lengths
                if frame_lengths is not None
                else torch.full(
                    (batch,), frames, dtype=torch.int32, device=latent.device
                )
            )
            hidden_states = hidden_states.transpose(1, 2).contiguous()
            hidden_states = mask_and_activate(
                hidden_states, valid_lengths, GENERATOR_LEAKY_SLOPE
            )
            valid_frames = frames
            upsample_count = len(self.ups)
            output_scale = 1.0 / self.blocks_per_upsample
            for index, upsample in enumerate(self.ups):
                hidden_states = hidden_states.to(upsample.weight.dtype)
                hidden_states = channels_last_conv_transpose1d(
                    hidden_states,
                    upsample,
                    upsample.weight,
                    upsample.bias,
                )
                valid_frames *= upsample.stride[0]
                valid_lengths = valid_lengths * upsample.stride[0]
                activated_input = mask_and_activate(
                    hidden_states, valid_lengths, GENERATOR_LEAKY_SLOPE
                )
                first_block_index = index * self.blocks_per_upsample
                blocks = self.resblocks[
                    first_block_index : first_block_index + self.blocks_per_upsample
                ]
                stage_slope = (
                    GENERATOR_LEAKY_SLOPE
                    if index + 1 < upsample_count
                    else GENERATOR_FINAL_LEAKY_SLOPE
                )
                if len(blocks) == 1:
                    summed = blocks[0].forward_channels_last(
                        hidden_states,
                        None,
                        activated_input,
                        valid_lengths=valid_lengths,
                        output_scale=output_scale,
                        output_leaky_slope=stage_slope,
                    )
                else:
                    summed = blocks[0].forward_channels_last(
                        hidden_states,
                        None,
                        activated_input,
                        valid_lengths=valid_lengths,
                    )
                    for block_offset, block in enumerate(blocks[1:], start=1):
                        is_last_block = block_offset + 1 == len(blocks)
                        summed = block.forward_channels_last(
                            hidden_states,
                            None,
                            activated_input,
                            summed,
                            valid_lengths=valid_lengths,
                            output_scale=output_scale if is_last_block else 1.0,
                            output_leaky_slope=stage_slope if is_last_block else 0.0,
                        )
                hidden_states = summed
            return fused_conv_post_tanh(
                hidden_states,
                self.conv_post,
                self.packed_conv_post_weight,
                valid_lengths,
                valid_frames,
            )
        else:
            pass
        # note (XXXXRT666): rows past the end stay zero, as each conv's zero padding would be, so the padding leaves the waveform unchanged
        if valid_mask is None:
            hidden_states[:, :, frames:] = 0
        else:
            valid_mask = F.pad(valid_mask.to(hidden_states.dtype), (0, bucket_padding))
            hidden_states = hidden_states * valid_mask
            valid_mask = valid_mask.transpose(1, 2)
        hidden_states = hidden_states.transpose(1, 2)
        valid_frames = frames
        for index, upsample in enumerate(self.ups):
            hidden_states = hidden_states.to(upsample.weight.dtype)
            if valid_mask is not None:
                valid_mask = valid_mask.to(upsample.weight.dtype)
            else:
                pass
            hidden_states = channels_last_conv_transpose1d(
                F.leaky_relu(hidden_states, GENERATOR_LEAKY_SLOPE).contiguous(),
                upsample,
                upsample.weight,
                upsample.bias,
            )
            valid_frames *= upsample.stride[0]
            if valid_mask is None:
                hidden_states[:, valid_frames:] = 0
                block_mask = hidden_states.new_ones(1, hidden_states.shape[1], 1)
                block_mask[:, valid_frames:] = 0
            else:
                valid_mask = valid_mask.repeat_interleave(upsample.stride[0], dim=1)
                hidden_states = hidden_states * valid_mask
                block_mask = valid_mask
            first_block_index = index * self.blocks_per_upsample
            blocks = self.resblocks[
                first_block_index : first_block_index + self.blocks_per_upsample
            ]
            activated_input = (
                F.leaky_relu(hidden_states, GENERATOR_LEAKY_SLOPE)
                if self.fuse_activations
                else None
            )
            summed = blocks[0].forward_channels_last(
                hidden_states, block_mask, activated_input
            )
            for block in blocks[1:]:
                # note (XXXXRT666): the final residual convolution updates the partial sum before its full-rate output would have to be stored and read again.
                summed = block.forward_channels_last(
                    hidden_states, block_mask, activated_input, summed
                )
            hidden_states = summed / self.blocks_per_upsample
        # note (XXXXRT666): keep the last full-rate activation channels-last through the single-channel projection.
        waveform = (
            F.conv2d(
                F.leaky_relu(hidden_states).transpose(1, 2).unsqueeze(2),
                self.conv_post.weight.unsqueeze(2),
                self.conv_post.bias,
                padding=(0, self.conv_post.padding[0]),
            )
            .squeeze(2)
            .tanh()
        )
        if valid_mask is not None:
            waveform = waveform * valid_mask.transpose(1, 2)
        else:
            pass
        return waveform[:, :, :valid_frames]
