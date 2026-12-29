# SPDX-License-Identifier: Apache-2.0
"""The DACVAE audio codec of Irodori-TTS: 48 kHz mono waveforms to 32-dim latents at 25 frames per second and back.

Inference only. Weight norm is folded at load time and the codec's own watermark branch is left out, as Irodori-TTS was trained without it. A fast-decoder weights file holds the same encoder without the DACVAE decoder, and loads as an encoder-only codec.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from sglang_omni.models.irodori_tts.fast_decoder import FAST_DECODER_FORMAT
from sglang_omni.models.irodori_tts.kernels import (
    channels_last_snake_,
    channels_last_sum_snake_,
    snake,
)

CODEC_WEIGHTS_FILE = "weights.pth"
FRAMES_PER_SECOND = 25
# note (XXXXRT666): reference audio is loudness-normalized to -16 LUFS before encoding, as in training
REFERENCE_LOUDNESS_DB = -16.0
# note (XXXXRT666): BS.1770 gates 400 ms blocks, so torchaudio refuses shorter clips; the original (audiotools) measures a clip under half a second zero-padded to half a second
LOUDNESS_MIN_SECONDS = 0.5
TAIL_WINDOW_FRAMES = 20
# note (XXXXRT666): cuDNN builds its plans again for every decoder length (about 15 ms in bfloat16 on an H200, against 2.7 ms to decode a length it has seen), so a clip decodes zero-padded to a multiple of this many frames and is cut back; the padding changes the kept audio far less than bfloat16 does
DECODE_FRAME_MULTIPLE = 16
TAIL_STD_THRESHOLD = 0.05
TAIL_MEAN_THRESHOLD = 0.1


class ClipDecoder(Protocol):
    """Decodes clips' latents (frames, latent_dim) to float32 audio (frames * hop_length,) at sample_rate."""

    sample_rate: int
    hop_length: int
    latent_dim: int

    def decode_clip(self, latents: torch.Tensor) -> torch.Tensor: ...

    def decode_clips(self, clips: list[torch.Tensor]) -> list[torch.Tensor]: ...


def read_codec_file(weights_file: Path) -> dict[str, object]:
    checkpoint = torch.load(
        weights_file, map_location="cpu", weights_only=True, mmap=True
    )
    assert isinstance(checkpoint, dict)
    return checkpoint


def is_fast_decoder_file(checkpoint: Mapping[str, object]) -> bool:
    return checkpoint.get("format") == FAST_DECODER_FORMAT


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return snake(hidden_states, self.alpha)


def same_padding_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Conv1d:
    return nn.Conv1d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        dilation=dilation,
        padding=(kernel_size - stride) * dilation // 2,
    )


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            Snake(channels),
            same_padding_conv(channels, channels, 7, dilation=dilation),
            Snake(channels),
            same_padding_conv(channels, channels, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.block(hidden_states)


class EncoderBlock(nn.Module):
    def __init__(self, channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(channels // 2, 1),
            ResidualUnit(channels // 2, 3),
            ResidualUnit(channels // 2, 9),
            Snake(channels // 2),
            same_padding_conv(channels // 2, channels, 2 * stride, stride=stride),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.block(hidden_states)


class DecoderBlock(nn.Module):
    """Upsampling block; module indices follow the checkpoint, whose other indices belong to the unused watermark path."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.ModuleDict(
            {
                "0": Snake(in_channels),
                "1": nn.ConvTranspose1d(
                    in_channels,
                    out_channels,
                    2 * stride,
                    stride=stride,
                    padding=(stride + 1) // 2,
                    output_padding=stride % 2,
                ),
                "4": ResidualUnit(out_channels, 1),
                "5": ResidualUnit(out_channels, 3),
                "8": ResidualUnit(out_channels, 9),
            }
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.block.values():
            hidden_states = module(hidden_states)
        return hidden_states


@dataclass(frozen=True)
class ChannelsLastConv:
    """A decoder convolution run as a 2-D convolution over (B, C, T, 1) channels-last states, without its bias.

    Its weight shares storage with the module's, laid out channels-last once.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    stride: int
    padding: int
    dilation: int
    output_padding: int
    transposed: bool

    @classmethod
    def of(cls, conv: nn.Conv1d | nn.ConvTranspose1d) -> ChannelsLastConv:
        # note (XXXXRT666): time runs along the height; along the width, cuDNN picked a direct kernel 700x slower for some bf16 dilated convolutions on H200 (192 channels, dilation 9)
        weight = conv.weight.detach().unsqueeze(3)
        weight = weight.contiguous(memory_format=torch.channels_last)
        conv.weight.data = weight.squeeze(3)
        return cls(
            weight=weight,
            bias=conv.bias.detach(),
            stride=conv.stride[0],
            padding=conv.padding[0],
            dilation=conv.dilation[0],
            output_padding=(
                conv.output_padding[0] if isinstance(conv, nn.ConvTranspose1d) else 0
            ),
            transposed=isinstance(conv, nn.ConvTranspose1d),
        )

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        """(B, T', C_out) convolution of (B, T, C_in) states, without the bias."""
        batch_size, length, channels = states.shape
        planar = states.view(batch_size, length, 1, channels).permute(0, 3, 1, 2)
        if self.transposed:
            output = F.conv_transpose2d(
                planar,
                self.weight,
                None,
                (self.stride, 1),
                (self.padding, 0),
                (self.output_padding, 0),
                1,
                (self.dilation, 1),
            )
        else:
            output = F.conv2d(
                planar,
                self.weight,
                None,
                (self.stride, 1),
                (self.padding, 0),
                (self.dilation, 1),
            )
        return output.permute(0, 2, 3, 1).reshape(batch_size, -1, output.shape[1])


@dataclass(frozen=True)
class ChannelsLastResidualUnit:
    input_alpha: torch.Tensor
    dilated: ChannelsLastConv
    middle_alpha: torch.Tensor
    pointwise: ChannelsLastConv


@dataclass(frozen=True)
class ChannelsLastDecoderBlock:
    alpha: torch.Tensor
    upsample: ChannelsLastConv
    units: tuple[ChannelsLastResidualUnit, ...]


def snake_alpha(module: nn.Module) -> torch.Tensor:
    assert isinstance(module, Snake)
    return module.alpha.detach().flatten()


def residual_unit(module: nn.Module) -> ChannelsLastResidualUnit:
    assert isinstance(module, ResidualUnit)
    input_snake, dilated, middle_snake, pointwise = module.block
    return ChannelsLastResidualUnit(
        input_alpha=snake_alpha(input_snake),
        dilated=ChannelsLastConv.of(dilated),
        middle_alpha=snake_alpha(middle_snake),
        pointwise=ChannelsLastConv.of(pointwise),
    )


class ChannelsLastDecoder:
    """The codec decoder over (B, T, C) states.

    cuDNN runs NHWC kernels for these convolutions and wrapped each NCHW call in layout conversions; here the states stay channels-last, and each convolution's bias and each residual add are folded into the Snake that follows.
    """

    def __init__(self, codec: DACVAECodec) -> None:
        layers = list(codec.decoder.model)
        output_snake, output_conv, _ = codec.decoder.wm_model.encoder_block.pre
        self.device = codec.quantizer.out_proj.weight.device
        self.dtype = codec.dtype
        self.input_proj = ChannelsLastConv.of(codec.quantizer.out_proj)
        self.input_conv = ChannelsLastConv.of(layers[0])
        self.blocks = []
        for layer in layers[1:]:
            assert isinstance(layer, DecoderBlock)
            modules = layer.block
            self.blocks.append(
                ChannelsLastDecoderBlock(
                    alpha=snake_alpha(modules["0"]),
                    upsample=ChannelsLastConv.of(modules["1"]),
                    units=tuple(residual_unit(modules[key]) for key in ("4", "5", "8")),
                )
            )
        self.output_alpha = snake_alpha(output_snake)
        self.output_conv = ChannelsLastConv.of(output_conv)

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        """Waveforms (B, frames * hop_length) in float32 of (B, frames, latent_dim) latents."""
        # note (XXXXRT666): each convolution output is left without its bias, which the next Snake adds in place; no name keeps a spent activation alive, so a residual unit holds at most three, as the module path does
        states = self.input_proj(latents.to(self.dtype)).add_(self.input_proj.bias)
        states = self.input_conv(states)
        bias = self.input_conv.bias
        residual = None
        for block in self.blocks:
            states = channels_last_snake_(states, bias, block.alpha, residual)
            residual = None
            states = block.upsample(states)
            bias = block.upsample.bias
            for unit in block.units:
                residual, states = channels_last_sum_snake_(
                    states, bias, unit.input_alpha, residual
                )
                states = unit.dilated(states)
                states = unit.pointwise(
                    channels_last_snake_(states, unit.dilated.bias, unit.middle_alpha)
                )
                bias = unit.pointwise.bias
        states = channels_last_snake_(states, bias, self.output_alpha, residual)
        output = self.output_conv(states)[..., 0]
        return torch.tanh(output + self.output_conv.bias).float()


class DACVAECodec(nn.Module):
    """Module names follow the codec checkpoint's state dict."""

    def __init__(
        self,
        *,
        encoder_dim: int,
        encoder_rates: list[int],
        latent_dim: int,
        decoder_dim: int,
        decoder_rates: list[int],
        codebook_dim: int,
        sample_rate: int,
        include_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = math.prod(encoder_rates)
        self.latent_dim = codebook_dim
        channels = encoder_dim
        encoder_layers: list[nn.Module] = [same_padding_conv(1, channels, 7)]
        for stride in encoder_rates:
            channels *= 2
            encoder_layers.append(EncoderBlock(channels, stride))
        encoder_layers += [Snake(channels), same_padding_conv(channels, latent_dim, 3)]
        self.encoder = nn.Module()
        self.encoder.block = nn.Sequential(*encoder_layers)
        self.quantizer = nn.Module()
        self.quantizer.in_proj = same_padding_conv(latent_dim, codebook_dim * 2, 1)
        self.channels_last_decoder: ChannelsLastDecoder | None = None
        if not include_decoder:
            return
        else:
            self.quantizer.out_proj = same_padding_conv(codebook_dim, latent_dim, 1)
        decoder_layers: list[nn.Module] = [
            same_padding_conv(latent_dim, decoder_dim, 7)
        ]
        for index, stride in enumerate(decoder_rates):
            decoder_layers.append(
                DecoderBlock(
                    decoder_dim // 2**index, decoder_dim // 2 ** (index + 1), stride
                )
            )
        output_channels = decoder_dim // 2 ** len(decoder_rates)
        self.decoder = nn.Module()
        self.decoder.model = nn.Sequential(*decoder_layers)
        self.decoder.wm_model = nn.Module()
        self.decoder.wm_model.encoder_block = nn.Module()
        self.decoder.wm_model.encoder_block.pre = nn.Sequential(
            Snake(output_channels), same_padding_conv(output_channels, 1, 7), nn.Tanh()
        )

    @classmethod
    def from_file(cls, weights_file: Path) -> DACVAECodec:
        return cls.from_checkpoint(read_codec_file(weights_file))

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping[str, object]) -> DACVAECodec:
        """The codec of a DACVAE weights file, or the encoder alone of a fast-decoder file."""
        fast_decoder = is_fast_decoder_file(checkpoint)
        if fast_decoder:
            encoder = checkpoint["encoder"]
            assert isinstance(encoder, Mapping)
            arguments, state = encoder["kwargs"], encoder["state_dict"]
        else:
            metadata = checkpoint["metadata"]
            assert isinstance(metadata, Mapping)
            arguments, state = metadata["kwargs"], checkpoint["state_dict"]
        assert isinstance(arguments, Mapping) and isinstance(state, Mapping)
        codec = cls(
            encoder_dim=arguments["encoder_dim"],
            encoder_rates=list(arguments["encoder_rates"]),
            latent_dim=arguments["latent_dim"],
            decoder_dim=arguments["decoder_dim"],
            decoder_rates=list(arguments["decoder_rates"]),
            codebook_dim=arguments["codebook_dim"],
            sample_rate=arguments["sample_rate"],
            include_decoder=not fast_decoder,
        )
        folded = {}
        for name, tensor in state.items():
            if name.endswith(".weight_v"):
                prefix = name.removesuffix(".weight_v")
                magnitude = state[f"{prefix}.weight_g"]
                norm = (
                    tensor.flatten(1).norm(dim=1).view(-1, *([1] * (tensor.ndim - 1)))
                )
                folded[f"{prefix}.weight"] = magnitude * tensor / norm
            elif not name.endswith(".weight_g"):
                folded[name] = tensor
            else:
                pass
        wanted = codec.state_dict().keys()
        codec.load_state_dict({name: folded[name] for name in wanted})
        return codec.eval()

    def encode(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Latent means (B, frames, latent_dim) of (B, samples) waveforms at the codec rate. Pad to whole frames by reflection, or with zeros if the reference limit left too few samples to reflect."""
        remainder = waveforms.shape[-1] % self.hop_length
        if remainder:
            padding_samples = self.hop_length - remainder
            padding_mode = (
                "reflect" if padding_samples < waveforms.shape[-1] else "constant"
            )
            waveforms = F.pad(
                waveforms[:, None], (0, padding_samples), mode=padding_mode
            )[:, 0]
        else:
            pass
        hidden_states = self.encoder.block(waveforms[:, None].to(self.dtype))
        means = self.quantizer.in_proj(hidden_states)[:, : self.latent_dim]
        return means.transpose(1, 2).float()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Waveforms (B, frames * hop_length) in float32 of (B, frames, latent_dim) latents."""
        decoder = self.channels_last_decoder
        if (
            decoder is None
            or decoder.device != self.quantizer.out_proj.weight.device
            or decoder.dtype != self.dtype
        ):
            # note (XXXXRT666): the first decode may run under inference mode, whose tensors could not later serve the module path
            with torch.inference_mode(False), torch.no_grad():
                decoder = ChannelsLastDecoder(self)
            self.channels_last_decoder = decoder
        else:
            pass
        return decoder(latents)

    def decode_clip(self, latents: torch.Tensor) -> torch.Tensor:
        """The float32 waveform (frames * hop_length,) of one clip's (frames, latent_dim) latents, decoded padded to a multiple of DECODE_FRAME_MULTIPLE frames."""
        frames = latents.shape[0]
        padded = F.pad(latents, (0, 0, 0, -frames % DECODE_FRAME_MULTIPLE))
        return self.decode(padded[None])[0, : frames * self.hop_length]

    def decode_clips(self, clips: list[torch.Tensor]) -> list[torch.Tensor]:
        """Each clip decoded alone: the decoder is convolutional and gains nothing from batching on H200, while padding a batch to its longest clip nearly doubled its GPU time on mixed lengths."""
        return [self.decode_clip(latents) for latents in clips]

    def decode_reference(self, latents: torch.Tensor) -> torch.Tensor:
        """decode through the modules in the checkpoint's channels-first layout."""
        hidden_states = self.quantizer.out_proj(latents.transpose(1, 2).to(self.dtype))
        hidden_states = self.decoder.model(hidden_states)
        return self.decoder.wm_model.encoder_block.pre(hidden_states)[:, 0].float()

    @property
    def dtype(self) -> torch.dtype:
        return self.quantizer.in_proj.weight.dtype


def normalize_reference_loudness(
    waveform: torch.Tensor, sample_rate: int
) -> torch.Tensor:
    """Scale a mono float32 waveform (samples,) to the reference loudness and keep its peak within 1; a clip under half a second is measured zero-padded to half a second."""
    min_samples = int(LOUDNESS_MIN_SECONDS * sample_rate)
    measured = (
        F.pad(waveform, (0, min_samples - waveform.numel()))
        if waveform.numel() < min_samples
        else waveform
    )
    loudness = float(torchaudio.functional.loudness(measured[None], sample_rate))
    if math.isfinite(loudness):
        waveform = waveform * 10.0 ** ((REFERENCE_LOUDNESS_DB - loudness) / 20.0)
    else:
        pass
    peak = float(waveform.abs().max()) if waveform.numel() else 0.0
    return waveform / peak if peak > 1.0 else waveform


def speech_end_frames(
    latents: torch.Tensor, frame_counts: torch.Tensor
) -> torch.Tensor:
    """Per row of (B, frames, latent_dim), the start of the first window where the latent goes flat after the speech, or the row's length.

    A window of TAIL_WINDOW_FRAMES frames is flat when its values have a small spread and a mean near zero; the latent is read as followed by zeros.
    """
    batch_size, width, latent_dim = latents.shape
    valid = torch.arange(width, device=latents.device)[None] < frame_counts[:, None]
    padded = F.pad(latents.float() * valid[:, :, None], (0, 0, 0, TAIL_WINDOW_FRAMES))
    sums = F.pad(padded.sum(dim=-1).cumsum(dim=1), (1, 0))
    squares = F.pad(padded.square().sum(dim=-1).cumsum(dim=1), (1, 0))
    count = TAIL_WINDOW_FRAMES * latent_dim
    window_sums = sums[:, TAIL_WINDOW_FRAMES:] - sums[:, :-TAIL_WINDOW_FRAMES]
    window_squares = squares[:, TAIL_WINDOW_FRAMES:] - squares[:, :-TAIL_WINDOW_FRAMES]
    means = window_sums / count
    deviations = (window_squares / count - means.square()).clamp_min(0).sqrt()
    starts = torch.arange(width + 1, device=latents.device)[None]
    flat = (
        (deviations < TAIL_STD_THRESHOLD)
        & (means.abs() < TAIL_MEAN_THRESHOLD)
        & (starts[:, : width + 1] < frame_counts[:, None])
    )
    first_flat = torch.where(flat, starts, torch.full_like(starts, width + 1)).amin(
        dim=1
    )
    return torch.minimum(first_flat, frame_counts)
