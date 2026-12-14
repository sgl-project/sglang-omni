# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""SpectroStream, the 48 kHz stereo audio codec Magenta RealTime 3 speaks through.

Stereo audio → STFT (960-sample Hann frames, 480 hop) → 2D convolutional encoder
over time and frequency, each audio channel on its own until the last strided
level → 25 Hz embeddings → residual vector quantizer (64 codebooks of 1024) and
back through the mirrored decoder and inverse STFT. Both directions run one
1920-sample frame per step over state tensors that keep fixed addresses, so a
device graph captured over a step keeps reading the same state.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional

from sglang_omni.models.magenta_rt3.components.spectrostream_layers import (
    CausalConv2d,
    DecoderResidualBlock,
    EncoderResidualBlock,
    ResidualLevel,
    delay_frames,
    first_step_frame_mask,
)

SAMPLE_RATE_HZ = 48_000
AUDIO_CHANNELS = 2
SAMPLES_PER_FRAME = 1920
STFT_WINDOW_SAMPLES = 960
STFT_HOP_SAMPLES = 480
STFT_FRAMES_PER_FRAME = SAMPLES_PER_FRAME // STFT_HOP_SAMPLES
# Note (Junnan Li): The Nyquist bin is dropped, the DC bin kept.
FREQUENCY_BINS = STFT_WINDOW_SAMPLES // 2
CODEBOOK_COUNT = 64
CODEBOOK_SIZE = 1024
EMBEDDING_DIM = 256
BOTTLENECK_FREQUENCY_BINS = 5
BOTTLENECK_CHANNELS = 256
DECODER_INPUT_CHANNELS = 512
BASE_KERNEL_SIZE = (7, 7)
DECODER_CODEBOOKS_NAME = "params/quantizer/embedding"
QUANTIZER_CODEBOOKS_NAME = "params/soundstream/quantizer/embedding"

CHECKPOINT_RENAMES: tuple[tuple[str, str], ...] = (
    (r"^params/", ""),
    (r"/(?:encoder|decoder)_(\d+)/", r"/levels/\1/"),
    (r"/output_convs/conv1x1_last/conv/", "/output_body/"),
    (r"/output_convs/shortcut_layer/conv1x1_b1/conv/", "/output_shortcut_first/"),
    (r"/output_convs/shortcut_layer/conv1x1_b2/conv/", "/output_shortcut_second/"),
    (r"/input_layer/conv1x1_first/conv/", "/input_body/"),
    (r"/input_layer/shortcut_layer/conv1x1_b1/conv/", "/input_shortcut_first/"),
    (r"/input_layer/shortcut_layer/conv1x1_b2/conv/", "/input_shortcut_second/"),
    (r"/shortcut_layer/conv1x1/conv/", "/shortcut/"),
    (r"/(?:conv2dtranspose_\d+x\d+|conv2d_\d+x\d+_a)/", "/resample/"),
    (r"/conv2d_3x3/", "/conv/"),
    (r"/output_layer/", "/"),
    (r"/kernel$", "/weight"),
)


# Note (Junnan Li): Levels 0-5 run per audio channel; level 6 sees both channels concatenated.
ENCODER_LEVELS = (
    ResidualLevel(32, 64, 1, 2, 480),
    ResidualLevel(64, 64, 1, 2, 240),
    ResidualLevel(64, 128, 1, 3, 120),
    ResidualLevel(128, 128, 1, 2, 40),
    ResidualLevel(128, 128, 1, 2, 20),
    ResidualLevel(128, 256, 2, 2, 10),
    ResidualLevel(512, 256, 2, 1, 5),
)
ENCODER_BOTTLENECK = ResidualLevel(256, 256, 1, 1, 5)
DECODER_INPUT_UNIT = ResidualLevel(512, 512, 1, 1, 5)
# Note (Junnan Li): Level 0 sees both channels; it emits them concatenated and levels 1-6 run per audio channel.
DECODER_LEVELS = (
    ResidualLevel(512, 1024, 2, 1, 5),
    ResidualLevel(512, 256, 2, 2, 5),
    ResidualLevel(256, 256, 1, 2, 10),
    ResidualLevel(256, 256, 1, 2, 20),
    ResidualLevel(256, 128, 1, 3, 40),
    ResidualLevel(128, 128, 1, 2, 120),
    ResidualLevel(128, 64, 1, 2, 240),
)


class SpectroStreamEncoder(nn.Module):
    """Per-channel spectra of one frame → one 256-dimensional embedding per stream."""

    def __init__(self) -> None:
        super().__init__()
        self.base_conv_first = CausalConv2d(
            2,
            ENCODER_LEVELS[0].input_channels,
            BASE_KERNEL_SIZE,
            (1, 1),
            FREQUENCY_BINS,
        )
        self.levels = nn.ModuleList(
            EncoderResidualBlock(level) for level in ENCODER_LEVELS
        )
        self.bottleneck = EncoderResidualBlock(ENCODER_BOTTLENECK)
        flat_features = BOTTLENECK_FREQUENCY_BINS * BOTTLENECK_CHANNELS
        self.output_body = nn.Linear(flat_features, EMBEDDING_DIM)
        self.output_shortcut_first = nn.Linear(flat_features, flat_features)
        self.output_shortcut_second = nn.Linear(flat_features, EMBEDDING_DIM)

    def init_state(self, batch_size: int) -> list[torch.Tensor]:
        channel_rows = batch_size * AUDIO_CHANNELS
        *per_frame_levels, strided_level, joint_level = self.levels
        weight = self.output_body.weight
        buffers = [self.base_conv_first.init_state(channel_rows)]
        for level in per_frame_levels:
            buffers += level.init_state(channel_rows)
        buffers.append(
            weight.new_zeros(
                channel_rows,
                ENCODER_LEVELS[-2].input_channels,
                1,
                ENCODER_LEVELS[-2].input_frequency_bins,
            )
        )
        buffers += strided_level.init_state(channel_rows)
        buffers.append(
            weight.new_zeros(
                batch_size,
                ENCODER_LEVELS[-1].input_channels,
                1,
                ENCODER_LEVELS[-1].input_frequency_bins,
            )
        )
        buffers += joint_level.init_state(batch_size)
        buffers += self.bottleneck.init_state(batch_size)
        return buffers

    def step(
        self,
        channel_spectra: torch.Tensor,
        buffers: Iterator[torch.Tensor],
        is_first_step: torch.Tensor,
    ) -> torch.Tensor:
        """[batch * 2, 2 (real, imaginary), 4, 480] spectra → [batch, 256] embeddings."""
        batch_size = is_first_step.shape[0]
        dtype = self.output_body.weight.dtype
        *per_frame_levels, strided_level, joint_level = self.levels
        frame_mask = first_step_frame_mask(
            is_first_step, STFT_FRAMES_PER_FRAME, 1, AUDIO_CHANNELS, dtype
        )
        hidden_states = self.base_conv_first.step(
            channel_spectra.to(dtype), next(buffers), frame_mask
        )
        for level in per_frame_levels:
            hidden_states = level.step(hidden_states, buffers, frame_mask)
        hidden_states = delay_frames(hidden_states, next(buffers))
        hidden_states = strided_level.step(
            hidden_states,
            buffers,
            first_step_frame_mask(
                is_first_step, STFT_FRAMES_PER_FRAME, 2, AUDIO_CHANNELS, dtype
            ),
        )
        hidden_states = hidden_states.reshape(
            batch_size, -1, hidden_states.shape[2], hidden_states.shape[3]
        )
        hidden_states = delay_frames(hidden_states, next(buffers))
        hidden_states = joint_level.step(
            hidden_states,
            buffers,
            first_step_frame_mask(is_first_step, hidden_states.shape[2], 2, 1, dtype),
        )
        hidden_states = self.bottleneck.step(
            hidden_states, buffers, first_step_frame_mask(is_first_step, 1, 1, 1, dtype)
        )
        flat = hidden_states.permute(0, 2, 3, 1).reshape(batch_size, -1)
        shortcut = self.output_shortcut_second(
            functional.elu(self.output_shortcut_first(functional.elu(flat)))
        )
        return self.output_body(flat) + shortcut


class SpectroStreamDecoder(nn.Module):
    """[batch, 256] embeddings → per-channel spectra of one frame."""

    def __init__(self) -> None:
        super().__init__()
        projected_features = BOTTLENECK_FREQUENCY_BINS * DECODER_INPUT_CHANNELS
        self.input_body = nn.Linear(EMBEDDING_DIM, projected_features)
        self.input_shortcut_first = nn.Linear(EMBEDDING_DIM, projected_features)
        self.input_shortcut_second = nn.Linear(projected_features, projected_features)
        self.input_layers_residual_unit = DecoderResidualBlock(DECODER_INPUT_UNIT)
        self.levels = nn.ModuleList(
            DecoderResidualBlock(level) for level in DECODER_LEVELS
        )
        self.base_conv_last = CausalConv2d(
            DECODER_LEVELS[-1].output_channels,
            2,
            BASE_KERNEL_SIZE,
            (1, 1),
            FREQUENCY_BINS,
        )

    def init_state(self, batch_size: int) -> list[torch.Tensor]:
        channel_rows = batch_size * AUDIO_CHANNELS
        joint_level, *per_channel_levels = self.levels
        buffers = self.input_layers_residual_unit.init_state(batch_size)
        buffers += joint_level.init_state(batch_size)
        for level in per_channel_levels:
            buffers += level.init_state(channel_rows)
        buffers.append(self.base_conv_last.init_state(channel_rows))
        return buffers

    def step(
        self, embeddings: torch.Tensor, buffers: Iterator[torch.Tensor]
    ) -> torch.Tensor:
        """[batch, 256] embeddings → [batch * 2, 2 (real, imaginary), 4, 480] spectra."""
        batch_size = embeddings.shape[0]
        embeddings = embeddings.to(self.input_body.weight.dtype)
        joint_level, *per_channel_levels = self.levels
        hidden_states = self.input_body(embeddings) + self.input_shortcut_second(
            functional.elu(self.input_shortcut_first(embeddings))
        )
        hidden_states = hidden_states.view(
            batch_size, BOTTLENECK_FREQUENCY_BINS, DECODER_INPUT_CHANNELS
        )
        hidden_states = hidden_states.transpose(1, 2).unsqueeze(2)
        hidden_states = self.input_layers_residual_unit.step(hidden_states, buffers)
        hidden_states = joint_level.step(hidden_states, buffers)
        hidden_states = hidden_states.reshape(
            batch_size * AUDIO_CHANNELS,
            -1,
            hidden_states.shape[2],
            hidden_states.shape[3],
        )
        for level in per_channel_levels:
            hidden_states = level.step(hidden_states, buffers)
        return self.base_conv_last.step(functional.elu(hidden_states), next(buffers))


@dataclass(kw_only=True)
class StreamingState:
    """One direction's per-stream tensors; per-channel buffers hold two rows per stream."""

    buffers: list[torch.Tensor]
    # Note (Junnan Li): 1.0 until the stream's first step, then 0.0.
    is_first_step: torch.Tensor

    @property
    def batch_size(self) -> int:
        return self.is_first_step.shape[0]

    def reset(self) -> None:
        for buffer in self.buffers:
            buffer.zero_()
        self.is_first_step.fill_(1.0)

    def reset_row(self, row: int) -> None:
        for buffer in self.buffers:
            buffer.view(self.batch_size, -1)[row].zero_()
        self.is_first_step[row] = 1.0

    def select_rows(self, rows: torch.Tensor) -> StreamingState:
        selected_buffers = []
        for buffer in self.buffers:
            rows_per_stream = buffer.shape[0] // self.batch_size
            selected = buffer.view(self.batch_size, -1).index_select(0, rows)
            selected_buffers.append(
                selected.view(rows.shape[0] * rows_per_stream, *buffer.shape[1:])
            )
        return StreamingState(
            buffers=selected_buffers,
            is_first_step=self.is_first_step.index_select(0, rows),
        )

    def store_rows(self, rows: torch.Tensor, selected: StreamingState) -> None:
        for buffer, selected_buffer in zip(self.buffers, selected.buffers, strict=True):
            buffer.view(self.batch_size, -1).index_copy_(
                0, rows, selected_buffer.view(rows.shape[0], -1)
            )
        self.is_first_step.index_copy_(0, rows, selected.is_first_step)


class SpectroStreamCodec(nn.Module):
    """Streaming SpectroStream: 1920 stereo samples ↔ one frame of RVQ codes per step."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = SpectroStreamEncoder()
        self.decoder = SpectroStreamDecoder()
        self.register_buffer(
            "codebooks", torch.zeros(CODEBOOK_COUNT, CODEBOOK_SIZE, EMBEDDING_DIM)
        )
        self.register_buffer(
            "codebook_squared_norms",
            torch.zeros(CODEBOOK_COUNT, CODEBOOK_SIZE),
            persistent=False,
        )
        self.register_buffer(
            "codebook_offsets",
            torch.arange(CODEBOOK_COUNT) * CODEBOOK_SIZE,
            persistent=False,
        )
        sample_indices = torch.arange(STFT_WINDOW_SAMPLES, dtype=torch.float32)
        analysis_window = 0.5 - 0.5 * torch.cos(
            2 * math.pi * sample_indices / STFT_WINDOW_SAMPLES
        )
        # Note (Junnan Li): Divides by the summed squared windows of the overlapping frames, so analysis then synthesis is identity.
        overlap_energy = analysis_window.square().view(-1, STFT_HOP_SAMPLES).sum(dim=0)
        self.register_buffer("analysis_window", analysis_window, persistent=False)
        self.register_buffer(
            "synthesis_window",
            analysis_window
            / overlap_energy.repeat(STFT_WINDOW_SAMPLES // STFT_HOP_SAMPLES),
            persistent=False,
        )

    @property
    def device(self) -> torch.device:
        return self.codebooks.device

    def init_encode_state(self, batch_size: int) -> StreamingState:
        sample_buffer = self.codebooks.new_zeros(
            batch_size, AUDIO_CHANNELS, STFT_WINDOW_SAMPLES - STFT_HOP_SAMPLES
        )
        return StreamingState(
            buffers=[sample_buffer] + self.encoder.init_state(batch_size),
            is_first_step=self.codebooks.new_ones(batch_size),
        )

    def init_decode_state(self, batch_size: int) -> StreamingState:
        overlap_buffer = self.codebooks.new_zeros(
            batch_size, AUDIO_CHANNELS, STFT_WINDOW_SAMPLES - STFT_HOP_SAMPLES
        )
        return StreamingState(
            buffers=self.decoder.init_state(batch_size) + [overlap_buffer],
            is_first_step=self.codebooks.new_ones(batch_size),
        )

    def encode_embedding_step(
        self, waveform: torch.Tensor, state: StreamingState
    ) -> torch.Tensor:
        """[batch, 1920, 2] samples → [batch, 256] float32 embeddings."""
        batch_size = waveform.shape[0]
        buffers = iter(state.buffers)
        sample_buffer = next(buffers)
        samples = torch.cat([sample_buffer, waveform.transpose(1, 2).float()], dim=2)
        sample_buffer.copy_(samples[:, :, SAMPLES_PER_FRAME:])
        frames = (
            samples.unfold(2, STFT_WINDOW_SAMPLES, STFT_HOP_SAMPLES)
            * self.analysis_window
        )
        spectra = torch.view_as_real(
            torch.fft.rfft(frames, dim=-1)[..., :FREQUENCY_BINS]
        )
        channel_spectra = spectra.permute(0, 1, 4, 2, 3).reshape(
            batch_size * AUDIO_CHANNELS, 2, STFT_FRAMES_PER_FRAME, FREQUENCY_BINS
        )
        embeddings = self.encoder.step(channel_spectra, buffers, state.is_first_step)
        state.is_first_step.zero_()
        return embeddings.float()

    def encode_step(
        self, waveform: torch.Tensor, state: StreamingState, codebook_count: int
    ) -> torch.Tensor:
        """[batch, 1920, 2] samples → [batch, codebook_count] codes of the previous frame.

        The codes lag the audio by one frame, so a stream's first step yields zeros.
        """
        is_first_step = state.is_first_step > 0
        residual = self.encode_embedding_step(waveform, state)
        codes = []
        for level in range(codebook_count):
            codebook = self.codebooks[level]
            distances = (
                -2 * (residual @ codebook.T) + self.codebook_squared_norms[level]
            )
            level_codes = distances.argmin(dim=-1)
            quantized = codebook[level_codes]
            # Note (Junnan Li): Mirrors the straight-through form q = r + (e - r), which is not bitwise e in float32.
            residual = residual - (residual + (quantized - residual))
            codes.append(level_codes)
        return torch.stack(codes, dim=-1).masked_fill(is_first_step[:, None], 0)

    def decode_step(self, codes: torch.Tensor, state: StreamingState) -> torch.Tensor:
        """[batch, levels] codes in [0, 1024) → [batch, 1920, 2] float32 samples.

        A stream's first step yields silence: its spectra still lack the next frame's overlap.
        """
        batch_size = codes.shape[0]
        buffers = iter(state.buffers)
        embeddings = self.codebooks.view(-1, EMBEDDING_DIM)[
            codes + self.codebook_offsets[: codes.shape[1]]
        ].sum(dim=1)
        channel_spectra = self.decoder.step(embeddings, buffers).float()
        channel_spectra = channel_spectra.view(
            batch_size, AUDIO_CHANNELS, 2, STFT_FRAMES_PER_FRAME, FREQUENCY_BINS
        )
        # Note (Junnan Li): The inverse real FFT reads only the real part of the DC bin; the Nyquist bin is zero.
        real = functional.pad(channel_spectra[:, :, 0], (0, 1))
        imaginary = functional.pad(channel_spectra[:, :, 1, :, 1:], (1, 1))
        frames = torch.fft.irfft(
            torch.complex(real, imaginary), n=STFT_WINDOW_SAMPLES, dim=-1
        )
        frames = (
            frames
            * self.synthesis_window
            * (1 - state.is_first_step)[:, None, None, None]
        )
        overlap_buffer = next(buffers)
        heads = frames[..., :STFT_HOP_SAMPLES]
        tails = frames[..., STFT_HOP_SAMPLES:]
        waveform = heads + torch.cat(
            [overlap_buffer[:, :, None], tails[:, :, :-1]], dim=2
        )
        overlap_buffer.copy_(tails[:, :, -1])
        state.is_first_step.zero_()
        return waveform.reshape(
            batch_size, AUDIO_CHANNELS, SAMPLES_PER_FRAME
        ).transpose(1, 2)


def load_spectrostream_codec(
    weights_directory: Path, device: torch.device
) -> SpectroStreamCodec:
    """Builds the codec from encoder, decoder and quantizer safetensors in float32."""
    codec = SpectroStreamCodec()
    expected_tensors = codec.state_dict()
    transposed_weight_names = {
        f"{module_name}.weight"
        for module_name, module in codec.named_modules()
        if isinstance(module, nn.ConvTranspose2d)
    }
    loaded_tensors: dict[str, torch.Tensor] = {}
    for file_name in ("encoder.safetensors", "decoder.safetensors"):
        for checkpoint_name, checkpoint_tensor in load_file(
            weights_directory / file_name
        ).items():
            if checkpoint_name == DECODER_CODEBOOKS_NAME:
                continue
            else:
                pass
            parameter_name = checkpoint_name
            for pattern, replacement in CHECKPOINT_RENAMES:
                parameter_name = re.sub(pattern, replacement, parameter_name)
            parameter_name = parameter_name.replace("/", ".")
            expected_shape = expected_tensors[parameter_name].shape
            # Note (Junnan Li): Kernels are stored [time, frequency, in, out]; a transposed kernel is also flipped.
            if parameter_name in transposed_weight_names:
                tensor = checkpoint_tensor.flip(0, 1).permute(2, 3, 0, 1)
            elif checkpoint_tensor.dim() == 4 and len(expected_shape) == 4:
                tensor = checkpoint_tensor.permute(3, 2, 0, 1)
            elif checkpoint_tensor.dim() == 4:
                tensor = checkpoint_tensor[0, 0].T
            else:
                tensor = checkpoint_tensor
            assert tensor.shape == expected_shape, (checkpoint_name, tensor.shape)
            loaded_tensors[parameter_name] = tensor
    loaded_tensors["codebooks"] = load_file(
        weights_directory / "quantizer.safetensors"
    )[QUANTIZER_CODEBOOKS_NAME]
    codec.load_state_dict(loaded_tensors, strict=True)
    codec.codebook_squared_norms.copy_(codec.codebooks.square().sum(dim=-1))
    return codec.to(device).eval()


__all__ = [
    "SpectroStreamCodec",
    "StreamingState",
    "load_spectrostream_codec",
]
