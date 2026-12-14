# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""SpectroStream's streaming building blocks over [batch, channels, time, frequency] tensors.

Each layer runs one block of frames per step over a state tensor the caller owns;
the state keeps a fixed size and is only updated in place.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional


class ResidualLevel(NamedTuple):
    input_channels: int
    output_channels: int
    time_stride: int
    frequency_stride: int
    input_frequency_bins: int


def first_step_frame_mask(
    is_first_step: torch.Tensor,
    frame_count: int,
    invalid_frame_count: int,
    rows_per_stream: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """[batch * rows_per_stream, 1, frame_count, 1] weights zeroing a first step's leading frames.

    Those frames hold no audio yet: the STFT pre-roll frame and the frames each one-frame delay inserts.
    """
    mask = is_first_step.new_ones(is_first_step.shape[0], frame_count)
    mask[:, :invalid_frame_count] = 1 - is_first_step[:, None]
    return mask.repeat_interleave(rows_per_stream, dim=0)[:, None, :, None].to(dtype)


def delay_frames(hidden_states: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Shifts frames later by the carried state's length, zeros before the first step."""
    delayed = torch.cat([state, hidden_states], dim=2)
    state.copy_(delayed[:, :, hidden_states.shape[2] :])
    return delayed[:, :, : hidden_states.shape[2]]


class CausalConv2d(nn.Module):
    """Conv2d over [batch, channels, time, frequency], causal in time and zero padded in frequency.

    The kernel - stride frames before each block come from the carried state.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        input_frequency_bins: int,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride)
        self.buffer_frames = kernel_size[0] - stride[0]
        assert self.buffer_frames > 0, (kernel_size, stride)
        frequency_padding = max(kernel_size[1] - stride[1], 0)
        self.frequency_padding = (
            frequency_padding // 2,
            frequency_padding - frequency_padding // 2,
        )
        self.input_frequency_bins = input_frequency_bins

    def init_state(self, batch_size: int) -> torch.Tensor:
        return self.conv.weight.new_zeros(
            batch_size,
            self.conv.in_channels,
            self.buffer_frames,
            self.input_frequency_bins,
        )

    def step(
        self,
        x: torch.Tensor,
        state: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if frame_mask is not None:
            x = x * frame_mask
        else:
            pass
        x = torch.cat([state, x], dim=2)
        state.copy_(x[:, :, x.shape[2] - self.buffer_frames :])
        return self.conv(functional.pad(x, self.frequency_padding))


class CausalConvTranspose2d(nn.Module):
    """ConvTranspose2d over [batch, channels, time, frequency] with "same" frequency output.

    Its last kernel - stride output frames are held back, bias excluded, until
    the next block adds its own contribution to them.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        input_frequency_bins: int,
    ) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride
        )
        self.buffer_frames = kernel_size[0] - stride[0]
        assert self.buffer_frames > 0, (kernel_size, stride)
        frequency_kernel, frequency_stride = kernel_size[1], stride[1]
        if frequency_stride > frequency_kernel - 1:
            leading_padding = frequency_kernel - 1
        else:
            leading_padding = math.ceil((frequency_kernel + frequency_stride - 2) / 2)
        self.frequency_crop = frequency_kernel - 1 - leading_padding
        self.output_frequency_bins = input_frequency_bins * frequency_stride

    def init_state(self, batch_size: int) -> torch.Tensor:
        return self.conv.weight.new_zeros(
            batch_size,
            self.conv.out_channels,
            self.buffer_frames,
            self.output_frequency_bins,
        )

    def step(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        frames = functional.conv_transpose2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            padding=(0, self.frequency_crop),
        )[..., : self.output_frequency_bins]
        output_frames = x.shape[2] * self.conv.stride[0]
        frames[:, :, : self.buffer_frames] += state
        state.copy_(frames[:, :, output_frames:])
        return frames[:, :, :output_frames] + self.conv.bias[:, None, None]


class EncoderResidualBlock(nn.Module):
    """ELU → 3x3 conv → ELU → strided conv, plus an average-pooled, projected shortcut."""

    def __init__(self, level: ResidualLevel) -> None:
        super().__init__()
        self.stride = (level.time_stride, level.frequency_stride)
        self.conv = CausalConv2d(
            level.input_channels,
            level.input_channels,
            (3, 3),
            (1, 1),
            level.input_frequency_bins,
        )
        self.resample = CausalConv2d(
            level.input_channels,
            level.output_channels,
            (max(3, 2 * level.time_stride), max(3, 2 * level.frequency_stride)),
            self.stride,
            level.input_frequency_bins,
        )
        self.shortcut = (
            nn.Conv2d(level.input_channels, level.output_channels, 1)
            if level.input_channels != level.output_channels
            else None
        )

    def init_state(self, batch_size: int) -> list[torch.Tensor]:
        return [self.conv.init_state(batch_size), self.resample.init_state(batch_size)]

    def step(
        self,
        hidden_states: torch.Tensor,
        buffers: Iterator[torch.Tensor],
        frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        body = self.conv.step(functional.elu(hidden_states), next(buffers), frame_mask)
        body = self.resample.step(functional.elu(body), next(buffers), frame_mask)
        if self.stride != (1, 1):
            shortcut = functional.avg_pool2d(hidden_states * frame_mask, self.stride)
        else:
            shortcut = hidden_states
        if self.shortcut is not None:
            shortcut = self.shortcut(shortcut)
        else:
            pass
        return body + shortcut


class DecoderResidualBlock(nn.Module):
    """ELU → transposed (or 3x3) conv → ELU → 3x3 conv, plus a projected, upsampled shortcut."""

    def __init__(self, level: ResidualLevel) -> None:
        super().__init__()
        self.stride = (level.time_stride, level.frequency_stride)
        if self.stride == (1, 1):
            self.resample: CausalConv2d | CausalConvTranspose2d = CausalConv2d(
                level.input_channels,
                level.output_channels,
                (3, 3),
                (1, 1),
                level.input_frequency_bins,
            )
        else:
            self.resample = CausalConvTranspose2d(
                level.input_channels,
                level.output_channels,
                (max(3, 2 * level.time_stride), max(3, 2 * level.frequency_stride)),
                self.stride,
                level.input_frequency_bins,
            )
        self.conv = CausalConv2d(
            level.output_channels,
            level.output_channels,
            (3, 3),
            (1, 1),
            level.input_frequency_bins * level.frequency_stride,
        )
        self.shortcut = (
            nn.Conv2d(level.input_channels, level.output_channels, 1)
            if level.input_channels != level.output_channels
            else None
        )

    def init_state(self, batch_size: int) -> list[torch.Tensor]:
        return [self.resample.init_state(batch_size), self.conv.init_state(batch_size)]

    def step(
        self, hidden_states: torch.Tensor, buffers: Iterator[torch.Tensor]
    ) -> torch.Tensor:
        body = self.resample.step(functional.elu(hidden_states), next(buffers))
        body = self.conv.step(functional.elu(body), next(buffers))
        if self.shortcut is not None:
            shortcut = self.shortcut(hidden_states)
        else:
            shortcut = hidden_states
        if self.stride != (1, 1):
            shortcut = shortcut.repeat_interleave(self.stride[0], dim=2)
            shortcut = shortcut.repeat_interleave(self.stride[1], dim=3)
        else:
            pass
        return body + shortcut
