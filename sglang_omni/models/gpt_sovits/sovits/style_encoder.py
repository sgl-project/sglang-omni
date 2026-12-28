# SPDX-License-Identifier: Apache-2.0
"""Reference style encoder: linear-spectrogram frames to one timbre vector."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

STYLE_HIDDEN_CHANNELS = 128
STYLE_KERNEL_SIZE = 5
STYLE_HEADS = 2


class LinearNorm(nn.Module):
    """Linear layer kept under the checkpoint attribute name fc."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc(hidden_states)


class ConvNorm(nn.Module):
    """Same-padded convolution kept under the checkpoint attribute name conv."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.conv(hidden_states)


class GatedConvolution(nn.Module):
    """Residual gated linear unit over [batch, channels, frames]."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.channels = channels
        self.conv1 = ConvNorm(channels, 2 * channels, kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values, gates = torch.split(self.conv1(hidden_states), self.channels, dim=1)
        return hidden_states + values * torch.sigmoid(gates)


class StyleSelfAttention(nn.Module):
    """Multi-head self-attention with a residual over [batch, frames, channels]."""

    def __init__(self, channels: int, head_count: int) -> None:
        super().__init__()
        self.head_count = head_count
        self.head_channels = channels // head_count
        # note (XXXXRT666): scores are scaled by the model width, not the head width, as trained
        self.temperature = math.sqrt(channels)
        self.w_qs = nn.Linear(channels, channels)
        self.w_ks = nn.Linear(channels, channels)
        self.w_vs = nn.Linear(channels, channels)
        self.fc = nn.Linear(channels, channels)

    def split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        batch, frames, _ = projected.shape
        return projected.view(
            batch, frames, self.head_count, self.head_channels
        ).transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, frames, channels = hidden_states.shape
        query = self.split_heads(self.w_qs(hidden_states))
        key = self.split_heads(self.w_ks(hidden_states))
        value = self.split_heads(self.w_vs(hidden_states))
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.temperature
        output = torch.matmul(F.softmax(scores, dim=-1), value)
        output = output.transpose(1, 2).reshape(batch, frames, channels)
        return self.fc(output) + hidden_states


class MelStyleEncoder(nn.Module):
    """Spectrogram [batch, bins, frames] to a timbre vector [batch, style_vector_channels, 1]."""

    def __init__(self, *, in_channels: int, style_vector_channels: int) -> None:
        super().__init__()
        # note (XXXXRT666): identity slots stand where dropout was trained, keeping checkpoint indices
        self.spectral = nn.Sequential(
            LinearNorm(in_channels, STYLE_HIDDEN_CHANNELS),
            nn.Mish(),
            nn.Identity(),
            LinearNorm(STYLE_HIDDEN_CHANNELS, STYLE_HIDDEN_CHANNELS),
            nn.Mish(),
            nn.Identity(),
        )
        self.temporal = nn.Sequential(
            GatedConvolution(STYLE_HIDDEN_CHANNELS, STYLE_KERNEL_SIZE),
            GatedConvolution(STYLE_HIDDEN_CHANNELS, STYLE_KERNEL_SIZE),
        )
        self.slf_attn = StyleSelfAttention(STYLE_HIDDEN_CHANNELS, STYLE_HEADS)
        self.fc = LinearNorm(STYLE_HIDDEN_CHANNELS, style_vector_channels)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        hidden_states = self.spectral(spectrogram.transpose(1, 2))
        hidden_states = self.temporal(hidden_states.transpose(1, 2)).transpose(1, 2)
        hidden_states = self.fc(self.slf_attn(hidden_states))
        return hidden_states.mean(dim=1).unsqueeze(-1)
