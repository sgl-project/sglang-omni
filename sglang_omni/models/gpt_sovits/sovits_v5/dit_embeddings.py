# SPDX-License-Identifier: Apache-2.0
"""Input embeddings of the SoVITS V5 diffusion transformer: timestep, text features and noisy mel."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.gpt_sovits.sovits.decoder import mask_padding

TIMESTEP_FREQUENCY_CHANNELS = 256
# note (XXXXRT666): timesteps in [0, 1] are scaled to the 0-1000 range the sinusoid was designed for
TIMESTEP_SCALE = 1000.0
SINUSOID_BASE = 10000.0
TEXT_MAX_POSITIONS = 4096
CONVNEXT_KERNEL_SIZE = 7
CONVNEXT_LAYER_NORM_EPSILON = 1e-6
GLOBAL_RESPONSE_NORM_EPSILON = 1e-6
POSITION_KERNEL_SIZE = 31
POSITION_GROUPS = 16


class TimestepEmbedding(nn.Module):
    """Flow time [batch] in [0, 1] to a conditioning vector [batch, hidden channels]."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(TIMESTEP_FREQUENCY_CHANNELS, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_channels = TIMESTEP_FREQUENCY_CHANNELS // 2
        exponent = math.log(SINUSOID_BASE) / (half_channels - 1)
        frequencies = torch.exp(
            torch.arange(half_channels, device=timesteps.device).float() * -exponent
        )
        angles = TIMESTEP_SCALE * timesteps.float()[:, None] * frequencies[None, :]
        sinusoid = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.time_mlp(sinusoid.to(self.time_mlp[0].weight.dtype))


class GlobalResponseNorm(nn.Module):
    """ConvNeXt-V2 global response normalization over [batch, frames, channels]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, channels))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # note (XXXXRT666): the norm runs over frames, so every frame depends on the whole sequence
        frame_norms = torch.linalg.vector_norm(hidden_states, dim=1, keepdim=True)
        relative_norms = frame_norms / (
            frame_norms.mean(dim=-1, keepdim=True) + GLOBAL_RESPONSE_NORM_EPSILON
        )
        return self.gamma * (hidden_states * relative_norms) + self.beta + hidden_states


class ConvNeXtV2Block(nn.Module):
    """Residual depthwise convolution and pointwise MLP over [batch, frames, channels]."""

    def __init__(self, channels: int, inner_channels: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            channels,
            channels,
            CONVNEXT_KERNEL_SIZE,
            padding=CONVNEXT_KERNEL_SIZE // 2,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels, eps=CONVNEXT_LAYER_NORM_EPSILON)
        self.pwconv1 = nn.Linear(channels, inner_channels)
        self.grn = GlobalResponseNorm(inner_channels)
        self.pwconv2 = nn.Linear(inner_channels, channels)

    def forward(
        self, hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        hidden_states = mask_padding(hidden_states, valid_mask)
        mixed = self.dwconv(hidden_states.transpose(1, 2)).transpose(1, 2)
        mixed = F.gelu(self.pwconv1(self.norm(mixed)))
        # note (XXXXRT666): convolution and linear biases would otherwise contribute to the frame norm beyond the sentence end
        return hidden_states + self.pwconv2(self.grn(mask_padding(mixed, valid_mask)))


def sinusoidal_position_table(channels: int, position_count: int) -> torch.Tensor:
    """Cosines then sines of position times frequency, [position_count, channels] float32."""
    frequencies = 1.0 / (
        SINUSOID_BASE
        ** (torch.arange(0, channels, 2)[: channels // 2].float() / channels)
    )
    angles = torch.outer(torch.arange(position_count), frequencies).float()
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class TextEmbedding(nn.Module):
    """Content conditioning [batch, frames, channels] plus absolute positions through ConvNeXt-V2 blocks."""

    def __init__(self, channels: int, layer_count: int, inner_multiplier: int) -> None:
        super().__init__()
        self.register_buffer(
            "sinusoidal_positions",
            sinusoidal_position_table(channels, TEXT_MAX_POSITIONS),
            persistent=False,
        )
        self.text_blocks = nn.ModuleList(
            [
                ConvNeXtV2Block(channels, channels * inner_multiplier)
                for _ in range(layer_count)
            ]
        )

    def forward(
        self, conditioning: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        positions = torch.arange(
            conditioning.shape[1], device=conditioning.device
        ).clamp(max=TEXT_MAX_POSITIONS - 1)
        hidden_states = conditioning + self.sinusoidal_positions[positions]
        for block in self.text_blocks:
            hidden_states = block(hidden_states, valid_mask)
        return hidden_states


class ConvolutionalPositionEmbedding(nn.Module):
    """Two grouped convolutions with Mish over [batch, frames, channels]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1d = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                POSITION_KERNEL_SIZE,
                groups=POSITION_GROUPS,
                padding=POSITION_KERNEL_SIZE // 2,
            ),
            nn.Mish(),
            nn.Conv1d(
                channels,
                channels,
                POSITION_KERNEL_SIZE,
                groups=POSITION_GROUPS,
                padding=POSITION_KERNEL_SIZE // 2,
            ),
            nn.Mish(),
        )

    def forward(
        self, hidden_states: torch.Tensor, valid_mask: torch.Tensor | None
    ) -> torch.Tensor:
        # note (XXXXRT666): run as channels-last 2D convolutions with the kernel along height; on H200 cuDNN takes 60-70 us for this grouped shape against about 400 us for conv1d, whose kernel lies along width
        hidden_states = hidden_states.unsqueeze(2).permute(0, 3, 1, 2)
        for convolution in (self.conv1d[0], self.conv1d[2]):
            if valid_mask is not None:
                hidden_states = hidden_states * valid_mask[:, None]
            else:
                pass
            hidden_states = F.mish(
                F.conv2d(
                    hidden_states,
                    convolution.weight.unsqueeze(-1),
                    convolution.bias,
                    padding=(POSITION_KERNEL_SIZE // 2, 0),
                    groups=POSITION_GROUPS,
                )
            )
        return hidden_states.squeeze(-1).transpose(1, 2)


class InputEmbedding(nn.Module):
    """Noisy mel, prompt mel and text embedding to transformer width.

    The prompt and text columns of proj are applied once per sample by project_condition; each Euler step only projects the noisy mel and adds that cached projection.
    """

    def __init__(
        self, mel_channels: int, text_channels: int, hidden_channels: int
    ) -> None:
        super().__init__()
        self.mel_channels = mel_channels
        self.proj = nn.Linear(2 * mel_channels + text_channels, hidden_channels)
        self.conv_pos_embed = ConvolutionalPositionEmbedding(hidden_channels)

    def project_condition(
        self, padded_prompt_mel: torch.Tensor, text_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Prompt mel [batch, frames, mel] and text embedding [batch, frames, text] to [batch, frames, hidden]."""
        return F.linear(
            torch.cat((padded_prompt_mel, text_embedding), dim=-1),
            self.proj.weight[:, self.mel_channels :],
            self.proj.bias,
        )

    def forward(
        self,
        noisy_mel: torch.Tensor,
        projected_condition: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Noisy mel [batch, frames, mel] plus each of the rows / batch condition copies in projected_condition [rows, frames, hidden]."""
        projected_mel = F.linear(noisy_mel, self.proj.weight[:, : self.mel_channels])
        hidden_states = (
            projected_condition.unflatten(0, (-1, noisy_mel.shape[0])) + projected_mel
        ).flatten(0, 1)
        return self.conv_pos_embed(hidden_states, valid_mask) + hidden_states
