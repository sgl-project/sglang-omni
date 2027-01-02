# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/models/vibevoice_codec.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""VibeVoice acoustic codec: causal convolution stacks that take and return their left context, so a clip and a frame run the same code."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.haru.model_config import CodecConfig

State = list[torch.Tensor]


def sessionwise_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, batch_size: int
) -> torch.Tensor:
    """Keep each codec session's linear operand shape and strides unchanged."""
    if batch_size == 1:
        return F.linear(x, weight, bias)
    else:
        return torch.cat(
            [
                F.linear(session, weight, bias)
                for session in x.split(x.shape[0] // batch_size, dim=0)
            ],
            dim=0,
        )


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS norm over the last dimension, computed in float32."""
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.eps) * self.weight


class CausalConv1d(nn.Module):
    """Conv1d over [B, C, T] whose left padding is an explicit state."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.in_channels, self.stride, self.groups = in_channels, stride, groups
        self.context = kernel - stride

    def state_shape(self) -> tuple[int, int]:
        return (self.in_channels, self.context)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        partial_hop = x.shape[-1] % self.stride
        if partial_hop:
            x = F.pad(x, (0, self.stride - partial_hop))
        else:
            pass
        x = torch.cat([state, x], dim=-1)
        y = F.conv1d(x, self.weight, self.bias, stride=self.stride, groups=self.groups)
        return y, x[..., x.shape[-1] - self.context :]


class CausalConvTranspose1d(nn.Module):
    """ConvTranspose1d with kernel = 2 * stride; the state is the overlap tail."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, 2 * stride))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.out_channels, self.stride = out_channels, stride

    def state_shape(self) -> tuple[int, int]:
        return (self.out_channels, self.stride)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y = F.conv_transpose1d(x, self.weight, stride=self.stride)
        output_samples = x.shape[-1] * self.stride
        overlapped = y[..., : self.stride] + state
        output = torch.cat([overlapped, y[..., self.stride : output_samples]], dim=-1)
        return output + self.bias[:, None], y[..., output_samples:]


class Block(nn.Module):
    """Depthwise causal conv mixer and an MLP, each with a scaled residual."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.conv = CausalConv1d(dim, dim, 7, groups=dim)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.ffn_norm = RMSNorm(dim, eps)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.ffn_gamma = nn.Parameter(torch.ones(dim))

    def state_shape(self) -> tuple[int, int]:
        return self.conv.state_shape()

    def forward(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, state = self.conv(self.norm(x.transpose(1, 2)).transpose(1, 2), state)
        x = x + y * self.gamma[:, None]
        h = self.fc2(F.gelu(self.fc1(self.ffn_norm(x.transpose(1, 2)))))
        return x + (h * self.ffn_gamma).transpose(1, 2), state


class Stack(nn.Module):
    """A fixed sequence of layers that each keep their left context in a state."""

    # A plain list, so the checkpoint names of the layers stay those of the submodules.
    stateful_layers: list[CausalConv1d | CausalConvTranspose1d | Block]

    def init_state(self, batch_size: int) -> State:
        weight = self.head.weight
        return [
            weight.new_zeros(batch_size, *layer.state_shape())
            for layer in self.stateful_layers
        ]

    def run(self, x: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        new_state = []
        for layer, layer_state in zip(self.stateful_layers, state, strict=True):
            x, layer_state = layer(x, layer_state)
            new_state.append(layer_state)
        return x, new_state


class Encoder(Stack):
    """Audio [B, 1, samples] to latent means [B, frames, latent_dim]."""

    def __init__(self, config: CodecConfig) -> None:
        super().__init__()
        channels = config.base_channels
        strides = config.ratios[::-1]
        self.stem = CausalConv1d(1, channels, 7)
        self.down = nn.ModuleList(
            CausalConv1d(channels << i, channels << (i + 1), 2 * stride, stride=stride)
            for i, stride in enumerate(strides)
        )
        self.stages = nn.ModuleList(
            nn.ModuleList(Block(channels << i, config.norm_eps) for _ in range(depth))
            for i, depth in enumerate(config.encoder_depths)
        )
        self.head = CausalConv1d(channels << len(strides), config.latent_dim, 7)
        self.stateful_layers = [
            layer
            for resample, stage in zip(
                [self.stem, *self.down], self.stages, strict=True
            )
            for layer in (resample, *stage)
        ] + [self.head]

    def forward(self, audio: torch.Tensor, state: State) -> tuple[torch.Tensor, State]:
        x, state = self.run(audio, state)
        return x.transpose(1, 2), state


class Decoder(Stack):
    """Latents [B, frames, latent_dim] to audio [B, samples]."""

    def __init__(self, config: CodecConfig) -> None:
        super().__init__()
        channels = config.base_channels << len(config.ratios)
        self.stem = CausalConv1d(config.latent_dim, channels, 7)
        self.up = nn.ModuleList(
            CausalConvTranspose1d(channels >> i, channels >> (i + 1), stride)
            for i, stride in enumerate(config.ratios)
        )
        self.stages = nn.ModuleList(
            nn.ModuleList(Block(channels >> i, config.norm_eps) for _ in range(depth))
            for i, depth in enumerate(config.decoder_depths)
        )
        self.head = CausalConv1d(config.base_channels, 1, 7)
        self.stateful_layers = [
            layer
            for resample, stage in zip([self.stem, *self.up], self.stages, strict=True)
            for layer in (resample, *stage)
        ] + [self.head]

    def forward(
        self, latents: torch.Tensor, state: State
    ) -> tuple[torch.Tensor, State]:
        x, state = self.run(latents.transpose(1, 2), state)
        return x[:, 0], state


class VibeVoiceCodec(nn.Module):
    def __init__(self, config: CodecConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.silence_latent: torch.Tensor | None = None

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.head.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.encoder.head.weight.device

    def sample(
        self, latent_means: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """Draw latents around the means [B, frames, latent_dim], with one noise scale per row."""
        noise_scales = torch.randn(
            (latent_means.shape[0], 1, 1),
            device=latent_means.device,
            dtype=latent_means.dtype,
            generator=generator,
        )
        noise = torch.randn(
            latent_means.shape,
            device=latent_means.device,
            dtype=latent_means.dtype,
            generator=generator,
        )
        return latent_means + noise_scales * (self.config.latent_std / 0.8) * noise

    @torch.no_grad()
    def encode(self, clip: torch.Tensor) -> torch.Tensor:
        """Latent means [1, frames, latent_dim] of a whole clip [samples]; a partial last frame counts."""
        latent_means, _ = self.encoder(
            clip.to(self.device, self.dtype)[None, None], self.encoder.init_state(1)
        )
        return latent_means
