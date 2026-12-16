# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/models/meanflow_head.py in haru-speech 0.1.1.
"""MeanFlow head: one audio latent from one LM hidden state, guided in a single forward pass."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.haru.codec import RMSNorm, rms_norm
from sglang_omni.models.haru.model_config import HeadConfig

FREQUENCY_DIM = 256


class ScalarEmbed(nn.Module):
    """Sinusoidal features of a scalar per row, then a two-layer MLP."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(FREQUENCY_DIM, hidden_size, bias=False)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=False)
        half_dim = FREQUENCY_DIM // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32) / half_dim
        )
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, scalars: torch.Tensor) -> torch.Tensor:
        angles = scalars.float()[:, None] * self.frequencies.float()
        features = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.fc2(F.silu(self.fc1(features.to(scalars.dtype))))


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class HeadLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps)
        self.ada = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.ffn = FeedForward(hidden_size, intermediate_size)

    def forward(
        self, hidden_states: torch.Tensor, conditioning: torch.Tensor
    ) -> torch.Tensor:
        shift, scale, gate = self.ada(conditioning).chunk(3, dim=-1)
        return hidden_states + gate * self.ffn(
            self.norm(hidden_states) * (1 + scale) + shift
        )


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, latent_dim: int, eps: float) -> None:
        super().__init__()
        self.ada = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, latent_dim, bias=False)
        self.eps = eps

    def forward(
        self, hidden_states: torch.Tensor, conditioning: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = self.ada(conditioning).chunk(2, dim=-1)
        return self.proj(rms_norm(hidden_states, self.eps) * (1 + scale) + shift)


class MeanFlowHead(nn.Module):
    """Predicts the mean velocity of the flow from noise to a latent; the guidance scale is an input."""

    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size
        self.latent_proj = nn.Linear(config.latent_dim, hidden_size, bias=False)
        self.cond_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.t_embed = ScalarEmbed(hidden_size)
        self.dt_embed = ScalarEmbed(hidden_size)
        self.h_embed = ScalarEmbed(hidden_size)
        self.omega_embed = ScalarEmbed(hidden_size)
        intermediate_size = int(hidden_size * config.ffn_ratio)
        self.layers = nn.ModuleList(
            HeadLayer(hidden_size, intermediate_size, config.norm_eps)
            for _ in range(config.num_layers)
        )
        self.final = FinalLayer(hidden_size, config.latent_dim, config.norm_eps)

    def velocity(
        self,
        latents: torch.Tensor,
        hidden_conditioning: torch.Tensor,
        time: float,
        interval: float,
        guidance_scales: torch.Tensor,
    ) -> torch.Tensor:
        def per_row(scalar: float) -> torch.Tensor:
            return latents.new_full((latents.shape[0],), scalar)

        conditioning = hidden_conditioning + self.t_embed(per_row(time))
        conditioning = conditioning + self.dt_embed(per_row(self.config.interval_embed))
        conditioning = conditioning + self.h_embed(per_row(interval))
        conditioning = conditioning + self.omega_embed(
            (1.0 - 1.0 / guidance_scales.float()).to(latents.dtype)
        )
        conditioning = F.silu(conditioning)
        hidden_states = self.latent_proj(latents)
        for layer in self.layers:
            hidden_states = layer(hidden_states, conditioning)
        return self.final(hidden_states, conditioning)

    @torch.no_grad()
    def sample(
        self,
        hidden_states: torch.Tensor,
        noise: torch.Tensor,
        guidance_scales: torch.Tensor,
    ) -> torch.Tensor:
        """Normalized latents [B, latent_dim] from LM hidden states [B, hidden_size] and noise [B, latent_dim]."""
        hidden_conditioning = self.cond_proj(hidden_states.to(noise.dtype))
        latents = noise
        interval = 1.0 / self.config.num_steps
        for step in range(self.config.num_steps):
            latents = latents + interval * self.velocity(
                latents, hidden_conditioning, step * interval, interval, guidance_scales
            )
        return latents
