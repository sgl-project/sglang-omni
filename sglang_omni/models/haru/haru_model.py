# SPDX-License-Identifier: Apache-2.0
# Adapted from higurashi-ai/Haru (haru-speech 0.1.1).
"""Haru: a full-duplex spoken dialogue model.

One language-model position is one 133 ms frame. Its input is the sum of three
streams at that frame: the model's text token, the model's audio latent and the
user's audio latent. The hidden state at frame ``t`` predicts frame ``t + 1``:
the text token through the tied output embedding and the audio latent through
the MeanFlow head.
"""

from __future__ import annotations

import torch
from torch import nn


class AudioProjector(nn.Module):
    """Audio latent -> LM embedding space."""

    def __init__(self, latent_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.norm(self.fc1(x)))


class HaruModel(nn.Module):
    @property
    def device(self) -> torch.device:
        return self.latent_scale.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model_audio_proj.fc1.weight.dtype

    # --------------------------------------------------------------- latents

    def scale_latents(self, raw: torch.Tensor) -> torch.Tensor:
        """Codec latents -> the normalized space of the head and projectors."""
        return (raw.float() + self.latent_bias.float()) * self.latent_scale.float()

    def unscale_latents(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.float() / self.latent_scale.float() - self.latent_bias.float()

    # ------------------------------------------------------------ backbone

    def embed(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor | None = None,
        user_latents: torch.Tensor | None = None,
        model_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum the three streams: ``tokens [B, T]`` and raw latents ``[B, T, D]`` -> ``[B, T, H]``.

        A mask ``[B, T]`` zeroes an audio stream at positions that have none
        (the system prompt has neither, the voice reference has no user audio).
        """
        x = self.lm.embed_tokens(tokens)
        for proj, latents, mask in (
            (self.model_audio_proj, model_latents, model_mask),
            (self.user_audio_proj, user_latents, user_mask),
        ):
            if latents is None:
                continue
            else:
                pass
            y = proj(self.scale_latents(latents).to(x.dtype))
            if mask is not None:
                y = y * mask[..., None].to(y.dtype)
            else:
                pass
            x = x + y
        return x
