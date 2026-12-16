# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

# Note (Junnan Li): What each causal layer keeps of the latents before: frames, a marker diffusers sets on a stream's first latent, or nothing yet.
DecoderCache = list[torch.Tensor | str | None]


class WanDecoder:
    """The Wan VAE's decoder over a stream of latents, its causal cache handed in and out instead of kept."""

    def __init__(
        self,
        vae: AutoencoderKLWan,
        latent_mean: torch.Tensor,
        latent_inverse_std: torch.Tensor,
    ) -> None:
        self.vae = vae
        self.latent_mean = latent_mean
        self.latent_inverse_std = latent_inverse_std
        self.convolutions = sum(
            isinstance(module, WanCausalConv3d) for module in vae.decoder.modules()
        )
        # Note (Junnan Li): A stream's first latent, its second and every later one find different caches, three graphs in all, which the warm-up compiles.
        self.decode_latent = torch.compile(self.run_latent, dynamic=False)

    def run_latent(
        self, latent: torch.Tensor, cache: DecoderCache
    ) -> tuple[torch.Tensor, DecoderCache]:
        cache = list(cache)
        return self.vae.decoder(latent, feat_cache=cache, feat_idx=[0]), cache

    def decode(
        self, latents: torch.Tensor, cache: DecoderCache
    ) -> tuple[torch.Tensor, DecoderCache]:
        """The frames of latents (1, frames, C, H, W) that follow the cache's, (4 * frames, 3, 8H, 8W) in [0, 1], and the cache after them."""
        unscaled = self.vae.post_quant_conv(
            latents.transpose(1, 2) / self.latent_inverse_std + self.latent_mean
        )
        video = []
        for latent in unscaled.split(1, dim=2):
            frames, cache = self.decode_latent(latent, cache)
            video.append(frames)
        frames = torch.cat(video, dim=2)[0].transpose(0, 1).float()
        return (frames * 0.5 + 0.5).clamp(0, 1), cache

    def prime(self, portrait_latent: torch.Tensor) -> DecoderCache:
        """The cache after the portrait's latent, which a Session's first block follows."""
        return self.decode(portrait_latent, [None] * self.convolutions)[1]


__all__ = ["DecoderCache", "WanDecoder"]
