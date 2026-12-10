# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

CACHE_FRAMES = 2


class StreamingDecoder:
    def __init__(
        self,
        vae: AutoencoderKLWan,
        latent_mean: torch.Tensor,
        latent_inv_std: torch.Tensor,
    ) -> None:
        self.vae = vae
        self.latent_mean = latent_mean
        self.latent_inv_std = latent_inv_std
        decoder = vae.decoder
        self.convs = sum(
            isinstance(module, WanCausalConv3d) for module in decoder.modules()
        )
        self.up_cache_start = 1 + 2 * len(decoder.mid_block.resnets)
        self.cache: list[torch.Tensor | str | None] = []

    def cached_conv(
        self, conv: WanCausalConv3d, x: torch.Tensor, index: int
    ) -> torch.Tensor:
        kept = x[:, :, -CACHE_FRAMES:].clone()
        if kept.shape[2] < CACHE_FRAMES and self.cache[index] is not None:
            kept = torch.cat([self.cache[index][:, :, -1:], kept], dim=2)
        else:
            pass
        out = conv(x, self.cache[index])
        self.cache[index] = kept
        return out

    def run_latent(self, x: torch.Tensor) -> torch.Tensor:
        decoder = self.vae.decoder
        x = self.cached_conv(decoder.conv_in, x, 0)
        x = decoder.mid_block(x, feat_cache=self.cache, feat_idx=[1])
        feat_idx = [self.up_cache_start]
        for block in decoder.up_blocks:
            x = block(x, feat_cache=self.cache, feat_idx=feat_idx)
        x = decoder.nonlinearity(decoder.norm_out(x))
        return self.cached_conv(decoder.conv_out, x, self.convs - 1)

    def decode(self, latent: torch.Tensor, first: bool) -> torch.Tensor:
        # Note (Junnan Li): A block's (C, T, H, W) latents decode to (1, 3, 4T, 8H, 8W) frames in [-1, 1], 4T - 3 for a Session's first block.
        # Note (Junnan Li): The causal cache runs on across a Session's blocks, so a block decodes its own latents once, as the whole video would decode, where the authors decode the last three latents of the block before again.
        if first:
            self.cache = [None] * self.convs
        else:
            pass
        latent = latent[None] / self.latent_inv_std + self.latent_mean
        x = self.vae.post_quant_conv(latent)
        return torch.cat(
            [
                self.run_latent(x[:, :, index : index + 1])
                for index in range(x.shape[2])
            ],
            dim=2,
        ).clamp_(-1, 1)


__all__ = ["StreamingDecoder"]
