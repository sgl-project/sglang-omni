# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

# Note (Junnan Li): The Wan 2.1 decoder of TAEHV (MIT); its repository has the current weights, which Hugging Face copies do not, so they come from its commit, checked against the hash in the file name.
TINY_DECODER_URL = "https://raw.githubusercontent.com/madebyollin/taehv/1a88a7dcafa06f46866661c0d687654aafa5521b/taew2_1.pth"
TINY_DECODER_FILE = "taew2_1-d26151e7.pth"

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


class BoundedLatent(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3) * 3


class MemoryBlock(nn.Module):
    """A residual block that also reads the frame before each one."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(torch.cat([x, past], dim=1)) + x)


class FrameGrowth(nn.Module):
    """Turns each frame into `growth` frames."""

    def __init__(self, channels: int, growth: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * growth, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).reshape(-1, *x.shape[1:])


def tiny_layers() -> nn.Sequential:
    """TAEHV's decoder, its layers in the order their weights are numbered."""
    layers: list[nn.Module] = [
        BoundedLatent(),
        nn.Conv2d(16, 256, 3, padding=1),
        nn.ReLU(),
    ]
    for channels, next_channels, growth in ((256, 128, 1), (128, 64, 2), (64, 64, 2)):
        layers += [
            *(MemoryBlock(channels) for _ in range(3)),
            nn.Upsample(scale_factor=2),
            FrameGrowth(channels, growth),
            nn.Conv2d(channels, next_channels, 3, padding=1, bias=False),
        ]
    return nn.Sequential(*layers, nn.ReLU(), nn.Conv2d(64, 3, 3, padding=1))


class TinyDecoder:
    """TAEHV in the Wan VAE decoder's place: a small causal network that approximates its pictures."""

    def __init__(self, layers: nn.Sequential) -> None:
        self.layers = layers

    @classmethod
    def load(cls, device: torch.device, dtype: torch.dtype) -> TinyDecoder:
        weights = torch.hub.load_state_dict_from_url(
            TINY_DECODER_URL,
            map_location="cpu",
            check_hash=True,
            file_name=TINY_DECODER_FILE,
            weights_only=True,
        )
        layers = tiny_layers()
        layers.load_state_dict(
            {
                name.removeprefix("decoder."): value
                for name, value in weights.items()
                if name.startswith("decoder.")
            }
        )
        return cls(layers.to(device, dtype).eval().requires_grad_(False))

    def decode(
        self, latents: torch.Tensor, cache: DecoderCache
    ) -> tuple[torch.Tensor, DecoderCache]:
        """As WanDecoder.decode; the cache is each memory block's last frame."""
        x = latents[0]
        last_frames: DecoderCache = []
        for layer in self.layers:
            if isinstance(layer, MemoryBlock):
                past = cache[len(last_frames)] if cache else torch.zeros_like(x[:1])
                last_frames.append(x[-1:].clone())
                x = layer(x, torch.cat([past, x[:-1]]))
            else:
                x = layer(x)
        return x.float().clamp(0, 1), last_frames

    def prime(self, portrait_latent: torch.Tensor) -> DecoderCache:
        # Note (Junnan Li): The portrait's latent decodes to four frames here and to one in the Wan VAE; none of them is shown, so the frames after it line up.
        return self.decode(portrait_latent, [])[1]


__all__ = ["DecoderCache", "TinyDecoder", "WanDecoder"]
