# SPDX-License-Identifier: Apache-2.0
"""The Wan VAE decoder over a Session's latents as one causal stream, each GPU decoding a band of rows."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

# Note (Junnan Li): each up block runs six 3x3 convs, then one more after its 2x upsample or as the output conv, so 7 rows of each neighbour's band keep a GPU's own rows exact.
HALO_ROWS = 7
CACHE_FRAMES = 2


class FrameStackedConv(torch.nn.Module):
    """A causal 3x3x3 conv as one 2D conv over each frame's three input frames stacked on the channels."""

    def __init__(self, conv: WanCausalConv3d) -> None:
        super().__init__()
        self.taps = conv.kernel_size[0]
        weight = torch.cat(list(conv.weight.detach().unbind(2)), dim=1)
        self.weight = torch.nn.Parameter(
            weight.contiguous(memory_format=torch.channels_last), requires_grad=False
        )
        self.bias = conv.bias
        self.spatial_padding = conv.kernel_size[1] // 2

    def forward(
        self, x: torch.Tensor, cache_x: torch.Tensor | None = None
    ) -> torch.Tensor:
        frames = x.shape[2]
        if cache_x is not None:
            x = torch.cat([cache_x, x], dim=2)
        else:
            pass
        x = F.pad(x, (0, 0, 0, 0, self.taps - 1 - (x.shape[2] - frames), 0))
        stacked = torch.cat(
            [x[:, :, tap : tap + frames] for tap in range(self.taps)], dim=1
        )
        out = F.conv2d(
            stacked[0].transpose(0, 1),
            self.weight,
            self.bias,
            padding=self.spatial_padding,
        )
        return out.transpose(0, 1)[None]


def stack_frames(module: torch.nn.Module) -> None:
    """Swap every causal 3x3x3 conv under the module for a FrameStackedConv."""
    for name, child in list(module.named_children()):
        if isinstance(child, WanCausalConv3d) and child.kernel_size == (3, 3, 3):
            setattr(module, name, FrameStackedConv(child))
        else:
            stack_frames(child)


class StreamingDecoder:
    def __init__(
        self,
        vae: AutoencoderKLWan,
        latent_mean: torch.Tensor,
        latent_inv_std: torch.Tensor,
        rows: int,
        group: dist.ProcessGroup | None,
    ) -> None:
        self.vae = vae
        self.latent_mean = latent_mean
        self.latent_inv_std = latent_inv_std
        decoder = vae.decoder
        self.convs = sum(
            isinstance(module, (WanCausalConv3d, FrameStackedConv))
            for module in decoder.modules()
        )
        self.up_cache_start = 1 + 2 * len(decoder.mid_block.resnets)
        # Note (Junnan Li): cuDNN's 2D convs run the 96-channel full-size layers about twice as fast as its 3D ones.
        stack_frames(decoder)
        self.cache: list[torch.Tensor | str | None] = []
        self.rank = 0 if group is None else dist.get_rank(group)
        world = 1 if group is None else dist.get_world_size(group)
        # Note (Junnan Li): the bands are equal, so as many GPUs decode as the latent rows divide among.
        self.parts = max(
            parts
            for parts in range(1, world + 1)
            if rows % parts == 0 and rows // parts >= HALO_ROWS
        )
        if self.parts == world:
            self.group = group
        else:
            self.group = dist.new_group(
                dist.get_process_group_ranks(group)[: self.parts]
            )
        self.decode_latent = self.run_latent

    def compile(self) -> None:
        # Note (Junnan Li): one graph per latent, halo exchanges included, as the up blocks share one forward whose separate compiles would exceed Dynamo's recompile limit.
        self.decode_latent = torch.compile(self.run_latent, dynamic=False)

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

    def run_stage_in(self, x: torch.Tensor) -> torch.Tensor:
        decoder = self.vae.decoder
        x = self.cached_conv(decoder.conv_in, x, 0)
        return decoder.mid_block(x, feat_cache=self.cache, feat_idx=[1])

    def run_head(self, x: torch.Tensor) -> torch.Tensor:
        decoder = self.vae.decoder
        x = decoder.nonlinearity(decoder.norm_out(x))
        return self.cached_conv(decoder.conv_out, x, self.convs - 1)

    def with_halo(self, band: torch.Tensor) -> torch.Tensor:
        """A GPU's band of a stage's input with HALO_ROWS rows of each neighbour's band around it."""
        if self.parts == 1:
            return band
        else:
            pass
        edges = torch.stack(
            [band[..., :HALO_ROWS, :], band[..., -HALO_ROWS:, :]]
        ).contiguous()
        gathered = funcol.all_gather_single(edges, 0, self.group).view(
            self.parts, *edges.shape
        )
        parts = [band]
        if self.rank > 0:
            parts.insert(0, gathered[self.rank - 1, 1])
        else:
            pass
        if self.rank < self.parts - 1:
            parts.append(gathered[self.rank + 1, 0])
        else:
            pass
        return torch.cat(parts, dim=-2)

    def run_latent(self, x: torch.Tensor) -> torch.Tensor:
        # Note (Junnan Li): every GPU runs the input conv and the middle block, whose attention spans the frame, on the whole frame.
        x = self.run_stage_in(x)
        rows = x.shape[-2] // self.parts
        band = x[..., self.rank * rows : (self.rank + 1) * rows, :]
        feat_idx = [self.up_cache_start]
        blocks = self.vae.decoder.up_blocks
        for index, block in enumerate(blocks):
            slab = self.with_halo(band)
            x = block(slab, feat_cache=self.cache, feat_idx=feat_idx)
            if index == len(blocks) - 1:
                x = self.run_head(x)
            else:
                pass
            scale = x.shape[-2] // slab.shape[-2]
            above = min(self.rank, 1) * HALO_ROWS * scale
            band = x[..., above : above + band.shape[-2] * scale, :]
        return band

    def decode(self, latent: torch.Tensor, first: bool) -> torch.Tensor:
        """A block's (C, T, H, W) latents as (1, 3, 4T or 4T - 3, 8H, 8W) frames in [-1, 1] on every decoding GPU; first starts a Session."""
        # Note (Junnan Li): The causal cache runs on across a Session's blocks, so a block decodes its own latents once, as the whole video would decode, where the authors decode the last three latents of the block before again.
        if first:
            self.cache = [None] * self.convs
        else:
            pass
        latent = latent[None] / self.latent_inv_std + self.latent_mean
        x = self.vae.post_quant_conv(latent)
        video = torch.cat(
            [
                self.decode_latent(x[:, :, index : index + 1])
                for index in range(x.shape[2])
            ],
            dim=2,
        ).clamp_(-1, 1)
        if self.parts == 1:
            return video
        else:
            pass
        bands = video.new_empty(self.parts * video.shape[0], *video.shape[1:])
        dist.all_gather_single(bands, video.contiguous(), group=self.group)
        return torch.cat(bands.split(video.shape[0]), dim=-2)


__all__ = ["HALO_ROWS", "StreamingDecoder"]
