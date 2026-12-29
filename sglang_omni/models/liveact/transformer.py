# SPDX-License-Identifier: Apache-2.0
# SoulX-LiveAct's audio-driven Wan2.1 I2V 14B transformer with its ConvKV memory (Soul AI Lab, arXiv:2603.11746), on Wan2.1 (Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0).
from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
from einops import rearrange

from sglang_omni.models.liveact.attention import (
    AudioAttention,
    CrossAttention,
    LayerNorm,
    SelfAttention,
    rope_params,
)

PATCH_SIZE = (1, 2, 2)


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        eps: float,
        audio_dim: int,
        group: dist.ProcessGroup | None,
        rank: int,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.norm1 = LayerNorm(dim, eps)
        self.self_attn = SelfAttention(dim, num_heads, eps, group, rank)
        self.norm3 = LayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = CrossAttention(dim, num_heads, eps)
        self.norm2 = LayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))
        self.audio_cross_attn = AudioAttention(dim, audio_dim, num_heads)
        self.norm_x = LayerNorm(dim, eps, elementwise_affine=True)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        grid: tuple[int, int, int],
        freqs: torch.Tensor,
        context: tuple[torch.Tensor, ...],
        audio: torch.Tensor,
        cache: dict[str, torch.Tensor],
        start: int,
        end: int,
        update_cache: bool,
        skip_audio: bool,
    ) -> torch.Tensor:
        dtype = x.dtype
        e = (self.modulation + e).chunk(6, dim=1)
        y = self.self_attn(
            (self.norm1(x).float() * (1 + e[1]) + e[0]).type_as(x),
            grid,
            freqs,
            cache,
            start,
            end,
            update_cache,
        )
        x = (x + y * e[2]).to(dtype)
        x = x + self.cross_attn(self.norm3(x), context)
        if not skip_audio:
            fs = grid[1] * grid[2]
            frames = x.shape[1] // fs
            x_a = self.audio_cross_attn(
                self.norm_x(x), audio, frames, start // fs + self.rank * frames
            )
            # Note (Junnan Li): The reference frame takes no speech.
            if start == 0 and self.rank == 0:
                x_a[:, :fs] = 0
            else:
                pass
            x = x + x_a
        else:
            pass
        y = self.ffn((self.norm2(x).float() * (1 + e[4]) + e[3]).to(dtype))
        return (x + y * e[5]).to(dtype)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = LayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(PATCH_SIZE) * out_dim)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + e[1]) + e[0])


class AudioProjection(nn.Module):
    def __init__(
        self,
        window: int,
        vae_scale: int,
        intermediate_dim: int,
        output_dim: int,
        context_tokens: int,
        layers: int = 12,
        channels: int = 768,
    ) -> None:
        super().__init__()
        self.context_tokens = context_tokens
        self.output_dim = output_dim
        self.proj1 = nn.Linear(window * layers * channels, intermediate_dim)
        self.proj1_vf = nn.Linear(
            (window + vae_scale - 1) * layers * channels, intermediate_dim
        )
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, first: torch.Tensor, latter: torch.Tensor) -> torch.Tensor:
        frames = first.shape[1] + latter.shape[1]
        b = first.shape[0]
        first = torch.relu(self.proj1(first.flatten(2).flatten(0, 1)))
        latter = torch.relu(self.proj1_vf(latter.flatten(2).flatten(0, 1)))
        tokens = torch.concat(
            [first.view(b, -1, first.shape[-1]), latter.view(b, -1, latter.shape[-1])],
            dim=1,
        )
        tokens = torch.relu(self.proj2(tokens.view(b * frames, -1)))
        tokens = self.proj3(tokens).reshape(
            b * frames, self.context_tokens, self.output_dim
        )
        return rearrange(self.norm(tokens), "(bz f) m c -> bz f m c", f=frames)


class LiveActTransformer(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        dim: int,
        ffn_dim: int,
        freq_dim: int,
        out_dim: int,
        num_heads: int,
        num_layers: int,
        eps: float,
        text_len: int,
        audio_window: int,
        intermediate_dim: int,
        output_dim: int,
        context_tokens: int,
        vae_scale: int,
        text_dim: int = 4096,
        clip_dim: int = 1280,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.group = group
        if group is None:
            self.rank, self.world = 0, 1
        else:
            self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.dim = dim
        self.freq_dim = freq_dim
        self.out_dim = out_dim
        self.text_len = text_len
        self.audio_window = audio_window
        self.vae_scale = vae_scale
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                Block(dim, ffn_dim, num_heads, eps, output_dim, group, self.rank)
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, eps)
        self.img_emb = nn.Module()
        self.img_emb.proj = nn.Sequential(
            nn.LayerNorm(clip_dim),
            nn.Linear(clip_dim, clip_dim),
            nn.GELU(),
            nn.Linear(clip_dim, dim),
            nn.LayerNorm(dim),
        )
        self.audio_proj = AudioProjection(
            audio_window, vae_scale, intermediate_dim, output_dim, context_tokens
        )
        d = dim // num_heads
        # Note (Junnan Li): float64, so it stays off the module's buffers, which the model's dtype cast would round; built on the CPU as the module may be built on the meta device.
        with torch.device("cpu"):
            self.freqs = torch.cat(
                [
                    rope_params(1024, d - 4 * (d // 6)),
                    rope_params(1024, 2 * (d // 6)),
                    rope_params(1024, 2 * (d // 6)),
                ],
                dim=1,
            )

    def embed_context(
        self, text: torch.Tensor, clip: torch.Tensor
    ) -> list[tuple[torch.Tensor, ...]]:
        text = torch.cat(
            [text, text.new_zeros(self.text_len - text.size(0), text.size(1))]
        )
        context = self.text_embedding(text[None])
        context = torch.concat([self.img_emb.proj(clip), context], dim=1).to(text.dtype)
        return [block.cross_attn.context_kv(context) for block in self.blocks]

    def forward(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        *,
        y: torch.Tensor,
        context: list[tuple[torch.Tensor, ...]],
        audio: torch.Tensor,
        cache: dict[int, dict[str, torch.Tensor]],
        start: int,
        end: int,
        update_cache: bool,
        skip_audio: bool,
    ) -> torch.Tensor:
        x = torch.cat([latent, y], dim=0).to(y.dtype)
        x = self.patch_embedding(x.unsqueeze(0))
        grid = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        half = self.freq_dim // 2
        position = t.type(torch.float64)
        sinusoid = torch.outer(
            position, torch.pow(10000, -torch.arange(half).to(position).div(half))
        )
        e = self.time_embedding(
            torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).float()
        )
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        first = audio[:, :1]
        latter = rearrange(
            audio[:, 1:], "b (n_t n) w s c -> b n_t n w s c", n=self.vae_scale
        )
        middle = self.audio_window // 2
        latter = torch.concat(
            [
                rearrange(
                    latter[:, :, :1, : middle + 1], "b n_t n w s c -> b n_t (n w) s c"
                ),
                rearrange(
                    latter[:, :, 1:-1, middle : middle + 1],
                    "b n_t n w s c -> b n_t (n w) s c",
                ),
                rearrange(
                    latter[:, :, -1:, middle:], "b n_t n w s c -> b n_t (n w) s c"
                ),
            ],
            dim=2,
        )
        tokens = self.audio_proj(first, latter)
        audio = torch.concat(tokens.split(1), dim=2).to(x.dtype)
        if self.group is not None:
            x = x.chunk(self.world, dim=1)[self.rank]
        else:
            pass
        for index, block in enumerate(self.blocks):
            x = block(
                x,
                e0,
                grid,
                self.freqs,
                context[index],
                audio,
                cache[index],
                start,
                end,
                update_cache,
                skip_audio,
            )
        x = self.head(x, e)
        if self.group is not None:
            parts = [torch.empty_like(x) for _ in range(self.world)]
            dist.all_gather(parts, x.contiguous(), group=self.group)
            x = torch.cat(parts, dim=1)
        else:
            pass
        f, h, w = grid
        x = x[0, : f * h * w].view(f, h, w, *PATCH_SIZE, self.out_dim)
        x = torch.einsum("fhwpqrc->cfphqwr", x)
        return x.reshape(
            self.out_dim, f * PATCH_SIZE[0], h * PATCH_SIZE[1], w * PATCH_SIZE[2]
        )


__all__ = ["LiveActTransformer", "PATCH_SIZE"]
