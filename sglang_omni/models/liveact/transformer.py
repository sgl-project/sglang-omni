# SPDX-License-Identifier: Apache-2.0
# SoulX-LiveAct's audio-driven Wan2.1 I2V 14B transformer with its ConvKV memory (Soul AI Lab, arXiv:2603.11746), on Wan2.1 (Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0).
from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

PATCH_SIZE = (1, 2, 2)
# Note (Junnan Li): the KV cache holds 6 latent frames of memory (the reference frame, a compressed past and the last two frames) and the 8 frames of the block.
MEMORY_LATENTS = 6
BLOCK_LATENTS = 8
MEMORY_KERNEL = 5
CLIP_TOKENS = 257


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half))
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_params(max_seq_len: int, dim: int, theta: float = 10000) -> torch.Tensor:
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.view_as_real(torch.polar(torch.ones_like(freqs), freqs))


def rope_apply(
    x: torch.Tensor, grid: tuple[int, int, int], freqs: torch.Tensor, start_frame: int
) -> torch.Tensor:
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    f0, f1, f2 = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    _, h, w = grid
    f = s // (h * w)
    table = torch.cat(
        [
            f0[start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            f1[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            f2[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(s, 1, -1, 2)
    # Note (Junnan Li): the authors' complex float64 product, written out in real numbers, which torch.compile fuses and does not with complex ones.
    real, imag = x[0].to(torch.float64).reshape(s, n, -1, 2).unbind(-1)
    cos, sin = table.unbind(-1)
    return (
        torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1)
        .flatten(2)
        .unsqueeze(0)
    )


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2).to(torch.bfloat16),
        k.transpose(1, 2).to(torch.bfloat16),
        v.transpose(1, 2).to(torch.bfloat16),
    ).transpose(1, 2)


def sequence_to_heads(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    world = dist.get_world_size(group)
    b, s, h, d = x.shape
    x = x.reshape(b, s, world, h // world, d).permute(2, 0, 1, 3, 4).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=group)
    return out.permute(1, 0, 2, 3, 4).reshape(b, world * s, h // world, d)


def heads_to_sequence(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    world = dist.get_world_size(group)
    b, s, h, d = x.shape
    x = x.reshape(b, world, s // world, h, d).permute(1, 0, 2, 3, 4).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=group)
    return out.permute(1, 2, 0, 3, 4).reshape(b, s // world, world * h, d)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (
            y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        ).type_as(x) * self.weight


class LayerNorm(nn.LayerNorm):
    def __init__(
        self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False
    ) -> None:
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            None if self.weight is None else self.weight.float(),
            None if self.bias is None else self.bias.float(),
            self.eps,
        ).to(x.dtype)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.memory_proj_k = nn.Conv1d(
            dim, dim, MEMORY_KERNEL, stride=MEMORY_KERNEL, groups=dim, bias=False
        )
        self.memory_proj_v = nn.Conv1d(
            dim, dim, MEMORY_KERNEL, stride=MEMORY_KERNEL, groups=dim, bias=False
        )
        self.group: dist.ProcessGroup | None = None

    def compress(self, frames: torch.Tensor) -> torch.Tensor:
        b, n, h, c = frames.shape
        channels = h * c
        first = 0 if self.group is None else dist.get_rank(self.group) * channels
        # Note (Junnan Li): the authors compress values with memory_proj_k too, and the checkpoint was trained that way.
        x = F.conv1d(
            frames.reshape(b, n, channels).transpose(1, 2),
            self.memory_proj_k.weight[first : first + channels],
            stride=MEMORY_KERNEL,
            groups=channels,
        )
        return x.view(b, h, c, n // MEMORY_KERNEL).permute(0, 3, 1, 2)

    def update_memory(self, cache: torch.Tensor, fs: int) -> None:
        m = MEMORY_LATENTS * fs
        if self.group is None:
            cache[:, 2 * fs : 3 * fs].copy_(self.compress(cache[:, 2 * fs : 7 * fs]))
            cache[:, 3 * fs : 4 * fs].copy_(self.compress(cache[:, 7 * fs : 12 * fs]))
        else:
            # Note (Junnan Li): the authors' two-GPU code splits the memory and the block between the GPUs by frames and compresses each GPU's own frames, so its memory differs from one GPU's.
            low = self.compress(
                torch.cat([cache[:, 2 * fs : 3 * fs], cache[:, m : m + 4 * fs]], dim=1)
            )
            high = self.compress(
                torch.cat(
                    [cache[:, 3 * fs : m], cache[:, m + 4 * fs : m + 6 * fs]], dim=1
                )
            )
            cache[:, 2 * fs : 3 * fs].copy_(low)
            cache[:, 3 * fs : 4 * fs].copy_(high)
        cache[:, 4 * fs : 6 * fs].copy_(cache[:, 12 * fs : 14 * fs])

    def forward(
        self,
        x: torch.Tensor,
        grid: tuple[int, int, int],
        freqs: torch.Tensor,
        cache: dict[str, torch.Tensor],
        start: int,
        end: int,
        update_cache: bool,
    ) -> torch.Tensor:
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        if self.group is not None:
            q, k, v = (sequence_to_heads(t, self.group) for t in (q, k, v))
        else:
            pass
        k_cache, v_cache = cache["k"], cache["v"]
        fs = grid[1] * grid[2]
        if update_cache:
            self.update_memory(k_cache, fs)
            self.update_memory(v_cache, fs)
        else:
            pass
        if start != 0:
            k_cache[:, MEMORY_LATENTS * fs :] = k
            v_cache[:, MEMORY_LATENTS * fs :] = v
        else:
            k_cache[:, : MEMORY_LATENTS * fs] = k
            v_cache[:, : MEMORY_LATENTS * fs] = v
        roped_q = rope_apply(q, grid, freqs, start // fs).type_as(v)
        roped_k = rope_apply(k_cache, grid, freqs, 0).type_as(v)
        out = attention(roped_q, roped_k[:, :end], v_cache[:, :end]).type_as(x)
        if self.group is not None:
            out = heads_to_sequence(out, self.group)
        else:
            pass
        return self.o(out.flatten(2))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = RMSNorm(dim, eps=eps)

    def context_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, ...]:
        context_img, context = context[:, :CLIP_TOKENS], context[:, CLIP_TOKENS:]
        b, n, d = context.size(0), self.num_heads, self.head_dim
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
        return k, v, k_img, v_img

    def forward(
        self, x: torch.Tensor, context: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        k, v, k_img, v_img = context
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        img_x = attention(q, k_img, v_img)
        x = attention(q, k, v)
        return self.o(x.flatten(2) + img_x.flatten(2))


class AudioAttention(nn.Module):
    def __init__(self, dim: int, audio_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(audio_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, x: torch.Tensor, audio: torch.Tensor, frames: int, start_frame: int
    ) -> torch.Tensor:
        audio = audio.squeeze(0)
        x = rearrange(x, "B (N_t S) C -> (B N_t) S C", N_t=frames)
        b, n, c = x.shape
        q = self.q_linear(x).view(b, n, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)
        b_a, n_a, _ = audio.shape
        kv = self.kv_linear(audio).view(b_a, n_a, 2, self.num_heads, self.head_dim)
        k, v = kv[start_frame : start_frame + b].permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = self.proj(x.transpose(1, 2).reshape(b, n, c))
        return rearrange(x, "(B N_t) S C -> B (N_t S) C", N_t=frames)


class Block(nn.Module):
    def __init__(
        self, dim: int, ffn_dim: int, num_heads: int, eps: float, audio_dim: int
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, eps)
        self.self_attn = SelfAttention(dim, num_heads, eps)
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
        e = (self.modulation.to(e.device) + e).chunk(6, dim=1)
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
            rank = (
                0
                if self.self_attn.group is None
                else dist.get_rank(self.self_attn.group)
            )
            x_a = self.audio_cross_attn(
                self.norm_x(x), audio, frames, start // fs + rank * frames
            )
            # Note (Junnan Li): the reference frame takes no speech.
            if start == 0 and rank == 0:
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
        e = (self.modulation.to(e.device) + e.unsqueeze(1)).chunk(2, dim=1)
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
    ) -> None:
        super().__init__()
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
            [Block(dim, ffn_dim, num_heads, eps, output_dim) for _ in range(num_layers)]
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

    def parallelize(self, group: dist.ProcessGroup) -> None:
        for block in self.blocks:
            block.self_attn.group = group

    def embed_context(
        self, text: torch.Tensor, clip: torch.Tensor
    ) -> list[tuple[torch.Tensor, ...]]:
        """Every block's cross-attention keys and values of the prompt and the portrait, which a Session's steps share."""
        text = torch.cat(
            [text, text.new_zeros(self.text_len - text.size(0), text.size(1))]
        )
        context = self.text_embedding(text[None])
        context = torch.concat([self.img_emb.proj(clip), context], dim=1).to(text.dtype)
        return [block.cross_attn.context_kv(context) for block in self.blocks]

    def audio_tokens(self, audio: torch.Tensor) -> torch.Tensor:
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
        return torch.concat(tokens.split(1), dim=2)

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
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        audio = self.audio_tokens(audio.to(device=x.device, dtype=x.dtype)).to(x.dtype)
        group = self.blocks[0].self_attn.group
        if group is not None:
            x = x.chunk(dist.get_world_size(group), dim=1)[dist.get_rank(group)]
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
        if group is not None:
            parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
            dist.all_gather(parts, x.contiguous(), group=group)
            x = torch.cat(parts, dim=1)
        else:
            pass
        f, h, w = grid
        x = x[0, : f * h * w].view(f, h, w, *PATCH_SIZE, self.out_dim)
        x = torch.einsum("fhwpqrc->cfphqwr", x)
        return x.reshape(
            self.out_dim, f * PATCH_SIZE[0], h * PATCH_SIZE[1], w * PATCH_SIZE[2]
        )


__all__ = ["BLOCK_LATENTS", "MEMORY_LATENTS", "LiveActTransformer"]
