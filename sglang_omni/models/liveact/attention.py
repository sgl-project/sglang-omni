# SPDX-License-Identifier: Apache-2.0
# The attention layers of SoulX-LiveAct's audio-driven Wan2.1 I2V 14B transformer with its ConvKV memory (Soul AI Lab, arXiv:2603.11746), on Wan2.1 (Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0).
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Note (Junnan Li): The KV cache holds 6 latent frames of memory (the reference frame, a compressed past and the last two frames) before the block's frames.
MEMORY_LATENTS = 6
MEMORY_KERNEL = 5
CLIP_TOKENS = 257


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
    # Note (Junnan Li): The authors' complex float64 product, written out in real numbers, which torch.compile fuses and does not with complex ones.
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
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float,
        group: dist.ProcessGroup | None,
        rank: int,
    ) -> None:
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
        self.group = group
        self.rank = rank

    def compress(self, frames: torch.Tensor) -> torch.Tensor:
        b, n, h, c = frames.shape
        channels = h * c
        first = self.rank * channels
        # Note (Junnan Li): The authors compress values with memory_proj_k too, and the checkpoint was trained that way.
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
            # Note (Junnan Li): The authors' two-GPU code splits the memory and the block between the GPUs by frames and compresses each GPU's own frames, so its memory differs from one GPU's.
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


__all__ = [
    "AudioAttention",
    "CrossAttention",
    "LayerNorm",
    "MEMORY_LATENTS",
    "SelfAttention",
    "rope_params",
]
