# SPDX-License-Identifier: Apache-2.0
# The inference path of KlingAIResearch/AvatarForcing's CausalWanModel, on Wan2.1 (Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0).
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 1536
FFN_DIM = 8960
FREQ_DIM = 256
TEXT_DIM = 4096
NUM_HEADS = 12
HEAD_DIM = DIM // NUM_HEADS
NUM_LAYERS = 30
LATENT_CHANNELS = 16
IN_CHANNELS = 2 * LATENT_CHANNELS + 1
PATCH = (1, 2, 2)
EPS = 1e-6
FRAMES_PER_LATENT = 4
# Note (Junnan Li): The audio condition is wav2vec 2.0's last hidden state and its 13 hidden states, one row per video frame.
AUDIO_LAYERS = 14
AUDIO_DIM = AUDIO_LAYERS * 768
AUDIO_HIDDEN = 32
# Note (Junnan Li): Blocks 2 to 15 add the audio token of a latent frame to every token of that frame.
AUDIO_BLOCKS = range(2, NUM_LAYERS // 2 + 1)
# Note (Junnan Li): The length of the authors' rotary table.
ROPE_FRAMES = 1024

# Note (Junnan Li): A block's keys, before their rotary position, and values, each (1, tokens, NUM_HEADS, HEAD_DIM).
LayerKeys = tuple[torch.Tensor, torch.Tensor]


def rope_frequencies() -> torch.Tensor:
    """The cosines and sines of every position, (ROPE_FRAMES, HEAD_DIM // 2, 2), the temporal, vertical and horizontal dimensions side by side."""
    side = 2 * (HEAD_DIM // 6)
    tables = []
    for dim in (HEAD_DIM - 2 * side, side, side):
        angles = torch.outer(
            torch.arange(ROPE_FRAMES),
            1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
        )
        tables.append(torch.polar(torch.ones_like(angles), angles))
    return torch.view_as_real(torch.cat(tables, dim=1))


def rope_table(
    frequencies: torch.Tensor, start_frame: int, frames: int, height: int, width: int
) -> torch.Tensor:
    """The cosine and sine of each token of a grid of latent frames from start_frame, (tokens, 1, HEAD_DIM // 2, 2)."""
    side = HEAD_DIM // 6
    temporal, vertical, horizontal = frequencies.split(
        [HEAD_DIM // 2 - 2 * side, side, side], dim=1
    )
    grid = (frames, height, width, -1, 2)
    return torch.cat(
        [
            temporal[start_frame : start_frame + frames, None, None].expand(grid),
            vertical[None, :height, None].expand(grid),
            horizontal[None, None, :width].expand(grid),
        ],
        dim=3,
    ).reshape(frames * height * width, 1, -1, 2)


def apply_rope(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    # Note (Junnan Li): The authors' complex float64 product, written out in real numbers, which torch.compile fuses and does not with complex ones.
    real, imag = x[0].to(torch.float64).unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = table.unbind(-1)
    return (
        torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1)
        .flatten(2)[None]
        .to(x.dtype)
    )


def sinusoidal_embedding(position: torch.Tensor) -> torch.Tensor:
    half = FREQ_DIM // 2
    position = position.to(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half))
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + EPS)).to(
            x.dtype
        ) * self.weight


def attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    ).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)
        self.o = nn.Linear(DIM, DIM)
        self.norm_q = RMSNorm(DIM)
        self.norm_k = RMSNorm(DIM)

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (NUM_HEADS, HEAD_DIM))

    def keys(self, x: torch.Tensor) -> LayerKeys:
        return self.heads(self.norm_k(self.k(x))), self.heads(self.v(x))


class SelfAttention(Attention):
    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        memory: list[LayerKeys],
        memory_rope: torch.Tensor | None,
    ) -> tuple[torch.Tensor, LayerKeys]:
        query = self.heads(self.norm_q(self.q(x)))
        key, value = self.keys(x)
        keys, values = apply_rope(key, rope), value
        if memory_rope is None:
            pass
        else:
            remembered = torch.cat([layer_key for layer_key, _ in memory], dim=1)
            keys = torch.cat([apply_rope(remembered, memory_rope), keys], dim=1)
            values = torch.cat([*(layer_value for _, layer_value in memory), value], 1)
        out = attention(apply_rope(query, rope), keys, values)
        return self.o(out.flatten(2)), (key, value)


class CrossAttention(Attention):
    def forward(self, x: torch.Tensor, prompt: LayerKeys) -> torch.Tensor:
        query = self.heads(self.norm_q(self.q(x)))
        return self.o(attention(query, *prompt).flatten(2))


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=EPS, elementwise_affine=False)
        self.self_attn = SelfAttention()
        self.norm3 = nn.LayerNorm(DIM, eps=EPS)
        self.cross_attn = CrossAttention()
        self.norm2 = nn.LayerNorm(DIM, eps=EPS, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(DIM, FFN_DIM),
            nn.GELU(approximate="tanh"),
            nn.Linear(FFN_DIM, DIM),
        )
        self.modulation = nn.Parameter(torch.empty(1, 6, DIM))

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        rope: torch.Tensor,
        memory: list[LayerKeys],
        memory_rope: torch.Tensor | None,
        prompt: LayerKeys,
    ) -> tuple[torch.Tensor, LayerKeys]:
        by_frame = (time.shape[1], -1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.unsqueeze(1) + time
        ).chunk(6, dim=2)
        attended, written = self.self_attn(
            (
                self.norm1(x).unflatten(1, by_frame) * (1 + scale_msa) + shift_msa
            ).flatten(1, 2),
            rope,
            memory,
            memory_rope,
        )
        x = x + (attended.unflatten(1, by_frame) * gate_msa).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), prompt)
        fed = self.ffn(
            (
                self.norm2(x).unflatten(1, by_frame) * (1 + scale_mlp) + shift_mlp
            ).flatten(1, 2)
        )
        return x + (fed.unflatten(1, by_frame) * gate_mlp).flatten(1, 2), written


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(DIM, eps=EPS, elementwise_affine=False)
        self.head = nn.Linear(DIM, math.prod(PATCH) * LATENT_CHANNELS)
        self.modulation = nn.Parameter(torch.empty(1, 2, DIM))

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation.unsqueeze(1) + time).chunk(2, dim=2)
        return self.head(
            self.norm(x).unflatten(1, (time.shape[1], -1)) * (1 + scale) + shift
        )


class AudioPack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(AUDIO_DIM * FRAMES_PER_LATENT, AUDIO_HIDDEN)
        self.norm_out = nn.LayerNorm(AUDIO_HIDDEN)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        """One token per latent frame from its four rows of audio, (1, latent frames, AUDIO_HIDDEN)."""
        packed = rows.unflatten(1, (-1, FRAMES_PER_LATENT)).flatten(2)
        return self.norm_out(self.proj(packed))


class AvatarForcingTransformer(nn.Module):
    """The authors' network, with the keys and values it remembers passed in instead of kept in a cache of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv3d(
            IN_CHANNELS, DIM, kernel_size=PATCH, stride=PATCH
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(TEXT_DIM, DIM), nn.GELU(approximate="tanh"), nn.Linear(DIM, DIM)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(FREQ_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, DIM * 6))
        self.blocks = nn.ModuleList([Block() for _ in range(NUM_LAYERS)])
        self.head = Head()
        self.audio_proj = AudioPack()
        self.audio_cond_projs = nn.ModuleList(
            [nn.Linear(AUDIO_HIDDEN, DIM) for _ in AUDIO_BLOCKS]
        )

    def prompt_keys(self, prompt: torch.Tensor) -> list[LayerKeys]:
        """Each block's cross-attention keys and values of the prompt's encoding, the same for every forward."""
        context = self.text_embedding(prompt)
        return [block.cross_attn.keys(context) for block in self.blocks]

    def forward(
        self,
        latents: torch.Tensor,
        condition: torch.Tensor,
        timesteps: torch.Tensor,
        audio: torch.Tensor,
        rope: torch.Tensor,
        prompt: list[LayerKeys],
        memories: tuple[list[LayerKeys], ...],
        memory_rope: torch.Tensor | None,
        kept_frames: int,
    ) -> tuple[torch.Tensor | None, list[LayerKeys]]:
        """The flow of latents (1, frames, LATENT_CHANNELS, H, W), or, with kept_frames, each block's keys and values of the last kept_frames frames.

        condition is the portrait's (1, LATENT_CHANNELS + 1, 1, H, W), audio four rows a frame, (1, rows, AUDIO_DIM), and memories what the blocks attend to before the latents' own tokens, at the positions of memory_rope.
        """
        frames = latents.shape[1]
        x = self.patch_embedding(
            torch.cat(
                [latents.transpose(1, 2), condition.expand(-1, -1, frames, -1, -1)],
                dim=1,
            )
        )
        height, width = x.shape[3:]
        frame_tokens = height * width
        x = x.flatten(2).transpose(1, 2)
        embedded = self.time_embedding(sinusoidal_embedding(timesteps).to(x.dtype))
        time = self.time_projection(embedded).unflatten(1, (6, DIM))[None]
        packed = self.audio_proj(audio)
        written = []
        for index, block in enumerate(self.blocks):
            if index in AUDIO_BLOCKS:
                heard = self.audio_cond_projs[index - AUDIO_BLOCKS.start](packed)
                x = x + heard[:, :, None].expand(-1, -1, frame_tokens, -1).flatten(1, 2)
            else:
                pass
            x, (key, value) = block(
                x,
                time,
                rope,
                [memory[index] for memory in memories],
                memory_rope,
                prompt[index],
            )
            if kept_frames:
                kept = kept_frames * frame_tokens
                written.append((key[:, -kept:], value[:, -kept:]))
            else:
                pass
        if kept_frames:
            return None, written
        else:
            patches = self.head(x, embedded[None, :, None])
        flow = (
            patches.unflatten(2, (height, width))
            .unflatten(4, (*PATCH[1:], LATENT_CHANNELS))
            .permute(0, 1, 6, 2, 4, 3, 5)
            .flatten(5, 6)
            .flatten(3, 4)
        )
        return flow, written


__all__ = [
    "AUDIO_DIM",
    "AudioPack",
    "AvatarForcingTransformer",
    "FRAMES_PER_LATENT",
    "LATENT_CHANNELS",
    "LayerKeys",
    "PATCH",
    "ROPE_FRAMES",
    "apply_rope",
    "rope_frequencies",
    "rope_table",
]
