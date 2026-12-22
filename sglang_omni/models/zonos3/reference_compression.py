# SPDX-License-Identifier: Apache-2.0
"""Zonos3 compressed audio context: codec codes of a reference or input clip become a few backbone rows.

The frozen dequantizer turns each frame's codes into the codec decoder's latent, a bidirectional encoder runs over each clip's latents, and several consecutive frames are projected into one row embedding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.zonos3.hf_config import Zonos3Config

QUERY_KEY_NORM_EPSILON = 1e-6
DEQUANTIZER_NORM_EPSILON = 1e-6


@dataclass(frozen=True, kw_only=True)
class ContextSegment:
    """One clip that fills the prompt rows from first_row on, frames_per_row frames each: int64 codec codes [frames, codebooks], or float32 latents [frames, latent] of the checkpoint's own wave encoder."""

    codes: torch.Tensor
    first_row: int
    frames_per_row: int

    @property
    def row_count(self) -> int:
        return math.ceil(self.codes.shape[0] / self.frames_per_row)


class CausalConvNeXtBlock(nn.Module):
    """Depthwise causal convolution, layer norm and a GELU MLP over one clip [frames, width]."""

    def __init__(self, width: int, intermediate_size: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dwconv = nn.Conv1d(width, width, kernel_size, groups=width)
        self.norm = nn.LayerNorm(width, eps=DEQUANTIZER_NORM_EPSILON)
        self.pwconv1 = nn.Linear(width, intermediate_size)
        self.pwconv2 = nn.Linear(intermediate_size, width)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        convolved = self.dwconv(
            F.pad(hidden_states.t().unsqueeze(0), (self.kernel_size - 1, 0))
        )[0].t()
        return hidden_states + self.pwconv2(F.gelu(self.pwconv1(self.norm(convolved))))


class Zonos3ContextDequantizer(nn.Module):
    """Frozen float32 map from one clip's codes [frames, codebooks] to the codec decoder's latents [frames, latent]."""

    def __init__(
        self,
        *,
        n_residual: int,
        codebook_size: int,
        codebook_dim: int,
        width: int,
        hidden: int,
        depth: int,
        latent_dim: int,
        kernel: int,
    ) -> None:
        """The parameter names are the keys of the dequantizer file's shape entry."""
        super().__init__()
        self.sem_codebook = nn.Embedding(codebook_size, codebook_dim)
        self.sem_out = nn.Linear(codebook_dim, width)
        self.head = nn.ModuleList(
            CausalConvNeXtBlock(width, hidden, kernel) for _ in range(depth)
        )
        self.head_out = nn.Linear(width, latent_dim)
        self.res_codebooks = nn.ModuleList(
            nn.Embedding(codebook_size, codebook_dim) for _ in range(n_residual)
        )
        self.res_out = nn.ModuleList(
            nn.Linear(codebook_dim, latent_dim) for _ in range(n_residual)
        )
        self.requires_grad_(False)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        hidden_states = self.sem_out(self.sem_codebook(codes[:, 0]))
        for block in self.head:
            hidden_states = block(hidden_states)
        latents = self.head_out(hidden_states)
        for codebook_index, (codebook, projection) in enumerate(
            zip(self.res_codebooks, self.res_out, strict=True), start=1
        ):
            latents = latents + projection(codebook(codes[:, codebook_index]))
        return latents


class ContextEncoderLayer(nn.Module):
    """Pre-norm bidirectional attention with QK norm and RoPE, then a SwiGLU feed-forward."""

    def __init__(self, config: Zonos3Config) -> None:
        super().__init__()
        size = config.context_encoder_size
        self.head_dimension = config.context_encoder_head_dim
        self.head_count = size // self.head_dimension
        self.epsilon = config.rms_norm_eps
        self.attention_norm = nn.RMSNorm(size, eps=config.rms_norm_eps)
        self.wqkv = nn.Linear(size, 3 * size, bias=False)
        self.wo = nn.Linear(size, size, bias=False)
        self.temp = nn.Parameter(torch.empty(1, self.head_count, 1))
        self.ffn_norm = nn.RMSNorm(size, eps=config.rms_norm_eps)
        self.w13 = nn.Linear(
            size, 2 * config.context_encoder_intermediate_size, bias=False
        )
        self.w2 = nn.Linear(config.context_encoder_intermediate_size, size, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor
    ) -> torch.Tensor:
        """hidden_states [frames, size] of one clip; cosines and sines [frames, 1, head dimension / 2] float32."""
        frame_count = hidden_states.shape[0]
        q, k, v = (
            self.wqkv(self.attention_norm(hidden_states))
            .view(frame_count, 3 * self.head_count, self.head_dimension)
            .split(self.head_count, dim=1)
        )
        q = F.rms_norm(
            q, (self.head_dimension,), None, QUERY_KEY_NORM_EPSILON
        ) * self.temp.abs().to(q.dtype)
        k = F.rms_norm(k, (self.head_dimension,), None, QUERY_KEY_NORM_EPSILON)
        q = rotate_pairs(q, cosines, sines)
        k = rotate_pairs(k, cosines, sines)
        attention_output = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        ).transpose(0, 1)
        hidden_states = hidden_states + self.wo(
            attention_output.reshape(frame_count, -1)
        )
        up, gate = self.w13(self.ffn_norm(hidden_states)).chunk(2, dim=-1)
        return hidden_states + self.w2(up * F.silu(gate))


def rotate_pairs(
    states: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor
) -> torch.Tensor:
    """Rotary embedding of states [frames, heads, head dimension] over interleaved pairs, computed in float32."""
    pairs = states.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    return (
        torch.stack(
            (even * cosines - odd * sines, even * sines + odd * cosines), dim=-1
        )
        .flatten(-2)
        .to(states.dtype)
    )


class Zonos3ContextEncoder(nn.Module):
    """Encoder over one clip's latents and the projection of frames_per_row encoder states into one row embedding."""

    def __init__(self, config: Zonos3Config) -> None:
        super().__init__()
        size = config.context_encoder_size
        self.frames_per_row = config.context_frames_per_row
        self.in_norm = nn.RMSNorm(config.context_latent_size, eps=config.rms_norm_eps)
        self.w_in = nn.Linear(config.context_latent_size, size, bias=False)
        self.layers = nn.ModuleList(
            ContextEncoderLayer(config) for _ in range(config.context_encoder_layers)
        )
        self.out_norm = nn.RMSNorm(size, eps=config.rms_norm_eps)
        self.proj1 = nn.Linear(
            self.frames_per_row * size, config.hidden_size, bias=False
        )
        self.proj2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        inverse_frequencies = 1.0 / config.rope_theta ** (
            torch.arange(0, config.context_encoder_head_dim, 2, dtype=torch.float32)
            / config.context_encoder_head_dim
        )
        self.register_buffer(
            "inverse_frequencies", inverse_frequencies, persistent=False
        )

    def forward(self, latents: torch.Tensor, frames_per_row: int) -> torch.Tensor:
        """Row embeddings [rows, hidden] of one clip's latents [frames, latent] grouped frames_per_row frames per row."""
        phases = torch.outer(
            torch.arange(latents.shape[0], device=latents.device, dtype=torch.float32),
            self.inverse_frequencies,
        ).unsqueeze(1)
        cosines, sines = phases.cos(), phases.sin()
        hidden_states = self.w_in(self.in_norm(latents))
        for layer in self.layers:
            hidden_states = layer(hidden_states, cosines, sines)
        return self.proj2(
            F.gelu(
                self.proj1(
                    group_frames(
                        self.out_norm(hidden_states),
                        frames_per_row,
                        self.frames_per_row,
                    )
                )
            )
        )


def group_frames(
    frames: torch.Tensor, frames_per_row: int, row_capacity: int
) -> torch.Tensor:
    """Frames [frames, width] concatenated frames_per_row per row into [rows, row_capacity * width]; missing frames and the slots past frames_per_row are zero."""
    frame_count, width = frames.shape
    row_count = math.ceil(frame_count / frames_per_row)
    padded_frames = frames.new_zeros((row_count * frames_per_row, width))
    padded_frames[:frame_count] = frames
    rows = F.pad(
        padded_frames.view(row_count, frames_per_row, width),
        (0, 0, 0, row_capacity - frames_per_row),
    )
    return rows.reshape(row_count, row_capacity * width)
