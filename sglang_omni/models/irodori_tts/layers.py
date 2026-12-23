# SPDX-License-Identifier: Apache-2.0
"""Layers shared by the Irodori-TTS encoders, Duration Predictor and diffusion transformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.irodori_tts.kernels import (
    Fp8Rows,
    Fp8Weight,
    GatedResidual,
    modulated_rms_norm,
    project,
    silu_and_mul,
    silu_and_mul_fp8,
)

ROTARY_BASE = 10000.0
# note (XXXXRT666): the sinusoidal timestep embedding scales flow time in [0, 1] by 1000, as in training
TIMESTEP_SCALE = 1000.0


class RMSNorm(nn.Module):
    """RMS norm over the last axis, accumulated in float32; a tuple shape learns one scale per leading position (per head)."""

    def __init__(self, shape: int | tuple[int, ...], eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(shape if isinstance(shape, tuple) else (shape,))
        )
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(hidden_states.dtype)
        if weight.dim() == 1:
            return F.rms_norm(hidden_states, (weight.shape[0],), weight, self.eps)
        else:
            return (
                F.rms_norm(hidden_states, (weight.shape[-1],), None, self.eps) * weight
            )


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.fused_weight: torch.Tensor | None = None
        self.fp8_weights: tuple[Fp8Weight, Fp8Weight] | None = None

    def fuse(self) -> None:
        """Run w1 and w3 as one GEMM; their weights become views of the fused weight."""
        self.fused_weight = torch.cat((self.w1.weight, self.w3.weight))
        self.w1.weight = nn.Parameter(
            self.fused_weight[: self.hidden_dim], requires_grad=False
        )
        self.w3.weight = nn.Parameter(
            self.fused_weight[self.hidden_dim :], requires_grad=False
        )

    def use_fp8(self) -> None:
        """Keep FP8 copies of the fused and output weights, which FP8 inputs multiply; call after fuse."""
        assert self.fused_weight is not None
        self.fp8_weights = (
            Fp8Weight.quantize(self.fused_weight),
            Fp8Weight.quantize(self.w2.weight),
        )

    def forward(self, hidden_states: torch.Tensor | Fp8Rows) -> torch.Tensor:
        """The MLP output in the weights' dtype; FP8 rows (M, dim) run both projections in FP8."""
        if isinstance(hidden_states, Fp8Rows):
            assert self.fused_weight is not None and self.fp8_weights is not None
            fused, output = self.fp8_weights
            gated = silu_and_mul_fp8(project(hidden_states, self.fused_weight, fused))
            return project(gated, self.w2.weight, output)
        elif self.fused_weight is None:
            return self.w2(F.silu(self.w1(hidden_states)) * self.w3(hidden_states))
        else:
            return self.w2(silu_and_mul(F.linear(hidden_states, self.fused_weight)))


class LowRankAdaLN(nn.Module):
    """AdaLN whose shift, scale and gate each get a low-rank residual; returns the modulated input and tanh(gate)."""

    def __init__(self, model_dim: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.shift_down = nn.Linear(model_dim, rank, bias=False)
        self.scale_down = nn.Linear(model_dim, rank, bias=False)
        self.gate_down = nn.Linear(model_dim, rank, bias=False)
        self.shift_up = nn.Linear(rank, model_dim, bias=True)
        self.scale_up = nn.Linear(rank, model_dim, bias=True)
        self.gate_up = nn.Linear(rank, model_dim, bias=True)

    def modulation(
        self, timestep_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shift, scale and tanh gate for a (B, 1, 3 * model_dim) timestep embedding."""
        shift, scale, gate = timestep_embedding.chunk(3, dim=-1)
        shift = self.shift_up(self.shift_down(F.silu(shift))) + shift
        scale = self.scale_up(self.scale_down(F.silu(scale))) + scale
        gate = self.gate_up(self.gate_down(F.silu(gate))) + gate
        return shift, scale, torch.tanh(gate)

    def normalize(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        shift_index: int,
        scale_index: int,
        token_rows: torch.Tensor,
        residual: GatedResidual | None = None,
        quantize: bool = False,
    ) -> torch.Tensor | Fp8Rows:
        """RMS-normed hidden states (N, D) scaled and shifted by rows shift_index and scale_index (1 + scale) of a (R, 6, D) modulation, in FP8 rows with quantize; a residual is first added into hidden_states in place."""
        return modulated_rms_norm(
            hidden_states,
            modulation,
            shift_index,
            scale_index,
            self.eps,
            token_rows,
            residual,
            quantize,
        )


def timestep_embedding(flow_times: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding (B, dim) in float32 of flow times (B,)."""
    half = dim // 2
    frequencies = TIMESTEP_SCALE * torch.exp(
        -torch.log(torch.tensor(ROTARY_BASE, device=flow_times.device))
        * torch.arange(half, device=flow_times.device, dtype=torch.float32)
        / half
    )
    angles = flow_times.float()[:, None] * frequencies[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def rotary_angles(positions: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Rotation angles (B, S, head_dim / 2) in float32 for per-row positions (B, S)."""
    inverse_frequencies = ROTARY_BASE ** (
        -torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
        / head_dim
    )
    return positions.float()[:, :, None] * inverse_frequencies


def rotate(states: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved pairs of states (B, S, H, D) by angles (B, S, D / 2)."""
    cos = angles.cos()[:, :, None]
    sin = angles.sin()[:, :, None]
    even = states.float()[..., 0::2]
    odd = states.float()[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2).to(states.dtype)


def rotate_half_heads(states: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate the first half of the heads of (B, S, H, D); the other half carries no position."""
    positioned, unpositioned = states.chunk(2, dim=-2)
    return torch.cat((rotate(positioned, angles), unpositioned), dim=-2)


def rotary_tables(
    frame_count: int,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cos and signed sin (frames, heads, head_dim) that rotate interleaved pairs of the first half of the heads; the other heads pass through."""
    angles = rotary_angles(torch.arange(frame_count, device=device)[None], head_dim)[
        0
    ].repeat_interleave(2, dim=-1)
    sign = torch.tensor([-1.0, 1.0], device=device).repeat(head_dim // 2)
    cos = torch.ones(frame_count, heads, head_dim, device=device)
    sin = torch.zeros(frame_count, heads, head_dim, device=device)
    cos[:, : heads // 2] = angles.cos()[:, None]
    sin[:, : heads // 2] = (angles.sin() * sign)[:, None]
    return cos.to(dtype), sin.to(dtype)


def patch_frames(
    latents: torch.Tensor, frame_mask: torch.Tensor, patch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group (B, S, D) frames into (B, ceil(S / patch), D * patch) patches; a patch is valid when any of its frames is."""
    batch_size, frame_count, dim = latents.shape
    latents = latents.masked_fill(~frame_mask[:, :, None], 0)
    padding = (-frame_count) % patch_size if frame_count else patch_size
    latents = F.pad(latents, (0, 0, 0, padding))
    frame_mask = F.pad(frame_mask, (0, padding))
    return (
        latents.reshape(batch_size, -1, dim * patch_size),
        frame_mask.reshape(batch_size, -1, patch_size).any(dim=-1),
    )


def masked_mean(states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of (B, S, D) over the valid positions of (B, S); zero for a row with none."""
    weights = mask[:, :, None].to(states.dtype)
    return (states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
