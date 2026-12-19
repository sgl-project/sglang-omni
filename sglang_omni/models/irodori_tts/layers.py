# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Aratako. Adapted from Irodori-TTS; see LICENSE for the MIT notice.
"""Gated rotary attention and adaptive normalization for Irodori-TTS."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sglang_omni.models.irodori_tts.checkpoint import ModelConfig

ROPE_THETA: float = 10000.0


def rotary_frequencies(
    head_dim: int, sequence_length: int, device: torch.device
) -> Tensor:
    frequencies = 1.0 / (
        ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    angles = torch.outer(
        torch.arange(sequence_length, dtype=torch.float32), frequencies
    )
    return torch.complex(angles.cos(), angles.sin()).to(device)


def rotate(hidden_states: Tensor, frequencies: Tensor) -> Tensor:
    pairs = torch.view_as_complex(
        hidden_states.float().reshape(*hidden_states.shape[:-1], -1, 2)
    )
    return (
        torch.view_as_real(pairs * frequencies[None, :, None, :])
        .reshape_as(hidden_states)
        .to(hidden_states.dtype)
    )


class RMSNorm(nn.Module):
    def __init__(self, shape: int | tuple[int, int], eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape))
        self.eps = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        return (
            F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps)
            * self.weight
        ).to(hidden_states.dtype)


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(hidden_states)) * self.w3(hidden_states))


class Attention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, eps: float) -> None:
        super().__init__()
        self.heads = num_heads
        self.wq = nn.Linear(embed_dim, embed_dim, bias=False)
        self.wk = nn.Linear(embed_dim, embed_dim, bias=False)
        self.wv = nn.Linear(embed_dim, embed_dim, bias=False)
        self.wo = nn.Linear(embed_dim, embed_dim, bias=False)
        self.gate = nn.Linear(embed_dim, embed_dim, bias=False)
        self.q_norm = RMSNorm((num_heads, embed_dim // num_heads), eps)
        self.k_norm = RMSNorm((num_heads, embed_dim // num_heads), eps)

    def split_heads(self, hidden_states: Tensor) -> Tensor:
        return hidden_states.unflatten(-1, (self.heads, -1))

    def forward(
        self,
        hidden_states: Tensor,
        frequencies: Tensor,
        context: tuple[Tensor, Tensor] | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        queries = self.q_norm(self.split_heads(self.wq(hidden_states)))
        keys = self.k_norm(self.split_heads(self.wk(hidden_states)))
        values = self.split_heads(self.wv(hidden_states))
        if context is None:
            queries = rotate(queries, frequencies)
            keys = rotate(keys, frequencies)
        else:
            rotary_queries, plain_queries = queries.chunk(2, dim=2)
            rotary_keys, plain_keys = keys.chunk(2, dim=2)
            queries = torch.cat(
                (rotate(rotary_queries, frequencies), plain_queries), dim=2
            )
            keys = torch.cat((rotate(rotary_keys, frequencies), plain_keys), dim=2)
            keys = torch.cat(
                (keys, context[0].expand(hidden_states.shape[0], -1, -1, -1)), dim=1
            )
            values = torch.cat(
                (values, context[1].expand(hidden_states.shape[0], -1, -1, -1)), dim=1
            )
        attention_output = F.scaled_dot_product_attention(
            queries.transpose(1, 2),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            attn_mask=attention_mask,
        )
        return self.wo(
            attention_output.transpose(1, 2).reshape_as(hidden_states)
            * self.gate(hidden_states).sigmoid()
        )


class JointAttention(Attention):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(
            model_config.model_dim, model_config.num_heads, model_config.norm_eps
        )
        self.wk_text = nn.Linear(
            model_config.text_dim, model_config.model_dim, bias=False
        )
        self.wv_text = nn.Linear(
            model_config.text_dim, model_config.model_dim, bias=False
        )
        self.wk_speaker = nn.Linear(
            model_config.speaker_dim, model_config.model_dim, bias=False
        )
        self.wv_speaker = nn.Linear(
            model_config.speaker_dim, model_config.model_dim, bias=False
        )
        self.wk_caption = nn.Linear(
            model_config.caption_dim, model_config.model_dim, bias=False
        )
        self.wv_caption = nn.Linear(
            model_config.caption_dim, model_config.model_dim, bias=False
        )

    def project_context(
        self, condition_states: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        projections: dict[str, tuple[nn.Linear, nn.Linear]] = {
            "text": (self.wk_text, self.wv_text),
            "speaker": (self.wk_speaker, self.wv_speaker),
            "caption": (self.wk_caption, self.wv_caption),
        }
        projected_keys: list[Tensor] = []
        projected_values: list[Tensor] = []
        for condition_name, state in condition_states.items():
            key_projection, value_projection = projections[condition_name]
            projected_keys.append(self.k_norm(self.split_heads(key_projection(state))))
            projected_values.append(self.split_heads(value_projection(state)))
        return torch.cat(projected_keys, dim=1), torch.cat(projected_values, dim=1)


class LowRankAdaLN(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.eps = model_config.norm_eps
        self.shift_down = nn.Linear(
            model_config.model_dim, model_config.adaln_rank, bias=False
        )
        self.shift_up = nn.Linear(model_config.adaln_rank, model_config.model_dim)
        self.scale_down = nn.Linear(
            model_config.model_dim, model_config.adaln_rank, bias=False
        )
        self.scale_up = nn.Linear(model_config.adaln_rank, model_config.model_dim)
        self.gate_down = nn.Linear(
            model_config.model_dim, model_config.adaln_rank, bias=False
        )
        self.gate_up = nn.Linear(model_config.adaln_rank, model_config.model_dim)

    def forward(
        self, hidden_states: Tensor, timestep_modulation: Tensor
    ) -> tuple[Tensor, Tensor]:
        shift, scale, gate = timestep_modulation.chunk(3, dim=-1)
        shift = self.shift_up(self.shift_down(F.silu(shift))) + shift
        scale = self.scale_up(self.scale_down(F.silu(scale))) + scale
        gate = self.gate_up(self.gate_down(F.silu(gate))) + gate
        normalized = (
            F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps)
            * (1.0 + scale)
            + shift
        )
        return normalized, gate.tanh()


class DiffusionBlock(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.attention = JointAttention(model_config)
        self.mlp = SwiGLU(
            model_config.model_dim,
            int(model_config.model_dim * model_config.mlp_ratio),
        )
        self.attention_adaln = LowRankAdaLN(model_config)
        self.mlp_adaln = LowRankAdaLN(model_config)

    def forward(
        self,
        hidden_states: Tensor,
        timestep_modulation: Tensor,
        frequencies: Tensor,
        context: tuple[Tensor, Tensor],
        attention_mask: Tensor | None,
    ) -> Tensor:
        normalized, gate = self.attention_adaln(hidden_states, timestep_modulation)
        hidden_states = hidden_states + gate * self.attention(
            normalized, frequencies, context, attention_mask
        )
        normalized, gate = self.mlp_adaln(hidden_states, timestep_modulation)
        return hidden_states + gate * self.mlp(normalized)
