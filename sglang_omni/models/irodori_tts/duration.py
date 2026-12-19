# SPDX-License-Identifier: Apache-2.0
"""The Duration Predictor: frames of speech per text token, summed with tag handling.

Scope tags (<slow>...</slow> and the like) add no frames and scale the tokens they enclose by a predicted rate; the tokens of a closed [...] span are pooled into one unit with one frame count.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.irodori_tts.attention import device_tensor
from sglang_omni.models.irodori_tts.layers import RMSNorm, SwiGLU

MAX_LOG_RATE = 3.0
BRACKET_OPEN = 1
BRACKET_CLOSE_FIRST = 2
BRACKET_INSIDE_AFTER = 4
BRACKET_SELF_CLOSED = 8


def scope_token_pairs(
    special_tokens: tuple[str, ...], base_vocab_size: int
) -> list[tuple[int, int]]:
    """(open id, close id) of every <name> control token that has a </name>."""
    token_ids = {
        token: base_vocab_size + index for index, token in enumerate(special_tokens)
    }
    pairs = []
    for token, token_id in token_ids.items():
        closing = "</" + token[1:]
        if (
            token.startswith("<")
            and not token.startswith("</")
            and closing in token_ids
        ):
            pairs.append((token_id, token_ids[closing]))
        else:
            pass
    return pairs


@dataclass(frozen=True, kw_only=True)
class TokenLayout:
    """Per valid token, row-major: silent tokens add no frames, unit is the bracket unit index (-1 outside), scope_source the flat index of each enclosing open tag (-1 if none)."""

    silent: torch.Tensor
    unit: torch.Tensor
    scope_source: torch.Tensor
    has_silent: bool
    has_unit: bool
    has_scope: bool


def shift_right(values: torch.Tensor, fill: bool | int) -> torch.Tensor:
    return F.pad(values[:, :-1], (1, 0), value=fill)


def build_token_layout(
    token_ids: torch.Tensor,
    token_mask: torch.Tensor,
    bracket_codes: torch.Tensor,
    scope_pairs: list[tuple[int, int]],
) -> TokenLayout:
    """Layout of the valid tokens of right-padded token ids (B, S)."""
    batch_size, length = token_ids.shape
    positions = torch.arange(length, device=token_ids.device).expand(batch_size, length)
    codes = bracket_codes.long()[token_ids.clamp(0, bracket_codes.numel() - 1)]
    codes = torch.where(token_mask, codes, torch.zeros_like(codes))
    has_bracket = codes != 0
    scope_ids = sorted({token_id for pair in scope_pairs for token_id in pair})
    valid_tokens = token_ids[token_mask]
    has_any_scope_id = (
        bool(scope_ids)
        and valid_tokens.numel() > 0
        and int(valid_tokens.max()) >= scope_ids[0]
        and bool(
            torch.isin(
                valid_tokens, torch.tensor(scope_ids, dtype=token_ids.dtype)
            ).any()
        )
    )
    if not bool(has_bracket.any()) and not has_any_scope_id:
        return TokenLayout(
            silent=torch.empty(0, dtype=torch.bool),
            unit=torch.empty(0, dtype=torch.long),
            scope_source=torch.empty((0, len(scope_pairs)), dtype=torch.long),
            has_silent=False,
            has_unit=False,
            has_scope=False,
        )
    else:
        pass
    opens = (codes & BRACKET_OPEN) != 0
    close_first = (codes & BRACKET_CLOSE_FIRST) != 0
    inside_after = (codes & BRACKET_INSIDE_AFTER) != 0
    self_closed = (codes & BRACKET_SELF_CLOSED) != 0

    last_bracket = torch.where(has_bracket, positions, -1).cummax(dim=1).values
    state_after = inside_after.gather(1, last_bracket.clamp_min(0)) & (
        last_bracket >= 0
    )
    inside_before = shift_right(state_after, False)
    first_at_or_after = (
        torch.where(has_bracket, positions, length).flip(1).cummin(dim=1).values.flip(1)
    )
    next_bracket = F.pad(first_at_or_after[:, 1:], (0, 1), value=length)
    next_closes = close_first.gather(1, next_bracket.clamp_max(length - 1)) & (
        next_bracket < length
    )
    closed_at_open = opens & torch.where(inside_after, next_closes, self_closed)
    last_open = torch.where(opens, positions, -1).cummax(dim=1).values
    unit_closed = closed_at_open.gather(1, last_open.clamp_min(0)) & (last_open >= 0)
    member = token_mask & (inside_before | opens) & unit_closed
    silent = member.clone()

    flat_index = (token_mask.reshape(-1).long().cumsum(0) - 1).reshape(
        batch_size, length
    )
    sources = []
    for open_id, close_id in scope_pairs:
        is_open = token_mask & (token_ids == open_id)
        is_close = token_mask & (token_ids == close_id)
        silent = silent | is_open | is_close
        running = (is_open.long() - is_close.long()).cumsum(dim=1)
        depth = running - running.cummin(dim=1).values.clamp_max(0)
        inside = token_mask & (depth > 0) & ~is_open & ~is_close
        source = torch.full_like(positions, -1)
        for level in range(1, int(depth.max()) + 1):
            last = (
                torch.where(is_open & (depth == level), positions, -1)
                .cummax(dim=1)
                .values
            )
            at_level = inside & (depth == level) & (last >= 0)
            source = torch.where(
                at_level, flat_index.gather(1, last.clamp_min(0)), source
            )
        sources.append(source)

    silent_flat = silent[token_mask]
    flat_member = member[token_mask]
    unit_index = (member & opens)[token_mask].long().cumsum(0) - 1
    unit = torch.where(flat_member, unit_index, torch.full_like(unit_index, -1))
    scope_source = torch.stack(sources, dim=-1)[token_mask]
    return TokenLayout(
        silent=silent_flat,
        unit=unit,
        scope_source=scope_source,
        has_silent=bool(silent_flat.any()),
        has_unit=bool(flat_member.any()),
        has_scope=bool(scope_source.numel() > 0 and (scope_source >= 0).any()),
    )


class DurationBlock(nn.Module):
    """SwiGLU block modulated by the speaker, voice and style vectors."""

    def __init__(
        self, dim: int, speaker_dim: int, caption_dim: int, eps: float
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, dim)
        self.modulation = nn.Linear(speaker_dim, dim * 3, bias=True)
        self.voice_modulation = nn.Linear(caption_dim, dim * 3, bias=False)
        self.style_modulation = nn.Linear(caption_dim, dim * 3, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        speaker_vector: torch.Tensor,
        voice_vector: torch.Tensor,
        style_vector: torch.Tensor,
    ) -> torch.Tensor:
        modulation = (
            self.modulation(F.silu(speaker_vector))
            + self.voice_modulation(F.silu(voice_vector))
            + self.style_modulation(F.silu(style_vector))
        )
        shift, scale, gate = (part[:, None] for part in modulation.chunk(3, dim=-1))
        normed = self.norm(hidden_states) * (1.0 + scale) + shift
        return hidden_states + torch.tanh(gate) * self.mlp(normed)


class DurationPredictor(nn.Module):
    def __init__(
        self,
        *,
        text_dim: int,
        hidden_dim: int,
        layers: int,
        speaker_dim: int,
        caption_dim: int,
        vocab_size: int,
        scope_pairs: list[tuple[int, int]],
        eps: float,
    ) -> None:
        super().__init__()
        assert scope_pairs, "v5 checkpoints define scoped control tokens"
        self.scope_pairs = scope_pairs
        self.null_speaker = nn.Parameter(torch.zeros(speaker_dim))
        self.token_input_proj = nn.Linear(text_dim, hidden_dim)
        self.token_blocks = nn.ModuleList(
            DurationBlock(hidden_dim, speaker_dim, caption_dim, eps)
            for _ in range(layers)
        )
        self.token_out_norm = RMSNorm(hidden_dim, eps=eps)
        self.token_out_proj = nn.Linear(hidden_dim, 1)
        self.scope_rate_norm = RMSNorm(hidden_dim, eps=eps)
        self.scope_rate_out_proj = nn.Linear(hidden_dim, 1)
        self.register_buffer("bracket_codes", torch.zeros(vocab_size, dtype=torch.int8))
        self.host_bracket_codes: torch.Tensor | None = None
        self.unit_out_norm = RMSNorm(hidden_dim, eps=eps)
        self.unit_out_proj = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        text_states: torch.Tensor,
        host_ids: torch.Tensor,
        host_mask: torch.Tensor,
        speaker_vector: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vector: torch.Tensor,
        style_vector: torch.Tensor,
    ) -> torch.Tensor:
        """Predicted frames (B,) in float32 for right-padded text states, whose token ids and mask (B, L) are on the host.

        speaker_vector is each row's reference summary token; rows without a speaker use the learned null vector.
        """
        batch_size = text_states.shape[0]
        device = text_states.device
        speaker_vector = torch.where(
            has_speaker[:, None],
            speaker_vector,
            self.null_speaker[None].to(speaker_vector),
        )
        hidden_states = self.token_input_proj(text_states)
        for block in self.token_blocks:
            hidden_states = block(
                hidden_states, speaker_vector, voice_vector, style_vector
            )
        if self.host_bracket_codes is None:
            self.host_bracket_codes = self.bracket_codes.cpu()
        else:
            pass
        # note (XXXXRT666): the token layout depends only on the token ids, which the host has; built there it costs no device round trip, and skips tag/unit kernels when none are present
        host_layout = build_token_layout(
            host_ids, host_mask, self.host_bracket_codes, self.scope_pairs
        )
        valid = host_mask.flatten().nonzero().squeeze(1)
        rows = device_tensor(valid // host_ids.shape[1], torch.long, device)
        token_states = hidden_states.flatten(0, 1)[
            device_tensor(valid, torch.long, device)
        ]
        frames = F.softplus(
            self.token_out_proj(self.token_out_norm(token_states)).squeeze(-1).float()
        )
        if host_layout.has_scope:
            scope_source = device_tensor(host_layout.scope_source, torch.long, device)
            rates = (
                self.scope_rate_out_proj(self.scope_rate_norm(token_states))
                .squeeze(-1)
                .float()
            )
            gathered = rates[scope_source.clamp_min(0)]
            log_rate = torch.where(
                scope_source >= 0, gathered, torch.zeros_like(gathered)
            ).sum(dim=-1)
            frames = frames * torch.exp(log_rate.clamp(-MAX_LOG_RATE, MAX_LOG_RATE))
        else:
            pass
        if host_layout.has_silent:
            silent = device_tensor(host_layout.silent, torch.bool, device)
            frames = torch.where(silent, torch.zeros_like(frames), frames)
        else:
            pass
        if host_layout.has_unit:
            unit = device_tensor(host_layout.unit, torch.long, device)
            token_count = token_states.shape[0]
            member = unit >= 0
            unit_index = torch.where(member, unit, torch.full_like(unit, token_count))
            pooled = token_states.new_zeros(
                token_count + 1, token_states.shape[-1], dtype=torch.float32
            )
            pooled.index_add_(0, unit_index, token_states.float())
            unit_sizes = frames.new_zeros(token_count + 1).index_add_(
                0, unit_index, torch.ones_like(frames)
            )[:token_count]
            unit_means = (pooled[:token_count] / unit_sizes.clamp_min(1.0)[:, None]).to(
                token_states.dtype
            )
            unit_frames = F.softplus(
                self.unit_out_proj(self.unit_out_norm(unit_means)).squeeze(-1).float()
            ) / unit_sizes.clamp_min(1.0)
            unit_share = unit_frames[unit.clamp_min(0)]
            frames = frames + torch.where(
                member, unit_share, torch.zeros_like(unit_share)
            )
        else:
            pass
        return frames.new_zeros(batch_size).index_add_(0, rows, frames)
