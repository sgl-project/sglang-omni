# SPDX-License-Identifier: Apache-2.0
"""User-channel fusion and causal audio yield heads for AmphionLive-1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from sglang_omni.models.amphionlive.spec import (
    SUPPORTED_YIELD_READOUT_MODES,
    AmphionLiveSpec,
    YieldAudioSpec,
    YieldReadoutMode,
)

CONTROL_SLOTS = 5
YIELD_CONTROL_SLOT = 0
OPEN_USER_NORM_EPS = 1e-6
DEFAULT_FUSION_LAYERS = 2
DEFAULT_FUSION_HEADS = 8
DEFAULT_FUSION_FFN_MULT = 4


def validate_null_logit_penalty(penalty_value: float) -> float:
    """Validate that the auxiliary null-readout logit penalty is finite and nonnegative."""
    penalty = float(penalty_value)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError("yield_null_logit_penalty must be finite and nonnegative")
    else:
        return penalty


def distribute_lookback_frames(
    total_lookback_frames: int, num_layers: int
) -> list[int]:
    """Split a total causal lookback span across transformer layers."""
    if total_lookback_frames < 0 or num_layers < 1:
        raise ValueError(
            "total_lookback_frames must be nonnegative and num_layers must be positive"
        )
    else:
        return [
            total_lookback_frames // num_layers
            + int(layer_index < total_lookback_frames % num_layers)
            for layer_index in range(num_layers)
        ]


def compute_layer_output_lengths(lookbacks: list[int], output_tokens: int) -> list[int]:
    """Compute minimum trailing positions each causal layer must emit for output_tokens."""
    remaining_tokens = output_tokens
    layer_output_lengths: list[int] = []
    for layer_lookback in reversed(lookbacks):
        layer_output_lengths.append(remaining_tokens)
        remaining_tokens += layer_lookback
    layer_output_lengths.reverse()
    return layer_output_lengths


class AudioProjector(nn.Module):
    """LayerNorm and two-layer GELU MLP from frozen encoder frames to Thinker embeddings."""

    def __init__(self, input_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        hidden_features = self.fc1(self.norm(encoder_frames))
        return self.fc2(F.gelu(hidden_features))


class BandedWindowLayer(nn.Module):
    """Pre-norm GELU transformer layer with causal banded relative attention bias."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_dim: int,
        lookback_frames: int,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        else:
            pass
        self.num_heads = num_heads
        self.lookback = lookback_frames
        self.norm1 = nn.LayerNorm(model_dim)
        self.qkv = nn.Linear(model_dim, 3 * model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.linear1 = nn.Linear(model_dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, model_dim)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, lookback_frames + 1))

    def forward(
        self,
        sequence_features: torch.Tensor,
        *,
        output_tokens: int | None = None,
        valid_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, model_dim = sequence_features.shape
        head_dim = model_dim // self.num_heads
        if output_tokens is None or output_tokens >= sequence_length:
            query_length = sequence_length
            key_start = 0
            kv_features = sequence_features
        else:
            query_length = output_tokens
            query_start = sequence_length - query_length
            key_start = max(0, query_start - self.lookback)
            kv_features = sequence_features[:, key_start:]
        key_length = int(kv_features.shape[1])
        qkv_projected = (
            self.qkv(self.norm1(kv_features))
            .view(batch_size, key_length, 3, self.num_heads, head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if query_length < key_length:
            query = qkv_projected[0][:, :, -query_length:, :]
        else:
            query = qkv_projected[0]
        key = qkv_projected[1]
        value = qkv_projected[2]
        query_positions = torch.arange(
            sequence_length - query_length,
            sequence_length,
            device=sequence_features.device,
        )
        key_positions = torch.arange(
            key_start,
            sequence_length,
            device=sequence_features.device,
        )
        frame_distance = query_positions[:, None] - key_positions[None, :]
        attention_bias = self.relative_bias[:, frame_distance.clamp(0, self.lookback)]
        attention_bias = attention_bias.masked_fill(
            (frame_distance < 0) | (frame_distance > self.lookback),
            float("-inf"),
        )
        attention_mask = attention_bias.to(query.dtype).unsqueeze(0)
        if valid_start is not None:
            invalid_keys = key_positions[None, :] < valid_start[:, None]
            valid_queries = query_positions[None, :] >= valid_start[:, None]
            ragged_mask = valid_queries[:, :, None] & invalid_keys[:, None, :]
            attention_mask = attention_mask.expand(batch_size, -1, -1, -1).masked_fill(
                ragged_mask.unsqueeze(1), float("-inf")
            )
        else:
            pass
        attention_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
        )
        if query_length < sequence_length:
            residual_features = sequence_features[:, -query_length:]
        else:
            residual_features = sequence_features
        attended = residual_features + self.out_proj(
            attention_output.transpose(1, 2).reshape(
                batch_size, query_length, model_dim
            )
        )
        return attended + self.linear2(F.gelu(self.linear1(self.norm2(attended))))


class UserChannelFusion(nn.Module):
    """Causal window fusion mixing assistant carrier embeddings with user audio frames."""

    def __init__(
        self,
        hidden_size: int,
        *,
        dim: int = 1024,
        window_frames: int = 38,
        num_layers: int = DEFAULT_FUSION_LAYERS,
        num_heads: int = DEFAULT_FUSION_HEADS,
        ffn_mult: int = DEFAULT_FUSION_FFN_MULT,
        open_user_norm: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.dim = int(dim)
        self.window_frames = int(window_frames)
        self.carrier_proj = nn.Linear(self.hidden_size, self.dim, bias=False)
        self.user_proj = nn.Linear(self.hidden_size, self.dim, bias=False)
        self.window_pad = nn.Parameter(torch.zeros(self.dim))
        self.lookbacks = distribute_lookback_frames(self.window_frames - 1, num_layers)
        self.window_transformer = nn.ModuleList(
            [
                BandedWindowLayer(
                    self.dim,
                    num_heads,
                    ffn_mult * self.dim,
                    layer_lookback,
                )
                for layer_lookback in self.lookbacks
            ]
        )
        self.norm = nn.LayerNorm(self.dim)
        self.up_proj = nn.Linear(self.dim, self.hidden_size, bias=False)
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.open_user_scale = nn.Parameter(torch.zeros(()))
        self.open_user_norm = bool(open_user_norm)
        if self.open_user_norm:
            self.register_buffer("text_rms", torch.zeros(()))
        else:
            pass

    def run_window(
        self,
        projected_frames: torch.Tensor,
        *,
        output_tokens: int | None = None,
        left_pad_frames: int | None = None,
    ) -> torch.Tensor:
        pad_count = (
            self.window_frames - 1 if left_pad_frames is None else left_pad_frames
        )
        if pad_count > 0:
            pad_prefix = self.window_pad.to(projected_frames.dtype).expand(
                projected_frames.shape[0], pad_count, -1
            )
            window_states = torch.cat([pad_prefix, projected_frames], dim=1)
        else:
            window_states = projected_frames
        requested_output = (
            int(projected_frames.shape[1]) if output_tokens is None else output_tokens
        )
        layer_lengths = compute_layer_output_lengths(self.lookbacks, requested_output)
        for layer, layer_output_tokens in zip(self.window_transformer, layer_lengths):
            window_states = layer(window_states, output_tokens=layer_output_tokens)
        return window_states

    def forward(
        self,
        text_embeds: torch.Tensor,
        user_embeds: torch.Tensor,
        is_closed_slot: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse text and user embeddings across the causal window.

        Args:
            text_embeds: Assistant or control embeddings with shape [B, T, H].
            user_embeds: Projected user audio embeddings with shape [B, T, H].
            is_closed_slot: Boolean mask with shape [B, T] selecting closed listening slots.
            history: Optional earlier projected frames with shape [B, W, dim].

        Returns:
            Tuple of fused Thinker input embeddings [B, T, H] and this call's projected frames [B, T, dim].
        """
        closed_mask = is_closed_slot.unsqueeze(-1)
        carrier_embeds = torch.where(closed_mask, user_embeds, text_embeds)
        projected_frames = self.carrier_proj(carrier_embeds) + self.user_proj(
            user_embeds
        )
        step_count = int(projected_frames.shape[1])
        max_lookback = self.window_frames - 1
        if history is None or max_lookback == 0:
            window_output = self.run_window(
                projected_frames,
                output_tokens=step_count,
                left_pad_frames=max_lookback,
            )
        else:
            history_tail = history[:, -max_lookback:]
            history_length = int(history_tail.shape[1])
            combined_frames = torch.cat(
                [history_tail.to(projected_frames.dtype), projected_frames], dim=1
            )
            window_output = self.run_window(
                combined_frames,
                output_tokens=step_count,
                left_pad_frames=max(0, max_lookback - history_length),
            )
        open_user_embeds = torch.where(
            closed_mask, torch.zeros_like(user_embeds), user_embeds
        )
        if self.open_user_norm:
            rms_scale = (
                open_user_embeds.float()
                .pow(2)
                .mean(dim=-1, keepdim=True)
                .add(OPEN_USER_NORM_EPS)
                .sqrt()
            )
            open_user_embeds = (
                open_user_embeds.float() * (self.text_rms / rms_scale)
            ).to(user_embeds.dtype)
        else:
            pass
        fused_embeds = (
            carrier_embeds
            + self.open_user_scale * open_user_embeds
            + self.residual_scale * self.up_proj(self.norm(window_output))
        )
        return fused_embeds, projected_frames

    def forward_batched_histories(
        self,
        text_embeds: torch.Tensor,
        user_embeds: torch.Tensor,
        is_closed_slot: torch.Tensor,
        histories: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run causal fusion for a batch of sessions with independent history lengths."""
        batch_size = int(text_embeds.shape[0])
        if len(histories) != batch_size:
            raise ValueError(
                f"fusion histories count {len(histories)} does not match batch_size {batch_size}"
            )
        else:
            pass
        max_lookback = self.window_frames - 1
        if max_lookback == 0 or all(history is None for history in histories):
            return self.forward(text_embeds, user_embeds, is_closed_slot, history=None)
        elif all(
            history is not None and int(history.shape[1]) >= max_lookback
            for history in histories
        ):
            stacked_history = torch.cat(
                [
                    history[:, -max_lookback:]
                    for history in histories
                    if history is not None
                ],
                dim=0,
            )
            return self.forward(
                text_embeds, user_embeds, is_closed_slot, history=stacked_history
            )
        else:
            # Left-filling shorter session histories with window_pad matches per-session run_window exactly.
            stacked_history = (
                self.window_pad.to(device=text_embeds.device, dtype=text_embeds.dtype)
                .view(1, 1, self.dim)
                .expand(batch_size, max_lookback, self.dim)
                .clone()
            )
            for row_index, history in enumerate(histories):
                if history is not None and int(history.shape[1]) > 0:
                    take_frames = min(int(history.shape[1]), max_lookback)
                    stacked_history[row_index, max_lookback - take_frames :] = history[
                        0, -take_frames:
                    ].to(device=text_embeds.device, dtype=text_embeds.dtype)
                else:
                    pass
            return self.forward(
                text_embeds, user_embeds, is_closed_slot, history=stacked_history
            )


class CausalAudioYieldHead(nn.Module):
    """Causal banded audio-window transformer predicting residual barge-in yield logits."""

    def __init__(
        self,
        hidden_size: int,
        audio_dim: int,
        *,
        dim: int = 1024,
        window_frames: int = 37,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_mult: int = 4,
        banded: bool = True,
        null_hidden: bool = True,
    ) -> None:
        super().__init__()
        dimension_values = (
            hidden_size,
            audio_dim,
            dim,
            window_frames,
            num_layers,
            num_heads,
            ffn_mult,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in dimension_values
        ):
            raise ValueError(
                "yield audio dimensions, window, and layer counts must be positive integers"
            )
        else:
            pass
        if dim % num_heads != 0:
            raise ValueError("yield audio dim must be divisible by num_heads")
        else:
            pass

        self.window_frames = window_frames
        self.num_heads = num_heads
        self.banded = bool(banded)
        self.null_hidden: nn.Parameter | None
        if null_hidden:
            self.null_hidden = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.null_hidden = None

        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, dim),
        )
        self.thinker_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, dim),
        )
        self.lookbacks = distribute_lookback_frames(window_frames - 1, num_layers)
        if self.banded:
            self.layers = nn.ModuleList(
                [
                    BandedWindowLayer(dim, num_heads, ffn_mult * dim, lookback_frames)
                    for lookback_frames in self.lookbacks
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        dim,
                        num_heads,
                        ffn_mult * dim,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in self.lookbacks
                ]
            )
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def run_audio_layers(
        self,
        projected_sequence: torch.Tensor,
        *,
        frame_count: int,
        valid_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        window_states = projected_sequence
        if self.banded:
            layer_lengths = compute_layer_output_lengths(self.lookbacks, frame_count)
            current_valid_start = valid_start
            for layer, layer_output_tokens in zip(self.layers, layer_lengths):
                input_length = int(window_states.shape[1])
                window_states = layer(
                    window_states,
                    output_tokens=layer_output_tokens,
                    valid_start=current_valid_start,
                )
                if current_valid_start is not None:
                    dropped_prefix = input_length - int(window_states.shape[1])
                    if dropped_prefix > 0:
                        current_valid_start = (
                            current_valid_start - dropped_prefix
                        ).clamp(min=0)
                    else:
                        pass
                else:
                    pass
            return window_states[:, -frame_count:]
        else:
            sequence_length = int(window_states.shape[1])
            frame_positions = torch.arange(sequence_length, device=window_states.device)
            frame_distance = frame_positions[:, None] - frame_positions[None, :]
            if valid_start is not None:
                invalid_keys = frame_positions[None, :] < valid_start[:, None]
                valid_queries = frame_positions[None, :] >= valid_start[:, None]
                ragged_mask = valid_queries[:, :, None] & invalid_keys[:, None, :]
            else:
                ragged_mask = None
            for layer, lookback_frames in zip(self.layers, self.lookbacks):
                base_mask = (frame_distance < 0) | (frame_distance > lookback_frames)
                if ragged_mask is not None:
                    batch_mask = base_mask.unsqueeze(0) | ragged_mask
                    expanded_mask = batch_mask.repeat_interleave(self.num_heads, dim=0)
                    window_states = layer(window_states, src_mask=expanded_mask)
                else:
                    window_states = layer(window_states, src_mask=base_mask)
            return window_states[:, -frame_count:]

    def encode_audio(
        self,
        encoder_frames: torch.Tensor,
        audio_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the causal audio window over physical encoder frames."""
        if encoder_frames.ndim != 3 or encoder_frames.shape[1] == 0:
            raise ValueError(
                "yield head expects non-empty encoder frames with shape [B, T, D]"
            )
        else:
            pass
        projected_audio = self.audio_proj(
            encoder_frames.to(self.audio_proj[1].weight.dtype)
        )
        if audio_history is not None:
            if (
                audio_history.ndim != 3
                or audio_history.shape[0] != projected_audio.shape[0]
                or audio_history.shape[2] != projected_audio.shape[2]
            ):
                raise ValueError("invalid yield audio history shape")
            else:
                projected_sequence = torch.cat(
                    [audio_history.to(projected_audio), projected_audio], dim=1
                )
        else:
            projected_sequence = projected_audio

        frame_count = int(encoder_frames.shape[1])
        audio_context = self.run_audio_layers(
            projected_sequence, frame_count=frame_count, valid_start=None
        )
        keep_frames = self.window_frames - 1
        if keep_frames > 0:
            updated_history = projected_sequence[:, -keep_frames:]
        else:
            updated_history = projected_sequence[:, :0]
        return audio_context, updated_history

    def encode_audio_batched_histories(
        self,
        encoder_frames: torch.Tensor,
        audio_histories: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the causal audio window for a batch of sessions with independent history lengths."""
        if encoder_frames.ndim != 3 or encoder_frames.shape[1] == 0:
            raise ValueError(
                "yield head expects non-empty encoder frames with shape [B, T, D]"
            )
        else:
            pass
        batch_size = int(encoder_frames.shape[0])
        if len(audio_histories) != batch_size:
            raise ValueError(
                f"yield audio_histories count {len(audio_histories)} does not match batch_size {batch_size}"
            )
        else:
            pass
        projected_audio = self.audio_proj(
            encoder_frames.to(self.audio_proj[1].weight.dtype)
        )
        keep_frames = self.window_frames - 1
        history_lengths = [
            0 if history is None else min(int(history.shape[1]), keep_frames)
            for history in audio_histories
        ]
        max_history = max(history_lengths) if history_lengths else 0
        min_history = min(history_lengths) if history_lengths else 0

        if max_history == 0:
            projected_sequence = projected_audio
            valid_start: torch.Tensor | None = None
        elif min_history == max_history:
            stacked_history = torch.cat(
                [
                    history[:, -max_history:].to(projected_audio)
                    for history in audio_histories
                    if history is not None
                ],
                dim=0,
            )
            projected_sequence = torch.cat([stacked_history, projected_audio], dim=1)
            valid_start = None
        else:
            stacked_history = projected_audio.new_zeros(
                (batch_size, max_history, int(projected_audio.shape[2]))
            )
            valid_start_values: list[int] = []
            for row_index, (history, history_length) in enumerate(
                zip(audio_histories, history_lengths)
            ):
                pad_length = max_history - history_length
                valid_start_values.append(pad_length)
                if history is not None and history_length > 0:
                    stacked_history[row_index, pad_length:] = history[
                        0, -history_length:
                    ].to(projected_audio)
                else:
                    pass
            projected_sequence = torch.cat([stacked_history, projected_audio], dim=1)
            valid_start = torch.tensor(
                valid_start_values,
                dtype=torch.long,
                device=projected_audio.device,
            )

        frame_count = int(encoder_frames.shape[1])
        audio_context = self.run_audio_layers(
            projected_sequence, frame_count=frame_count, valid_start=valid_start
        )
        updated_histories: list[torch.Tensor] = []
        for row_index, history_length in enumerate(history_lengths):
            if keep_frames > 0:
                retained_frames = min(history_length + frame_count, keep_frames)
                updated_histories.append(
                    projected_sequence[row_index : row_index + 1, -retained_frames:]
                    .detach()
                    .clone()
                )
            else:
                updated_histories.append(
                    projected_sequence[row_index : row_index + 1, :0].detach().clone()
                )
        return audio_context, updated_histories

    def score_audio_context(
        self,
        hidden_states: torch.Tensor,
        audio_context: torch.Tensor,
    ) -> torch.Tensor:
        """Compute residual yield logits from Thinker hidden states and encoded audio context."""
        thinker_context = self.thinker_proj(
            hidden_states.to(self.thinker_proj[1].weight.dtype)
        )
        combined_features = torch.cat([thinker_context, audio_context], dim=-1)
        return self.readout(combined_features).squeeze(-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_frames: torch.Tensor,
        audio_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            hidden_states.ndim != 3
            or encoder_frames.ndim != 3
            or hidden_states.shape[:2] != encoder_frames.shape[:2]
        ):
            raise ValueError(
                "yield head expects aligned hidden and audio tensors [B, T, D]"
            )
        else:
            pass
        audio_context, updated_history = self.encode_audio(
            encoder_frames, audio_history
        )
        residual_logits = self.score_audio_context(hidden_states, audio_context)
        return residual_logits, updated_history


@dataclass(frozen=True, kw_only=True)
class YieldReadoutResult:
    """Outputs from one state-aware yield-head evaluation."""

    selected_logits: torch.Tensor
    audio_history: torch.Tensor | None
    real_logits: torch.Tensor
    null_logits: torch.Tensor | None


@dataclass(frozen=True, kw_only=True)
class BatchedYieldReadoutResult:
    """Outputs from one batched multi-session state-aware yield-head evaluation."""

    selected_logits: torch.Tensor
    audio_histories: list[torch.Tensor | None]
    real_logits: torch.Tensor
    null_logits: torch.Tensor | None


class DuplexHeads(nn.Module):
    """Container matching duplex_heads.safetensors keys for Thinker Stage 1."""

    def __init__(
        self,
        *,
        hidden_size: int,
        encoder_dim: int,
        fusion_dim: int,
        fusion_window_frames: int,
        open_user_norm: bool,
        yield_audio: YieldAudioSpec | None,
    ) -> None:
        super().__init__()
        self.audio_proj = AudioProjector(encoder_dim, hidden_size)
        self.fusion = UserChannelFusion(
            hidden_size,
            dim=fusion_dim,
            window_frames=fusion_window_frames,
            open_user_norm=open_user_norm,
        )
        self.control_embedding = nn.Embedding(CONTROL_SLOTS, hidden_size)
        self.control_head = nn.Linear(hidden_size, CONTROL_SLOTS)
        self.audio_yield_head: CausalAudioYieldHead | None
        if yield_audio is not None:
            if yield_audio.audio_dim != encoder_dim:
                raise ValueError(
                    "yield audio_dim must match encoder_dim: "
                    f"{yield_audio.audio_dim} != {encoder_dim}"
                )
            else:
                pass
            self.audio_yield_head = CausalAudioYieldHead(
                hidden_size,
                encoder_dim,
                dim=yield_audio.dim,
                window_frames=yield_audio.window_frames,
                num_layers=yield_audio.num_layers,
                num_heads=yield_audio.num_heads,
                ffn_mult=yield_audio.ffn_mult,
                banded=yield_audio.banded,
                null_hidden=yield_audio.null_hidden,
            )
        else:
            self.audio_yield_head = None

    @classmethod
    def from_spec(
        cls,
        spec: AmphionLiveSpec,
        *,
        device: torch.device | str = "cpu",
        weights_path: Path | None = None,
    ) -> DuplexHeads:
        """Instantiate DuplexHeads from AmphionLiveSpec and load duplex_heads.safetensors."""
        resolved_weights = (
            spec.duplex_heads_path if weights_path is None else Path(weights_path)
        )
        if not resolved_weights.is_file():
            raise FileNotFoundError(
                f"Duplex heads weights not found at {resolved_weights}"
            )
        else:
            pass
        module = cls(
            hidden_size=spec.hidden_size,
            encoder_dim=spec.encoder_dim,
            fusion_dim=spec.fusion_dim,
            fusion_window_frames=spec.fusion_window_frames,
            open_user_norm=spec.open_user_norm,
            yield_audio=spec.yield_audio,
        )
        state_dict = load_file(str(resolved_weights), device="cpu")
        module.load_state_dict(state_dict, strict=True)
        module.to(device=device)
        module.eval()
        return module

    def project_user(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        """Project raw 1024-dim encoder frames into Thinker embedding space."""
        projector_weight = self.audio_proj.norm.weight
        aligned_frames = encoder_frames.to(
            device=projector_weight.device, dtype=projector_weight.dtype
        )
        return self.audio_proj(aligned_frames)

    def yield_control_embedding(self, dtype: torch.dtype) -> torch.Tensor:
        """Return the learned control embedding fed on the slot after a yield."""
        return self.control_embedding.weight[YIELD_CONTROL_SLOT].to(dtype=dtype)

    def apply_null_hidden(
        self,
        hidden_states: torch.Tensor,
        drop_hidden_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.audio_yield_head is None or self.audio_yield_head.null_hidden is None:
            raise ValueError(
                "dropping Thinker hidden states requires a yield head with null_hidden"
            )
        else:
            null_vector = self.audio_yield_head.null_hidden.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
            return torch.where(
                drop_hidden_mask.to(hidden_states.device)[..., None],
                null_vector,
                hidden_states,
            )

    def score_legacy_and_residual(
        self,
        hidden_states: torch.Tensor,
        audio_context: torch.Tensor | None,
        squeeze_dims: int,
    ) -> torch.Tensor:
        legacy_logits = self.control_head(
            hidden_states.to(self.control_head.weight.dtype)
        )[..., YIELD_CONTROL_SLOT]
        if self.audio_yield_head is None or audio_context is None:
            return legacy_logits
        else:
            expanded_hidden = hidden_states
            for _ in range(squeeze_dims):
                expanded_hidden = expanded_hidden.unsqueeze(0)
            residual_logits = self.audio_yield_head.score_audio_context(
                expanded_hidden, audio_context
            )
            for _ in range(squeeze_dims):
                residual_logits = residual_logits.squeeze(0)
            return legacy_logits.float() + residual_logits.float()

    def compute_yield_logits(
        self,
        hidden_states: torch.Tensor,
        encoder_frames: torch.Tensor | None = None,
        *,
        audio_history: torch.Tensor | None = None,
        drop_hidden_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute legacy control-head logit plus optional causal direct-audio residual."""
        effective_hidden = (
            self.apply_null_hidden(hidden_states, drop_hidden_mask)
            if drop_hidden_mask is not None
            else hidden_states
        )
        if self.audio_yield_head is None:
            legacy_logits = self.control_head(
                effective_hidden.to(self.control_head.weight.dtype)
            )[..., YIELD_CONTROL_SLOT]
            return legacy_logits, None
        else:
            if encoder_frames is None:
                raise ValueError(
                    "direct-audio yield head requires current encoder frames"
                )
            else:
                pass
            if (
                effective_hidden.ndim not in (1, 2, 3)
                or encoder_frames.ndim != effective_hidden.ndim
            ):
                raise ValueError(
                    "yield hidden and audio tensors must have matching ranks 1, 2, or 3"
                )
            else:
                pass
            squeeze_dims = 3 - effective_hidden.ndim
            expanded_audio = encoder_frames
            for _ in range(squeeze_dims):
                expanded_audio = expanded_audio.unsqueeze(0)
            audio_context, updated_history = self.audio_yield_head.encode_audio(
                expanded_audio, audio_history
            )
            combined_logits = self.score_legacy_and_residual(
                effective_hidden, audio_context, squeeze_dims
            )
            return combined_logits, updated_history

    def readout_yield_logits(
        self,
        hidden_states: torch.Tensor,
        encoder_frames: torch.Tensor | None = None,
        *,
        audio_history: torch.Tensor | None = None,
        is_text_frame: torch.Tensor,
        readout: YieldReadoutMode = "real",
        null_logit_penalty: float = 0.0,
    ) -> YieldReadoutResult:
        """Evaluate state-aware yield logits using h_t on PAD frames and h_null on active TEXT frames."""
        if readout not in SUPPORTED_YIELD_READOUT_MODES:
            raise ValueError(
                f"yield readout must be one of {SUPPORTED_YIELD_READOUT_MODES}, got {readout!r}"
            )
        else:
            pass
        validated_penalty = validate_null_logit_penalty(null_logit_penalty)

        if self.audio_yield_head is None:
            real_logits, updated_history = self.compute_yield_logits(
                hidden_states, encoder_frames, audio_history=audio_history
            )
            return YieldReadoutResult(
                selected_logits=real_logits,
                audio_history=updated_history,
                real_logits=real_logits,
                null_logits=None,
            )
        else:
            if encoder_frames is None:
                raise ValueError(
                    "direct-audio yield head requires current encoder frames"
                )
            else:
                pass
            if (
                hidden_states.ndim not in (1, 2, 3)
                or encoder_frames.ndim != hidden_states.ndim
            ):
                raise ValueError(
                    "yield hidden and audio tensors must have matching ranks 1, 2, or 3"
                )
            else:
                pass
            squeeze_dims = 3 - hidden_states.ndim
            expanded_audio = encoder_frames
            for _ in range(squeeze_dims):
                expanded_audio = expanded_audio.unsqueeze(0)
            # Encode the causal audio window once and reuse it across real and null hidden readouts.
            audio_context, updated_history = self.audio_yield_head.encode_audio(
                expanded_audio, audio_history
            )
            real_logits = self.score_legacy_and_residual(
                hidden_states, audio_context, squeeze_dims
            )
            if readout == "real" or not bool(is_text_frame.any()):
                return YieldReadoutResult(
                    selected_logits=real_logits,
                    audio_history=updated_history,
                    real_logits=real_logits,
                    null_logits=None,
                )
            else:
                null_hidden_states = self.apply_null_hidden(
                    hidden_states, is_text_frame.reshape(real_logits.shape)
                )
                null_logits = self.score_legacy_and_residual(
                    null_hidden_states, audio_context, squeeze_dims
                )
                if readout == "null":
                    selected_logits = null_logits
                else:
                    selected_logits = torch.maximum(
                        real_logits.float(),
                        null_logits.float() - validated_penalty,
                    )
                return YieldReadoutResult(
                    selected_logits=selected_logits,
                    audio_history=updated_history,
                    real_logits=real_logits,
                    null_logits=null_logits,
                )

    def readout_yield_logits_batched(
        self,
        hidden_states: torch.Tensor,
        encoder_frames: torch.Tensor,
        *,
        audio_histories: list[torch.Tensor | None],
        is_text_frame: torch.Tensor,
        readouts: list[YieldReadoutMode],
        null_logit_penalties: list[float],
    ) -> BatchedYieldReadoutResult:
        """Evaluate state-aware yield logits for a batch of active sessions in one pass."""
        if hidden_states.ndim != 2 or encoder_frames.ndim != 2:
            raise ValueError(
                "batched yield readout expects 2D [B, H] hidden states and [B, D] encoder frames"
            )
        else:
            pass
        batch_size = int(hidden_states.shape[0])
        if (
            int(encoder_frames.shape[0]) != batch_size
            or int(is_text_frame.shape[0]) != batch_size
            or len(audio_histories) != batch_size
            or len(readouts) != batch_size
            or len(null_logit_penalties) != batch_size
        ):
            raise ValueError("batched yield readout inputs must share batch size")
        else:
            pass
        for readout in readouts:
            if readout not in SUPPORTED_YIELD_READOUT_MODES:
                raise ValueError(
                    f"yield readout must be one of {SUPPORTED_YIELD_READOUT_MODES}, got {readout!r}"
                )
            else:
                pass
        validated_penalties = [
            validate_null_logit_penalty(penalty) for penalty in null_logit_penalties
        ]

        if self.audio_yield_head is None:
            real_logits = self.control_head(
                hidden_states.to(self.control_head.weight.dtype)
            )[..., YIELD_CONTROL_SLOT]
            return BatchedYieldReadoutResult(
                selected_logits=real_logits,
                audio_histories=[None] * batch_size,
                real_logits=real_logits,
                null_logits=None,
            )
        else:
            audio_context, updated_histories = (
                self.audio_yield_head.encode_audio_batched_histories(
                    encoder_frames.unsqueeze(1), audio_histories
                )
            )
            real_logits = self.score_legacy_and_residual(
                hidden_states.unsqueeze(1), audio_context, squeeze_dims=0
            ).squeeze(1)
            any_non_real = any(mode != "real" for mode in readouts)
            if not any_non_real or not bool(is_text_frame.any()):
                return BatchedYieldReadoutResult(
                    selected_logits=real_logits,
                    audio_histories=list(updated_histories),
                    real_logits=real_logits,
                    null_logits=None,
                )
            else:
                null_hidden_states = self.apply_null_hidden(
                    hidden_states, is_text_frame.reshape(real_logits.shape)
                )
                null_logits = self.score_legacy_and_residual(
                    null_hidden_states.unsqueeze(1), audio_context, squeeze_dims=0
                ).squeeze(1)
                if all(mode == "null" for mode in readouts):
                    selected_logits = null_logits
                else:
                    penalty_tensor = torch.tensor(
                        validated_penalties,
                        dtype=torch.float32,
                        device=real_logits.device,
                    )
                    either_logits = torch.maximum(
                        real_logits.float(),
                        null_logits.float() - penalty_tensor,
                    )
                    mode_real_mask = torch.tensor(
                        [mode == "real" for mode in readouts],
                        dtype=torch.bool,
                        device=real_logits.device,
                    )
                    mode_null_mask = torch.tensor(
                        [mode == "null" for mode in readouts],
                        dtype=torch.bool,
                        device=real_logits.device,
                    )
                    selected_logits = torch.where(
                        mode_real_mask,
                        real_logits.float(),
                        torch.where(mode_null_mask, null_logits.float(), either_logits),
                    )
                return BatchedYieldReadoutResult(
                    selected_logits=selected_logits,
                    audio_histories=list(updated_histories),
                    real_logits=real_logits,
                    null_logits=null_logits,
                )


__all__ = [
    "CONTROL_SLOTS",
    "YIELD_CONTROL_SLOT",
    "AudioProjector",
    "BandedWindowLayer",
    "BatchedYieldReadoutResult",
    "CausalAudioYieldHead",
    "DuplexHeads",
    "UserChannelFusion",
    "YieldReadoutResult",
    "validate_null_logit_penalty",
]
