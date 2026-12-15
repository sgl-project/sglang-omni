# SPDX-License-Identifier: Apache-2.0
"""Causal audio context encoding for yield prediction."""

from __future__ import annotations

import torch
from torch import nn

from sglang_omni.models.amphionlive.spec import YieldAudioSpec
from sglang_omni.models.amphionlive.user_fusion import (
    BandedWindowLayer,
    compute_layer_output_lengths,
    distribute_lookback_frames,
)


class CausalAudioYieldHead(nn.Module):
    """Causal banded audio-window transformer predicting residual barge-in yield logits."""

    def __init__(
        self,
        hidden_size: int,
        audio_feature_size: int,
        *,
        yield_hidden_size: int = YieldAudioSpec.dim,
        window_frames: int = YieldAudioSpec.window_frames,
        layer_count: int = YieldAudioSpec.num_layers,
        attention_head_count: int = YieldAudioSpec.num_heads,
        feed_forward_multiplier: int = YieldAudioSpec.ffn_mult,
        banded: bool = YieldAudioSpec.banded,
        null_hidden: bool = YieldAudioSpec.null_hidden,
    ) -> None:
        super().__init__()
        dimension_values = (
            hidden_size,
            audio_feature_size,
            yield_hidden_size,
            window_frames,
            layer_count,
            attention_head_count,
            feed_forward_multiplier,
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
        if yield_hidden_size % attention_head_count != 0:
            raise ValueError(
                "yield_hidden_size must be divisible by attention_head_count"
            )
        else:
            pass

        self.window_frames: int = window_frames
        self.attention_head_count: int = attention_head_count
        self.banded: bool = banded
        self.null_hidden: nn.Parameter | None
        if null_hidden:
            self.null_hidden = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.null_hidden = None

        self.audio_proj: nn.Sequential = nn.Sequential(
            nn.LayerNorm(audio_feature_size),
            nn.Linear(audio_feature_size, yield_hidden_size),
        )
        self.thinker_proj: nn.Sequential = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, yield_hidden_size),
        )
        self.lookbacks: list[int] = distribute_lookback_frames(
            window_frames - 1, layer_count
        )
        self.layers: nn.ModuleList
        if self.banded:
            self.layers = nn.ModuleList(
                [
                    BandedWindowLayer(
                        yield_hidden_size,
                        attention_head_count,
                        feed_forward_multiplier * yield_hidden_size,
                        lookback_frames,
                    )
                    for lookback_frames in self.lookbacks
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        yield_hidden_size,
                        attention_head_count,
                        feed_forward_multiplier * yield_hidden_size,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in self.lookbacks
                ]
            )
        self.readout: nn.Sequential = nn.Sequential(
            nn.LayerNorm(2 * yield_hidden_size),
            nn.Linear(2 * yield_hidden_size, yield_hidden_size),
            nn.GELU(),
            nn.Linear(yield_hidden_size, 1),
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
                    expanded_mask = batch_mask.repeat_interleave(
                        self.attention_head_count, dim=0
                    )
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
        assert (
            encoder_frames.ndim == 3 and encoder_frames.shape[1] != 0
        ), "yield head expects non-empty encoder frames with shape [B, T, D]"
        projected_audio = self.audio_proj(
            encoder_frames.to(self.audio_proj[1].weight.dtype)
        )
        if audio_history is not None:
            assert (
                audio_history.ndim == 3
                and audio_history.shape[0] == projected_audio.shape[0]
                and audio_history.shape[2] == projected_audio.shape[2]
            ), "invalid yield audio history shape"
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
        assert (
            encoder_frames.ndim == 3 and encoder_frames.shape[1] != 0
        ), "yield head expects non-empty encoder frames with shape [B, T, D]"
        batch_size = int(encoder_frames.shape[0])
        assert (
            len(audio_histories) == batch_size
        ), f"yield audio_histories count {len(audio_histories)} does not match batch_size {batch_size}"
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
        assert (
            hidden_states.ndim == 3
            and encoder_frames.ndim == 3
            and hidden_states.shape[:2] == encoder_frames.shape[:2]
        ), "yield head expects aligned hidden and audio tensors [B, T, D]"
        audio_context, updated_history = self.encode_audio(
            encoder_frames, audio_history
        )
        residual_logits = self.score_audio_context(hidden_states, audio_context)
        return residual_logits, updated_history


__all__ = ["CausalAudioYieldHead"]
