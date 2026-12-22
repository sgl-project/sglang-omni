# SPDX-License-Identifier: Apache-2.0
"""Causal user-channel projection and windowed fusion."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang_omni.models.amphionlive.spec import AmphionLiveSpec

OPEN_USER_NORM_EPS = 1e-6
DEFAULT_FUSION_LAYERS = 2
DEFAULT_FUSION_HEADS = 8
DEFAULT_FUSION_FFN_MULT = 4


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

    def __init__(self, input_feature_size: int, hidden_size: int) -> None:
        super().__init__()
        self.norm: nn.LayerNorm = nn.LayerNorm(input_feature_size)
        self.fc1: nn.Linear = nn.Linear(input_feature_size, hidden_size)
        self.fc2: nn.Linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, encoder_frames: torch.Tensor) -> torch.Tensor:
        hidden_features = self.fc1(self.norm(encoder_frames))
        return self.fc2(F.gelu(hidden_features))


class BandedWindowLayer(nn.Module):
    """Pre-norm GELU transformer layer with causal banded relative attention bias."""

    def __init__(
        self,
        model_dimension: int,
        attention_head_count: int,
        feed_forward_width: int,
        lookback_frames: int,
    ) -> None:
        super().__init__()
        if model_dimension % attention_head_count != 0:
            raise ValueError(
                "model_dimension must be divisible by attention_head_count"
            )
        else:
            pass
        self.attention_head_count: int = attention_head_count
        self.lookback: int = lookback_frames
        self.norm1: nn.LayerNorm = nn.LayerNorm(model_dimension)
        self.qkv: nn.Linear = nn.Linear(model_dimension, 3 * model_dimension)
        self.out_proj: nn.Linear = nn.Linear(model_dimension, model_dimension)
        self.norm2: nn.LayerNorm = nn.LayerNorm(model_dimension)
        self.linear1: nn.Linear = nn.Linear(model_dimension, feed_forward_width)
        self.linear2: nn.Linear = nn.Linear(feed_forward_width, model_dimension)
        self.relative_bias: nn.Parameter = nn.Parameter(
            torch.zeros(attention_head_count, lookback_frames + 1)
        )

    def forward(
        self,
        sequence_features: torch.Tensor,
        *,
        output_tokens: int | None = None,
        valid_start: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, model_dimension = sequence_features.shape
        head_dimension = model_dimension // self.attention_head_count
        if output_tokens is None or output_tokens >= sequence_length:
            query_length = sequence_length
            key_start = 0
            key_value_features = sequence_features
        else:
            query_length = output_tokens
            query_start = sequence_length - query_length
            key_start = max(0, query_start - self.lookback)
            key_value_features = sequence_features[:, key_start:]
        key_length = int(key_value_features.shape[1])
        projected_queries_keys_values = (
            self.qkv(self.norm1(key_value_features))
            .view(batch_size, key_length, 3, self.attention_head_count, head_dimension)
            .permute(2, 0, 3, 1, 4)
        )
        if query_length < key_length:
            attention_queries = projected_queries_keys_values[0][
                :, :, -query_length:, :
            ]
        else:
            attention_queries = projected_queries_keys_values[0]
        attention_keys = projected_queries_keys_values[1]
        attention_values = projected_queries_keys_values[2]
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
        attention_mask = attention_bias.to(attention_queries.dtype).unsqueeze(0)
        if valid_start is not None:
            invalid_keys = key_positions[None, :] < valid_start[:, None]
            valid_queries = query_positions[None, :] >= valid_start[:, None]
            ragged_mask = valid_queries[:, :, None] & invalid_keys[:, None, :]
            attention_mask = attention_mask.expand(batch_size, -1, -1, -1).masked_fill(
                ragged_mask.unsqueeze(1), float("-inf")
            )
        else:
            pass
        # note (wangzihao): cuDNN can build a new attention plan for each history length as the audio window fills.
        attention_backend = (
            sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
            if attention_queries.is_cuda
            else nullcontext()
        )
        with attention_backend:
            attention_output = F.scaled_dot_product_attention(
                attention_queries,
                attention_keys,
                attention_values,
                attn_mask=attention_mask,
            )
        if query_length < sequence_length:
            residual_features = sequence_features[:, -query_length:]
        else:
            residual_features = sequence_features
        attended = residual_features + self.out_proj(
            attention_output.transpose(1, 2).reshape(
                batch_size, query_length, model_dimension
            )
        )
        return attended + self.linear2(F.gelu(self.linear1(self.norm2(attended))))


@dataclass
class AudioWindowGraph:
    graph: torch.cuda.CUDAGraph
    frames: torch.Tensor
    output: torch.Tensor

    @classmethod
    @torch.inference_mode()
    def capture(
        cls, frames: torch.Tensor, forward: Callable[[torch.Tensor], torch.Tensor]
    ) -> AudioWindowGraph:
        graph = torch.cuda.CUDAGraph()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            forward(frames)
            with torch.cuda.graph(graph):
                output = forward(frames)
        return cls(graph, frames, output)

    def matches(self, frames: torch.Tensor) -> bool:
        return (
            frames.shape == self.frames.shape
            and frames.device == self.frames.device
            and frames.dtype == self.frames.dtype
            and not torch.cuda.is_current_stream_capturing()
        )

    def replay(self, frames: torch.Tensor) -> torch.Tensor:
        self.frames.copy_(frames)
        self.graph.replay()
        return self.output.clone()


class UserChannelFusion(nn.Module):
    """Causal window fusion mixing assistant carrier embeddings with user audio frames."""

    def __init__(
        self,
        hidden_size: int,
        *,
        fusion_hidden_size: int = AmphionLiveSpec.fusion_dim,
        window_frames: int = 38,
        num_layers: int = DEFAULT_FUSION_LAYERS,
        num_heads: int = DEFAULT_FUSION_HEADS,
        feed_forward_multiplier: int = DEFAULT_FUSION_FFN_MULT,
        open_user_norm: bool = AmphionLiveSpec.open_user_norm,
    ) -> None:
        super().__init__()
        self.hidden_size: int = hidden_size
        self.fusion_hidden_size: int = fusion_hidden_size
        self.window_frames: int = window_frames
        self.window_graphs: dict[int, AudioWindowGraph] = {}
        self.carrier_proj: nn.Linear = nn.Linear(
            self.hidden_size, self.fusion_hidden_size, bias=False
        )
        self.user_proj: nn.Linear = nn.Linear(
            self.hidden_size, self.fusion_hidden_size, bias=False
        )
        self.window_pad: nn.Parameter = nn.Parameter(
            torch.zeros(self.fusion_hidden_size)
        )
        self.lookbacks: list[int] = distribute_lookback_frames(
            self.window_frames - 1, num_layers
        )
        self.window_transformer: nn.ModuleList = nn.ModuleList(
            [
                BandedWindowLayer(
                    self.fusion_hidden_size,
                    num_heads,
                    feed_forward_multiplier * self.fusion_hidden_size,
                    layer_lookback,
                )
                for layer_lookback in self.lookbacks
            ]
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(self.fusion_hidden_size)
        self.up_proj: nn.Linear = nn.Linear(
            self.fusion_hidden_size, self.hidden_size, bias=False
        )
        self.residual_scale: nn.Parameter = nn.Parameter(torch.zeros(()))
        self.open_user_scale: nn.Parameter = nn.Parameter(torch.zeros(()))
        self.open_user_norm: bool = open_user_norm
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
        captured = self.window_graphs.get(projected_frames.shape[0])
        if (
            captured is not None
            and output_tokens == 1
            and left_pad_frames == 0
            and captured.matches(projected_frames)
        ):
            return captured.replay(projected_frames)
        else:
            pass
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
        text_embeddings: torch.Tensor,
        user_embeddings: torch.Tensor,
        is_closed_slot: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fused Thinker embeddings and projected frames for the causal history."""
        closed_mask = is_closed_slot.unsqueeze(-1)
        carrier_embeddings = torch.where(closed_mask, user_embeddings, text_embeddings)
        projected_frames = self.carrier_proj(carrier_embeddings) + self.user_proj(
            user_embeddings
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
        open_user_embeddings = torch.where(
            closed_mask, torch.zeros_like(user_embeddings), user_embeddings
        )
        if self.open_user_norm:
            rms_scale = (
                open_user_embeddings.float()
                .pow(2)
                .mean(dim=-1, keepdim=True)
                .add(OPEN_USER_NORM_EPS)
                .sqrt()
            )
            open_user_embeddings = (
                open_user_embeddings.float() * (self.text_rms / rms_scale)
            ).to(user_embeddings.dtype)
        else:
            pass
        fused_embeddings = (
            carrier_embeddings
            + self.open_user_scale * open_user_embeddings
            + self.residual_scale * self.up_proj(self.norm(window_output))
        )
        return fused_embeddings, projected_frames

    def fuse_open_text(
        self, text_embeddings: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse a known text burst with no user input, retaining single-token BF16 rounding."""
        fused_rows: list[torch.Tensor] = []
        projected_rows: list[torch.Tensor] = []
        # note (bianyutong): Batched GEMM and attention change BF16 rounding.
        for text_row in text_embeddings.split(1, dim=1):
            projected = self.carrier_proj(text_row.contiguous())
            projected_rows.append(projected)
            window = torch.cat([history, projected], dim=1)
            residual = self.run_window(window, output_tokens=1, left_pad_frames=0)
            fused_rows.append(
                text_row + self.residual_scale * self.up_proj(self.norm(residual))
            )
            history = window[:, 1:]
        return torch.cat(fused_rows, dim=1), torch.cat(projected_rows, dim=1)

    def forward_batched_histories(
        self,
        text_embeddings: torch.Tensor,
        user_embeddings: torch.Tensor,
        is_closed_slot: torch.Tensor,
        histories: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run causal fusion for a batch of sessions with independent history lengths."""
        batch_size = int(text_embeddings.shape[0])
        assert (
            len(histories) == batch_size
        ), f"fusion histories count {len(histories)} does not match batch_size {batch_size}"
        max_lookback = self.window_frames - 1
        if max_lookback == 0 or all(history is None for history in histories):
            return self.forward(
                text_embeddings, user_embeddings, is_closed_slot, history=None
            )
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
                text_embeddings,
                user_embeddings,
                is_closed_slot,
                history=stacked_history,
            )
        else:
            # note (bianyutong): Short histories need the same left padding as a single-session window.
            stacked_history = (
                self.window_pad.to(
                    device=text_embeddings.device, dtype=text_embeddings.dtype
                )
                .view(1, 1, self.fusion_hidden_size)
                .expand(batch_size, max_lookback, self.fusion_hidden_size)
                .clone()
            )
            for row_index, history in enumerate(histories):
                if history is not None and int(history.shape[1]) > 0:
                    take_frames = min(int(history.shape[1]), max_lookback)
                    stacked_history[row_index, max_lookback - take_frames :] = history[
                        0, -take_frames:
                    ].to(device=text_embeddings.device, dtype=text_embeddings.dtype)
                else:
                    pass
            return self.forward(
                text_embeddings,
                user_embeddings,
                is_closed_slot,
                history=stacked_history,
            )


__all__ = ["AudioProjector", "BandedWindowLayer", "UserChannelFusion"]
