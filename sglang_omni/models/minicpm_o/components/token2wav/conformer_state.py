# SPDX-License-Identifier: Apache-2.0
"""Explicit Conformer histories and the packed vocoder cache boundary."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from sglang_omni.models.minicpm_o.components.token2wav.causal_conv import ConvState


@dataclass(frozen=True, kw_only=True)
class AttentionState:
    """Keys and values concatenated along the last axis, in batch/head/time order."""

    history: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class ConformerRaggedLayout:
    """Each row's real chunk frames (right-padded) and history frames (left-padded)."""

    frame_counts: list[int]
    history_counts: list[int]
    padded_frames: int
    padded_history: int

    def scale(self, stride: int) -> ConformerRaggedLayout:
        return ConformerRaggedLayout(
            frame_counts=[count * stride for count in self.frame_counts],
            history_counts=[count * stride for count in self.history_counts],
            padded_frames=self.padded_frames * stride,
            padded_history=self.padded_history * stride,
        )

    def attention_mask(self, device: torch.device) -> torch.Tensor:
        """Keys are [left-padded history, right-padded chunk]; keep relative offsets exact."""
        keys = torch.arange(self.padded_history + self.padded_frames, device=device)[
            None, :
        ]
        history_counts = torch.tensor(self.history_counts, device=device)[:, None]
        frame_counts = torch.tensor(self.frame_counts, device=device)[:, None]
        visible = (keys >= self.padded_history - history_counts) & (
            keys < self.padded_history + frame_counts
        )
        return visible[:, None, :]


@dataclass(frozen=True, kw_only=True)
class ConformerState:
    lookahead: ConvState = field(default_factory=ConvState)
    upsample: ConvState = field(default_factory=ConvState)
    attention: tuple[AttentionState, ...] = ()
    up_attention: tuple[AttentionState, ...] = ()

    @classmethod
    def from_packed(
        cls,
        packed_convolution: torch.Tensor | None,
        packed_attention: torch.Tensor | None,
        num_blocks: int,
        stride: int,
    ) -> ConformerState:
        """Borrow read-only histories while retaining the packed tensor strides."""
        if packed_attention is None:
            return cls()
        else:
            assert packed_convolution is not None
            history_length = packed_attention.shape[3] // stride
            return cls(
                lookahead=ConvState(history=packed_convolution[:, :, :2]),
                upsample=ConvState(history=packed_convolution[:, :, 2:]),
                attention=tuple(
                    AttentionState(history=layer[:, :, :history_length])
                    for layer in packed_attention[:num_blocks]
                ),
                up_attention=tuple(
                    AttentionState(history=layer[:, :, : history_length * stride])
                    for layer in packed_attention[num_blocks:]
                ),
            )

    @classmethod
    def from_packed_batch(
        cls,
        packed_convolutions: list[torch.Tensor],
        packed_attentions: list[torch.Tensor],
        *,
        frame_counts: list[int],
        num_blocks: int,
        stride: int,
    ) -> tuple[ConformerState, ConformerRaggedLayout | None]:
        """Pack heterogeneous stream histories into one left-padded ConformerState."""
        packed_convolution = torch.cat(packed_convolutions, dim=0)
        history_counts = [
            packed_attention.shape[3] // stride
            for packed_attention in packed_attentions
        ]
        padded_frames = max(frame_counts)
        padded_history = max(history_counts)
        has_ragged_frames = len(set(frame_counts)) > 1
        has_ragged_history = len(set(history_counts)) > 1
        if has_ragged_frames:
            valid_frames = torch.tensor(frame_counts, device=packed_convolution.device)
            valid_up_frames = valid_frames * stride
        else:
            valid_frames = None
            valid_up_frames = None
        if not has_ragged_history:
            packed_attention = torch.cat(packed_attentions, dim=1)
            attention = tuple(
                AttentionState(history=layer[:, :, :padded_history])
                for layer in packed_attention[:num_blocks]
            )
            up_attention = tuple(
                AttentionState(history=layer[:, :, : padded_history * stride])
                for layer in packed_attention[num_blocks:]
            )
        else:
            sample = packed_attentions[0]
            num_up_blocks = sample.shape[0] - num_blocks
            batch_size = len(packed_attentions)
            heads = sample.shape[2]
            kv_width = sample.shape[4]
            up_padded_history = padded_history * stride
            stage0_history = sample.new_zeros(
                (num_blocks, batch_size, heads, padded_history, kv_width)
            )
            stage1_history = sample.new_zeros(
                (num_up_blocks, batch_size, heads, up_padded_history, kv_width)
            )
            for row, (packed_row, history_count) in enumerate(
                zip(packed_attentions, history_counts, strict=True)
            ):
                if history_count > 0:
                    stage0_history[
                        :, row : row + 1, :, padded_history - history_count :, :
                    ] = packed_row[:num_blocks, :, :, :history_count, :]
                    up_history_count = history_count * stride
                    stage1_history[
                        :, row : row + 1, :, up_padded_history - up_history_count :, :
                    ] = packed_row[num_blocks:, :, :, :up_history_count, :]
                else:
                    pass
            attention = tuple(
                AttentionState(history=stage0_history[index])
                for index in range(num_blocks)
            )
            up_attention = tuple(
                AttentionState(history=stage1_history[index])
                for index in range(num_up_blocks)
            )
        state = cls(
            lookahead=ConvState(
                history=packed_convolution[:, :, :2],
                valid_frame_counts=valid_frames,
            ),
            upsample=ConvState(
                history=packed_convolution[:, :, 2:],
                valid_frame_counts=valid_up_frames,
            ),
            attention=attention,
            up_attention=up_attention,
        )
        if not has_ragged_frames and not has_ragged_history:
            layout = None
        else:
            layout = ConformerRaggedLayout(
                frame_counts=frame_counts,
                history_counts=history_counts,
                padded_frames=padded_frames,
                padded_history=padded_history,
            )
        return state, layout

    def to_packed(self, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lookahead.history is not None
        assert self.upsample.history is not None
        convolution = torch.cat((self.lookahead.history, self.upsample.history), dim=2)
        histories: list[torch.Tensor] = []
        for layer in self.attention + self.up_attention:
            assert layer.history is not None
            histories.append(layer.history)
        # note (Junnan Li): The vocoder ABI repeats whole histories along time.
        first = torch.stack(histories[: len(self.attention)]).repeat(1, 1, 1, stride, 1)
        second = torch.stack(histories[len(self.attention) :])
        return convolution, torch.cat((first, second))

    def to_packed_batch(
        self, stride: int, layout: ConformerRaggedLayout | None
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Unpack each stream's exact convolution and attention caches from a batched state."""
        if layout is None:
            group_convolution, group_attention = self.to_packed(stride)
            return [
                (
                    group_convolution[row : row + 1].clone(),
                    group_attention[:, row : row + 1].clone(),
                )
                for row in range(group_convolution.shape[0])
            ]
        else:
            assert self.lookahead.history is not None
            assert self.upsample.history is not None
            convolution = torch.cat(
                (self.lookahead.history, self.upsample.history), dim=2
            )
            stage0_layers: list[torch.Tensor] = []
            for layer in self.attention:
                assert layer.history is not None
                stage0_layers.append(layer.history)
            stage1_layers: list[torch.Tensor] = []
            for layer in self.up_attention:
                assert layer.history is not None
                stage1_layers.append(layer.history)
            stage0_histories = torch.stack(stage0_layers)
            stage1_histories = torch.stack(stage1_layers)
            up_padded_history = layout.padded_history * stride
            packed_by_stream: list[tuple[torch.Tensor, torch.Tensor]] = []
            for row, (frame_count, history_count) in enumerate(
                zip(layout.frame_counts, layout.history_counts, strict=True)
            ):
                first = stage0_histories[
                    :,
                    row : row + 1,
                    :,
                    layout.padded_history
                    - history_count : layout.padded_history
                    + frame_count,
                    :,
                ].repeat(1, 1, 1, stride, 1)
                second = stage1_histories[
                    :,
                    row : row + 1,
                    :,
                    up_padded_history
                    - history_count * stride : up_padded_history
                    + frame_count * stride,
                    :,
                ]
                packed_by_stream.append(
                    (
                        convolution[row : row + 1].clone(),
                        torch.cat((first, second), dim=0),
                    )
                )
            return packed_by_stream
