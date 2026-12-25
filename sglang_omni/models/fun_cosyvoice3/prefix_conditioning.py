# SPDX-License-Identifier: Apache-2.0
"""What a prefix step's Euler solve reads besides its cached prefix, built on the device
inside the captured solve from the rows' tokens, prompt mels and speaker embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F

from sglang_omni.models.fun_cosyvoice3.prefix_cache import PrefixStepLayout

NO_TOKEN = -1


@dataclass(kw_only=True, frozen=True)
class ConditioningRow:
    """One solve row on the host. Frames past the prompt mel are unconditioned."""

    tokens: np.ndarray
    prompt_mel: np.ndarray
    speaker_embedding: np.ndarray
    start_frame: int
    end_frame: int


class PrefixConditioning(Protocol):
    """The part of a step's staged int64 vector that follows its attention layout."""

    def size(self, layout: PrefixStepLayout) -> int: ...

    def load(
        self,
        staged: np.ndarray,
        layout: PrefixStepLayout,
        rows: Sequence[ConditioningRow],
    ) -> int:
        """Fill staged for the rows, in packed order, and return the length to upload."""
        ...

    def __call__(
        self, staged: torch.Tensor, layout: PrefixStepLayout, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """noise, mu, mel_conditioning: (1, half frames, channels); speaker_embeddings:
        (row slots, channels). positions: the half's frames in their utterances."""
        ...


class TokenConditioning:
    """The Flow's token encoder, noise table and speaker projection over new frames only.

    A mel frame reads its own token's hidden state, which reads the lookahead tokens
    after it and the two hidden states before it, so each row brings that many tokens of
    context and the encoder runs once over the packed rows."""

    def __init__(
        self,
        *,
        input_embedding: torch.nn.Embedding,
        lookahead_conv: torch.nn.Conv1d,
        history_conv: torch.nn.Conv1d,
        speaker_projection: torch.nn.Linear,
        noise_table: torch.Tensor,
        token_mel_ratio: int,
    ) -> None:
        """noise_table: (1, mel channels, frames)."""
        self.input_embedding = input_embedding
        self.lookahead_conv = lookahead_conv
        self.history_conv = history_conv
        self.speaker_projection = speaker_projection
        self.lookahead = lookahead_conv.kernel_size[0] - 1
        self.history = history_conv.kernel_size[0] - 1
        self.token_mel_ratio = token_mel_ratio
        self.mel_channels = noise_table.shape[1]
        self.speaker_channels = speaker_projection.in_features
        self.noise = noise_table[0].T.contiguous().to(input_embedding.weight.device)

    def sizes(self, layout: PrefixStepLayout) -> tuple[int, ...]:
        """token ids, the second conv's input rows, each frame's hidden state, token and
        prompt flag, then as float32 pairs the speaker embeddings and the prompt mel."""
        frames = layout.half_frames
        tokens = -(-frames // self.token_mel_ratio) + layout.row_slots
        return (
            tokens + layout.row_slots * (self.history + self.lookahead),
            tokens + layout.row_slots * self.history,
            frames,
            frames,
            frames,
            -(-layout.row_slots * self.speaker_channels // 2),
            -(-frames * self.mel_channels // 2),
        )

    def size(self, layout: PrefixStepLayout) -> int:
        return sum(self.sizes(layout))

    def load(
        self,
        staged: np.ndarray,
        layout: PrefixStepLayout,
        rows: Sequence[ConditioningRow],
    ) -> int:
        *index_parts, speaker_embeddings, prompt_mel = np.split(
            staged, np.cumsum(self.sizes(layout))[:-1]
        )
        token_ids, hidden_rows, frame_hidden, frame_token, is_prompt = index_parts
        speaker_embeddings = speaker_embeddings.view(np.float32)
        prompt_mel = prompt_mel.view(np.float32)
        ratio = self.token_mel_ratio
        # note (XXXXRT): the encoder pads its second conv with zeros, not with hidden states of empty tokens, so what precedes an utterance reads the zero row appended after the first conv's outputs.
        zero_row = len(token_ids) - self.lookahead
        token_ids[:] = NO_TOKEN
        hidden_rows[:] = zero_row
        frame_hidden[:] = 0
        frame_token[:] = 0
        is_prompt[:] = 0
        id_start = hidden_start = frame = 0
        prompt_end = 0
        for slot, row in enumerate(rows):
            first_token = row.start_frame // ratio
            end_token = -(-row.end_frame // ratio)
            window_start = first_token - self.history
            window_end = min(end_token + self.lookahead, len(row.tokens))
            skipped = max(-window_start, 0)
            window = row.tokens[window_start + skipped : window_end]
            token_ids[id_start + skipped :][: len(window)] = window
            hidden_count = end_token - window_start
            hidden_rows[hidden_start + skipped : hidden_start + hidden_count] = (
                np.arange(id_start + skipped, id_start + hidden_count)
            )
            frame_count = row.end_frame - row.start_frame
            new_tokens = (
                np.arange(row.start_frame, row.end_frame) // ratio - first_token
            )
            packed = slice(frame, frame + frame_count)
            frame_hidden[packed] = hidden_start + new_tokens
            frame_token[packed] = id_start + self.history + new_tokens
            speaker_embeddings[slot * self.speaker_channels :][
                : self.speaker_channels
            ] = row.speaker_embedding
            prompt_frames = min(row.end_frame, len(row.prompt_mel)) - row.start_frame
            if prompt_frames > 0:
                is_prompt[frame : frame + prompt_frames] = 1
                prompt_end = (frame + prompt_frames) * self.mel_channels
                prompt_mel[frame * self.mel_channels : prompt_end] = row.prompt_mel[
                    row.start_frame : row.start_frame + prompt_frames
                ].reshape(-1)
            else:
                pass
            id_start += hidden_count + self.lookahead
            hidden_start += hidden_count
            frame += frame_count
        return sum(self.sizes(layout)[:-1]) + -(-prompt_end // 2)

    def __call__(
        self, staged: torch.Tensor, layout: PrefixStepLayout, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        *index_parts, speaker_embeddings, prompt_mel = staged.split(
            list(self.sizes(layout))
        )
        token_ids, hidden_rows, frame_hidden, frame_token, is_prompt = index_parts
        embedded = self.input_embedding(token_ids.clamp(min=0))
        embedded = embedded * (token_ids != NO_TOKEN).unsqueeze(1).to(embedded.dtype)
        hidden = F.leaky_relu(self.lookahead_conv(embedded.T.unsqueeze(0)))
        hidden = F.pad(hidden, (0, 1))[:, :, hidden_rows]
        hidden = self.history_conv(hidden)[0].T
        mu = hidden[frame_hidden] + embedded[frame_token]
        prompt_mel = prompt_mel.view(torch.float32)[
            : layout.half_frames * self.mel_channels
        ].view(-1, self.mel_channels)
        mel_conditioning = prompt_mel.to(mu.dtype).masked_fill(
            is_prompt.unsqueeze(1) == 0, 0
        )
        speaker_embeddings = speaker_embeddings.view(torch.float32)[
            : layout.row_slots * self.speaker_channels
        ].view(-1, self.speaker_channels)
        noise = self.noise[positions].to(mu.dtype)
        return (
            noise.unsqueeze(0),
            mu.unsqueeze(0),
            self.speaker_projection(F.normalize(speaker_embeddings, dim=1)),
            mel_conditioning.unsqueeze(0),
        )
