# SPDX-License-Identifier: Apache-2.0
"""Zonos3 chat layout: control tokens and the frame rows of a conversation.

A row is the audio codebook columns plus one text column. Text rows carry a text id and audio padding; compressed context rows are all padding and take their embeddings from the context encoder; an audio span is its frames, sheared so codebook c lags c rows, closed by end-of-audio in every codebook.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

import torch
from tokenizers import Tokenizer

from sglang_omni.models.zonos3.hf_config import Zonos3Config
from sglang_omni.models.zonos3.reference_compression import ContextSegment

# Offsets of the control tokens from the first id after the tokenizer's block.
CONTROL_TOKEN_OFFSETS = {
    "system": 0,
    "user": 1,
    "assistant": 2,
    "end": 3,
    "audio": 4,
    "tts": 5,
    "asr": 6,
    "generate": 7,
    "caption": 8,
    "chat": 9,
    "stream": 27,
    "more": 28,
    "eot": 29,
    "ahead": 30,
    "skip": 31,
    "pauses": 58,
}
SPEAKER_TOKEN_OFFSET = 10
BACKCHANNEL_TOKEN_OFFSET = 31
PAUSE_TOKEN_OFFSET = 47
MAX_SPEAKER_NUMBER = 16
# Lower edges in seconds of the pause tokens; a shorter gap between words has no token.
PAUSE_EDGE_SECONDS = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
SPECIAL_SURFACE = re.compile(
    r"\[(?P<backchannel>backchannel:)?speaker[: ](?P<speaker>\d{1,2})\]"
    r"|\[pause:(?P<pause>\d+(?:\.\d+)?)s?\]"
)


class ChatVocabulary:
    """Text ids of free text and of the control tokens."""

    def __init__(
        self,
        *,
        tokenizer: Tokenizer,
        text_token_offset: int,
        begin_of_text_id: int,
        end_of_text_id: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.text_token_offset = text_token_offset
        self.begin_of_text_id = begin_of_text_id
        self.end_of_text_id = end_of_text_id
        self.control_token_base = text_token_offset + tokenizer.get_vocab_size(
            with_added_tokens=True
        )

    def control(self, name: str) -> int:
        return self.control_token_base + CONTROL_TOKEN_OFFSETS[name]

    def speaker(self, speaker_number: int) -> int:
        if not 1 <= speaker_number <= MAX_SPEAKER_NUMBER:
            raise ValueError(
                f"speaker number {speaker_number} is outside 1..{MAX_SPEAKER_NUMBER}"
            )
        else:
            return self.control_token_base + SPEAKER_TOKEN_OFFSET + speaker_number

    def text(self, text: str) -> list[int]:
        """Ids of free text; [speaker:k], [backchannel:speaker:k] and [pause:seconds] each become one control id."""
        token_ids: list[int] = []
        position = 0
        for match in SPECIAL_SURFACE.finditer(text):
            if match.group("pause") is not None:
                bucket = bisect.bisect_right(
                    PAUSE_EDGE_SECONDS, float(match.group("pause")) + 1e-9
                )
                if bucket == 0:
                    continue
                else:
                    special_id = self.control_token_base + PAUSE_TOKEN_OFFSET + bucket
            else:
                speaker_number = int(match.group("speaker"))
                if not 1 <= speaker_number <= MAX_SPEAKER_NUMBER:
                    continue
                elif match.group("backchannel"):
                    special_id = (
                        self.control_token_base
                        + BACKCHANNEL_TOKEN_OFFSET
                        + speaker_number
                    )
                else:
                    special_id = self.speaker(speaker_number)
            token_ids += self.plain_text(text[position : match.start()])
            token_ids.append(special_id)
            position = match.end()
        return token_ids + self.plain_text(text[position:])

    def plain_text(self, text: str) -> list[int]:
        return [
            token_id + self.text_token_offset
            for token_id in self.tokenizer.encode(text, add_special_tokens=False).ids
        ]

    def decode(self, token_ids: list[int]) -> str:
        """Text of generated ids; a speaker or pause token reads as its typed form and other control tokens are dropped."""
        pieces: list[str] = []
        plain_ids: list[int] = []
        for token_id in [*token_ids, self.control_token_base]:
            if self.text_token_offset <= token_id < self.control_token_base:
                plain_ids.append(token_id - self.text_token_offset)
                continue
            else:
                pass
            if plain_ids:
                pieces.append(self.tokenizer.decode(plain_ids))
                plain_ids = []
            else:
                pass
            offset = token_id - self.control_token_base
            if (
                SPEAKER_TOKEN_OFFSET
                < offset
                <= SPEAKER_TOKEN_OFFSET + MAX_SPEAKER_NUMBER
            ):
                pieces.append(f"[speaker:{offset - SPEAKER_TOKEN_OFFSET}]")
            elif (
                BACKCHANNEL_TOKEN_OFFSET
                < offset
                <= BACKCHANNEL_TOKEN_OFFSET + MAX_SPEAKER_NUMBER
            ):
                pieces.append(
                    f"[backchannel:speaker:{offset - BACKCHANNEL_TOKEN_OFFSET}]"
                )
            elif (
                PAUSE_TOKEN_OFFSET
                < offset
                <= PAUSE_TOKEN_OFFSET + len(PAUSE_EDGE_SECONDS)
            ):
                pieces.append(
                    f"[pause:{PAUSE_EDGE_SECONDS[offset - PAUSE_TOKEN_OFFSET - 1]:g}]"
                )
            else:
                pass
        return "".join(pieces)


def audio_span_rows(codes: torch.Tensor, config: Zonos3Config) -> torch.Tensor:
    """Audio columns [frames + codebooks, codebooks] of a whole span of codes [frames, codebooks]: codebook c lags c rows, ends with end-of-audio at row frames + c, and is padding elsewhere."""
    frame_count, codebook_count = codes.shape
    rows = torch.full(
        (frame_count + codebook_count, codebook_count),
        config.audio_pad_id,
        dtype=torch.int64,
    )
    for codebook_index in range(codebook_count):
        rows[codebook_index : codebook_index + frame_count, codebook_index] = codes[
            :, codebook_index
        ]
        rows[frame_count + codebook_index, codebook_index] = config.end_of_audio_id
    return rows


@dataclass
class ChatPromptBuilder:
    """Accumulates the rows of a conversation and the compressed context clips inside it."""

    config: Zonos3Config
    row_blocks: list[torch.Tensor] = field(default_factory=list)
    context_segments: list[ContextSegment] = field(default_factory=list)
    row_count: int = 0

    def add_text(self, token_ids: list[int]) -> None:
        rows = torch.full(
            (len(token_ids), self.config.frame_width),
            self.config.audio_pad_id,
            dtype=torch.int64,
        )
        rows[:, -1] = torch.tensor(token_ids, dtype=torch.int64)
        self.row_blocks.append(rows)
        self.row_count += len(token_ids)

    def add_context(self, codes: torch.Tensor, frames_per_row: int) -> None:
        """Placeholder rows of a clip's codes [frames, codebooks], or of its wave-encoder latents [frames, latent], at frames_per_row frames each."""
        segment = ContextSegment(
            codes=codes, first_row=self.row_count, frames_per_row=frames_per_row
        )
        rows = torch.full(
            (segment.row_count, self.config.frame_width),
            self.config.audio_pad_id,
            dtype=torch.int64,
        )
        rows[:, -1] = self.config.text_pad_id
        self.context_segments.append(segment)
        self.row_blocks.append(rows)
        self.row_count += segment.row_count

    def add_audio_span(self, codes: torch.Tensor) -> None:
        """A whole audio span of codes [frames, codebooks] as input rows."""
        self.add_audio_rows(audio_span_rows(codes, self.config))

    def add_audio_span_prefix(self, codes: torch.Tensor) -> None:
        """The first rows of an audio span that generation continues: one delayed row per frame of codes [frames, codebooks]."""
        self.add_audio_rows(audio_span_rows(codes, self.config)[: codes.shape[0]])

    def add_audio_rows(self, span: torch.Tensor) -> None:
        """Delayed audio columns [rows, codebooks] as input rows."""
        rows = torch.full(
            (span.shape[0], self.config.frame_width),
            self.config.text_pad_id,
            dtype=torch.int64,
        )
        rows[:, :-1] = span
        self.row_blocks.append(rows)
        self.row_count += span.shape[0]

    def rows(self) -> torch.Tensor:
        return torch.cat(self.row_blocks)
