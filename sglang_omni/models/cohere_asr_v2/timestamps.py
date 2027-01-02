# SPDX-License-Identifier: Apache-2.0
"""CTC word timestamps for Cohere ASR v2 transcripts."""

from __future__ import annotations

import math
import unicodedata

import numpy as np
import torch
from tokenizers import pre_tokenizers
from torchaudio.functional import forced_align, merge_tokens
from transformers import PreTrainedTokenizerBase

from sglang_omni.scheduling.types import TranscriptWord

_NO_SPACE_LANGUAGES = frozenset(("ja", "zh"))


def is_chinese_or_japanese_char(char: str) -> bool:
    codepoint = ord(char)
    return (
        (0x4E00 <= codepoint <= 0x9FFF)
        or (0x3400 <= codepoint <= 0x4DBF)
        or (0x20000 <= codepoint <= 0x2A6DF)
        or (0x2A700 <= codepoint <= 0x2B73F)
        or (0x2B740 <= codepoint <= 0x2B81F)
        or (0x2B820 <= codepoint <= 0x2CEAF)
        or (0xF900 <= codepoint <= 0xFAFF)
        or (0x2F800 <= codepoint <= 0x2FA1F)
        or (0x3040 <= codepoint <= 0x30FF)
        or (0x31F0 <= codepoint <= 0x31FF)
        or (0xFF66 <= codepoint <= 0xFF9F)
    )


def is_chinese_or_japanese_script(text: str) -> bool:
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(is_chinese_or_japanese_char(char) for char in letters) > len(letters)


def place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    *,
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    if not anchors:
        return []
    else:
        pass
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        else:
            pass
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[
            low : high + 1
        ] - penalty * np.abs(positions - anchor)
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = (
                np.minimum(positions - gap, previous_start + len(previous_values) - 1)
                - previous_start
            )
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (previous_start, np.where(reachable, previous_best_index[latest], 0))
            )
        if values.max() < unreachable / 2:
            return None
        else:
            pass
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(
            np.where(values >= previous_best, indices, 0)
        )
    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


class CohereAsrV2TimestampAligner:
    def __init__(
        self,
        *,
        tokenizer: PreTrainedTokenizerBase,
        alignment_tokenizer: PreTrainedTokenizerBase,
        sampling_rate: int,
        hop_length: int,
        subsampling_factor: int,
        word_start_token: str = "▁",
    ) -> None:
        self.tokenizer = tokenizer
        self.alignment_tokenizer = alignment_tokenizer
        self.subsampling_factor = subsampling_factor
        self.hop_duration = hop_length / sampling_rate
        self.word_start_token = word_start_token
        self.blank_id = alignment_tokenizer.convert_tokens_to_ids(word_start_token)

    def split_words(self, text: str, language: str | None) -> list[str]:
        no_space = language in _NO_SPACE_LANGUAGES or (
            language is None and is_chinese_or_japanese_script(text)
        )
        if no_space:
            words: list[str] = []
            byte_pieces: list[str] = []
            for piece in self.tokenizer.tokenize(text):
                word = self.tokenizer.convert_tokens_to_string([piece])
                if word == "\ufffd":
                    byte_pieces.append(piece)
                else:
                    words.extend(self.tokenizer.convert_tokens_to_string(byte_pieces))
                    words.append(word)
                    byte_pieces = []
            words.extend(self.tokenizer.convert_tokens_to_string(byte_pieces))
            return words
        else:
            pass
        splitter = pre_tokenizers.Metaspace(
            replacement=self.word_start_token, prepend_scheme="never", split=True
        )
        normalized = self.tokenizer.backend_tokenizer.normalizer.normalize_str(text)
        return [
            self.tokenizer.convert_tokens_to_string([word])
            for word, _ in splitter.pre_tokenize_str(normalized)
        ]

    def alignment_targets(
        self, text: str, language: str | None
    ) -> tuple[list[tuple[str, list[int]]], list[int], int]:
        words = []
        for word in self.split_words(text, language):
            labels = self.alignment_tokenizer.encode(
                unicodedata.normalize("NFKC", word).casefold(),
                add_special_tokens=False,
            )
            words.append((word, [label for label in labels if label != self.blank_id]))
        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(
            label == next_label for label, next_label in zip(labels, labels[1:])
        )
        return words, labels, repeats

    def align(
        self,
        *,
        text: str,
        language: str | None,
        word_timestamp_logits: torch.Tensor,
        attention_mask: torch.Tensor,
        word_boundary_logits: torch.Tensor | None = None,
    ) -> list[TranscriptWord]:
        words, labels, repeats = self.alignment_targets(text, language)
        if not labels:
            return []
        else:
            pass
        num_frames = -(-int(attention_mask[0].sum()) // self.subsampling_factor)
        split = next(
            (parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats),
            None,
        )
        if split is None:
            raise ValueError(
                f"{num_frames} encoder frames are too few for {len(labels)} CTC labels"
            )
        else:
            pass
        log_probs = (
            word_timestamp_logits[0, :num_frames].detach().float().log_softmax(-1).cpu()
        )
        if split > 1:
            log_probs = log_probs.repeat_interleave(split, dim=0)
        else:
            pass
        frame_labels, frame_scores = forced_align(
            log_probs[None], torch.tensor([labels]), blank=self.blank_id
        )
        step = self.subsampling_factor // split
        label_spans = iter(
            (span.start * step, span.end * step)
            for span in merge_tokens(
                frame_labels[0], frame_scores[0], blank=self.blank_id
            )
        )
        frame_limit = int(attention_mask[0].sum())
        word_spans = []
        for word, word_labels in words:
            spans = [next(label_spans) for _ in word_labels]
            if not spans:
                continue
            else:
                pass
            word_spans.append((word, spans[0][0], spans[-1][1]))
        ctc_timed = [
            {
                "word": word,
                "start": round(start * self.hop_duration, 2),
                "end": round(min(end, frame_limit) * self.hop_duration, 2),
            }
            for word, start, end in word_spans
        ]
        if word_boundary_logits is None:
            return ctc_timed
        else:
            pass
        scores = (
            torch.nn.functional.logsigmoid(
                word_boundary_logits[0, :frame_limit].detach().float()
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        scores = np.concatenate([scores, scores[-1:]])
        boundaries = place_word_boundaries(
            scores[:, 0],
            scores[:, 1],
            [(start, end) for _, start, end in word_spans],
            window=48,
            penalty=0.05,
            min_duration=6,
        )
        if boundaries is None:
            return ctc_timed
        else:
            pass
        return [
            {
                "word": word,
                "start": round(start * self.hop_duration, 2),
                "end": round(end * self.hop_duration, 2),
            }
            for (word, _, _), (start, end) in zip(word_spans, boundaries, strict=True)
        ]
