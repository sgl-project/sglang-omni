# SPDX-License-Identifier: Apache-2.0
"""CTC word timestamps for Cohere ASR v2 transcripts."""

from __future__ import annotations

import unicodedata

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
        timed_words: list[TranscriptWord] = []
        for word, word_labels in words:
            spans = [next(label_spans) for _ in word_labels]
            if not spans:
                continue
            else:
                pass
            timed_words.append(
                {
                    "word": word,
                    "start": round(spans[0][0] * self.hop_duration, 2),
                    "end": round(min(spans[-1][1], frame_limit) * self.hop_duration, 2),
                }
            )
        return timed_words
