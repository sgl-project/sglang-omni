# SPDX-License-Identifier: Apache-2.0
"""Stable text prefixes for interleaved dots speech generation."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.talker_numerals import (
    spoken_number_words,
    stable_text_length,
)


def is_cjk_character(character: str) -> bool:
    return ("\u4e00" <= character <= "\u9fff") or ("\u3400" <= character <= "\u4dbf")


def is_word_boundary_after(text: str, end_offset: int) -> bool:
    """Return whether the token ending at end_offset is stable to feed into dots TTS."""
    remaining = text[end_offset:]
    if any(not character.isalnum() for character in remaining):
        return True
    else:
        pass
    if (
        end_offset > 0
        and not (text[end_offset - 1].isascii() and text[end_offset - 1].isalnum())
        and len(remaining) >= 2
        and is_cjk_character(remaining[0])
        and is_cjk_character(remaining[1])
    ):
        return True
    else:
        return False


@dataclass
class ReplyText:
    """Track committed source characters and spoken token boundaries separately."""

    text: str = ""
    text_finished: bool = False
    pushed_tokens: int = 0
    cached_token_ids: list[int] = field(default_factory=list)
    cached_token_ends: list[int] = field(default_factory=list)
    cached_spoken_text: str = ""
    committed_source_end: int = 0
    is_token_cache_dirty: bool = True

    def refresh_turn_tokens(
        self, tokenizer: PreTrainedTokenizerBase, should_spell_numbers: bool
    ) -> None:
        if not self.is_token_cache_dirty:
            return
        else:
            pass
        raw_text = self.text
        if should_spell_numbers:
            stable_character_count = stable_text_length(
                raw_text, finished=self.text_finished
            )
            suffix, source_ends = spoken_number_words(
                raw_text[:stable_character_count],
                source_start=self.committed_source_end,
            )
            spoken_text = self.cached_spoken_text + suffix
            if source_ends:
                self.committed_source_end = source_ends[-1]
            else:
                pass
        else:
            spoken_text = raw_text
        token_count = self.pushed_tokens
        if token_count:
            # note (bianyutong): Multiple byte tokens can share one character offset.
            prefix_end = self.cached_token_ends[token_count - 1]
            token_count = bisect_right(
                self.cached_token_ends, prefix_end, lo=token_count
            )
        else:
            prefix_end = 0
        encoded = tokenizer(
            spoken_text[prefix_end:],
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        self.cached_token_ids[token_count:] = [
            int(token_id) for token_id in encoded["input_ids"]
        ]
        self.cached_token_ends[token_count:] = [
            prefix_end + int(end) for _, end in encoded["offset_mapping"]
        ]
        self.cached_spoken_text = spoken_text
        self.is_token_cache_dirty = False

    def take_tokens(self, limit: int) -> list[int]:
        start = self.pushed_tokens
        for end in self.cached_token_ends[start : start + limit]:
            if self.text_finished or is_word_boundary_after(
                self.cached_spoken_text, end
            ):
                self.pushed_tokens += 1
            else:
                break
        return self.cached_token_ids[start : self.pushed_tokens]
