# SPDX-License-Identifier: Apache-2.0
"""Text frontend: request text to per-language phone ids, the normalized text and word-to-phone counts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sglang_omni.models.gpt_sovits.config import MAX_REQUEST_CHARACTERS
from sglang_omni.models.gpt_sovits.frontend.chinese import ChineseGraphemeToPhoneme
from sglang_omni.models.gpt_sovits.frontend.english import EnglishGraphemeToPhoneme
from sglang_omni.models.gpt_sovits.frontend.g2pw import G2PWPredictor
from sglang_omni.models.gpt_sovits.frontend.language_split import (
    LanguageSpan,
    SpanLanguage,
    split_languages,
)
from sglang_omni.models.gpt_sovits.frontend.symbols import (
    CONSECUTIVE_PUNCTUATION_PATTERN,
    PUNCTUATION,
    SYMBOL_TO_ID,
    UNKNOWN_SYMBOL,
)

FrontendLanguage = Literal["zh", "en"]

CLAUSE_PUNCTUATION = frozenset("，。？！,.?!~:：—…")
CLAUSE_SPLIT_PATTERN = re.compile(
    "[" + "".join(re.escape(mark) for mark in CLAUSE_PUNCTUATION) + "]"
)
REPEATED_SPACES_PATTERN = re.compile(" {2,}")
WORD_CHARACTER_PATTERN = re.compile(r"\w")
SENTENCE_END = re.compile(
    r"""(?:[。？！!?]+|(?<!\.)\.+(?=[\s"'”’)]|$))["'”’」』）)]*|$"""
)
# note (0xtoward): Dotted initials such as U.S.A. end with a single-letter boundary match, so checking the trailing window suffices in O(1).
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|[a-z])\.$", re.I | re.ASCII)
ABBREVIATION_LOOKBACK_CHARACTERS = 6
QUOTE_OPEN = re.compile(r'[“「『"]')
QUOTE_CLOSERS = {"“": "”", "「": "」", "『": "』", '"': '"'}
SOFT_BREAK = re.compile(r"[;；]|(?<!\d)[,，]|[,，](?!\d)")
SPOKEN_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\w")
ASCII_LETTER_PATTERN = re.compile(r"[A-Za-z]")
BREAKABLE_TOKEN = re.compile(r"\d+(?:[.,，]\d+)*|" + SPOKEN_TOKEN.pattern)
# note (XXXXRT666): roughly one to ten seconds of speech at normal speed.
MIN_SENTENCE_UNITS = 6
MAX_SENTENCE_UNITS = 48
# note (XXXXRT666): every kana and hangul block, enclosed and halfwidth forms included; the katakana middle dot is allowed.
KANA_OR_HANGUL_PATTERN = re.compile(
    r"[\u1100-\u11ff\u3040-\u30fa\u30fc-\u30ff\u3130-\u318f\u31f0-\u31ff\u3200-\u321e\u3260-\u327e"
    r"\u32d0-\u32fe\u3300-\u3357\ua960-\ua97f\uac00-\ud7ff\uff66-\uff9f\uffa0-\uffdc\U0001aff0-\U0001b16f]"
)
MINIMUM_PHONE_COUNT = 6
MINIMUM_ENGLISH_PHONE_COUNT = 4
MINIMUM_FIRST_CLAUSE_CHARACTERS = 4
# note (XXXXRT666): the Chinese BERT reads at most 512 tokens including its two special tokens.
MAXIMUM_TEXT_CHARACTERS = 510
# note (XXXXRT666): target preparation can add a leading pause and a final stop.
MAX_SEGMENT_CHARACTERS = MAXIMUM_TEXT_CHARACTERS - 2


def speech_units(text: str) -> float:
    tokens = SPOKEN_TOKEN.findall(text)
    if ASCII_LETTER_PATTERN.search(text) is None:
        return float(len(tokens))
    else:
        return sum(
            1.5 if token[0].isascii() and token[0].isalpha() else 1 for token in tokens
        )


def find_quoted_spans(text: str) -> list[tuple[int, int]]:
    """Find non-overlapping quoted spans in linear time without backtracking on unclosed quotes."""
    spans: list[tuple[int, int]] = []
    missing_closers: set[str] = set()
    cursor = 0
    text_length = len(text)
    while cursor < text_length:
        open_match = QUOTE_OPEN.search(text, cursor)
        if open_match is None:
            break
        else:
            pass
        open_index = open_match.start()
        closer = QUOTE_CLOSERS[open_match.group()]
        if closer in missing_closers:
            cursor = open_index + 1
            continue
        else:
            pass
        close_index = text.find(closer, open_index + 1)
        if close_index == -1:
            missing_closers.add(closer)
            cursor = open_index + 1
        else:
            spans.append((open_index, close_index + 1))
            cursor = close_index + 1
    return spans


def split_long_sentence(text: str) -> list[str]:
    """Prefer the natural pause nearest the midpoint that leaves two speakable parts."""
    total = speech_units(text)
    fits_segment = len(text.strip()) <= MAX_SEGMENT_CHARACTERS
    if total <= MAX_SENTENCE_UNITS and fits_segment:
        return [text]
    else:
        pass
    quotes = find_quoted_spans(text)
    candidates = []
    before = 0.0
    start = 0
    quote_index = 0
    for match in SOFT_BREAK.finditer(text):
        end = match.end()
        while quote_index < len(quotes) and quotes[quote_index][1] <= end:
            quote_index += 1
        if quote_index < len(quotes) and quotes[quote_index][0] < end:
            continue
        else:
            pass
        before += speech_units(text[start:end])
        start = end
        if min(before, total - before) >= MIN_SENTENCE_UNITS:
            candidates.append((abs(total - 2 * before), end))
        else:
            pass
    if candidates:
        _, end = min(candidates)
    elif total <= 2 * MAX_SENTENCE_UNITS and fits_segment:
        return [text]
    else:
        tokens = list(BREAKABLE_TOKEN.finditer(text))
        if len(tokens) < 2:
            return [text]
        else:
            end = tokens[len(tokens) // 2].start()
    return split_long_sentence(text[:end]) + split_long_sentence(text[end:])


def split_sentences(text: str) -> list[str]:
    """Balance speech within each line, retaining punctuation and original word boundaries."""
    text = text.strip()
    if not text:
        raise ValueError("Text is empty")
    elif len(text) > MAX_REQUEST_CHARACTERS:
        raise ValueError(f"Text is longer than {MAX_REQUEST_CHARACTERS} characters")
    else:
        pass
    sentences = []
    for line in text.splitlines():
        quotes = find_quoted_spans(line)
        parts: list[str] = []
        previous = 0.0
        start = 0
        quote_index = 0
        word_scan_cursor = 0
        has_word_character = False
        for match in SENTENCE_END.finditer(line):
            match_end = match.end()
            if match.group() == "." and ABBREVIATION.search(
                line[
                    max(start, match_end - ABBREVIATION_LOOKBACK_CHARACTERS) : match_end
                ]
            ):
                continue
            else:
                pass
            while quote_index < len(quotes) and quotes[quote_index][1] <= match_end:
                quote_index += 1
            if quote_index < len(quotes) and quotes[quote_index][0] < match_end:
                continue
            else:
                pass
            if not has_word_character:
                has_word_character = (
                    WORD_CHARACTER_PATTERN.search(line, word_scan_cursor, match_end)
                    is not None
                )
                word_scan_cursor = match_end
            else:
                pass
            if not has_word_character:
                continue
            else:
                pass
            part = line[start:match_end]
            start = match_end
            word_scan_cursor = start
            has_word_character = False
            for piece in split_long_sentence(part):
                size = speech_units(piece)
                if (
                    parts
                    and min(previous, size) < MIN_SENTENCE_UNITS
                    and previous + size <= MAX_SENTENCE_UNITS
                    and len((parts[-1] + piece).strip()) <= MAX_SEGMENT_CHARACTERS
                ):
                    parts[-1] += piece
                    previous += size
                else:
                    parts.append(piece)
                    previous = size
        sentences.extend(part.strip() for part in parts)
    if not sentences:
        raise ValueError("Text has nothing to speak")
    else:
        return sentences


@dataclass(kw_only=True)
class TextSegment:
    language: SpanLanguage
    phone_ids: list[int]
    word_to_phone_counts: list[int] | None
    normalized_text: str


@dataclass(kw_only=True)
class FrontendResult:
    segments: list[TextSegment]
    phone_ids: list[int]
    normalized_text: str


def phone_symbol_ids(phones: list[str]) -> list[int]:
    return [SYMBOL_TO_ID.get(phone, SYMBOL_TO_ID[UNKNOWN_SYMBOL]) for phone in phones]


class TextFrontend:
    """Turns Chinese, English or mixed text into the phone ids both GPT-SoVITS models read."""

    def __init__(self, *, asset_dir: Path, g2pw: G2PWPredictor) -> None:
        """asset_dir is a converted checkpoint's frontend directory."""
        self.chinese_grapheme_to_phoneme: ChineseGraphemeToPhoneme = (
            ChineseGraphemeToPhoneme(asset_dir=asset_dir, g2pw=g2pw)
        )
        self.english_grapheme_to_phoneme: EnglishGraphemeToPhoneme = (
            EnglishGraphemeToPhoneme(asset_dir=asset_dir)
        )

    def process(self, text: str, language: FrontendLanguage) -> FrontendResult:
        return self.process_batch([text], language)[0]

    def process_batch(
        self, texts: list[str], language: FrontendLanguage
    ) -> list[FrontendResult]:
        """Predict Chinese pronunciations once across all sentences and restore the original span order."""
        sentences = [self.prepare_segments(text, language) for text in texts]
        chinese = [
            segment
            for segments in sentences
            for segment in segments
            if segment.language == "zh"
        ]
        if chinese:
            pronunciations = self.chinese_grapheme_to_phoneme.to_phones_batch(
                [segment.normalized_text for segment in chinese]
            )
            for segment, phones in zip(chinese, pronunciations, strict=True):
                assert segment.word_to_phone_counts is not None
                assert len(phones) == sum(
                    segment.word_to_phone_counts
                ), segment.normalized_text
                segment.phone_ids = phone_symbol_ids(phones)
        else:
            pass
        return [
            FrontendResult(
                segments=segments,
                phone_ids=[
                    phone_id for segment in segments for phone_id in segment.phone_ids
                ],
                normalized_text="".join(
                    segment.normalized_text for segment in segments
                ),
            )
            for segments in sentences
        ]

    def prepare_segments(
        self, text: str, language: FrontendLanguage
    ) -> list[TextSegment]:
        """Normalize each span, retrying a short sentence with a leading period before G2PW."""
        if KANA_OR_HANGUL_PATTERN.search(text) is not None:
            raise ValueError("Japanese and Korean text is not supported")
        elif not text.strip():
            raise ValueError("Text is empty")
        else:
            pass
        text = REPEATED_SPACES_PATTERN.sub(" ", text)
        for attempt_text in (text, "." + text):
            if language == "en":
                spans = [LanguageSpan(language="en", text=attempt_text)]
            else:
                spans = split_languages(attempt_text)
            segments: list[TextSegment] = []
            phone_count = 0
            for span in spans:
                if span.language == "zh":
                    normalized_text = self.chinese_grapheme_to_phoneme.normalize(
                        span.text
                    )
                    # note (XXXXRT666): each normalized syllable has an initial and a final regardless of the pronunciation G2PW selects.
                    word_to_phone_counts = [
                        1 if character in PUNCTUATION else 2
                        for character in normalized_text
                    ]
                    phone_count += sum(word_to_phone_counts)
                    segment_phone_ids = []
                else:
                    normalized_text = self.english_grapheme_to_phoneme.normalize(
                        span.text
                    )
                    phones = self.english_grapheme_to_phoneme.to_phones(normalized_text)
                    if len(phones) < MINIMUM_ENGLISH_PHONE_COUNT:
                        phones = [","] + phones
                    else:
                        pass
                    word_to_phone_counts = None
                    segment_phone_ids = phone_symbol_ids(phones)
                    phone_count += len(phones)
                segments.append(
                    TextSegment(
                        language=span.language,
                        phone_ids=segment_phone_ids,
                        word_to_phone_counts=word_to_phone_counts,
                        normalized_text=normalized_text,
                    )
                )
            if phone_count >= MINIMUM_PHONE_COUNT:
                break
            else:
                pass
        return segments

    @staticmethod
    def prepare_prompt_text(text: str) -> str:
        """Closes the reference transcript with a full stop unless it already ends a clause."""
        text = text.strip("\n")
        if not text:
            raise ValueError("Prompt text is empty")
        elif text[-1] in CLAUSE_PUNCTUATION:
            return text
        else:
            return text + "。"

    @staticmethod
    def prepare_target_text(text: str, language: FrontendLanguage) -> str:
        """Cleans the text to synthesize as one segment: collapsed punctuation, every line closed, a lead-in for a short first clause."""
        full_stop = "." if language == "en" else "。"
        text = CONSECUTIVE_PUNCTUATION_PATTERN.sub(r"\1", text).strip("\n")
        if not text:
            raise ValueError("Text is empty")
        else:
            pass
        prepared_text = " ".join(
            line if line[-1] in CLAUSE_PUNCTUATION else line + full_stop
            for line in text.split("\n")
            if WORD_CHARACTER_PATTERN.search(line) is not None
        )
        if not prepared_text:
            raise ValueError("Text has nothing to speak")
        elif (
            prepared_text[0] not in CLAUSE_PUNCTUATION
            and len(CLAUSE_SPLIT_PATTERN.split(prepared_text)[0].strip())
            < MINIMUM_FIRST_CLAUSE_CHARACTERS
        ):
            # note (XXXXRT666): the model reads a very short opening clause badly without a pause in front of it.
            prepared_text = full_stop + prepared_text
        else:
            pass
        if len(prepared_text) > MAXIMUM_TEXT_CHARACTERS:
            raise ValueError(
                f"Text is longer than {MAXIMUM_TEXT_CHARACTERS} characters; split it first"
            )
        else:
            return prepared_text
