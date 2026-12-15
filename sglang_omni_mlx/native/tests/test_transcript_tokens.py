# SPDX-License-Identifier: Apache-2.0
"""Check multilingual transcript tokens and their effect on error rates."""

from __future__ import annotations

import pytest

from sglang_omni_mlx.native.ci.long_audio_client import score
from sglang_omni_mlx.native.ci.transcript_tokens import tokens


@pytest.mark.parametrize(
    ("language", "text", "expected_tokens"),
    [
        ("ja", "今日はいい天気です。コーヒー", list("今日はいい天気ですコーヒー")),
        ("ko", "오늘 날씨가 좋아요.", list("오늘날씨가좋아요")),
        ("ko", "한국어와 English", ["한", "국", "어", "와", "english"]),
        ("th", "วันนี้อากาศดี", ["วั", "น", "นี้", "อ", "า", "ก", "า", "ศ", "ดี"]),
        (
            "th",
            "ทำ น้ำ คำ๒๐๒๖",
            ["ท\u0e4d", "า", "น\u0e49\u0e4d", "า", "ค\u0e4d", "า", "๒๐๒๖"],
        ),
        ("lo", "ລາວ", ["ລ", "າ", "ວ"]),
        ("km", "ខ្មែរ", ["ខ្", "មែ", "រ"]),
        ("my", "မြန်မာ", ["မြ", "န်", "မာ"]),
        ("ru", "Сегодня хорошая погода.", ["сегодня", "хорошая", "погода"]),
        ("hi", "आज मौसम अच्छा है।", ["आज", "मौसम", "अच्छा", "है"]),
        ("fr", "L’homme don’t café ‘quoted’", ["l'homme", "don't", "café", "quoted"]),
        ("tr", "Erdoğan bugün konuştu.", ["erdoğan", "bugün", "konuştu"]),
        ("tr", "İstanbul café", ["i\u0307stanbul", "café"]),
    ],
)
def test_tokens_preserves_multilingual_scripts_and_diacritics(
    language: str, text: str, expected_tokens: list[str]
) -> None:
    """Scoring dropped entire scripts and split words at accented letters."""
    assert tokens(text, language) == expected_tokens


@pytest.mark.parametrize(
    ("language", "text", "expected_tokens"),
    [
        ("en", "It’s FIVE words, 'here'!", ["it's", "five", "words", "here"]),
        ("en", "Café東京résumé", ["café", "東", "京", "résumé"]),
        (
            "mixed",
            "今天 OpenAI 2026年 basketball或者soccer",
            ["今", "天", "openai", "2026", "年", "basketball", "或", "者", "soccer"],
        ),
        (
            "zh",
            "埃尔多安（Recep Tayyip Erdoğan）",
            ["埃", "尔", "多", "安", "recep", "tayyip", "erdoğan"],
        ),
        ("zh", "a'中文", ["a", "中", "文"]),
        ("mixed", "二〇二六 人々 東京・大阪", list("二〇二六人々東京大阪")),
        ("mixed", "Ａ𠀀Ｂ﨑Ｃｶﾞ𛀀D", ["a", "𠀀", "b", "﨑", "c", "ガ", "𛀀", "d"]),
        ("zh", "甲\ue000乙", ["甲", "乙"]),
        ("zh", "今天❤️", ["今", "天"]),
        ("th", "\u0e35ก.\u0e35", ["ก"]),
    ],
)
def test_tokens_handles_boundaries_apostrophes_and_marks(
    language: str, text: str, expected_tokens: list[str]
) -> None:
    """Script boundaries separate words and punctuation breaks mark attachment."""
    assert tokens(text, language) == expected_tokens


@pytest.mark.parametrize(
    ("language", "reference", "hypothesis", "errors"),
    [
        ("zh", "今天", "今าาา天", 3),
        ("en", "hello", "hello 你好", 2),
        ("en", "café", "caf", 1),
        ("zh", "今天", "今天❤️", 0),
    ],
)
def test_score_counts_cross_script_insertions_and_english_diacritics(
    language: str, reference: str, hypothesis: str, errors: int
) -> None:
    """Count missing or inserted letters while ignoring emoji variation selectors."""
    assert score(reference, hypothesis, language).errors == errors
