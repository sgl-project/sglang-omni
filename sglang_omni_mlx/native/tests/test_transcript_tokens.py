# SPDX-License-Identifier: Apache-2.0
"""Check which words and characters a transcript is scored on."""

from __future__ import annotations

import pytest

from sglang_omni_mlx.native.ci.transcript_tokens import tokens


@pytest.mark.parametrize(
    ("text", "expected_tokens"),
    [
        ("今日はいい天気です。コーヒー", list("今日はいい天気ですコーヒー")),
        ("한국어와 English", ["한", "국", "어", "와", "english"]),
        ("ลาว ລາວ ខ្មែរ မြန်မာ", list("ลาวລາວ") + ["ខ្", "មែ", "រ", "မြ", "န်", "မာ"]),
        ("ทำ น้ำ ๒๐๒๖", ["ท\u0e4d", "า", "น\u0e49\u0e4d", "า", "๒๐๒๖"]),
        ("आज मौसम अच्छा है।", ["आज", "मौसम", "अच्छा", "है"]),
        ("क्\u200dया می\u200cخواهم", ["क्या", "میخواهم"]),
        ("埃尔多安（Recep Erdoğan）", ["埃", "尔", "多", "安", "recep", "erdoğan"]),
        ("L’homme don't ‘quoted’ rock ' roll", ["l'homme", "don't", "quoted", "rock", "roll"]),
        ("二〇〇六年 人々々", list("二〇〇六年人々々")),
        ("Ａ𠀀Ｂ﨑Ｃｶﾞ𛀀D", ["a", "𠀀", "b", "﨑", "c", "ガ", "𛀀", "d"]),
        ("今天❤️.\u0e35", ["今", "天"]),
    ],
)  # fmt: skip
def test_tokens_keep_every_script(text: str, expected_tokens: list[str]) -> None:
    """Kana, Thai, Cyrillic and Devanagari were dropped, and words were cut at accented letters and zero-width joiners."""
    assert tokens(text) == expected_tokens
