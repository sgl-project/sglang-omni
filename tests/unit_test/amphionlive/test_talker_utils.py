# SPDX-License-Identifier: Apache-2.0
"""Spoken numbers and source offsets for streaming speech and alignment."""

import pytest

from sglang_omni.models.amphionlive.talker_utils import (
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.streaming_cascade.numerals import spoken_text


@pytest.mark.parametrize(
    ("text", "talker_words", "aligner_words"),
    [
        ("0", "zero", "zero"),
        ("0.05", "zero point zero five", "zero point zero five"),
        ("1405", "fourteen oh five", "one thousand four hundred five"),
        ("2005", "two thousand five", "two thousand five"),
        ("2024", "twenty twenty-four", "twenty twenty four"),
        ("121st", "one hundred twenty-first", "one hundred twenty first"),
        ("40th", "fortieth", "fortieth"),
        (
            "1,000,000,021",
            "one billion twenty-one",
            "one zero zero zero zero zero zero zero two one",
        ),
    ],
)
def test_english_number_spellings_and_offsets(
    text: str, talker_words: str, aligner_words: str
) -> None:
    assert spoken_number_words(text) == (talker_words, [len(text)] * len(talker_words))
    assert spoken_text(text, "English") == (
        aligner_words,
        [len(text) - 1] * len(aligner_words),
    )


def test_decimal_with_ordinal_suffix() -> None:
    """An ordinal suffix on a decimal raised ValueError during speech normalization."""
    assert (
        spoken_number_words("The 1.5th percentile")[0]
        == "The one point five percentile"
    )


def test_chinese_number_groups_in_mixed_text() -> None:
    text = "A组10010.02件"
    assert spoken_number_words(text) == (
        "A组一万零一十点零二件",
        [1, 2] + [10] * 8 + [11],
    )
    assert spoken_text(text, "Chinese") == (
        "A组 一零零一零点零二 件",
        [0, 1] + [9] * 10 + [10],
    )
    assert spoken_text("1010", "Chinese")[0] == "一千零一十"


def test_streamed_price_keeps_cents_and_source_span() -> None:
    text = "Pay $21.01!"
    for end in range(5, len(text)):
        assert stable_text_length(text[:end]) == 4
    stable_end = stable_text_length(text)
    assert stable_end == len(text)
    price = "twenty-one dollars and one cent"
    assert spoken_number_words(text[:stable_end]) == (
        f"Pay {price}!",
        [1, 2, 3, 4] + [10] * len(price) + [11],
    )
