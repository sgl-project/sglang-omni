# SPDX-License-Identifier: Apache-2.0
"""Spoken numbers and source offsets for streaming speech and alignment."""

from unittest.mock import patch

import pytest
import torch

from sglang_omni.models.amphionlive.talker_utils import (
    high_quality_resample,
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


@pytest.mark.parametrize("target_rate", [16000, 48000])
def test_coprime_reference_rate_bypasses_sinc_kernel(target_rate: int) -> None:
    source_rate = 44101
    samples = torch.full((1, source_rate), 0.25)
    with patch("sglang_omni.utils.audio.resample_kernel") as kernel:
        resampled = high_quality_resample(samples, source_rate, target_rate)
    kernel.assert_not_called()
    assert resampled.shape == (1, target_rate)
    assert torch.isfinite(resampled).all()
    torch.testing.assert_close(
        resampled[:, 100:-100],
        torch.full((1, target_rate - 200), 0.25),
        atol=0.001,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1.5", "one dollar and fifty cents"),
        ("$1.005", "one point zero zero five dollars"),
        (
            "1234567890123456.7",
            "one two three four five six seven eight nine zero one two three four five six point seven",
        ),
        ("中文1234567890123.4", "中文一二三四五六七八九零一二三点四"),
    ],
)
def test_streamed_decimal_preserves_all_digits(text: str, expected: str) -> None:
    """Short prices and long numbers lost their fractional part."""
    assert spoken_number_words(text)[0] == expected
    source_start = 0
    spoken = ""
    for end in range(1, len(text) + 1):
        stable = stable_text_length(text[:end], finished=end == len(text))
        suffix, source_ends = spoken_number_words(
            text[:stable], source_start=source_start
        )
        spoken += suffix
        if source_ends:
            source_start = source_ends[-1]
        else:
            pass
    assert spoken == expected
    assert source_start == len(text)


def test_trailing_cjk_does_not_rewrite_english_amount() -> None:
    prefix = "I have 12 apples."
    words, offsets = spoken_number_words(prefix)
    suffix, ends = spoken_number_words(prefix + " 中文2个", source_start=offsets[-1])
    assert words + suffix == "I have twelve apples. 中文两个"
    assert ends[-1] == len(prefix + " 中文2个")
