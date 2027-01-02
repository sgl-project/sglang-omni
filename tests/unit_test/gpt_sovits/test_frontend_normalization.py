# SPDX-License-Identifier: Apache-2.0
"""Chinese and English text normalization against recorded expected readings."""

from __future__ import annotations

import time

import inflect
import pytest
from opencc import OpenCC

from sglang_omni.models.gpt_sovits.frontend.chinese_normalization import (
    normalize_chinese_sentences,
)
from sglang_omni.models.gpt_sovits.frontend.english_normalization import (
    normalize_english_text,
)


@pytest.fixture(scope="module")
def traditional_to_simplified() -> OpenCC:
    return OpenCC("t2s")


@pytest.mark.parametrize(
    "text,expected_sentences",
    [
        pytest.param(
            "2024年3月15日是星期五。", ["二零二四年三月十五日是星期五。"], id="date"
        ),
        pytest.param(
            "会议时间是8:30~9:15。",
            ["会议时间是八点半至九点十五分。"],
            id="time-range-reads-each-minute",
        ),
        pytest.param(
            "我的手机号是13812345678。",
            ["我的手机号是幺三八幺二三四五六七八。"],
            id="mobile-number",
        ),
        pytest.param(
            "办公室电话是010-87654321。",
            ["办公室电话是零幺零，八七六五四三二幺。"],
            id="dashed-landline-is-not-subtraction",
        ),
        pytest.param(
            "我买了2个苹果和3本书。", ["我买了两个苹果和三本书。"], id="quantifier"
        ),
        pytest.param(
            "這是一個繁體字的句子。", ["这是一个繁体字的句子。"], id="traditional"
        ),
        pytest.param(
            "你好！今天怎么样？很好。",
            ["你好！", "今天怎么样？", "很好。"],
            id="sentence-split",
        ),
        pytest.param(
            "今天25摄氏度，湿度80%。",
            ["今天二十五摄氏度，", "湿度百分之八十。"],
            id="temperature-keeps-celsius-and-percentage",
        ),
        pytest.param(
            "零件长5mm。", ["零件长五毫米。"], id="millimetre-is-not-two-metres"
        ),
        pytest.param(
            "售价¥6999，门票￥50元。",
            ["售价六千九百九十九元，", "门票五十元。"],
            id="currency-amount-is-not-read-digit-by-digit",
        ),
        # note (XXXXRT666): the expected value is the recorded reading of "1000元".
        pytest.param("١٠٠٠元", ["一千元"], id="arabic-indic-digits-read-as-ascii"),
    ],
)
def test_chinese_normalization_reads_numbers_dates_and_symbols_in_chinese(
    traditional_to_simplified: OpenCC, text: str, expected_sentences: list[str]
) -> None:
    assert (
        normalize_chinese_sentences(text, traditional_to_simplified)
        == expected_sentences
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        pytest.param(
            "I have 3 apples and 25 oranges.",
            "I have three apples and twenty-five oranges.",
            id="cardinals",
        ),
        pytest.param(
            "It costs $25.50, or £3 in cash.",
            "It costs twenty-five dollars and fifty cents, or three pounds in cash.",
            id="money",
        ),
        pytest.param(
            "He came 1st, she came 22nd and they came 103rd.",
            "He came first, she came twenty-second and they came one hundred and third.",
            id="ordinals",
        ),
        pytest.param(
            "In 2026, 1,000,000 people voted.",
            "In twenty twenty-six, one million people voted.",
            id="year-and-grouped-digits",
        ),
        pytest.param(
            "Meet at 9:30 or 10:05 pm, or at 13:00.",
            "Meet at nine thirty or ten oh five pm, or at thirteen hundred.",
            id="clock-times",
        ),
        pytest.param(
            "Pi is about 3.14 and -5 is negative.",
            "Pi is about three point one four and negative five is negative.",
            id="decimal-and-negative",
        ),
        pytest.param(
            "Hello，world. Wait; then: go. I’m at 9:30.",
            "Hello,world. Wait, then, go. I'm at nine thirty.",
            id="punctuation-reads-as-pauses",
        ),
        pytest.param(
            "It costs (5$), $,5 or £,5.",
            "It costs five dollars, five dollars or five pounds.",
            id="currency-with-stray-commas-or-brackets",
        ),
        pytest.param(
            "It was 5. 6 people came: 1. Apples 2. Pears",
            "It was five. six people came, one. Apples two. Pears",
            id="a-number-before-a-full-stop-stays-a-cardinal",
        ),
        pytest.param(
            "Wait 5s, not the 1990s or his 20s.",
            "Wait five seconds, not the nineteen ninetys or his twentys.",
            id="decades-are-not-seconds",
        ),
    ],
)
def test_english_normalization_spells_out_numbers_money_and_times(
    text: str, expected: str
) -> None:
    """Rows fixed earlier misreadings: an a.m. added to every time, a pause dropped at ; : ， and a curly apostrophe, "to -5" read as "tonegative", a crash on (5$), $,5 and £,5, "5. 6" read as "fifth, six" and 1990s read as seconds."""
    assert normalize_english_text(text, inflect.engine()) == expected


def test_english_normalization_handles_long_comma_runs_in_linear_time() -> None:
    engine = inflect.engine()
    comma_count = 15000
    raw_text = "1" + "," * comma_count + "a"
    expected_text = "one,a"
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    normalized = normalize_english_text(raw_text, engine)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert normalized == expected_text
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"normalize_english_text took {elapsed_seconds:.3f}s on {len(raw_text)} chars"


@pytest.mark.parametrize(
    ("raw_text", "expected_sentences"),
    [
        pytest.param("1-2/3", ["一减三分之二"], id="signed-fraction-after-digit"),
        pytest.param("-5℃", ["零下五度"], id="negative-celsius-temperature"),
        pytest.param("1-2%", ["一减百分之二"], id="signed-percentage-after-digit"),
    ],
)
def test_chinese_normalization_preserves_signed_fractions_and_percentages(
    traditional_to_simplified: OpenCC,
    raw_text: str,
    expected_sentences: list[str],
) -> None:
    normalized = normalize_chinese_sentences(raw_text, traditional_to_simplified)

    assert normalized == expected_sentences


def test_chinese_normalization_handles_long_digit_runs_in_linear_time(
    traditional_to_simplified: OpenCC,
) -> None:
    digit_count = 12000
    raw_text = "1" * digit_count + "中"
    expected_sentences = ["幺" * digit_count + "中"]
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    normalized = normalize_chinese_sentences(raw_text, traditional_to_simplified)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert normalized == expected_sentences
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"normalize_chinese_sentences took {elapsed_seconds:.3f}s on {len(raw_text)} chars"
