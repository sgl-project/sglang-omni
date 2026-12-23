# SPDX-License-Identifier: Apache-2.0
"""Script-based language split and the kana and hangul check against recorded expected spans."""

from __future__ import annotations

import pytest

from sglang_omni.models.gpt_sovits.frontend.language_split import (
    SpanLanguage,
    split_languages,
)
from sglang_omni.models.gpt_sovits.frontend.text_frontend import KANA_OR_HANGUL_PATTERN

SpanText = tuple[SpanLanguage, str]


@pytest.mark.parametrize(
    "text,expected_spans",
    [
        pytest.param(
            "这个API的latency大约是200毫秒，throughput可以达到每秒1000个requests。",
            [
                ("zh", "这个"),
                ("en", "API"),
                ("zh", "的"),
                ("en", "latency"),
                ("zh", "大约是200毫秒，"),
                ("en", "throughput"),
                ("zh", "可以达到每秒1000个"),
                ("en", "requests。"),
            ],
            id="numbers-stay-with-their-chinese-units",
        ),
        pytest.param(
            "2024 is a year",
            [("en", "2024 is a year")],
            id="leading-digits-join-the-next",
        ),
        pytest.param(
            "Room 101", [("en", "Room 101")], id="trailing-digits-join-the-last"
        ),
        pytest.param("123", [("zh", "123")], id="digits-alone-are-chinese"),
        pytest.param(
            "Hello,3个人",
            [("en", "Hello,"), ("zh", "3个人")],
            id="digits-after-a-clause-end-join-the-right",
        ),
        pytest.param(
            "第3.Chapter one",
            [("zh", "第3."), ("en", "Chapter one")],
            id="digits-ending-a-sentence-join-the-left",
        ),
        pytest.param(
            "你好5apples here",
            [("zh", "你好"), ("en", "5apples here")],
            id="digits-join-the-longer-neighbour",
        ),
        pytest.param(
            "abcd5毫秒钟以后",
            [("en", "abcd"), ("zh", "5毫秒钟以后")],
            id="a-han-run-counts-as-one-neighbour",
        ),
        pytest.param(
            "“Hello”你好",
            [("en", "“Hello”"), ("zh", "你好")],
            id="leading-punctuation-joins-the-first-run",
        ),
        pytest.param("!!!", [("zh", "!!!")], id="punctuation-only-text-is-chinese"),
        pytest.param(
            "喂，Hello",
            [("zh", "喂，"), ("en", "Hello")],
            id="a-comma-before-english-stays",
        ),
        pytest.param(
            "Café au lait很好喝",
            [("en", "Café au lait"), ("zh", "很好喝")],
            id="accented-latin-words-are-english",
        ),
        pytest.param(
            "这台电脑售价¥6999。",
            [("zh", "这台电脑售价¥6999。")],
            id="a-currency-sign-stays-in-the-chinese-span",
        ),
        pytest.param(
            "温度为37.5°C时需要就医。It is 25°C today.",
            [("zh", "温度为37.5°C时需要就医。"), ("en", "It is 25°C today.")],
            id="degree-units-stay-with-their-number",
        ),
    ],
)
def test_text_splits_into_chinese_and_english_spans_by_script(
    text: str, expected_spans: list[SpanText]
) -> None:
    """Expected spans were recorded; an earlier splitter dropped the comma in 喂，Hello and the words in Café au lait, and sent the price after ¥ to English."""
    assert [
        (span.language, span.text) for span in split_languages(text)
    ] == expected_spans


@pytest.mark.parametrize(
    "text,is_detected",
    [
        ("こんにちは", True),
        ("ｱ", True),
        ("ﾡ", True),
        ("ꥠ", True),
        ("ힰ", True),
        ("㋐", True),
        ("㌀", True),
        ("\U0001b001", True),
        ("안녕", True),
        ("你好・世界", False),
        ("東京大学", False),
    ],
)
def test_kana_and_hangul_are_detected(text: str, is_detected: bool) -> None:
    assert (KANA_OR_HANGUL_PATTERN.search(text) is not None) == is_detected
