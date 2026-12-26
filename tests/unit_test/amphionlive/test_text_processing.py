# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AmphionLive talker numeral gating and tool-call parsing."""

from __future__ import annotations

import time

import pytest

from sglang_omni.models.amphionlive.reply_text import ParsedToolCall, checked_tool_call
from sglang_omni.models.amphionlive.talker_numerals import stable_text_length


@pytest.mark.parametrize(
    ("text", "expected_length"),
    [
        ("We expect 100", len("We expect ")),
        ("Revenue hit 12.5 million", len("Revenue hit ")),
        ("Send 10-20 copies", len("Send 10-20 copies")),
        ("Code 123x", len("Code ")),
        ("Code 123x ", len("Code 123x ")),
        ("Area 10m²", len("Area 10m²")),
        ("Gas CO₂", len("Gas CO₂")),
        ("Value 2² million", len("Value 2² million")),
        ("x " + "1," * 6000 + "!", len("x " + "1," * 6000 + "!")),
    ],
    ids=[
        "trailing_number",
        "trailing_scale_word",
        "completed_range_before_word",
        "alphanumeric_suffix_held",
        "completed_alphanumeric_token",
        "superscript_digit_not_decimal",
        "subscript_digit_not_decimal",
        "superscript_before_scale_word",
        "long_delimited_digit_tail",
    ],
)
def test_stable_text_length_holds_trailing_numerals_in_linear_time(
    text: str, expected_length: int
) -> None:
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    length = stable_text_length(text)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert length == expected_length
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"stable_text_length took {elapsed_seconds:.3f}s on {len(text)} chars"


def test_checked_tool_call_parses_multiple_parameters() -> None:
    raw_call = (
        "<tool_call><function=get_weather>"
        "<parameter=city>Paris</parameter>"
        "<parameter=unit>celsius</parameter>"
        "</function></tool_call>"
    )

    parsed = checked_tool_call(raw_call)

    assert parsed == ParsedToolCall(
        name="get_weather",
        arguments={"city": "Paris", "unit": "celsius"},
    )


def test_checked_tool_call_rejects_repeated_unclosed_parameters_in_linear_time() -> (
    None
):
    raw_call = (
        "<tool_call><function=search>"
        + "<parameter=query>x" * 6000
        + "</function></tool_call>"
    )
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    with pytest.raises(ValueError, match="malformed parameters"):
        checked_tool_call(raw_call)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"checked_tool_call took {elapsed_seconds:.3f}s on {len(raw_call)} chars"
