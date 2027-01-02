# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AmphionLive talker numeral normalization, streaming gating, and tool-call parsing."""

from __future__ import annotations

import time

import pytest

from sglang_omni.models.amphionlive.reply_text import ParsedToolCall, checked_tool_call
from sglang_omni.models.amphionlive.talker_numerals import stable_text_length
from sglang_omni.models.amphionlive.talker_text import ReplyText


class CharacterTokenizer:
    """Character-level tokenizer stand-in for ReplyText spoken-text tests."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, list[int] | list[tuple[int, int]]]:
        if add_special_tokens or not return_offsets_mapping:
            raise ValueError(
                "CharacterTokenizer expects add_special_tokens=False and return_offsets_mapping=True"
            )
        else:
            return {
                "input_ids": [ord(character) for character in text],
                "offset_mapping": [
                    (character_index, character_index + 1)
                    for character_index in range(len(text))
                ],
            }


def render_reply_spoken_text(chunks: tuple[str, ...]) -> str:
    tokenizer = CharacterTokenizer()
    reply = ReplyText()
    last_chunk_index = len(chunks) - 1
    for chunk_index, chunk in enumerate(chunks):
        reply.text += chunk
        reply.text_finished = chunk_index == last_chunk_index
        reply.is_token_cache_dirty = True
        reply.refresh_turn_tokens(tokenizer, should_spell_numbers=True)
    return reply.cached_spoken_text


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
        ("It is 20\n", len("It is ")),
        ("It is 20\n\ufffd", len("It is ")),
        ("It is 20\n\n", len("It is 20\n\n")),
        ("Revenue hit 12.5 mill\n", len("Revenue hit ")),
        ("\n", len("\n")),
        ("x " + "1," * 6000 + "!", len("x " + "1," * 6000 + "!")),
        ("x " + "1," * 6000 + "!\n", len("x " + "1," * 6000 + "!\n")),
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
        "trailing_number_before_newline",
        "trailing_number_before_newline_and_replacement",
        "double_newline_releases_number",
        "trailing_scale_word_before_newline",
        "bare_newline",
        "long_delimited_digit_tail",
        "long_delimited_digit_tail_with_newline",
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


@pytest.mark.parametrize(
    ("chunks", "expected_spoken_text"),
    [
        (("It is 20\n", "°C."), "It is twenty degrees Celsius."),
        (("Save 50\n", "% now."), "Save fifty percent now."),
        (("Ages 10\n", "-20."), "Ages ten to twenty."),
    ],
    ids=[
        "degree_unit_after_newline_chunk",
        "percent_sign_after_newline_chunk",
        "range_suffix_after_newline_chunk",
    ],
)
def test_reply_text_matches_one_shot_spoken_text_across_newline_chunk_splits(
    chunks: tuple[str, ...], expected_spoken_text: str
) -> None:
    """Unfinished chunks ending in a newline keep trailing numerals uncommitted until following units or range suffixes arrive."""
    full_text = "".join(chunks)

    one_shot_spoken_text = render_reply_spoken_text((full_text,))
    streamed_spoken_text = render_reply_spoken_text(chunks)

    assert (
        one_shot_spoken_text == expected_spoken_text
    ), f"one-shot spoken text mismatch for {full_text!r}"
    assert (
        streamed_spoken_text == expected_spoken_text
    ), f"streamed spoken text mismatch for {chunks!r}"
    assert (
        streamed_spoken_text == one_shot_spoken_text
    ), f"chunk split {chunks!r} diverged from one-shot output"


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
