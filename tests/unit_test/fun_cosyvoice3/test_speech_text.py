# SPDX-License-Identifier: Apache-2.0
"""Long speech text is cut where a speaker would pause, and no word is lost."""

from __future__ import annotations

import re
import textwrap

import pytest

from sglang_omni.models.fun_cosyvoice3.speech_text import (
    MAX_PIECE_UNITS,
    FunCosyVoice3SpeechRequestValidator,
    split_speech_text,
    spoken_units,
)

ENGLISH_SENTENCE = (
    "The morning train was late again, so the platform slowly filled with people."
)
CHINESE_SENTENCE = "今天早上的火车又晚点了，站台上慢慢挤满了拿着咖啡的人。"


def without_spaces(text: str) -> str:
    return re.sub(r"\s", "", text)


@pytest.mark.parametrize(
    "text",
    [
        "Hello.",
        " ".join([ENGLISH_SENTENCE] * 5),
        CHINESE_SENTENCE * 2,
        "<|endofprompt|>" + " ".join([ENGLISH_SENTENCE] * 20),
        "." * 1000,
    ],
    ids=["short", "english_limit", "chinese_limit", "control_token", "no_words"],
)
def test_text_that_must_stay_whole(text: str) -> None:
    assert split_speech_text(text) == [text]


@pytest.mark.parametrize(
    ("text", "piece_end"),
    [
        (" ".join([ENGLISH_SENTENCE] * 20), "."),
        (CHINESE_SENTENCE * 20, "。"),
        ("\n".join(["No full stop on this line of the poem"] * 30), "m"),
        ("and the crowd kept growing, " * 40 + "until noon.", ","),
        ("word " * 400 + "end.", "d"),
        ("字" * 500, "字"),
        ('She said, "It is late." ' * 40, '"'),
    ],
    ids=["english", "chinese", "lines", "clauses", "words", "characters", "quotes"],
)
def test_long_text_is_cut_at_the_strongest_pause_available(
    text: str, piece_end: str
) -> None:
    pieces = split_speech_text(text)

    assert len(pieces) > 1
    assert without_spaces("".join(pieces)) == without_spaces(text)
    assert all(spoken_units(piece) <= MAX_PIECE_UNITS for piece in pieces)
    assert all(piece.endswith(piece_end) for piece in pieces[:-1])


@pytest.mark.parametrize(
    "kept_together",
    ["Dr. Smith", "J. Smith", "costs 3.14 euros", "costs 1,000 euros"],
)
def test_a_dot_or_comma_inside_a_name_or_number_is_not_a_pause(
    kept_together: str,
) -> None:
    """Without the exception, the packing would fill a piece up to that dot or comma."""
    text = "word " * 72 + f"{kept_together} and then " + "word " * 72 + "end."

    assert any(kept_together in piece for piece in split_speech_text(text))


@pytest.mark.parametrize("line_width", range(40, 100, 5))
def test_a_line_break_inside_a_sentence_is_weaker_than_its_end(line_width: int) -> None:
    text = textwrap.fill(" ".join([ENGLISH_SENTENCE] * 12), line_width)

    assert all(piece.endswith(".") for piece in split_speech_text(text))


def test_long_input_becomes_prompt_parts_that_share_the_reference() -> None:
    service = FunCosyVoice3SpeechRequestValidator(default_model="tts")
    long_text = " ".join([ENGLISH_SENTENCE] * 12)

    def generate_request(text: str):
        return service.build_generate_request(
            service.parse_raw_request(
                {
                    "input": text,
                    "ref_audio": "data:audio/wav;base64,AAAA",
                    "ref_text": "reference words",
                }
            )
        )

    long_request = generate_request(long_text)
    assert long_request.prompt_parts is not None
    assert [part["text"] for part in long_request.prompt_parts] == split_speech_text(
        long_text
    )
    assert all(
        part["references"] == long_request.prompt["references"]
        for part in long_request.prompt_parts
    )
    assert generate_request(ENGLISH_SENTENCE).prompt_parts is None
