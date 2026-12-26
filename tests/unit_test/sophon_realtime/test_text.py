# SPDX-License-Identifier: Apache-2.0
"""What the talker speaks of a reply, and how the turn question is asked and read."""

import math
import time

import pytest

from sglang_omni.models.sophon_realtime.spoken_text import spoken_text
from sglang_omni.models.sophon_realtime.talker import SpokenTokens
from sglang_omni.models.sophon_realtime.turn_question import (
    BACKCHANNEL,
    FINISHED,
    HESITATING,
    NOT_FINISHED,
    OPTION_LETTERS,
    answer_probabilities,
    turn_question,
)

REPLIES = [
    '好的，我帮你查一下。<tool_call>\n{"name": "get_weather"}\n</tool_call>',
    "**第一步**：打开设置，然后（这一步可以跳过）点击<strong>保存，再确认。",
    "Sure [laughter] that is a [quick_breath] good one → we can go.",
    "这个问题<laughter>有意思</laughter>，[不是一个标签因为它太长了太长了太长了太长了太长了太长了太长了太长了",
]


class CharacterTokenizer:
    """One token per character, so token ids read back as the text."""

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return "".join(chr(token_id) for token_id in token_ids)

    def __call__(
        self, text: str, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> "CharacterTokens":
        return CharacterTokens([ord(character) for character in text])


class CharacterTokens:
    def __init__(self, input_ids: list[int]) -> None:
        self.input_ids = input_ids
        self.offset_mapping = [(index, index + 1) for index in range(len(input_ids))]


@pytest.mark.parametrize("reply", REPLIES)
def test_spoken_text_only_grows_while_the_reply_streams(reply: str) -> None:
    """The talker has already said what it was given, so a longer prefix must never take spoken text back."""
    final = spoken_text(reply, final=True)
    previous = ""
    for length in range(len(reply) + 1):
        spoken = spoken_text(reply[:length], final=False)
        assert spoken.startswith(previous)
        assert final.startswith(spoken)
        previous = spoken


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (REPLIES[0], "好的，我帮你查一下。"),
        (REPLIES[1], "第一步：打开设置，然后点击<strong>保存</strong>，再确认。"),
        (
            REPLIES[2],
            "Sure [laughter] that is a [quick_breath] good one , so  we can go.",
        ),
    ],
)
def test_spoken_text_drops_tool_calls_markdown_and_asides(
    reply: str, expected: str
) -> None:
    assert spoken_text(reply, final=True) == expected


def test_spoken_tokens_hold_back_the_last_token_until_the_reply_ends() -> None:
    """A streamed last token can still change (a word piece, an opening tag), so it is spoken only once final."""
    spoken = SpokenTokens(tokenizer=CharacterTokenizer())
    reply_ids = [ord(character) for character in "你好呀"]
    assert spoken(reply_ids, final=False) == reply_ids[:-1]
    assert spoken(reply_ids, final=True) == reply_ids


def test_turn_question_keeps_the_trained_option_order() -> None:
    """The model learned the letters in this shuffled order; another order reads the wrong option."""
    text, order = turn_question("zh", "你好")
    assert order == [NOT_FINISHED, HESITATING, BACKCHANNEL, FINISHED]
    assert text.count("<|audio|>") == 1
    assert text.startswith("助手刚才说的是：“你好”")


def test_answer_probabilities_map_letters_back_to_options() -> None:
    _, order = turn_question("en", "")
    top_logprobs = {
        f" {OPTION_LETTERS[0]}": math.log(0.6),
        OPTION_LETTERS[0]: math.log(0.1),
        OPTION_LETTERS[2]: math.log(0.3),
        "x": math.log(0.1),
    }
    probabilities = answer_probabilities(top_logprobs, order)
    assert probabilities[order[0]] == pytest.approx(2 / 3)
    assert probabilities[order[2]] == pytest.approx(1 / 3)
    assert probabilities[order[1]] == probabilities[order[3]] == 0.0


def test_spoken_text_handles_long_unclosed_brackets_in_linear_time() -> None:
    bracket_count = 90000
    raw_reply = "[" * bracket_count + "a" * bracket_count
    expected_text = "a" * bracket_count
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    cleaned = spoken_text(raw_reply, final=True)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert cleaned == expected_text
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"spoken_text took {elapsed_seconds:.3f}s on {len(raw_reply)} chars"
