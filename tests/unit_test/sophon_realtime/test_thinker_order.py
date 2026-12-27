# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime thinker's admission order: the turn question first, the speaker's clause second, the thought last."""

from types import SimpleNamespace

from sglang_omni.models.sophon_realtime.thinker_scheduler import (
    SPEAKER,
    THOUGHT,
    TURN_QUESTION,
    request_rank,
    thought_waits,
)


def request(is_turn_question=False, opens_reply=False):
    return SimpleNamespace(
        omni_data=SimpleNamespace(
            is_turn_question=is_turn_question, opens_reply=opens_reply
        )
    )


def test_the_turn_question_ranks_first_and_the_thought_last() -> None:
    assert request_rank(request(is_turn_question=True)) == TURN_QUESTION
    assert request_rank(request(opens_reply=True)) == SPEAKER
    assert request_rank(request()) == THOUGHT
    assert request_rank(SimpleNamespace()) == THOUGHT


def test_the_thought_waits_for_the_others_but_not_longer_than_its_yield() -> None:
    now = [10.0]
    thought = request()
    question = request(is_turn_question=True)

    def clock():
        return now[0]

    assert thought_waits(thought, [question], 0.35, clock)
    now[0] += 0.2
    assert thought_waits(thought, [question], 0.35, clock)
    # Nothing goes before it: it goes in.
    assert not thought_waits(thought, [request()], 0.35, clock)
    now[0] += 0.2
    # Past its yield it goes in whatever waits.
    assert not thought_waits(thought, [question], 0.35, clock)
    # Off, or not a thought: never held.
    assert not thought_waits(request(), [question], 0.0, clock)
    assert not thought_waits(question, [request(opens_reply=True)], 0.35, clock)
