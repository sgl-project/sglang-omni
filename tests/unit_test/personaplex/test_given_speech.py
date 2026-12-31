# SPDX-License-Identifier: Apache-2.0
"""Given text takes the place of the model's own words, at the moments the model speaks one."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.personaplex.architecture import TEXT_EPAD_ID, TEXT_PAD_ID
from sglang_omni.models.personaplex.given_speech import (
    SENTENCE_PAUSE_FRAMES,
    WORD_PAUSE_FRAMES,
    GivenPiece,
    GivenSpeech,
)
from tests.unit_test.fixtures.personaplex_fakes import (
    FakeModel,
    make_request,
    make_runner,
)

OWN_WORD = 9
HELLO, LO, THERE = 101, 102, 103
GIVEN = [
    GivenPiece(token=HELLO, starts_word=True),
    GivenPiece(token=LO, starts_word=False),
    GivenPiece(token=THERE, starts_word=True),
]


def play(given_speech: GivenSpeech, sampled_tokens: list[int]) -> list[int]:
    """The text stream of a session whose model samples these tokens."""
    stream = []
    for sampled_token in sampled_tokens:
        if given_speech.pieces:
            token = given_speech.next_token(sampled_token)
        else:
            token = sampled_token
        given_speech.record(token)
        stream.append(token)
    return stream


def test_the_agent_finishes_its_sentence_then_says_the_text_at_its_own_pace() -> None:
    given_speech = GivenSpeech()
    given_speech.add(GIVEN)
    pause = [TEXT_PAD_ID] * SENTENCE_PAUSE_FRAMES
    word_gap = pause[:-1]
    sampled = [OWN_WORD, *word_gap, OWN_WORD, *pause]
    # note (luojiaxuan): The first piece, the rest of its word, a pause the model asks for, and its next word.
    sampled += [TEXT_PAD_ID, TEXT_PAD_ID, TEXT_PAD_ID, TEXT_EPAD_ID, OWN_WORD, OWN_WORD]

    assert play(given_speech, sampled) == [
        OWN_WORD,
        *word_gap,
        OWN_WORD,
        *pause,
        HELLO,
        LO,
        TEXT_PAD_ID,
        TEXT_EPAD_ID,
        THERE,
        OWN_WORD,
    ]


def test_a_model_that_stays_quiet_does_not_hold_the_text_back() -> None:
    given_speech = GivenSpeech()
    given_speech.add(GIVEN)
    stream = play(given_speech, [TEXT_PAD_ID] * 3 * SENTENCE_PAUSE_FRAMES)

    first = stream.index(HELLO)
    assert first == SENTENCE_PAUSE_FRAMES
    assert stream[first + 1] == LO
    assert stream.index(THERE) == first + 2 + WORD_PAUSE_FRAMES


def test_the_runner_speaks_each_sessions_own_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampled = torch.tensor([OWN_WORD] * 4)
    monkeypatch.setattr(
        ModelRunner, "sample_next_token_ids", lambda *arguments: sampled.clone()
    )
    offline, idle, speaking, silenced = (make_request(1) for _ in range(4))
    idle.data.talker_model_inputs["given_speech"] = GivenSpeech()
    for request in (speaking, silenced):
        given_speech = GivenSpeech(quiet_frames=SENTENCE_PAUSE_FRAMES)
        given_speech.add(GIVEN)
        request.data.talker_model_inputs["given_speech"] = given_speech
    silenced.data.talker_model_inputs["silences_agent"] = True

    token_ids = make_runner(FakeModel(max_batch=4)).sample_next_token_ids(
        SimpleNamespace(), None, None, [offline, idle, speaking, silenced]
    )

    assert token_ids.tolist() == [OWN_WORD, OWN_WORD, HELLO, OWN_WORD]
    assert list(given_speech.pieces) == GIVEN


def test_a_session_is_penalized_for_the_text_it_speaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later tokens are penalized for the given piece, not for the word it took the place of."""
    vocab_size = 32000
    monkeypatch.setattr(
        ModelRunner,
        "sample_next_token_ids",
        lambda *arguments: torch.tensor([OWN_WORD]),
    )
    runner = make_runner(FakeModel())
    request = make_request(5, params={"repetition_penalty": 2.0})
    request.data.req.kv.req_pool_idx = 0
    given_speech = GivenSpeech(quiet_frames=SENTENCE_PAUSE_FRAMES)
    given_speech.add(GIVEN)
    request.data.talker_model_inputs["given_speech"] = given_speech
    slots = torch.tensor([0])
    logits = torch.ones(1, vocab_size)

    with get_context().override_server_args():
        params_pool = SamplingParamsPool(1, vocab_size, "cpu")
        params_pool.admit([request.data.req])
        params_pool.gather(slots, slots).penalties.commit(torch.tensor([OWN_WORD]))
        runner.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(sampling_params_pool=params_pool)
        )
        token_ids = runner.sample_next_token_ids(
            SimpleNamespace(), None, None, [request]
        )
        params_pool.gather(slots, slots).penalties.apply(logits)

    assert token_ids.tolist() == [HELLO]
    assert logits[0, [OWN_WORD, HELLO]].tolist() == [1.0, 0.5]


def test_dropped_text_is_not_spoken_and_a_later_text_is() -> None:
    given_speech = GivenSpeech()
    given_speech.add(GIVEN)
    play(given_speech, [TEXT_PAD_ID] * (SENTENCE_PAUSE_FRAMES + 1))
    given_speech.drop()
    given_speech.add(GIVEN[2:])

    # note (luojiaxuan): A new text waits for the longer pause, the one after a sentence.
    stream = play(given_speech, [TEXT_PAD_ID] * 2 * SENTENCE_PAUSE_FRAMES)
    assert stream.index(THERE) == SENTENCE_PAUSE_FRAMES
    assert stream.count(TEXT_PAD_ID) == len(stream) - 1
