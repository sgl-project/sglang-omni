# SPDX-License-Identifier: Apache-2.0
"""Keep utterance lifetime independent of task and playback lifetime."""

from collections.abc import Iterator
from queue import Queue
from threading import Event
from typing import Protocol

import numpy as np
import pytest

from sglang_omni.models.llada3_live.speech import Reply, SpeechSession
from sglang_omni.models.llada3_live.talker.instruct import select_instruct
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM16,
    SPEECH_ERROR,
    TOOL_CALL,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)


class Step(Protocol):
    def __call__(
        self,
        sequence: int,
        state: str = "response",
        text: str = "",
        opening: bool = False,
        tasks: tuple[str, ...] = (),
        end: bool = False,
        voiced: bool = False,
        attributes: tuple[str, ...] = (),
    ) -> None: ...


Conversation = tuple[SpeechSession, Step, Queue[TimedChunk], Event, Event]


@pytest.fixture
def conversation() -> Iterator[Conversation]:
    chunks = Queue()
    ended = Event()
    drain = Event()

    def speak(
        fragments: Iterator[str], *, language: str, instruct: str
    ) -> Iterator[np.ndarray]:
        for fragment in fragments:
            if fragment:
                yield np.zeros(1920, dtype=np.float32)
            else:
                pass
        ended.set()
        assert drain.wait(3)

    session = SpeechSession(speak)
    session.emit = chunks.put
    errors = []
    session.fail = errors.append

    def step(
        sequence: int,
        state: str = "response",
        text: str = "",
        opening: bool = False,
        tasks: tuple[str, ...] = (),
        end: bool = False,
        voiced: bool = False,
        attributes: tuple[str, ...] = (),
    ) -> None:
        with session.lock:
            session.step(
                dict(
                    state=state,
                    text=text,
                    attributes=list(attributes),
                    delegation_started=opening,
                    delegations=tasks,
                    turn_eos=end,
                ),
                voiced,
                sequence,
                f"unit_{sequence}",
            )

    step(0, text="Checking.")
    assert control_type(chunks.get(timeout=2)) == TURN_STARTED
    assert chunks.get(timeout=2).payload["text"] == "Checking."
    assert chunks.get(timeout=2).format == PCM16
    try:
        yield session, step, chunks, ended, drain
    finally:
        drain.set()
        session.interrupt(closing=True)
        assert not errors


@pytest.mark.parametrize("complete", [True, False])
def test_ack_closes_before_the_delegation_and_drains_once(
    conversation: Conversation, complete: bool
) -> None:
    session, step, chunks, ended, drain = conversation
    step(1, opening=True)
    assert ended.wait(2) and chunks.empty()
    if complete:
        step(2, tasks=("weather", "forecast"), end=True)
        calls = chunks.get(timeout=2)
        assert calls.turn == 1 and calls.format == TOOL_CALL
        assert [c["id"] for c in calls.payload["calls"]] == ["unit_2:0", "unit_2:1"]
    else:
        pass
    step(3, state="listen")
    assert session.current is None and chunks.empty()
    drain.set()
    assert control_type(chunks.get(timeout=2)) == TURN_DONE
    step(4, state="listen")
    assert chunks.empty()


def test_delegated_followups_drain_until_interrupted(
    conversation: Conversation,
) -> None:
    """A quiet listen or another follow-up dropped queued speech after a tool answer."""
    _, step, chunks, ended, drain = conversation
    step(1, opening=True, tasks=("weather",), end=True)
    assert ended.wait(2) and chunks.get(timeout=2).format == TOOL_CALL
    for turn, text in ((2, "Sunny."), (3, "Bring water.")):
        step(turn, text=text, end=True)
        assert control_type(chunks.get(timeout=2)) == TURN_STARTED
        assert chunks.get(timeout=2).payload == {"text": text}
    step(4, state="listen")
    assert chunks.empty()
    drain.set()
    for turn in (1, 2, 3):
        if turn > 1:
            audio = chunks.get(timeout=2)
            assert audio.format == PCM16 and audio.turn == turn
        else:
            pass
        done = chunks.get(timeout=2)
        assert control_type(done) == TURN_DONE and done.turn == turn


def test_voice_before_listen_interrupts_delegated_ack(
    conversation: Conversation,
) -> None:
    _, step, chunks, ended, _ = conversation
    step(1, opening=True, tasks=("weather",), end=True)
    assert ended.wait(2) and chunks.get(timeout=2).format == TOOL_CALL
    step(2, state="silence", voiced=True)
    step(3, state="listen")
    assert control_type(chunks.get(timeout=2)) == TURN_INTERRUPTED


@pytest.mark.parametrize("cancel_before_open", [True, False])
def test_stop_twice_preserves_a_late_task_without_resuming_speech(
    conversation: Conversation, cancel_before_open: bool
) -> None:
    """Cancelling speech discarded a delegation that finished in a later unit."""
    session, step, chunks, _, _ = conversation
    if not cancel_before_open:
        step(1, opening=True)
    else:
        pass
    session.interrupt(mute=True)
    session.interrupt(mute=True)
    assert control_type(chunks.get(timeout=2)) == TURN_INTERRUPTED
    step(2, text="Muted.", opening=cancel_before_open)
    assert chunks.empty()
    step(3, tasks=("weather",))
    assert control_type(chunks.get(timeout=2)) == TURN_STARTED
    task = chunks.get(timeout=2)
    assert task.turn == 2 and task.format == TOOL_CALL
    assert task.payload["calls"] == [
        {"name": "start_task", "id": "unit_3:0", "arguments": {"content": "weather"}}
    ]
    assert control_type(chunks.get(timeout=2)) == TURN_DONE
    step(4, text="Still muted.", end=True)
    assert chunks.empty()
    step(5, tasks=("fresh",), end=True)
    assert control_type(chunks.get(timeout=2)) == TURN_STARTED
    assert chunks.get(timeout=2).payload["calls"][0]["arguments"] == {
        "content": "fresh"
    }
    assert control_type(chunks.get(timeout=2)) == TURN_DONE


def test_cancelling_ack_discards_queued_speech_once(conversation: Conversation) -> None:
    """A manual stop clears queued speech but cannot silence a later answer."""
    session, step, chunks, ended, drain = conversation
    step(1, tasks=("weather",), end=True)
    assert ended.wait(2) and chunks.get(timeout=2).format == TOOL_CALL
    step(2, text="Sunny.", end=True)
    assert control_type(chunks.get(timeout=2)) == TURN_STARTED
    assert chunks.get(timeout=2).payload == {"text": "Sunny."}
    session.interrupt(mute=True, turn=1)
    for turn in (1, 2):
        stopped = chunks.get(timeout=2)
        assert control_type(stopped) == TURN_INTERRUPTED and stopped.turn == turn
    step(3, text="Fresh.")
    assert control_type(chunks.get(timeout=2)) == TURN_STARTED
    assert chunks.get(timeout=2).payload == {"text": "Fresh."}
    session.interrupt(mute=True, turn=1)
    step(4, end=True)
    drain.set()
    audio = chunks.get(timeout=2)
    assert audio.format == PCM16 and audio.turn == 3
    assert control_type(chunks.get(timeout=2)) == TURN_DONE
    assert chunks.empty()


def test_new_speech_replaces_an_undelivered_ordinary_reply(
    conversation: Conversation,
) -> None:
    """Replacing a draining reply discarded the new utterance's leading dialect tag."""
    session, step, chunks, ended, drain = conversation
    step(1, end=True)
    assert ended.wait(2)
    labels = []
    generate = session.synthesize

    def record(
        fragments: Iterator[str], *, language: str, instruct: str
    ) -> Iterator[np.ndarray]:
        labels.append(instruct)
        yield from generate(fragments, language=language, instruct=instruct)

    session.synthesize = record
    step(2, attributes=("粤语",))
    step(3, text="Next.", attributes=("喜悦",), end=True)
    assert control_type(chunks.get(timeout=2)) == TURN_INTERRUPTED
    assert chunks.get(timeout=2).turn == 2
    assert chunks.get(timeout=2).payload["text"] == "Next."
    drain.set()
    assert chunks.get(timeout=2).turn == 2
    assert control_type(chunks.get(timeout=2)) == TURN_DONE
    assert labels == ["粤语"]


@pytest.mark.parametrize("bad_frame", [True, False])
def test_bad_audio_ends_only_its_reply(
    conversation: Conversation, bad_frame: bool
) -> None:
    session, step, chunks, _, drain = conversation

    def broken(
        fragments: Iterator[str], *, language: str, instruct: str
    ) -> Iterator[np.ndarray]:
        if bad_frame:
            yield np.full(1920, np.nan)
        else:
            raise ValueError("Frame limit")

    session.interrupt()
    drain.set()
    chunks.get(timeout=2)
    session.synthesize = broken
    step(1, text="Next.", end=True)
    for _ in range(2):
        chunks.get(timeout=2)
    failed = chunks.get(timeout=2)
    assert control_type(failed) == TURN_DONE and failed.payload[SPEECH_ERROR]
    step(2, tasks=("still alive",), end=True)
    assert chunks.get(timeout=2).turn == 3
    assert chunks.get(timeout=2).format == TOOL_CALL


@pytest.mark.parametrize(
    "attributes,expected",
    [
        ([], ""),
        (["语速快", "音量小"], "语速非常快"),
        (["语调低", "喜悦", "生气"], "喜悦"),
        (["喜悦", "四川话", "粤语", "音量大"], "西南官话"),
    ],
)
def test_only_one_talker_instruction(attributes: list[str], expected: str) -> None:
    assert select_instruct(attributes) == expected


def test_full_text_queue_cancels_only_the_slow_reply() -> None:
    session = SpeechSession(None)
    reply = Reply(1, fragments=Queue(maxsize=2), started=True)
    reply.fragments.put_nowait("pending")
    session.current = reply
    session.replies[1] = reply
    emitted = []
    session.emit = emitted.append
    try:
        decision = dict(
            state="response",
            text="next",
            attributes=[],
            delegations=[],
            delegation_started=False,
            turn_eos=False,
        )
        session.step(decision, False, 1, "unit")
        assert reply.stopped.is_set() and session.muted and not session.replies
        assert control_type(emitted[-1]) == TURN_INTERRUPTED
        assert reply.fragments.get_nowait() == "pending"
        assert reply.fragments.get_nowait() is None
    finally:
        session.interrupt(closing=True)
