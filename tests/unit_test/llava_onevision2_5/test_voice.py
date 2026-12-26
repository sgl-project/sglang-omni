# SPDX-License-Identifier: Apache-2.0
"""Conversations with the LLaVA-OneVision-2.5 voice assistant, through its whole graph where they can be, and with its voice component alone where the order of two events matters."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
import pytest_asyncio
from PIL import Image

from sglang_omni.models.llava_onevision2_5.session_events import (
    ControlEvent,
    event_chunk,
)
from sglang_omni.models.llava_onevision2_5.voice import Voice
from sglang_omni.models.llava_onevision2_5.voice_config import INPUT_ENDED, VoiceConfig
from sglang_omni.models.llava_onevision2_5.voice_responses import MAX_WAITING_RESPONSES
from sglang_omni.models.streaming_cascade.base import control_chunk, transcript_chunk
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.session_graph import SessionGraphRunner, SessionGraphRuntime
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    CONFIGURE,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    PCM_F32,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    control_type,
)
from tests.unit_test.fixtures.llava_onevision_voice import (
    open_conversation,
    running_graph,
)


def picture_chunk(milliseconds: float, *, brightness: int = 0) -> TimedChunk:
    encoded = io.BytesIO()
    Image.new("RGB", (64, 64), (brightness,) * 3).save(encoded, format="PNG")
    return TimedChunk(IMAGE, milliseconds, 0, 0, encoded.getvalue(), format=IMAGE_FRAME)


SILENCE = event_chunk(
    ControlEvent(event="control", step=0, control="silence", answer=None), 0, turn=None
)


@pytest.mark.parametrize(
    ("inputs", "steps"),
    [
        pytest.param(
            [replace(picture_chunk(0), payload=b"\xff\xd8 cut off")],
            [],
            id="a-picture-that-would-end-the-session-of-the-model-is-dropped",
        ),
        pytest.param(
            [
                picture_chunk(0),
                picture_chunk(1000),
                control_chunk(INPUT_ENDED, 1000),
                SILENCE,
            ],
            [(0, 1, None)],
            id="a-picture-left-at-the-end-is-dropped",
        ),
        pytest.param(
            [
                control_chunk(SPEECH_STARTED, 0),
                control_chunk(SPEECH_STOPPED, 500),
                control_chunk(SPEECH_STARTED, 900),
                transcript_chunk("What is this?", True),
            ],
            [],
            id="an-earlier-transcript-does-not-end-the-speech",
        ),
        pytest.param(
            [
                picture_chunk(0),
                SILENCE,
                picture_chunk(200),
                control_chunk(SPEECH_STOPPED, 320),
                control_chunk(SPEECH_STOPPED, 2080),
                transcript_chunk("What is this?", True),
            ],
            [(0, 1, None), (200, 1, "What is this?")],
            id="a-late-transcript-keeps-the-time-of-its-utterance",
        ),
        pytest.param(
            [
                picture_chunk(0),
                picture_chunk(200),
                control_chunk(INPUT_ENDED, 2400),
                transcript_chunk("What is this?", True),
                SILENCE,
            ],
            [(0, 1, None), (2400, 0, "What is this?")],
            id="a-picture-from-long-before-the-end-is-left-out",
        ),
    ],
)
def test_what_the_model_is_asked_and_shown(
    inputs: list[TimedChunk], steps: list[tuple[float, int, str | None]]
) -> None:
    """Each step by its time, the number of its pictures and its question."""
    sent: list[TimedChunk] = []

    async def feed() -> None:
        voice = Voice(VoiceConfig())
        voice.emit = sent.append
        for chunk in inputs:
            async with asyncio.TaskGroup() as voice.tasks:
                voice.handle(chunk)

    asyncio.run(feed())
    assert [
        (chunk.t_start_ms, len(chunk.payload["frames"]), chunk.payload["text"])
        for chunk in sent
        if chunk.format == "frames"
    ] == steps


in_one_loop = pytest.mark.asyncio(loop_scope="module")


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def graph(checkpoint_directory: Path) -> AsyncIterator[Coordinator]:
    async with running_graph(checkpoint_directory) as coordinator:
        yield coordinator


@in_one_loop
@pytest.mark.parametrize("is_speech", [True, False], ids=["speech", "cancel"])
async def test_an_interrupted_reply_ends_and_the_model_stops_writing_it(
    graph: Coordinator, is_speech: bool
) -> None:
    async with open_conversation(graph) as conversation:
        await conversation.say("Tell me a story.")
        await conversation.wait_for(PCM_F32, 1)
        if is_speech:
            pass
        else:
            await graph.control_session(
                conversation.identity, control_chunk(INTERRUPT), should_preempt=True
            )
            await conversation.wait_for("turn.interrupted", 1)
        await conversation.say("Are you talking?")
        await conversation.wait_for("turn.done", 2)

        end = conversation.events.index(("turn.interrupted", 1))
        assert 1 not in [turn for _, turn in conversation.events[end + 1 :]]
        assert conversation.texts[2] == "No. "


@in_one_loop
async def test_a_question_is_answered_and_spoken_also_after_a_failed_speech(
    graph: Coordinator,
) -> None:
    """The time that the model writes in front of an answer is neither shown nor spoken."""
    async with open_conversation(graph) as conversation:
        await conversation.say("Is it broken?")
        await conversation.wait_for("turn.failed", 1)
        await conversation.say("What is this?")
        await conversation.wait_for("turn.done", 2)

        assert conversation.texts[2] == "You asked at 1200: What is this? "
        assert conversation.audio_ms[2] > 0


@in_one_loop
async def test_the_input_is_drained_when_every_question_has_had_its_one_end(
    graph: Coordinator,
) -> None:
    """Also one that the model meets with silence, and those that one question too many gives up. A client leaves once its input is drained."""
    async with open_conversation(graph, has_detection=False) as conversation:
        await conversation.ask_by_hand("Tell me a story.")
        await conversation.wait_for(PCM_F32, 1)
        await conversation.ask_by_hand("Say nothing.")
        await conversation.ask_by_hand("What is this?")
        # note (Yanchuan): the model has the third question, so it has met the second one with silence.
        await conversation.wait_for("response", None, 2)
        for _ in range(MAX_WAITING_RESPONSES - 2):
            await conversation.ask_by_hand("What is this?")
        await conversation.end_input()

        last_turn = MAX_WAITING_RESPONSES + 1
        ends = [
            (event, turn)
            for event, turn in conversation.events
            if event in ("turn.done", "turn.empty", "turn.interrupted", "turn.failed")
        ]
        assert ends == [
            ("turn.interrupted", 1),
            ("turn.empty", 2),
            *(("turn.interrupted", turn) for turn in range(3, last_turn)),
            ("turn.done", last_turn),
        ]


@in_one_loop
@pytest.mark.parametrize("is_during_speech", [False, True])
async def test_the_model_speaks_up_by_itself_but_not_about_what_happens_during_speech(
    graph: Coordinator, is_during_speech: bool
) -> None:
    async with open_conversation(graph) as conversation:
        if is_during_speech:
            await conversation.send_unit("Um.")
        else:
            pass
        await conversation.send(
            picture_chunk(conversation.milliseconds, brightness=255)
        )
        for _ in range(3):
            await conversation.send_unit()
        await conversation.wait_for("response", None)
        if is_during_speech:
            await conversation.end_input()
            assert conversation.texts == {}
        else:
            await conversation.wait_for("turn.done", 1)
            assert conversation.texts == {1: "The light is on. "}


@in_one_loop
async def test_the_last_question_is_asked_after_the_detection_went_off_in_mid_speech(
    graph: Coordinator,
) -> None:
    """Only the end of the input ends the utterance then, and the conversation waited for a stop or a commit until it timed out."""
    async with open_conversation(graph) as conversation:
        await conversation.send_unit("What is this?")
        await conversation.wait_for("speech.started", None)
        await conversation.send(
            control_chunk(CONFIGURE, conversation.milliseconds, turn_detection=None)
        )
        await conversation.send_unit("What is this?")
        await conversation.end_input()

        assert conversation.texts == {1: "You asked at 400: What is this? "}


@in_one_loop
async def test_a_transcript_may_come_before_the_end_of_its_utterance(
    graph: Coordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The edge from the detector was full. The question got the time 0, and the conversation waited for a second transcript until it timed out."""
    put_graph_inbox = SessionGraphRunner.put_graph_inbox
    async with open_conversation(graph) as conversation:

        async def hold_the_end(
            runner: SessionGraphRunner,
            session: SessionGraphRuntime,
            target: str,
            source: str,
            chunk: TimedChunk,
        ) -> None:
            if (target, control_type(chunk)) == ("voice", SPEECH_STOPPED):
                # note (Yanchuan): the client gets a transcript after the nodes that read it.
                await conversation.wait_for("transcript", None)
            else:
                pass
            await put_graph_inbox(runner, session, target, source, chunk)

        monkeypatch.setattr(SessionGraphRunner, "put_graph_inbox", hold_the_end)
        await conversation.say("What is this?")
        await conversation.wait_for("turn.done", 1)
        # note (Yanchuan): the next picture is due a second after the question.
        for _ in range(3):
            await conversation.send_unit()
        await conversation.send(
            picture_chunk(conversation.milliseconds, brightness=255)
        )
        await conversation.wait_for("response", None, 2)
        await conversation.end_input()

        assert conversation.texts == {
            1: "You asked at 400: What is this? ",
            2: "The light is on. ",
        }
