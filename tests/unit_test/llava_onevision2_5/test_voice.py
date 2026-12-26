# SPDX-License-Identifier: Apache-2.0
"""The voice component of LLaVA-OneVision-2.5 alone, where the order of two events matters."""

from __future__ import annotations

import asyncio
import io
from dataclasses import replace

import pytest
from PIL import Image

from sglang_omni.models.llava_onevision2_5.session_events import (
    ControlEvent,
    event_chunk,
)
from sglang_omni.models.llava_onevision2_5.voice import Voice
from sglang_omni.models.llava_onevision2_5.voice_config import INPUT_ENDED, VoiceConfig
from sglang_omni.models.streaming_cascade.base import control_chunk, transcript_chunk
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import IMAGE, IMAGE_FRAME, SPEECH_STARTED, SPEECH_STOPPED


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
