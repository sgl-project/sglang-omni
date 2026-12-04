# SPDX-License-Identifier: Apache-2.0
"""Per-turn marks and session.update of benchmarks/realtime_turn_latency.py against scripted server events."""

import asyncio
import base64
import json

import pytest

from benchmarks.realtime_turn_latency import RealtimeClient, measure_turn

CLIP_SENT = {"type": "sglang.input_audio.accepted"}
SPEECH_RESUMED = {"type": "input_audio_buffer.speech_started"}


class ScriptedClient(RealtimeClient):
    """Server events at scripted times, for a clip that plays from time zero and is still being sent until CLIP_SENT, the acknowledgement of its last packet, arrives."""

    def __init__(self, events: list[tuple[float, dict]]) -> None:
        super().__init__(websocket=None)
        self.events = list(events)
        self.now = 0.0
        self.events_while_sending = next(
            (index for index, (_, event) in enumerate(events) if event is CLIP_SENT), 0
        )

    async def recv(self) -> dict:
        self.now, event = self.events.pop(0)
        await asyncio.sleep(0)
        return event

    async def stream_audio(self, pcm: bytes) -> None:
        for _ in range(self.events_while_sending):
            await asyncio.sleep(0)

    def sent_time_of(self, audio_ms: float) -> float:
        return audio_ms / 1000


class RecordingWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def recv(self) -> str:
        return json.dumps({"type": "session.updated", "session": {}})


def audio_delta(ms: int) -> dict:
    return {
        "type": "response.output_audio.delta",
        "delta": base64.b64encode(bytes(48 * ms)).decode(),
    }


def frame(response_id: str | None) -> dict:
    return {
        "type": "sglang.output_chunk",
        "response_id": response_id,
        "format": "jpeg_frame",
    }


def speech_stopped(audio_end_ms: int) -> dict:
    return {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": audio_end_ms}


def transcribed(transcript: str) -> dict:
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": transcript,
    }


def reply_created(response_id: str) -> dict:
    return {"type": "response.created", "response": {"id": response_id}}


def reply_done(text: str) -> dict:
    return {
        "type": "response.done",
        "response": {"output": [{"content": [{"type": "output_text", "text": text}]}]},
    }


REPLY_CUT_BEFORE_ITS_TEXT = [(2.910, SPEECH_RESUMED), (2.912, reply_done(""))]
REPLY_SPOKEN_TO_ITS_END = [
    (2.925, {"type": "response.output_text.delta", "delta": "Which"}),
    (3.176, audio_delta(400)),
    (3.278, frame("resp_0")),
    (3.417, reply_done("Which airline?")),
    (3.500, SPEECH_RESUMED),
]


def test_reply_marks_ignore_idle_and_previous_reply_frames(monkeypatch) -> None:
    client = ScriptedClient(
        [
            (10.10, frame(None)),
            (10.80, speech_stopped(10_000)),
            (11.00, reply_created("resp_turn")),
            (11.02, frame("resp_previous")),
            (11.05, frame(None)),
            (11.10, {"type": "response.output_text.delta", "delta": "Hi"}),
            (11.20, audio_delta(80)),
            (11.25, audio_delta(80)),
            (11.30, frame("resp_turn")),
            (11.40, audio_delta(200)),
            (11.50, frame("resp_turn")),
            (11.60, transcribed("hello")),
            (
                12.00,
                {
                    "type": "response.done",
                    "response": {"output": [{"content": [{"type": "output_audio"}]}]},
                },
            ),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, b"", turn=0))

    expected = {
        "speech_end_to_response_created_ms": 1000,
        "speech_end_to_first_text_ms": 1100,
        "speech_end_to_first_audio_ms": 1200,
        "speech_end_to_audio_100ms_ms": 1250,
        "speech_end_to_audio_300ms_ms": 1400,
        "speech_end_to_first_frame_ms": 1300,
    }
    assert {key: result[key] for key in expected} == expected


@pytest.mark.parametrize(
    "premature_reply",
    [REPLY_CUT_BEFORE_ITS_TEXT, REPLY_SPOKEN_TO_ITS_END],
    ids=["cut-before-its-text", "spoken-to-its-end"],
)
def test_clip_split_at_a_pause_reports_the_reply_to_its_last_segment(
    monkeypatch, premature_reply: list[tuple[float, dict]]
) -> None:
    """A pause longer than the endpoint wait splits a clip into two segments; the turn ended at the first segment's response.done, so the next turn read the second segment's events and every later turn was timed against the previous clip."""
    client = ScriptedClient(
        [
            (2.805, speech_stopped(2_000)),
            (2.840, transcribed("Book a flight to Shanghai.")),
            (2.845, reply_created("resp_0")),
            *premature_reply,
            (5.900, CLIP_SENT),
            (6.000, speech_stopped(5_000)),
            (6.040, transcribed("No, to Hangzhou.")),
            (6.050, reply_created("resp_1")),
            (6.070, frame("resp_0")),
            (6.130, {"type": "response.output_text.delta", "delta": "Hangzhou"}),
            (6.250, audio_delta(100)),
            (6.300, frame("resp_1")),
            (6.450, audio_delta(200)),
            (7.000, reply_done("Hangzhou it is.")),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, b"", turn=0))

    assert result == {
        "turn": 0,
        "speech_end_to_stopped_ms": 1000,
        "speech_end_to_response_created_ms": 1050,
        "speech_end_to_first_text_ms": 1130,
        "speech_end_to_first_audio_ms": 1250,
        "speech_end_to_audio_100ms_ms": 1250,
        "speech_end_to_audio_300ms_ms": 1450,
        "speech_end_to_first_frame_ms": 1300,
        "speech_end_to_transcript_ms": 1040,
        "speech_end_to_done_ms": 2000,
        "audio_s": 0.3,
        "premature_replies": 1,
        "transcript": "Book a flight to Shanghai. No, to Hangzhou.",
        "text": "Hangzhou it is.",
    }


def test_responses_that_answer_no_segment_of_the_clip_are_not_timed(
    monkeypatch,
) -> None:
    """A response that answers no segment of this clip must not set the turn's marks: one the previous turn left running, or a second one to a segment, such as the cascade's prompt repeated after a refused speech call."""
    client = ScriptedClient(
        [
            (0.500, reply_created("resp_previous_turn")),
            (0.600, audio_delta(300)),
            (2.805, speech_stopped(2_000)),
            (2.840, transcribed("Hello.")),
            (2.845, reply_created("resp_0")),
            (2.900, reply_done("")),
            (2.950, reply_created("resp_follow_up")),
            (2.960, audio_delta(300)),
            (3.000, CLIP_SENT),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, b"", turn=0))

    expected = {
        "speech_end_to_response_created_ms": 845,
        "speech_end_to_first_audio_ms": None,
        "speech_end_to_done_ms": 900,
        "audio_s": 0.0,
    }
    assert {key: result[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("instructions", "sent_instructions"), [("", None), ("Be brief.", "Be brief.")]
)
def test_session_update_omits_empty_instructions(
    instructions: str, sent_instructions: str | None
) -> None:
    """An empty --instructions went out as instructions "", which replaced the deployment's system prompt with an empty one."""
    websocket = RecordingWebSocket()

    asyncio.run(
        RealtimeClient(websocket).configure(instructions, silence_duration_ms=800)
    )

    assert websocket.sent[0]["session"].get("instructions") == sent_instructions
