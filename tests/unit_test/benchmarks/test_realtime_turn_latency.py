# SPDX-License-Identifier: Apache-2.0
"""Per-turn marks and session.update of benchmarks/realtime_turn_latency.py against scripted server events."""

import asyncio
import base64
import json

import pytest

from benchmarks.realtime_turn_latency import RealtimeClient, measure_turn

SPEECH_END_S = 10.0


class ScriptedClient(RealtimeClient):
    def __init__(self, events: list[tuple[float, dict]]) -> None:
        super().__init__(websocket=None)
        self.events = list(events)
        self.now = 0.0

    async def recv(self) -> dict:
        self.now, event = self.events.pop(0)
        return event

    async def stream_audio(self, pcm: bytes) -> None:
        return None

    def sent_time_of(self, audio_ms: float) -> float:
        return SPEECH_END_S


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


def test_reply_marks_ignore_idle_and_previous_reply_frames(monkeypatch) -> None:
    client = ScriptedClient(
        [
            (10.10, frame(None)),
            (10.80, {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 0}),
            (11.00, {"type": "response.created", "response": {"id": "resp_turn"}}),
            (11.02, frame("resp_previous")),
            (11.05, frame(None)),
            (11.10, {"type": "response.output_text.delta", "delta": "Hi"}),
            (11.20, audio_delta(80)),
            (11.25, audio_delta(80)),
            (11.30, frame("resp_turn")),
            (11.40, audio_delta(200)),
            (11.50, frame("resp_turn")),
            (
                11.60,
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "hello",
                },
            ),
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
