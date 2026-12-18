# SPDX-License-Identifier: Apache-2.0
"""VoiceChat output events and framing through the shared WebSocket."""

import asyncio
import base64
from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from sglang_omni.models.nemotron_voicechat.duplex_config import (
    NemotronVoiceChatDuplexPipelineConfig,
)
from sglang_omni.models.nemotron_voicechat.realtime import VoiceChatOutput, deployment
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.output import ResponseFinished, ResponseStarted
from sglang_omni.serve.realtime.schema import JsonObject, JsonValue


class RecordingSessionClient:
    def __init__(self) -> None:
        self.chunks: list[TimedChunk] = []
        self.closed_sessions = 0
        self.output_queue: asyncio.Queue[OutputChunk | None] = asyncio.Queue()
        self.identity: SessionIdentity | None = None

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def open_session(
        self,
        request: OmniRequest,
        *,
        stages: list[str] | None = None,
        graph: object | None = None,
        limits: SessionLimits,
        session_id: str,
    ) -> SessionIdentity:
        assert stages is None and graph is None
        self.identity = SessionIdentity(session_id)
        self.output_queue = asyncio.Queue()
        return self.identity

    async def append_session(
        self,
        identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> None:
        assert identity == self.identity
        self.chunks.append(chunk)
        output = OutputChunk(
            identity,
            chunk.seq,
            chunk.seq,
            "audio",
            chunk.t_start_ms,
            chunk.duration_ms,
            {
                "pcm": b"\0\0" * (1764 if chunk.payload else 256),
                "text": "hello",
                "eos": chunk.eos,
            },
            "voicechat",
            chunk.eos,
        )
        await self.output_queue.put(output)
        await self.output_queue.put(replace(output, payload=None, kind="input_done"))

    async def session_outputs(
        self, identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        while True:
            output = await self.output_queue.get()
            if output is None:
                break
            else:
                yield output

    async def close_session(self, identity: SessionIdentity) -> None:
        self.closed_sessions += 1
        await self.output_queue.put(None)


def test_realtime_connection_capacity_follows_pipeline_sessions() -> None:
    config = NemotronVoiceChatDuplexPipelineConfig(model_path="unused", max_sessions=3)
    assert deployment(RecordingSessionClient(), config).max_connections == 3


def single_session_deployment(
    client: RecordingSessionClient,
) -> RealtimeDeployment:
    return deployment(
        client, NemotronVoiceChatDuplexPipelineConfig(model_path="unused")
    )


def test_warmup_sends_three_silent_units_and_closes_its_session() -> None:
    client = RecordingSessionClient()
    asyncio.run(single_session_deployment(client).warmup(30))
    assert [chunk.payload for chunk in client.chunks if chunk.payload] == [
        bytes(2560)
    ] * 3
    assert client.chunks[-1].eos
    assert client.closed_sessions == 1


class FailingCloseClient(RecordingSessionClient):
    async def close_session(self, identity: SessionIdentity) -> None:
        await super().close_session(identity)
        raise RuntimeError("session cleanup failed")


def test_warmup_fails_when_its_session_cleanup_fails() -> None:
    with pytest.raises(RuntimeError, match="session cleanup failed"):
        asyncio.run(single_session_deployment(FailingCloseClient()).warmup(30))


def send_event(
    websocket: WebSocketTestSession, event_type: str, **fields: JsonValue
) -> None:
    websocket.send_json({"type": event_type, "event_id": event_type, **fields})


def receive_until(websocket: WebSocketTestSession, event_type: str) -> list[JsonObject]:
    events: list[JsonObject] = []
    while not events or events[-1]["type"] != event_type:
        event = websocket.receive_json()
        assert event["type"] != "error", event
        events.append(event)
    return events


def append_audio(
    websocket: WebSocketTestSession, sequence: int, sample_count: int, start_ms: float
) -> None:
    send_event(
        websocket,
        "input_audio_buffer.append",
        audio=base64.b64encode(b"\0\0" * sample_count).decode(),
        sglang={"seq": sequence, "t_start_ms": start_ms},
    )


def test_native_websocket_partial_tail_continuation_and_close() -> None:
    client = RecordingSessionClient()
    app = create_app(
        client,
        model_name="nemotron-voicechat",
        realtime_deployment=single_session_deployment(client),
    )
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        receive_until(websocket, "session.created")
        send_event(
            websocket, "session.update", session={"output_modalities": ["audio"]}
        )
        update = receive_until(websocket, "session.updated")[-1]
        assert update["session"]["audio"]["output"]["format"]["rate"] == 22050
        # Note (ruoyu): The adapter answers response.cancel with not_supported, so a page must treat its stop button as a local mute.
        assert update["session"]["sglang"]["granted"]["supports_cancel"] is False
        append_audio(websocket, 0, 640, 0)
        receive_until(websocket, "sglang.input_audio.accepted")
        assert client.chunks == []
        append_audio(websocket, 1, 640, 40)
        first = receive_until(websocket, "sglang.unit.done")
        assert len(client.chunks) == 1 and len(client.chunks[0].payload) == 2560
        assert any(event["type"] == "response.output_audio.delta" for event in first)
        append_audio(websocket, 2, 100, 80)
        send_event(websocket, "sglang.input_audio.end")
        events = receive_until(websocket, "sglang.input_audio.drained")
        assert events[-1]["consumed_ms"] == 86.25
        assert events[-1]["padding_ms"] == 73.75
        assert client.chunks[-1].eos and len(client.chunks[-1].payload) == 2560
        assert client.chunks[-1].duration_ms == 6.25
        assert any(event["type"] == "response.done" for event in events)
        send_event(websocket, "session.close")
        receive_until(websocket, "session.closed")
    assert client.closed_sessions == 1


def test_native_websocket_disconnect_releases_session() -> None:
    client = RecordingSessionClient()
    app = create_app(
        client,
        model_name="nemotron-voicechat",
        realtime_deployment=single_session_deployment(client),
    )
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        receive_until(websocket, "session.created")
        send_event(websocket, "session.update", session={})
        receive_until(websocket, "session.updated")
    assert client.closed_sessions == 1


def test_native_websocket_reconnect_accepts_audio_after_session_close() -> None:
    client = RecordingSessionClient()
    application = create_app(
        client,
        model_name="nemotron-voicechat",
        realtime_deployment=single_session_deployment(client),
    )
    with TestClient(application) as http_client:
        for conversation_index in range(3):
            with http_client.websocket_connect("/v1/realtime") as websocket:
                receive_until(websocket, "session.created")
                send_event(
                    websocket,
                    "session.update",
                    session={"output_modalities": ["audio"]},
                )
                receive_until(websocket, "session.updated")
                append_audio(websocket, 0, 1280, 0)
                events = receive_until(websocket, "sglang.unit.done")
                audio_events = [
                    event
                    for event in events
                    if event["type"] == "response.output_audio.delta"
                ]
                assert len(audio_events) == 1
                assert base64.b64decode(audio_events[0]["delta"]) == bytes(1764 * 2)
                send_event(websocket, "session.close")
                receive_until(websocket, "session.closed")
                assert websocket.receive()["type"] == "websocket.close"
            assert client.closed_sessions == conversation_index + 1


def test_output_response_spans_units_and_restarts_after_reopen() -> None:
    converter = VoiceChatOutput()
    output = OutputChunk(
        SessionIdentity("conversation"),
        0,
        0,
        "audio",
        0,
        80,
        {"pcm": bytes(2), "text": "hi", "eos": False},
    )
    first_events = list(converter(output))
    continuation_events = list(converter(replace(output, input_seq=1)))
    assert isinstance(first_events[0], ResponseStarted)
    assert not any(isinstance(event, ResponseStarted) for event in continuation_events)
    reopened_output = replace(
        output, session_identity=SessionIdentity("conversation", open_index=2)
    )
    reopened_events = list(converter(reopened_output))
    assert isinstance(reopened_events[0], ResponseStarted)
    assert reopened_events[0].response_id != first_events[0].response_id
    final_events = list(
        converter(
            replace(reopened_output, payload={"pcm": b"", "text": "", "eos": True})
        )
    )
    assert isinstance(final_events[-1], ResponseFinished)
    assert final_events[-1].text == "hi"


@pytest.mark.parametrize(
    "terminal_payload",
    [
        b"not-a-mapping",
        {"pcm": "not-bytes", "text": "", "eos": False},
        {"pcm": b"", "text": None, "eos": False},
        {"pcm": b"", "text": "", "eos": "true"},
    ],
)
def test_output_converter_rejects_invalid_terminal_payload_before_starting_response(
    terminal_payload: bytes | dict[str, bytes | str | bool | None],
) -> None:
    converter = VoiceChatOutput()
    invalid_output = OutputChunk(
        SessionIdentity("validation"), 0, 0, "audio", 0, 80, terminal_payload
    )
    with pytest.raises(ValueError, match="invalid VoiceChat"):
        list(converter(invalid_output))
    valid_output = replace(
        invalid_output, payload={"pcm": bytes(2), "text": "hello", "eos": False}
    )
    assert isinstance(list(converter(valid_output))[0], ResponseStarted)
