# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
import weakref
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
from starlette.websockets import WebSocketState

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import session as session_module
from sglang_omni.serve.realtime.session import RealtimeSession


class AudioText(str):
    """A weakly referenceable audio frame or WAV data URI."""


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class RecordingWebSocket:
    application_state = WebSocketState.CONNECTED
    client_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send_text(self, payload: str) -> None:
        self.events.append(json.loads(payload))

    async def close(self) -> None:
        self.application_state = WebSocketState.DISCONNECTED
        self.client_state = WebSocketState.DISCONNECTED


StreamFactory = Callable[[], AsyncIterator[CompletionStreamChunk]]


class ScriptedClient:
    def __init__(self, streams: list[StreamFactory]) -> None:
        self.streams = list(streams)
        self.requests: list[str] = []
        self.aborted: list[str] = []
        self.abort_hook: Callable[[], Any] | None = None

    async def completion_stream(
        self, request: Any, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        del audio_format
        self.requests.append(request_id)
        async for chunk in self.streams.pop(0)():
            yield chunk

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)
        if self.abort_hook is not None:
            await self.abort_hook()


def make_chunk(
    *, text: str = "", modality: str = "text", finish_reason: str | None = None
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        request_id="request",
        modality=modality,
        text=text,
        audio_b64="AQI=" if modality == "audio" else None,
        finish_reason=finish_reason,
    )


def make_session(
    monkeypatch: pytest.MonkeyPatch, streams: list[StreamFactory]
) -> tuple[RealtimeSession, RecordingWebSocket, ScriptedClient]:
    monkeypatch.setattr(session_module, "StreamingVAD", FakeVAD)
    websocket = RecordingWebSocket()
    client = ScriptedClient(streams)
    session = RealtimeSession(
        websocket,  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        supports_audio_output=True,
    )
    session.session_object.modalities = ["text", "audio"]
    return session, websocket, client


@pytest.mark.asyncio
async def test_abort_finishes_before_transcription_and_omits_cancelled_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()
    abort_started = asyncio.Event()
    allow_abort = asyncio.Event()
    abort_done = asyncio.Event()
    transcription_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        yield make_chunk(text="partial")
        yield make_chunk(modality="audio")
        await abort_done.wait()
        raise RuntimeError("aborted stream")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        assert abort_done.is_set()
        transcription_started.set()
        yield make_chunk(text="original question")
        yield make_chunk(finish_reason="stop")

    session, websocket, client = make_session(monkeypatch, [response, transcription])

    async def abort() -> None:
        abort_started.set()
        await allow_abort.wait()
        abort_done.set()

    client.abort_hook = abort
    turn = asyncio.create_task(session.run_turn("item-user", "audio"))
    await response_started.wait()
    cancel = asyncio.create_task(
        session.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    )
    await abort_started.wait()
    await asyncio.sleep(0)
    dispatch_returned_before_abort = cancel.done()
    assert not transcription_started.is_set()
    allow_abort.set()
    await cancel
    await turn

    assert dispatch_returned_before_abort
    assert [item.text for item in session.conversation] == ["original question"]
    types = [event["type"] for event in websocket.events]
    assert types.count("response.text.done") == 1
    assert types.count("response.audio.done") == 1
    assert types.count("response.done") == 1
    response = next(
        e["response"] for e in websocket.events if e["type"] == "response.done"
    )
    assert response["status_details"]["reason"] == "turn_detected"


@pytest.mark.asyncio
async def test_failed_abort_cancels_local_response_before_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()
    release_response = asyncio.Event()
    transcription_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        yield make_chunk(text="partial")
        yield make_chunk(modality="audio")
        await release_response.wait()
        yield make_chunk(finish_reason="stop")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        yield make_chunk(text="original question")
        yield make_chunk(finish_reason="stop")

    session, websocket, client = make_session(monkeypatch, [response, transcription])

    async def abort() -> None:
        raise RuntimeError("abort failed")

    client.abort_hook = abort
    turn = asyncio.create_task(session.run_turn("item-user", "audio"))
    await response_started.wait()
    await session.dispatch({"type": "response.cancel"})

    try:
        await asyncio.wait_for(transcription_started.wait(), 0.05)
        transcription_started_before_stream_end = True
    except TimeoutError:
        transcription_started_before_stream_end = False
    terminal_count_before_stream_end = sum(
        event["type"] == "response.done" for event in websocket.events
    )

    release_response.set()
    await turn

    assert transcription_started_before_stream_end
    assert terminal_count_before_stream_end == 1
    response_done = next(
        event["response"]
        for event in websocket.events
        if event["type"] == "response.done"
    )
    assert response_done["status_details"]["reason"] == "client_cancelled"


@pytest.mark.asyncio
async def test_response_cancel_during_transcription_is_a_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcription_started = asyncio.Event()
    release_transcription = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="answer")
        yield make_chunk(finish_reason="stop")
        yield make_chunk(modality="audio")
        yield make_chunk(modality="audio", finish_reason="stop")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        await release_transcription.wait()
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    session, _, client = make_session(monkeypatch, [response, transcription])
    turn = asyncio.create_task(session.run_turn("item-user", "audio"))
    await transcription_started.wait()

    await session.dispatch({"type": "response.cancel"})

    assert client.aborted == []
    release_transcription.set()
    await turn


@pytest.mark.asyncio
async def test_idle_connection_releases_dispatched_audio_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An open socket kept its previous input frame until the next receive."""
    session, websocket, _ = make_session(monkeypatch, [])
    frame = AudioText('{"type":"input_audio_buffer.append","audio":"AQI="}')
    previous_frame = weakref.ref(frame)
    frames = [frame]
    del frame

    async def receive() -> dict[str, str]:
        if frames:
            return {"type": "websocket.receive", "text": frames.pop()}
        else:
            assert session.audio_buffer.num_samples == 1
            assert previous_frame() is None
            return {"type": "websocket.disconnect"}

    monkeypatch.setattr(websocket, "receive", receive, raising=False)
    monkeypatch.setattr(session.vad, "process", lambda samples: [], raising=False)
    try:
        await session.run()
    finally:
        await session.teardown()


@pytest.mark.asyncio
async def test_idle_conversation_releases_transcribed_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The completed utterance stayed alive until another turn arrived."""

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="answer", finish_reason="stop")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="question", finish_reason="stop")

    session, _, _ = make_session(monkeypatch, [response, transcription])
    session.session_object.modalities = ["text"]
    audio = AudioText("data:audio/wav;base64,AQI=")
    previous_audio = weakref.ref(audio)
    session.response_queue.put_nowait(("user", audio))
    del audio
    session.queue_drainer = asyncio.create_task(session.drain_queue())
    try:
        await asyncio.sleep(0)
        assert session.active_task is not None
        await session.active_task
        await asyncio.sleep(0)
        assert [turn.text for turn in session.conversation] == ["question", "answer"]
        assert previous_audio() is None
    finally:
        await session.teardown()


@pytest.mark.asyncio
async def test_speech_blocks_queued_response_until_speech_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _, _ = make_session(monkeypatch, [])
    response_started = asyncio.Event()

    async def run_turn(_item_id: str, _audio: str) -> None:
        response_started.set()

    session.run_turn = AsyncMock(side_effect=run_turn)  # type: ignore[method-assign]
    await session.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    await session.response_queue.put(("queued", "audio"))
    session.queue_drainer = asyncio.create_task(session.drain_queue())
    await asyncio.sleep(0)
    session.run_turn.assert_not_awaited()

    await session.handle_vad_emit(Emit(VADEvent.SPEECH_STOPPED, 0))
    await asyncio.wait_for(response_started.wait(), 1)
    session.run_turn.assert_awaited_once_with("queued", "audio")
    await session.teardown()


@pytest.mark.asyncio
async def test_pending_response_is_cancelled_before_stream_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, websocket, client = make_session(monkeypatch, [])
    session.response_start_pending = True
    await session.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))

    assert (await session.run_response("audio")).text == ""
    assert client.requests == []
    response = next(
        e["response"] for e in websocket.events if e["type"] == "response.done"
    )
    assert response["status_details"]["reason"] == "turn_detected"


@pytest.mark.asyncio
async def test_teardown_cancels_turn_without_starting_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        await asyncio.Event().wait()
        yield make_chunk()

    session, _, client = make_session(monkeypatch, [response])
    turn = asyncio.create_task(session.run_turn("item-user", "audio"))
    session.active_task = turn
    await response_started.wait()

    await session.teardown()

    assert turn.cancelled()
    assert len(client.requests) == 1
    assert session.conversation == []
