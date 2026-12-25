# SPDX-License-Identifier: Apache-2.0
"""A client that vanishes must not leave its realtime session behind."""

from __future__ import annotations

import asyncio
import base64
import json

import pytest
from fastapi import FastAPI
from starlette.types import Message
from starlette.websockets import WebSocket

from sglang_omni.client.client import Client
from sglang_omni.client.types import (
    AbortLevel,
    AbortResult,
    CompletionResult,
    GenerateRequest,
)
from sglang_omni.config import RealtimeTranscriptionConfig
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime import session as session_module
from sglang_omni.serve.realtime.manager import RealtimeSessionManager
from sglang_omni.serve.realtime.task_cleanup import close_websocket
from tests.unit_test.fixtures.realtime_fakes import MODEL_NAME, HealthCoordinator

SESSION_UPDATE = json.dumps({"type": "session.update", "session": {}})
INVALID_JSON = "not json"


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class IdleStrategy:
    def create_state(self, *, model_name: str, language: str | None) -> None:
        return None


class VanishingPeer:
    """ASGI peer whose socket fails the way uvicorn reports a closed connection."""

    def __init__(self, *, frames: list[str], failing_message_type: str) -> None:
        self.incoming: list[Message] = [
            {"type": "websocket.connect"},
            *({"type": "websocket.receive", "text": frame} for frame in frames),
        ]
        self.failing_message_type = failing_message_type
        self.sent_frame_count = 0

    async def receive(self) -> Message:
        if self.incoming:
            return self.incoming.pop(0)
        else:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def send(self, message: Message) -> None:
        if message["type"] == "websocket.send":
            self.sent_frame_count += 1
        else:
            pass
        # note (Qing Guo): The first frame reaches the client, so the failure is the reply to its last frame.
        if message["type"] == self.failing_message_type and (
            message["type"] != "websocket.send" or self.sent_frame_count > 1
        ):
            raise OSError("client vanished")
        else:
            pass


def websocket_scope(query_string: bytes = b"") -> dict[str, object]:
    return {
        "type": "websocket",
        "path": "/v1/realtime",
        "raw_path": b"/v1/realtime",
        "root_path": "",
        "scheme": "ws",
        "query_string": query_string,
        "headers": [],
        "subprotocols": [],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "asgi": {"version": "3.0"},
    }


@pytest.fixture
def realtime_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setattr(session_module, "StreamingVAD", FakeVAD)
    monkeypatch.setattr("sglang_omni.audio.smart_turn.load_smart_turn", lambda: None)
    return create_app(
        Client(HealthCoordinator(True)),
        model_name=MODEL_NAME,
        enable_realtime=True,
        realtime_transcription=RealtimeTranscriptionConfig(strategy_cls=IdleStrategy),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_string", "frame"),
    [(b"", SESSION_UPDATE), (b"intent=transcription", INVALID_JSON)],
    ids=["conversation", "transcription"],
)
async def test_client_vanishing_during_a_send_releases_its_session(
    realtime_app: FastAPI, query_string: bytes, frame: str
) -> None:
    peer = VanishingPeer(frames=[frame], failing_message_type="websocket.send")

    await realtime_app(websocket_scope(query_string), peer.receive, peer.send)

    assert peer.sent_frame_count == 2
    assert not realtime_app.state.realtime_manager.sessions


@pytest.mark.asyncio
async def test_close_websocket_tolerates_a_client_vanishing_mid_close() -> None:
    peer = VanishingPeer(frames=[], failing_message_type="websocket.close")
    websocket = WebSocket(websocket_scope(), peer.receive, peer.send)
    await websocket.accept()

    await close_websocket(websocket)


@pytest.mark.asyncio
async def test_manager_forgets_a_session_whose_teardown_failed() -> None:
    class FailingSession:
        async def teardown(self) -> None:
            raise RuntimeError("teardown failed")

    manager = RealtimeSessionManager(
        client=Client(HealthCoordinator(True)), model_name=MODEL_NAME
    )
    manager.sessions["session"] = FailingSession()

    with pytest.raises(RuntimeError, match="teardown failed"):
        await manager.close("session")

    assert not manager.sessions


class TranscriptionTestStrategy:
    def create_state(
        self, *, model_name: str, language: str | None
    ) -> dict[str, str | None]:
        return {"model_name": model_name, "language": language}

    def build_decode_request(
        self,
        *,
        audio: bytes,
        state: object,
        is_final: bool,
        request_id: str,
    ) -> GenerateRequest:
        return GenerateRequest(prompt="audio", stream=False)

    def update_hypothesis(
        self,
        *,
        generated_text: str,
        language: str | None,
        state: object,
    ) -> str:
        return generated_text


class BlockingDecodeClient(Client):
    def __init__(self) -> None:
        super().__init__(HealthCoordinator(True))
        self.calls: list[str] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> CompletionResult:
        self.calls.append(request_id)
        if len(self.calls) == 1:
            self.started.set()
            await self.release.wait()
        else:
            pass
        return CompletionResult(
            request_id=request_id,
            text=f"text-{len(self.calls)}",
            language="English",
        )

    async def abort(
        self,
        request_id: str,
        level: AbortLevel = AbortLevel.SOFT,
    ) -> AbortResult:
        return AbortResult(success=True, level_applied=level)


class VanishingTranscriptionPeer:
    """ASGI peer that vanishes after all finals are committed and before the first segment arrives."""

    def __init__(self, *, frames: list[str], expected_commits: int) -> None:
        self.incoming: list[Message] = [
            {"type": "websocket.connect"},
            *({"type": "websocket.receive", "text": frame} for frame in frames),
        ]
        self.expected_commits = expected_commits
        self.committed_count = 0
        self.all_committed = asyncio.Event()

    async def receive(self) -> Message:
        if self.incoming:
            return self.incoming.pop(0)
        else:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def send(self, message: Message) -> None:
        if message["type"] == "websocket.close":
            raise OSError("client vanished")
        elif message["type"] == "websocket.send":
            event = json.loads(message["text"])
            if event["type"] == "input_audio_buffer.committed":
                self.committed_count += 1
                if self.committed_count == self.expected_commits:
                    self.all_committed.set()
                else:
                    pass
            elif event["type"] == "transcription.segment":
                raise OSError("client vanished")
            else:
                pass
        else:
            pass


@pytest.mark.asyncio
async def test_transcription_client_vanishing_with_multiple_pending_finals_releases_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_module, "StreamingVAD", FakeVAD)
    monkeypatch.setattr("sglang_omni.audio.smart_turn.load_smart_turn", lambda: None)
    client = BlockingDecodeClient()
    app = create_app(
        client,
        model_name=MODEL_NAME,
        enable_realtime=True,
        realtime_transcription=RealtimeTranscriptionConfig(
            strategy_cls=TranscriptionTestStrategy,
            max_segment_s=1.0,
            server_vad=False,
        ),
    )
    pcm = (1000).to_bytes(2, "little", signed=True) * int(16000 * 2.5)
    frames = [
        json.dumps(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode(),
            }
        ),
        json.dumps({"type": "transcription.done"}),
    ]
    peer = VanishingTranscriptionPeer(frames=frames, expected_commits=3)

    app_task = asyncio.create_task(
        app(websocket_scope(b"intent=transcription"), peer.receive, peer.send)
    )
    await asyncio.wait_for(client.started.wait(), timeout=2.0)
    await asyncio.wait_for(peer.all_committed.wait(), timeout=2.0)
    await asyncio.sleep(0)
    client.release.set()

    await asyncio.wait_for(app_task, timeout=2.0)

    assert peer.committed_count == 3
    assert len(client.calls) == 1
    assert not app.state.realtime_manager.sessions
