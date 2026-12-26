# SPDX-License-Identifier: Apache-2.0
"""Exercise Awaken utterance boundaries through the realtime endpoint."""

import base64
import json
import threading
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.awaken_chat.stage import (
    AwakenSessionHooks,
    AwakenWorker,
    WorkerOperation,
    WorkerResult,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.session_client import FakeSessionClient


class ScriptedAwakenStage(FakeSessionClient):
    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        return await super().append_session(session_identity, chunk)

    def answer(self, chunk: TimedChunk) -> None:
        transcript = ("hello", "", "Friday", "")[chunk.seq]
        released = chunk.seq == 1 or chunk.eos
        pcm = b"\x01\x00" if released else b""
        self.outputs.put_nowait(
            OutputChunk(
                self.identity,
                chunk.seq,
                chunk.seq,
                "audio",
                chunk.t_start_ms,
                chunk.duration_ms,
                {"text": transcript, "pcm": pcm, "released": released},
                eos=chunk.eos,
            )
        )


def test_codec_release_publishes_held_audio_before_the_next_utterance(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["AwakenModel"], "model_type": "awaken_chat"})
    )
    config = resolve_config_cls_for_model_path(str(tmp_path))(model_path=str(tmp_path))
    stage = ScriptedAwakenStage()
    client = Client(stage)
    deployment = import_string(config.realtime_deployment_factory)(client, config)
    app = create_app(client, model_name="awaken-chat", realtime_deployment=deployment)
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json(
            {
                "event_id": "start",
                "type": "session.update",
                "session": {
                    "instructions": "Answer in English.",
                    "sglang": {"sampling": {"seed": 17}},
                },
            }
        )
        updated = websocket.receive_json()
        assert updated["session"]["sglang"]["granted"]["native_unit_ms"] == 200
        for sequence in range(3):
            websocket.send_json(
                {
                    "type": "input_audio_buffer.append",
                    "event_id": str(sequence),
                    "sglang": {"seq": sequence},
                    "audio": base64.b64encode(bytes(9600)).decode(),
                }
            )
        websocket.send_json({"type": "sglang.input_audio.end", "event_id": "end"})
        events = []
        while True:
            event = websocket.receive_json()
            assert event["type"] != "error", event
            events.append(event)
            if event["type"] == "sglang.input_audio.drained":
                break
            else:
                pass

    completed = [
        event["response"] for event in events if event["type"] == "response.done"
    ]
    assert [
        response["output"][0]["content"][0]["transcript"] for response in completed
    ] == ["hello", "Friday"]
    assert completed[0]["id"] != completed[1]["id"]
    audio_responses = [
        event["response_id"]
        for event in events
        if event["type"] == "response.output_audio.delta"
    ]
    assert audio_responses == [response["id"] for response in completed]
    assert stage.opened[0][0].params == {
        "instructions": "Answer in English.",
        "seed": 17,
    }
    assert [chunk.eos for chunk in stage.appended] == [False, False, False, True]


def test_reused_slot_starts_a_new_playout_clock_while_peer_continues() -> None:
    voices: dict[int, str] = {}

    def exchange(operation: WorkerOperation) -> list[WorkerResult]:
        name, value = operation
        if name == "open":
            slot, instructions, _ = value
            voices[slot] = instructions
        elif name == "close":
            voices.pop(value)
        else:
            return [(None, [(voices[slot], pcm, False)]) for slot, pcm, _ in value]
        return []

    worker = Mock(spec_set=AwakenWorker)
    worker.exchange.side_effect = exchange
    hooks = AwakenSessionHooks(worker, max_sessions=2)
    first, continuing, reopened = (
        SessionIdentity("a"),
        SessionIdentity("b"),
        SessionIdentity("a", 2),
    )
    outputs: dict[SessionIdentity, list[TimedChunk]] = {
        identity: [] for identity in (first, continuing, reopened)
    }

    def unit(identity: SessionIdentity, pcm: bytes) -> SessionAppend:
        return SessionAppend(
            chunk=TimedChunk("audio", 0, 200, 0, pcm, format="pcm16"),
            payload=StagePayload(identity.id, OmniRequest(inputs=None), {}),
            context=SessionContext(
                session_identity=identity,
                cancelled=threading.Event(),
                emit=outputs[identity].append,
            ),
        )

    hooks.open(first, OmniRequest(inputs=None, params={"instructions": "first"}))
    hooks.open(
        continuing, OmniRequest(inputs=None, params={"instructions": "continuing"})
    )
    hooks.append_batch([unit(first, bytes(9600)), unit(continuing, bytes(9600))])
    hooks.close(first)
    hooks.open(reopened, OmniRequest(inputs=None, params={"instructions": "new"}))
    hooks.append_batch([unit(continuing, b""), unit(reopened, b"")])
    assert [
        (frame.payload["text"], frame.t_start_ms) for frame in outputs[continuing]
    ] == [("continuing", 0), ("continuing", 200)]
    assert [
        (frame.payload["text"], frame.t_start_ms) for frame in outputs[reopened]
    ] == [("new", 0)]
