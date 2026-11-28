# SPDX-License-Identifier: Apache-2.0
"""Exercise Awaken utterance boundaries through the realtime endpoint."""

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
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
                "session": {"instructions": "Answer in English."},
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
    assert [chunk.eos for chunk in stage.appended] == [False, False, False, True]
