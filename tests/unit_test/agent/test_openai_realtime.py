# SPDX-License-Identifier: Apache-2.0
"""GA openai_realtime handler and WebSocket loopback contract tests."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import struct
from typing import Protocol

import pytest
import uvicorn
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import InvalidHandshake

from sglang_omni.agent.adapters.audio_io import (
    EnergyVoiceActivityDetector,
    ScriptedTranscriber,
    SilenceSpeechSynthesizer,
    SpeechSynthesizer,
)
from sglang_omni.agent.adapters.openai_realtime import OpenAIRealtimeSessionHandler
from sglang_omni.agent.adapters.realtime_server import create_realtime_app
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.mock_backend import (
    MockActionStep,
    MockAgentBackend,
    MockGateStep,
    MockTextStep,
    MockTurnPlan,
)
from sglang_omni.agent.session import ItemKind
from tests.unit_test.fixtures.agent_fakes import GateSpeechSynthesizer, MemoryWireSender

MODEL_NAME = "qwen4-agent"


def make_tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "name": "observe",
            "description": "Read window AX tree.",
            "parameters": {
                "type": "object",
                "properties": {"max_nodes": {"type": "integer"}},
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "finish_task",
            "description": "Finish task.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    ]


def make_session_update() -> dict[str, object]:
    pcm = {"type": "audio/pcm", "rate": 24000}
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": "Operate Mac with tools.",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": dict(pcm),
                    "turn_detection": {
                        "type": "server_vad",
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {"format": dict(pcm), "voice": "default"},
            },
            "tools": make_tools(),
            "tool_choice": "auto",
        },
    }


def pcm_bytes_with_amplitude(amplitude: int, duration_ms: int) -> bytes:
    count = 24000 * duration_ms // 1000
    return struct.pack(f"<{count}h", *([amplitude] * count))


class Condition(Protocol):
    def __call__(self) -> bool: ...


def as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return {str(k): v for k, v in value.items()}


def as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return list(value)


async def wait_until(condition: Condition) -> None:
    for _ in range(10000):
        if condition():
            return
        else:
            pass
        await asyncio.sleep(0)
    pytest.fail("Condition did not become true within bounded scheduling yields")


async def recv_until_type(
    ws: ClientConnection, target_type: str
) -> list[dict[str, object]]:
    seen: list[dict[str, object]] = []
    for _ in range(200):
        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
        assert isinstance(raw, str)
        event = json.loads(raw)
        assert isinstance(event, dict)
        seen.append(event)
        if event.get("type") == target_type:
            return seen
        else:
            pass
    pytest.fail(f"Did not receive {target_type}")


async def make_handler(
    plans: list[MockTurnPlan],
    transcriber_texts: list[str] | None = None,
    synthesizer: SpeechSynthesizer | None = None,
):
    backend = MockAgentBackend(plans)
    coordinator = AsyncAgentCoordinator(backend)
    sender = MemoryWireSender()
    handler = OpenAIRealtimeSessionHandler(
        session_id="ws_test_s1",
        model_name=MODEL_NAME,
        coordinator=coordinator,
        sender=sender,
        transcriber=ScriptedTranscriber(transcriber_texts or []),
        synthesizer=synthesizer or SilenceSpeechSynthesizer(),
        vad=EnergyVoiceActivityDetector(silence_duration_ms=100, min_speech_ms=60),
    )
    await handler.start()
    return handler, sender, coordinator


@pytest.mark.asyncio
async def test_handshake_echo_satisfies_compatible_client_rules():
    handler, sender, _ = await make_handler([])
    created = sender.of_type("session.created")[0]
    assert as_dict(created["session"])["model"] == MODEL_NAME

    await handler.handle_client_frame(json.dumps(make_session_update()))
    updated = sender.of_type("session.updated")[0]["session"]
    assert isinstance(updated, dict)
    assert updated["model"] == MODEL_NAME and updated["type"] == "realtime"
    assert updated["output_modalities"] == ["audio"]
    assert as_dict(as_dict(updated["audio"])["output"])["format"] == {
        "type": "audio/pcm",
        "rate": 24000,
    }
    assert as_dict(as_dict(updated["audio"])["input"])["format"] == {
        "type": "audio/pcm",
        "rate": 24000,
    }
    vad_cfg = as_dict(as_dict(as_dict(updated["audio"])["input"])["turn_detection"])
    assert vad_cfg["type"] == "server_vad"
    assert vad_cfg["create_response"] is True and vad_cfg["interrupt_response"] is True
    assert {as_dict(tool)["name"] for tool in as_list(updated["tools"])} == {
        "observe",
        "finish_task",
    }
    assert not sender.of_type("error")

    validator = handler.coordinator.validator_for(handler.session_id)
    assert validator("element_action", {}) is not None
    assert validator("observe", {"max_nodes": 10}) is None
    await handler.close()
    assert handler.coordinator.arbiter.active_task_count(handler.session_id) == 0


@pytest.mark.asyncio
async def test_tool_call_commit_folding_and_finish_task_audio_flow():
    plans = [
        MockTurnPlan(
            steps=[
                MockActionStep(
                    tool_name="observe",
                    arguments_json='{"max_nodes": 20}',
                    action_id="a1",
                    call_id="call_1",
                )
            ]
        ),
        MockTurnPlan(
            steps=[
                MockTextStep(text="All set."),
                MockActionStep(
                    tool_name="finish_task",
                    arguments_json="{}",
                    action_id="a2",
                    call_id="call_2",
                ),
            ]
        ),
    ]
    handler, sender, coordinator = await make_handler(plans)
    await handler.handle_client_frame(json.dumps(make_session_update()))

    await handler.handle_client_event(
        {"type": "response.create", "event_id": "dcx_rc1"}
    )
    await asyncio.wait_for(
        wait_until(lambda: len(sender.of_type("response.done")) >= 1), timeout=5.0
    )
    first_done = sender.of_type("response.done")[0]["response"]
    assert as_dict(first_done)["status"] == "completed"
    fc_items = [
        event["item"]
        for event in sender.of_type("response.output_item.done")
        if as_dict(event["item"]).get("type") == "function_call"
    ]
    assert len(fc_items) == 1 and fc_items[0]["name"] == "observe"
    assert fc_items[0]["status"] == "completed" and json.loads(
        str(fc_items[0]["arguments"])
    ) == {"max_nodes": 20}
    fc_item_id = fc_items[0]["id"]

    await handler.handle_client_event(
        {
            "type": "conversation.item.create",
            "item": {
                "id": "dcx_o0001",
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok\n# AX4 BEGIN \nwindow A",
            },
        }
    )
    assert len(sender.of_type("response.created")) == 1
    snapshot = await coordinator.sessions.get_snapshot(handler.session_id)
    assert snapshot.find_item("dcx_o0001") is not None

    await handler.handle_client_event(
        {"type": "response.create", "event_id": "dcx_rc2"}
    )
    await asyncio.wait_for(
        wait_until(lambda: len(sender.of_type("response.done")) >= 2), timeout=5.0
    )
    audio_deltas = sender.of_type("response.output_audio.delta")
    assert len(audio_deltas) > 0
    for delta in audio_deltas:
        base64.b64decode(str(delta["delta"]))
    message_done = [
        event["item"]
        for event in sender.of_type("response.output_item.done")
        if as_dict(event["item"]).get("type") == "message"
    ]
    assert message_done
    assert (
        as_dict(as_list(as_dict(message_done[0])["content"])[0])["transcript"]
        == "All set."
    )
    second_done = sender.of_type("response.done")[1]["response"]
    assert (
        as_dict(second_done)["status"] == "completed"
        and len(as_list(as_dict(second_done)["output"])) == 2
    )

    await handler.handle_client_event(
        {"type": "conversation.item.delete", "item_id": "dcx_o0001"}
    )
    await handler.handle_client_event(
        {
            "type": "conversation.item.create",
            "previous_item_id": fc_item_id,
            "item": {
                "id": "dcx_o0001f",
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok\n[earlier AX4 snapshot folded]",
            },
        }
    )
    snapshot = await coordinator.sessions.get_snapshot(handler.session_id)
    item_ids = [record.item_id for record in snapshot.items]
    assert snapshot.find_item("dcx_o0001") is None
    assert item_ids.index("dcx_o0001f") == item_ids.index(fc_item_id) + 1
    assert sender.of_type("conversation.item.deleted")[-1]["item_id"] == "dcx_o0001"
    await handler.close()


@pytest.mark.asyncio
async def test_barge_in_cancels_inflight_response_and_blocks_late_audio_and_stale_plan():
    blocker = asyncio.Event()
    synth = GateSpeechSynthesizer()
    synth.gate.clear()
    plans = [
        MockTurnPlan(
            steps=[
                MockTextStep(text="First sentence."),
                MockGateStep(gate=blocker),
                MockTextStep(text="NEVER_SPEAK"),
            ]
        ),
        MockTurnPlan(steps=[MockTextStep(text="Second answer.")]),
    ]
    handler, sender, coordinator = await make_handler(
        plans, transcriber_texts=["next user instruction"], synthesizer=synth
    )
    await handler.handle_client_frame(json.dumps(make_session_update()))
    epoch_before = (
        await coordinator.sessions.get_snapshot(handler.session_id)
    ).current_epoch

    await handler.handle_client_event(
        {"type": "response.create", "event_id": "dcx_rc1"}
    )
    await asyncio.wait_for(wait_until(lambda: len(synth.calls) == 1), timeout=5.0)
    cancelled_rid = handler.driver.active_response_id
    assert cancelled_rid is not None

    speech_pcm = pcm_bytes_with_amplitude(5000, 120)
    await handler.handle_client_event(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(speech_pcm).decode("ascii"),
        }
    )
    assert len(sender.of_type("input_audio_buffer.speech_started")) == 1

    synth.gate.set()
    blocker.set()
    silence_pcm = pcm_bytes_with_amplitude(0, 160)
    await handler.handle_client_event(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(silence_pcm).decode("ascii"),
        }
    )
    await asyncio.wait_for(
        wait_until(
            lambda: any(
                as_dict(e.get("response")).get("status") == "completed"
                for e in sender.of_type("response.done")
            )
        ),
        timeout=5.0,
    )
    for _ in range(20):
        await asyncio.sleep(0)

    done_events = [as_dict(e["response"]) for e in sender.of_type("response.done")]
    first_done = [r for r in done_events if r["id"] == cancelled_rid]
    assert len(first_done) == 1 and first_done[0]["status"] == "cancelled"
    old_audio = [
        d
        for d in sender.of_type("response.output_audio.delta")
        if d.get("response_id") == cancelled_rid
    ]
    assert old_audio == []
    all_transcript_text = "".join(
        str(d.get("delta"))
        for d in sender.of_type("response.output_audio_transcript.delta")
    )
    assert "NEVER_SPEAK" not in all_transcript_text
    assert "Second answer." in all_transcript_text
    assert (
        await coordinator.sessions.get_snapshot(handler.session_id)
    ).current_epoch > epoch_before
    await handler.close()


@pytest.mark.asyncio
async def test_websocket_server_auth_binary_guard_and_full_roundtrip():
    backend = MockAgentBackend(
        [MockTurnPlan(steps=[MockTextStep(text="Hello over WS")])]
    )
    coordinator = AsyncAgentCoordinator(backend)
    app = create_realtime_app(
        coordinator,
        model_name=MODEL_NAME,
        transcriber=ScriptedTranscriber(),
        synthesizer=SilenceSpeechSynthesizer(),
        api_key="secret-token",
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = int(sock.getsockname()[1])

    config = uvicorn.Config(app, log_level="error", lifespan="off")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    await wait_until(lambda: server.started)

    try:
        with pytest.raises(InvalidHandshake):
            bad_ws = await ws_connect(
                f"ws://127.0.0.1:{port}/v1/realtime?model={MODEL_NAME}",
                additional_headers={"Authorization": "Bearer wrong"},
            )
            await bad_ws.close()

        ws = await ws_connect(
            f"ws://127.0.0.1:{port}/v1/realtime?model={MODEL_NAME}",
            additional_headers={"Authorization": "Bearer secret-token"},
        )
        try:
            first_events = await recv_until_type(ws, "session.created")
            assert as_dict(first_events[0]["session"])["model"] == MODEL_NAME
            await ws.send(b"binary frame is not allowed")
            err_events = await recv_until_type(ws, "error")
            assert err_events[-1]["type"] == "error"
            await ws.send(json.dumps(make_session_update()))
            updated_events = await recv_until_type(ws, "session.updated")
            assert as_dict(updated_events[-1]["session"])["model"] == MODEL_NAME

            await ws.send(
                json.dumps({"type": "response.create", "event_id": "dcx_rc9"})
            )
            response_events = await recv_until_type(ws, "response.done")
            done = response_events[-1]["response"]
            assert as_dict(done)["status"] == "completed"
            texts = [
                as_dict(as_list(as_dict(event["item"])["content"])[0])["transcript"]
                for event in response_events
                if isinstance(event.get("item"), dict)
                and as_dict(event["item"]).get("type") == "message"
            ]
            assert "Hello over WS" in texts
        finally:
            await ws.close()
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)


class TwoGateTranscriber:
    def __init__(self) -> None:
        self.call_count = 0
        self.g1 = asyncio.Event()
        self.g2 = asyncio.Event()
        self.first_started = asyncio.Event()
        self.second_started = asyncio.Event()

    async def transcribe(self, pcm_bytes: bytes, sample_rate_hz: int) -> str:
        self.call_count += 1
        if self.call_count == 1:
            self.first_started.set()
            await self.g1.wait()
            return "OLD_QUESTION"
        self.second_started.set()
        await self.g2.wait()
        return "NEW_QUESTION"


@pytest.mark.asyncio
async def test_asr_nonblocking_and_stale_utterance_result_dropped_after_barge_in():
    backend = MockAgentBackend(
        [MockTurnPlan(steps=[MockTextStep(text="Reply received")])]
    )
    coordinator = AsyncAgentCoordinator(backend)
    sender = MemoryWireSender()
    transcriber = TwoGateTranscriber()
    handler = OpenAIRealtimeSessionHandler(
        session_id="ws_test_asr_nonblock",
        model_name=MODEL_NAME,
        coordinator=coordinator,
        sender=sender,
        transcriber=transcriber,
        synthesizer=SilenceSpeechSynthesizer(),
        vad=EnergyVoiceActivityDetector(silence_duration_ms=100, min_speech_ms=60),
    )
    await handler.start()
    await handler.handle_client_frame(json.dumps(make_session_update()))

    loud = base64.b64encode(pcm_bytes_with_amplitude(5000, 120)).decode("ascii")
    quiet = base64.b64encode(pcm_bytes_with_amplitude(0, 160)).decode("ascii")
    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": loud}
    )
    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": quiet}
    )

    await asyncio.wait_for(transcriber.first_started.wait(), timeout=5.0)
    assert len(sender.of_type("input_audio_buffer.speech_stopped")) == 1
    assert sender.of_type("response.created") == []

    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": loud}
    )
    assert len(sender.of_type("input_audio_buffer.speech_started")) == 2
    epoch_after_second_onset = (
        await coordinator.sessions.get_snapshot(handler.session_id)
    ).current_epoch

    transcriber.g1.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert epoch_after_second_onset > 1
    assert sender.of_type("response.created") == []
    snap = await coordinator.sessions.get_snapshot(handler.session_id)
    user_texts = [
        r.text
        for r in snap.items
        if r.item_type == ItemKind.MESSAGE and r.role == "user"
    ]
    assert "OLD_QUESTION" not in user_texts

    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": quiet}
    )
    await asyncio.wait_for(transcriber.second_started.wait(), timeout=5.0)
    transcriber.g2.set()
    await asyncio.wait_for(
        wait_until(lambda: len(sender.of_type("response.done")) >= 1), timeout=5.0
    )

    snap = await coordinator.sessions.get_snapshot(handler.session_id)
    user_texts = [
        r.text
        for r in snap.items
        if r.item_type == ItemKind.MESSAGE and r.role == "user"
    ]
    assert "NEW_QUESTION" in user_texts and "OLD_QUESTION" not in user_texts
    done = sender.of_type("response.done")[0]
    assert as_dict(done["response"])["status"] == "completed"
    await handler.close()


@pytest.mark.asyncio
async def test_blocked_tts_does_not_delay_tool_call_emission():
    synth = GateSpeechSynthesizer()
    synth.gate.clear()
    plans = [
        MockTurnPlan(
            steps=[
                MockTextStep(text="A short spoken preface."),
                MockActionStep(tool_name="observe", arguments_json="{}"),
            ]
        )
    ]
    backend = MockAgentBackend(plans=plans)
    coordinator = AsyncAgentCoordinator(backend)
    sender = MemoryWireSender()
    handler = OpenAIRealtimeSessionHandler(
        session_id="rt_tts_unblock",
        model_name=MODEL_NAME,
        coordinator=coordinator,
        sender=sender,
        transcriber=ScriptedTranscriber([]),
        synthesizer=synth,
        default_voice="stella",
    )
    await handler.start()
    try:
        await handler.handle_client_frame(json.dumps(make_session_update()))
        await handler.handle_client_event(
            {"type": "response.create", "event_id": "dcx_rc_tts"}
        )

        def has_observe_done() -> bool:
            for ev in sender.of_type("response.output_item.done"):
                item = ev.get("item")
                if isinstance(item, dict) and item.get("type") == "function_call":
                    if item.get("name") == "observe":
                        return True
                    else:
                        pass
                else:
                    pass
            return False

        await asyncio.wait_for(wait_until(has_observe_done), timeout=3.0)
        assert (
            not synth.gate.is_set()
        ), "TTS gate should still be closed when tool emitted"
        synth.gate.set()
        await asyncio.wait_for(
            wait_until(lambda: len(sender.of_type("response.done")) >= 1), timeout=3.0
        )
    finally:
        synth.gate.set()
        await handler.close()
