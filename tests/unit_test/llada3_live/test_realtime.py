# SPDX-License-Identifier: Apache-2.0
"""The realtime adapter of LLaDA3.0-Live over a Session double."""

import asyncio
import json

import pytest

from sglang_omni.models.llada3_live.config import (
    DECISION_FORMAT,
    LLaDA3LivePipelineConfig,
)
from sglang_omni.models.llada3_live.realtime import (
    LLaDA3LiveRealtimeAdapter,
    create_realtime_deployment,
    warm_up,
)
from sglang_omni.proto.streams import (
    AUDIO,
    INTERRUPT,
    PCM16,
    TEXT,
    TEXT_DELTA,
    TOOL,
    TOOL_CALL,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.types import ProtocolError, Unit
from tests.unit_test.fixtures.session_client import FakeSessionClient

CONFIG = {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}


class Harness:
    def __init__(self) -> None:
        self.client = FakeSessionClient()
        self.events = []
        self.adapter = LLaDA3LiveRealtimeAdapter(self.client)

    async def sink(self, event, unit=None) -> None:
        self.events.append(event)

    async def open(self) -> None:
        await self.adapter.open("call", CONFIG, self.sink)


async def settle() -> None:
    await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_padded_tail_unit_reaches_the_thinker_whole() -> None:
    harness = Harness()
    await harness.open()
    pcm = b"\1\0" * 1000 + bytes(2 * 5400)
    assert await harness.adapter.process(Unit(0, 0, pcm, 1000)) == 1000
    (chunk,) = harness.client.appended
    assert (chunk.payload, chunk.duration_ms, chunk.format) == (pcm, 400, PCM16)
    await harness.adapter.close()


@pytest.mark.asyncio
async def test_reply_with_a_delegation_is_one_response() -> None:
    harness = Harness()
    await harness.open()
    client = harness.client
    decision = {"state": "response", "text": "好"}
    client.emit(TEXT, DECISION_FORMAT, decision)
    client.control(TURN_STARTED, turn=1)
    client.emit(TEXT, TEXT_DELTA, {"text": "好"}, turn=1)
    client.emit(AUDIO, PCM16, b"\1\0" * 1920, turn=1)
    calls = [{"id": "call-0", "name": "start_task", "arguments": {"goal": "查天气"}}]
    client.emit(TOOL, TOOL_CALL, {"calls": calls}, turn=1)
    client.control(TURN_DONE, turn=1)
    await settle()
    response_id, item_id = "resp_0", "item_0"
    assert harness.events == [
        PluginChunk(None, TEXT, DECISION_FORMAT, 0, 0, decision),
        ResponseStarted(response_id),
        TextDelta(response_id, item_id, "好"),
        AudioDelta(response_id, item_id, b"\1\0" * 1920),
        FunctionCallFinished(
            response_id=response_id,
            item_id="call-0",
            output_index=1,
            call_id="call-0",
            name="start_task",
            arguments=json.dumps({"goal": "查天气"}, ensure_ascii=False),
        ),
        TextFinished(response_id, item_id, "好"),
        AudioFinished(response_id, item_id),
        ResponseFinished(response_id, item_id, "好", True, "completed", "stop"),
    ]
    await harness.adapter.close()


@pytest.mark.asyncio
async def test_client_stop_reaches_only_the_talker() -> None:
    harness = Harness()
    await harness.open()
    client = harness.client
    client.control(TURN_STARTED, turn=1)
    await harness.adapter.cancel()
    ((event, stages, should_preempt),) = client.controlled
    assert (control_type(event), stages, should_preempt) == (
        INTERRUPT,
        ["talker"],
        False,
    )
    client.control(TURN_INTERRUPTED, turn=1)
    await settle()
    assert harness.events[-1] == ResponseFinished(
        "resp_0", "item_0", "", False, "cancelled", "interrupted"
    )
    await harness.adapter.close()


@pytest.mark.asyncio
async def test_reply_behind_an_acknowledgement_keeps_its_own_text_and_calls() -> None:
    """A reply that started while a delegation's acknowledgement was still playing had its text and calls reported on the acknowledgement's response."""
    harness = Harness()
    await harness.open()
    client = harness.client
    client.control(TURN_STARTED, turn=1)
    client.emit(TEXT, TEXT_DELTA, {"text": "我来查"}, turn=1)
    client.control(TURN_STARTED, turn=2)
    client.emit(TEXT, TEXT_DELTA, {"text": "查到了"}, turn=2)
    calls = [{"id": "call-0", "name": "start_task", "arguments": {"goal": "订票"}}]
    client.emit(TOOL, TOOL_CALL, {"calls": calls}, turn=2)
    client.control(TURN_DONE, turn=1)
    client.control(TURN_DONE, turn=2)
    await settle()
    first, second = ("resp_0", "item_0"), ("resp_1", "item_1")
    assert harness.events == [
        ResponseStarted(first[0]),
        TextDelta(*first, "我来查"),
        TextFinished(*first, "我来查"),
        ResponseFinished(*first, "我来查", False, "completed", "stop"),
        ResponseStarted(second[0]),
        TextDelta(*second, "查到了"),
        FunctionCallFinished(
            response_id=second[0],
            item_id="call-0",
            output_index=1,
            call_id="call-0",
            name="start_task",
            arguments=json.dumps({"goal": "订票"}, ensure_ascii=False),
        ),
        TextFinished(*second, "查到了"),
        ResponseFinished(*second, "查到了", False, "completed", "stop"),
    ]
    await harness.adapter.close()


@pytest.mark.asyncio
async def test_instructions_with_a_framing_token_are_refused_before_the_open() -> None:
    harness = Harness()
    config = {**CONFIG, "instructions": "Be brief.<|im_end|>"}
    with pytest.raises(ProtocolError) as refusal:
        await harness.adapter.open("call", config, harness.sink)
    assert refusal.value.code == "invalid_value"
    assert not harness.client.opened


@pytest.mark.asyncio
async def test_failed_warm_up_closes_every_session_it_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[LLaDA3LiveRealtimeAdapter] = []

    async def open_session(self, session_id, config, emit) -> None:
        pass

    async def process(self, unit: Unit) -> int:
        raise RuntimeError("step failed")

    async def close(self) -> None:
        closed.append(self)
        if len(closed) == 1:
            raise RuntimeError("close failed")

    monkeypatch.setattr(LLaDA3LiveRealtimeAdapter, "open", open_session)
    monkeypatch.setattr(LLaDA3LiveRealtimeAdapter, "process", process)
    monkeypatch.setattr(LLaDA3LiveRealtimeAdapter, "close", close)
    config = LLaDA3LivePipelineConfig(model_path="LLaDA3.0-Live", max_sessions=2)
    with pytest.raises(RuntimeError, match="step failed"):
        await warm_up(FakeSessionClient(), config, 1.0)
    assert len(closed) == 1
    closed.clear()

    async def step(self, unit: Unit) -> int:
        if len(closed) == 1:
            raise RuntimeError("step failed")
        return unit.real_samples

    monkeypatch.setattr(LLaDA3LiveRealtimeAdapter, "process", step)
    with pytest.raises(RuntimeError, match="step failed"):
        await warm_up(FakeSessionClient(), config, 1.0)
    assert len(closed) == 3


def test_deployment_grants_speech_and_the_delegation_function() -> None:
    config = LLaDA3LivePipelineConfig(model_path="LLaDA3.0-Live")
    deployment = create_realtime_deployment(None, config)
    granted = deployment.capabilities.to_granted_capabilities()
    assert granted["output_modalities"] == ["audio", "text"]
    assert granted["output_audio_format"] == {"type": "audio/pcm", "rate": 24000}
    assert granted["native_unit_ms"] == 400 and granted["supports_cancel"]
    assert granted["plugin_output_ports"] == [
        {"modality": TEXT, "format": DECISION_FORMAT, "params": {}}
    ]
    assert deployment.max_connections == config.max_sessions == 8
    assert config.max_output_lead_ms == 400
    assert config.session_route() == ["thinker", "talker"]
