# SPDX-License-Identifier: Apache-2.0
"""Mid-session text injection and instruction updates through the realtime protocol and runtime."""

from __future__ import annotations

import asyncio
import base64

import pytest
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.runtime import (
    MAX_INJECTED_TEXT_CHARS,
    MAX_PENDING_TEXT_INJECTIONS,
    SessionRuntime,
)
from sglang_omni.serve.realtime.schema import (
    CLIENT_EVENT,
    ConversationItemCreateEvent,
    FunctionCallOutputItem,
    MessageItem,
    SessionConfiguration,
)
from sglang_omni.serve.realtime.types import (
    Capabilities,
    InteractionAdapter,
    OutputSink,
    ProtocolError,
    RuntimeLimits,
    Unit,
)
from tests.unit_test.fixtures.realtime_fakes import MODEL_NAME, HealthCoordinator


class RecordingAdapter(InteractionAdapter):
    def __init__(self) -> None:
        self.injected: list[tuple[str, str]] = []
        self.updates: list[SessionConfiguration] = []

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        pass

    async def process(self, unit: Unit) -> int:
        return 0

    async def create_item(self, role: str, text: str) -> None:
        self.injected.append((role, text))

    async def update(self, config: SessionConfiguration) -> None:
        self.updates.append(config)

    async def close(self) -> None:
        pass


class ReadOnlyAdapter(InteractionAdapter):
    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        pass

    async def process(self, unit: Unit) -> int:
        return 0


def test_schema_accepts_message_and_function_call_output_items() -> None:
    msg_event = CLIENT_EVENT.validate_python(
        {
            "event_id": "evt-1",
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": "Task done."}],
            },
        }
    )
    assert isinstance(msg_event, ConversationItemCreateEvent)
    assert isinstance(msg_event.item, MessageItem)
    assert msg_event.item.role == "system"
    assert msg_event.item.content[0].text == "Task done."

    call_event = CLIENT_EVENT.validate_python(
        {
            "event_id": "evt-2",
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call-0",
                "output": "sunny",
            },
        }
    )
    assert isinstance(call_event, ConversationItemCreateEvent)
    assert isinstance(call_event.item, FunctionCallOutputItem)
    assert call_event.item.call_id == "call-0"


def test_capabilities_expose_text_injection_only_when_enabled() -> None:
    default_granted = Capabilities().to_granted_capabilities()
    assert "supports_text_injection" not in default_granted
    assert default_granted["supports_instruction_updates"] is False

    enabled_granted = Capabilities(
        supports_text_injection=True, supports_instruction_updates=True
    ).to_granted_capabilities()
    assert enabled_granted["supports_text_injection"] is True
    assert enabled_granted["supports_instruction_updates"] is True


@pytest.mark.asyncio
async def test_runtime_dispatches_create_item_and_instruction_updates() -> None:
    adapter = RecordingAdapter()
    runtime = SessionRuntime(
        model="test-model",
        capabilities=Capabilities(
            supports_text_injection=True,
            supports_instruction_updates=True,
        ),
        adapter_factory=lambda: adapter,
        limits=RuntimeLimits(),
    )
    await runtime.update({"instructions": "Initial prompt"}, "evt-open")
    await runtime.create_item("system", "Executor result: done.")
    await runtime.update({"instructions": "Updated prompt"}, "evt-upd")
    await runtime.close("client_closed", "evt-close")

    assert adapter.injected == [("system", "Executor result: done.")]
    assert len(adapter.updates) == 1
    assert adapter.updates[0]["instructions"] == "Updated prompt"


@pytest.mark.asyncio
async def test_runtime_rejects_create_item_when_adapter_does_not_support_it() -> None:
    adapter = ReadOnlyAdapter()
    runtime = SessionRuntime(
        model="test-model",
        capabilities=Capabilities(),
        adapter_factory=lambda: adapter,
        limits=RuntimeLimits(),
    )
    await runtime.update({}, "evt-open")
    with pytest.raises(ProtocolError) as exc_info:
        await runtime.create_item("user", "hello")
    assert exc_info.value.code == "not_supported"
    await runtime.close("client_closed", "evt-close")


def test_websocket_wire_injects_message_and_updates_instructions() -> None:
    adapter = RecordingAdapter()
    capabilities = Capabilities(
        supports_text_injection=True,
        supports_instruction_updates=True,
    )
    app = create_app(
        Client(HealthCoordinator(is_running=True)),
        model_name=MODEL_NAME,
        realtime_deployment=RealtimeDeployment(
            capabilities,
            lambda: adapter,
            limits=RuntimeLimits(),
        ),
    )
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        created = websocket.receive_json()
        assert created["type"] == "session.created"

        websocket.send_json(
            {
                "event_id": "evt-open",
                "type": "session.update",
                "session": {"instructions": "Initial front prompt"},
            }
        )
        updated = websocket.receive_json()
        assert updated["type"] == "session.updated"
        granted = updated["session"]["sglang"]["granted"]
        assert granted["supports_text_injection"] is True
        assert granted["supports_instruction_updates"] is True

        websocket.send_json(
            {
                "event_id": "evt-inject",
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "system",
                    "content": [
                        {"type": "input_text", "text": "Task result: first paragraph"}
                    ],
                },
            }
        )
        websocket.send_json(
            {
                "event_id": "evt-reconfigure",
                "type": "session.update",
                "session": {"instructions": "Current task: search SGLang"},
            }
        )
        reupdated = websocket.receive_json()
        assert reupdated["type"] == "session.updated"
        assert reupdated["client_event_id"] == "evt-reconfigure"

        websocket.send_json({"event_id": "evt-close", "type": "session.close"})
        closed = websocket.receive_json()
        assert closed["type"] == "session.closed"

    assert adapter.injected == [("system", "Task result: first paragraph")]
    assert len(adapter.updates) == 1
    assert adapter.updates[0]["instructions"] == "Current task: search SGLang"


@pytest.mark.asyncio
async def test_runtime_orders_create_item_after_queued_audio_units() -> None:
    events: list[str] = []
    unit_0_started = asyncio.Event()
    release_unit_0 = asyncio.Event()

    class OrderingAdapter(InteractionAdapter):
        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            pass

        async def process(self, unit: Unit) -> int:
            events.append(f"audio:{unit.index}")
            if unit.index == 0:
                unit_0_started.set()
                await release_unit_0.wait()
            else:
                pass
            return unit.real_samples

        async def create_item(self, role: str, text: str) -> None:
            events.append(f"text:{role}:{text}")

        async def close(self) -> None:
            pass

    capabilities = Capabilities(supports_text_injection=True)
    runtime = SessionRuntime(
        model="test-model",
        capabilities=capabilities,
        adapter_factory=OrderingAdapter,
        limits=RuntimeLimits(),
    )
    await runtime.update({}, "evt-open")
    unit_pcm = b"\x00\x01" * (capabilities.native_unit_bytes // 2)

    await runtime.append(unit_pcm, 0, None, "evt-a0")
    await asyncio.wait_for(unit_0_started.wait(), timeout=2)

    # Queue an entire second audio unit while unit 0 is still in flight, then inject text.
    await runtime.append(unit_pcm, 1, None, "evt-a1")
    inject_task = asyncio.create_task(runtime.create_item("system", "After audio 1"))
    await asyncio.sleep(0.02)
    assert events == ["audio:0"]
    assert not inject_task.done()

    release_unit_0.set()
    await asyncio.wait_for(inject_task, timeout=2)
    await runtime.close("client_closed", "evt-close")

    assert events == ["audio:0", "audio:1", "text:system:After audio 1"]


@pytest.mark.asyncio
async def test_runtime_delivers_queued_create_item_before_eos() -> None:
    events: list[str] = []

    class OrderingAdapter(InteractionAdapter):
        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            pass

        async def process(self, unit: Unit) -> int:
            events.append(f"audio:{unit.index}:eos={unit.eos}")
            return unit.real_samples

        async def create_item(self, role: str, text: str) -> None:
            events.append(f"text:{role}:{text}")

        async def close(self) -> None:
            pass

    capabilities = Capabilities(supports_text_injection=True)
    runtime = SessionRuntime(
        model="test-model",
        capabilities=capabilities,
        adapter_factory=OrderingAdapter,
        limits=RuntimeLimits(),
    )
    await runtime.update({}, "evt-open")
    unit_pcm = b"\x00\x01" * (capabilities.native_unit_bytes // 2)

    await runtime.append(unit_pcm, 0, None, "evt-a0")
    inject_task = asyncio.create_task(runtime.create_item("system", "Final note"))
    await asyncio.sleep(0)
    await runtime.end("evt-end")
    await asyncio.wait_for(inject_task, timeout=2)
    await runtime.close("client_closed", "evt-close")

    assert events[:2] == ["audio:0:eos=False", "text:system:Final note"]
    assert events[-1].endswith("eos=True")


def test_websocket_cancel_is_not_blocked_by_queued_create_item() -> None:
    events: list[str] = []

    class BlockingAdapter(InteractionAdapter):
        def __init__(self) -> None:
            self.release_unit_0: asyncio.Event | None = None

        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            self.release_unit_0 = asyncio.Event()

        async def process(self, unit: Unit) -> int:
            events.append(f"audio:{unit.index}")
            if unit.index == 0:
                assert self.release_unit_0 is not None
                await self.release_unit_0.wait()
            else:
                pass
            return unit.real_samples

        async def create_item(self, role: str, text: str) -> None:
            events.append(f"text:{role}:{text}")

        async def cancel(self) -> None:
            events.append("cancel")
            if self.release_unit_0 is not None:
                self.release_unit_0.set()
            else:
                pass

        async def close(self) -> None:
            if self.release_unit_0 is not None:
                self.release_unit_0.set()
            else:
                pass

    capabilities = Capabilities(supports_text_injection=True)
    app = create_app(
        Client(HealthCoordinator(is_running=True)),
        model_name=MODEL_NAME,
        realtime_deployment=RealtimeDeployment(
            capabilities,
            BlockingAdapter,
            limits=RuntimeLimits(),
        ),
    )
    unit_b64 = base64.b64encode(
        b"\x00\x01" * (capabilities.native_unit_bytes // 2)
    ).decode()

    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json(
            {"event_id": "evt-open", "type": "session.update", "session": {}}
        )
        assert websocket.receive_json()["type"] == "session.updated"

        # Unit 0 blocks in adapter.process(); unit 1 is queued behind it.
        websocket.send_json(
            {
                "event_id": "evt-a0",
                "type": "input_audio_buffer.append",
                "audio": unit_b64,
                "sglang": {"seq": 0},
            }
        )
        assert websocket.receive_json()["type"] == "sglang.input_audio.accepted"
        websocket.send_json(
            {
                "event_id": "evt-a1",
                "type": "input_audio_buffer.append",
                "audio": unit_b64,
                "sglang": {"seq": 1},
            }
        )
        assert websocket.receive_json()["type"] == "sglang.input_audio.accepted"

        # Queue text injection, then immediately send response.cancel.
        # If create_item blocked the reader, response.cancel would deadlock waiting for unit 0.
        websocket.send_json(
            {
                "event_id": "evt-inject",
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "system",
                    "content": [{"type": "input_text", "text": "Confirm Submit?"}],
                },
            }
        )
        websocket.send_json({"event_id": "evt-cancel", "type": "response.cancel"})
        websocket.send_json({"event_id": "evt-close", "type": "session.close"})
        while True:
            msg = websocket.receive_json()
            if msg["type"] == "session.closed":
                break
            else:
                pass

    assert "cancel" in events
    assert "text:system:Confirm Submit?" not in events


@pytest.mark.asyncio
async def test_runtime_validates_text_length_and_bounds_pending_injections() -> None:
    unit_0_started = asyncio.Event()
    release_unit_0 = asyncio.Event()

    class SlowAdapter(InteractionAdapter):
        async def open(
            self, session_id: str, config: SessionConfiguration, emit: OutputSink
        ) -> None:
            pass

        async def process(self, unit: Unit) -> int:
            unit_0_started.set()
            await release_unit_0.wait()
            return unit.real_samples

        async def create_item(self, role: str, text: str) -> None:
            pass

        async def close(self) -> None:
            release_unit_0.set()

    capabilities = Capabilities(supports_text_injection=True)
    runtime = SessionRuntime(
        model="test-model",
        capabilities=capabilities,
        adapter_factory=SlowAdapter,
        limits=RuntimeLimits(),
    )
    await runtime.update({}, "evt-open")

    with pytest.raises(ProtocolError) as blank_exc:
        await runtime.create_item("system", "   ", wait=False)
    assert blank_exc.value.code == "invalid_request"

    with pytest.raises(ProtocolError) as oversize_exc:
        await runtime.create_item(
            "system", "x" * (MAX_INJECTED_TEXT_CHARS + 1), wait=False
        )
    assert oversize_exc.value.code == "invalid_request"

    unit_pcm = b"\x00\x01" * (capabilities.native_unit_bytes // 2)
    await runtime.append(unit_pcm, 0, None, "evt-a0")
    await asyncio.wait_for(unit_0_started.wait(), timeout=2)

    for index in range(MAX_PENDING_TEXT_INJECTIONS):
        await runtime.create_item("system", f"msg-{index}", wait=False)

    with pytest.raises(ProtocolError) as overflow_exc:
        await runtime.create_item("system", "one-too-many", wait=False)
    assert overflow_exc.value.code == "buffer_overflow"

    release_unit_0.set()
    await runtime.close("client_closed", "evt-close")
