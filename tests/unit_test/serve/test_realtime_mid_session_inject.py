# SPDX-License-Identifier: Apache-2.0
"""Mid-session text injection and instruction updates through the realtime protocol and runtime."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.runtime import SessionRuntime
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
