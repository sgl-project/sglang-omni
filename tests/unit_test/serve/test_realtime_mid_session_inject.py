# SPDX-License-Identifier: Apache-2.0
"""Mid-session text injection and instruction updates through the realtime protocol and runtime."""

from __future__ import annotations

import pytest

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
