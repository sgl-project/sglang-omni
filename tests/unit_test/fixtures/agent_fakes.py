# SPDX-License-Identifier: Apache-2.0
"""Shared fakes for agent runtime and realtime protocol tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from sglang_omni.agent.adapters.sglive_bridge import SGLiveOutputPort


@dataclass
class MemoryWireSender:
    events: list[dict[str, object]] = field(default_factory=list)
    incoming: asyncio.Queue[dict[str, object]] = field(default_factory=asyncio.Queue)

    async def send(self, event: dict[str, object]) -> None:
        self.events.append(event)
        self.incoming.put_nowait(event)

    async def next_of_type(self, event_type: str) -> dict[str, object]:
        while True:
            event = await self.incoming.get()
            if event.get("type") == event_type:
                return event
            else:
                pass

    def of_type(self, event_type: str) -> list[dict[str, object]]:
        return [event for event in self.events if event.get("type") == event_type]


class GateSpeechSynthesizer:
    """Blocks synthesis on an asyncio gate so tests control audio timing deterministically."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.gate.set()
        self.calls: list[str] = []

    async def synthesize(self, text: str, voice: str | None) -> bytes:
        self.calls.append(text)
        await self.gate.wait()
        return b"\x00\x00" * 2400


class RecordingSGLivePort(SGLiveOutputPort):
    def __init__(self) -> None:
        self.captions: list[str] = []
        self.actions: list[tuple[str, str, dict[str, object]]] = []
        self.confirmations: list[tuple[str, str, str]] = []
        self.interruptions: list[str] = []
        self.statuses: list[tuple[str, str, str]] = []
        self.action_received = asyncio.Event()
        self.interrupted_event = asyncio.Event()

    async def on_caption(self, text_delta: str) -> None:
        self.captions.append(text_delta)

    async def on_committed_action(
        self, action_id: str, tool_name: str, arguments: dict[str, object]
    ) -> None:
        self.actions.append((action_id, tool_name, arguments))
        self.action_received.set()

    async def on_confirmation_required(
        self, action_id: str, tool_name: str, arguments_json: str
    ) -> None:
        self.confirmations.append((action_id, tool_name, arguments_json))

    async def on_interrupted(self, reason: str) -> None:
        self.interruptions.append(reason)
        self.interrupted_event.set()

    async def on_tool_status(self, action_id: str, status: str, detail: str) -> None:
        self.statuses.append((action_id, status, detail))
