# SPDX-License-Identifier: Apache-2.0
"""Endpoint adapter contract shared by the realtime, OpenAI Live and Gemini Live clients."""

from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import JsonValue
from websockets.asyncio.client import ClientConnection

from benchmarks.duplex.fdx.items import HistoryTurn

HistoryMode = Literal["none", "instructions", "native"]
WireDirection = Literal["send", "recv"]
OutputKind = Literal["audio", "text", "cancel", "end"]
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
DEFAULT_OUTPUT_RATE_HZ = 24000
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
REPORT_SKIPPED_FIELDS = ("type", "event_id")


class WireRecorder(Protocol):
    def __call__(
        self, direction: WireDirection, message: dict[str, JsonValue]
    ) -> None: ...


@dataclass(kw_only=True)
class OutputEvent:
    kind: OutputKind
    audio: bytes = b""
    text: str = ""
    sample_rate_hz: int = DEFAULT_OUTPUT_RATE_HZ
    response_id: str = ""
    item_id: str = ""
    trace_fields: dict[str, JsonValue] = field(default_factory=dict)


class UnsupportedError(Exception):
    """The endpoint cannot do what the item needs; the item counts as unsupported."""


def history_as_instructions(
    instructions: str | None, history: list[HistoryTurn]
) -> str | None:
    """Prior turns folded into the system prompt, for the instructions condition."""
    if not history:
        return instructions
    else:
        lines = [
            f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['text']}"
            for turn in history
        ]
        block = (
            "Conversation so far:\n"
            + "\n".join(lines)
            + "\nContinue this conversation with the user."
        )
        return f"{instructions}\n\n{block}" if instructions else block


class EndpointAdapter(ABC):
    """One realtime session. PCM is little-endian int16; input is 16 kHz."""

    def __init__(self, *, endpoint_url: str, timeout_s: float) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_s = timeout_s
        self.wire_recorder: WireRecorder | None = None
        self.outputs_queue: asyncio.Queue[OutputEvent | None] = asyncio.Queue()
        self.failure: Exception | None = None
        self.failed = asyncio.Event()
        self.websocket: ClientConnection | None = None
        self.receiver: asyncio.Task[None] | None = None
        self.is_closed = False
        self.events_seen: dict[str, asyncio.Event] = {}
        self.latest_events: dict[str, dict[str, JsonValue]] = {}
        self.endpoint_report: dict[str, JsonValue] | None = None

    async def send_message(self, message: dict[str, JsonValue]) -> None:
        if self.wire_recorder is not None:
            self.wire_recorder("send", message)
        else:
            pass
        await self.websocket.send(json.dumps(message))

    async def send_event(self, event_type: str, **fields: JsonValue) -> str:
        """Send a typed event under a fresh event_id and return that id."""
        event: dict[str, JsonValue] = dict(
            type=event_type, event_id=uuid.uuid4().hex, **fields
        )
        await self.send_message(event)
        return event["event_id"]

    def record_received(self, message: dict[str, JsonValue]) -> None:
        if self.wire_recorder is not None:
            self.wire_recorder("recv", message)
        else:
            pass

    async def wait_until(self, signal: asyncio.Event) -> bool:
        """Wait for signal or a receive failure, at most timeout_s; False on timeout."""
        waiters = [
            asyncio.ensure_future(signal.wait()),
            asyncio.ensure_future(self.failed.wait()),
        ]
        try:
            done, _ = await asyncio.wait(
                waiters, timeout=self.timeout_s, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for waiter in waiters:
                waiter.cancel()
        return bool(done)

    async def wait_for_event(self, event_type: str) -> dict[str, JsonValue]:
        """The latest event of this type once one arrived; a receive failure is raised."""
        has_arrived = await self.wait_until(
            self.events_seen.setdefault(event_type, asyncio.Event())
        )
        if self.failure is not None:
            raise self.failure
        elif not has_arrived:
            raise TimeoutError(f"no {event_type} within {self.timeout_s}s")
        else:
            return self.latest_events[event_type]

    async def outputs(self) -> AsyncIterator[OutputEvent]:
        while (output_event := await self.outputs_queue.get()) is not None:
            yield output_event
        if self.failure is not None:
            raise self.failure
        else:
            pass

    async def close_transport(self) -> None:
        if self.websocket is not None:
            await self.websocket.close()
        else:
            pass
        if self.receiver is not None:
            self.receiver.cancel()
            await asyncio.gather(self.receiver, return_exceptions=True)
        else:
            pass

    def with_report(self, description: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """The description plus the mock endpoint's timing report, when one arrived."""
        if self.endpoint_report is not None:
            description["endpoint_report"] = self.endpoint_report
        else:
            pass
        return description

    @abstractmethod
    async def open(
        self,
        *,
        instructions: str | None,
        history: list[HistoryTurn],
        history_mode: HistoryMode,
    ) -> None:
        """Open the session and write prior turns; UnsupportedError if the mode is not available."""

    @abstractmethod
    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        """Send one 16 kHz chunk that starts at stream_offset_s on the input stream."""

    async def report_heard(
        self, response_id: str, item_id: str, item_heard_ms: float
    ) -> None:
        """Tell the endpoint how much of a cancelled response the user heard; by default nothing."""

    async def finish(self) -> None:
        """Signal the end of input; by default nothing."""

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    def describe(self) -> dict[str, JsonValue]: ...
