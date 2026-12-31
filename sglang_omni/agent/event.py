# SPDX-License-Identifier: Apache-2.0
"""Ordered session events, priorities, and a per-session priority event bus."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum


class Priority(IntEnum):
    """Scheduling classes where P0 preempts P2 and interrupts P1."""

    P0 = 0
    P1 = 10
    P2 = 20


class EventKind(str, Enum):
    AUDIO_CHUNK = "audio.chunk"
    SPEECH_STARTED = "speech.started"
    SPEECH_PARTIAL = "speech.partial"
    SPEECH_ENDED = "speech.ended"
    USER_TEXT = "user.text"
    USER_STOP = "user.stop"
    USER_STEER = "user.steer"
    SCREEN_FRAME = "screen.frame"
    SCREEN_DELTA = "screen.delta"
    MOUSE_USER_TAKEOVER = "mouse.user_takeover"
    PLAN_PROPOSED = "plan.proposed"
    PLAN_COMMITTED = "plan.committed"
    ACTION_PROPOSED = "action.proposed"
    ACTION_CONFIRMED = "action.confirmed"
    ACTION_EXECUTING = "action.executing"
    ACTION_ACK = "action.ack"
    ACTION_NACK = "action.nack"
    TOOL_RESULT = "tool.result"
    VERIFICATION_PASSED = "verification.passed"
    VERIFICATION_FAILED = "verification.failed"
    OUTPUT_TEXT_DELTA = "output.text.delta"
    OUTPUT_AUDIO_DELTA = "output.audio.delta"
    OUTPUT_INTERRUPTED = "output.interrupted"


EPOCH_BUMP_KINDS: frozenset[EventKind] = frozenset(
    {
        EventKind.USER_STOP,
        EventKind.USER_STEER,
        EventKind.MOUSE_USER_TAKEOVER,
    }
)


@dataclass(frozen=True, kw_only=True)
class Event:
    """One immutable fact about a session, stamped with sequence and versions."""

    session_id: str
    kind: EventKind
    priority: Priority
    epoch: int
    state_version: int
    timestamp_ns: int
    sequence_number: int = 0
    causal_parent: str | None = None
    payload: Mapping[str, object] = field(default_factory=dict)


def payload_str(payload: Mapping[str, object], field_name: str) -> str:
    value = payload.get(field_name)
    if isinstance(value, str):
        return value
    else:
        raise ValueError(f"Event payload field {field_name} must be a string")


def payload_optional_str(payload: Mapping[str, object], field_name: str) -> str | None:
    value = payload.get(field_name)
    if value is None:
        return None
    elif isinstance(value, str):
        return value
    else:
        raise ValueError(f"Event payload field {field_name} must be a string or None")


def payload_bool(
    payload: Mapping[str, object], field_name: str, default: bool = False
) -> bool:
    value = payload.get(field_name, default)
    if isinstance(value, bool):
        return value
    else:
        raise ValueError(f"Event payload field {field_name} must be a bool")


def make_event(
    session_id: str,
    kind: EventKind,
    priority: Priority,
    epoch: int,
    state_version: int,
    timestamp_ns: int,
    *,
    causal_parent: str | None = None,
    payload: Mapping[str, object] | None = None,
) -> Event:
    return Event(
        session_id=session_id,
        kind=kind,
        priority=priority,
        epoch=epoch,
        state_version=state_version,
        timestamp_ns=timestamp_ns,
        causal_parent=causal_parent,
        payload=dict(payload) if payload is not None else {},
    )


class EventBus:
    """Delivers one session's events in priority order with FIFO within a class."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.queues: dict[str, asyncio.PriorityQueue[tuple[int, int, Event]]] = {}
        self.logs: dict[str, list[Event]] = {}
        self.next_sequences: dict[str, int] = {}

    def session_queue(
        self, session_id: str
    ) -> asyncio.PriorityQueue[tuple[int, int, Event]]:
        queue = self.queues.get(session_id)
        if queue is None:
            queue = asyncio.PriorityQueue()
            self.queues[session_id] = queue
        else:
            pass
        return queue

    async def publish(self, event: Event) -> Event:
        async with self.lock:
            queue = self.session_queue(event.session_id)
            sequence_number = self.next_sequences.get(event.session_id, 1)
            self.next_sequences[event.session_id] = sequence_number + 1
            stamped = replace(event, sequence_number=sequence_number)
            self.logs.setdefault(event.session_id, []).append(stamped)
            queue.put_nowait((int(stamped.priority), sequence_number, stamped))
            return stamped

    async def next_event(self, session_id: str) -> Event:
        queue = self.session_queue(session_id)
        _, _, event = await queue.get()
        return event

    def backlog_count(self, session_id: str) -> int:
        queue = self.queues.get(session_id)
        if queue is None:
            return 0
        else:
            return queue.qsize()

    def event_log(self, session_id: str) -> list[Event]:
        return list(self.logs.get(session_id, []))
