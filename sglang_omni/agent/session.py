# SPDX-License-Identifier: Apache-2.0
"""Session working state, ordered conversation items, and epoch reducer."""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field, replace
from enum import Enum

from sglang_omni.agent.event import (
    EPOCH_BUMP_KINDS,
    Event,
    EventKind,
    payload_bool,
    payload_optional_str,
    payload_str,
)


class ItemKind(str, Enum):
    MESSAGE = "message"
    FUNCTION_CALL = "function_call"
    FUNCTION_CALL_OUTPUT = "function_call_output"


class TakeoverOwner(str, Enum):
    NONE = "none"
    AGENT = "agent"
    HUMAN = "human"


class SafetyLevel(str, Enum):
    NORMAL = "normal"
    CAUTIOUS = "cautious"
    LOCKED = "locked"


@dataclass(frozen=True, kw_only=True)
class ItemRecord:
    """One conversation item indexed by its client-visible item id."""

    item_id: str
    item_type: ItemKind
    role: str = ""
    text: str = ""
    tool_name: str | None = None
    call_id: str | None = None
    arguments_json: str | None = None
    epoch: int = 0
    truncated_audio_end_ms: float | None = None


@dataclass(kw_only=True)
class SessionState:
    """Reduced working state mutated only through SessionStore under its lock."""

    session_id: str
    current_epoch: int = 1
    state_version: int = 1
    user_goal: str = ""
    committed_plan: str = ""
    candidate_plan: str = ""
    screen_summary: str = ""
    visible_app: str | None = None
    screen_hash: str | None = None
    observation_id: str | None = None
    plan_version: int = 0
    pending_action_id: str | None = None
    last_action_result: str | None = None
    heard_audio_prefix: str = ""
    takeover_owner: TakeoverOwner = TakeoverOwner.NONE
    safety_level: SafetyLevel = SafetyLevel.NORMAL
    instructions: str = ""
    items: list[ItemRecord] = field(default_factory=list)

    def find_item(self, item_id: str) -> ItemRecord | None:
        for record in self.items:
            if record.item_id == item_id:
                return record
            else:
                pass
        return None

    def find_item_index(self, item_id: str) -> int | None:
        for index, record in enumerate(self.items):
            if record.item_id == item_id:
                return index
            else:
                pass
        return None

    def upsert_item(
        self, record: ItemRecord, previous_item_id: str | None = None
    ) -> None:
        existing_index = self.find_item_index(record.item_id)
        if existing_index is not None:
            self.items[existing_index] = record
            return
        else:
            pass
        previous_index = (
            self.find_item_index(previous_item_id)
            if previous_item_id is not None
            else None
        )
        if previous_index is not None:
            self.items.insert(previous_index + 1, record)
        else:
            self.items.append(record)

    def delete_item(self, item_id: str) -> bool:
        index = self.find_item_index(item_id)
        if index is None:
            return False
        else:
            self.items.pop(index)
            return True

    def snapshot(self) -> SessionState:
        return copy.deepcopy(self)


def reduce_session(session: SessionState, event: Event) -> bool:
    """Fold one event into working state in place; return whether epoch changed."""

    epoch_changed = event.kind in EPOCH_BUMP_KINDS or (
        event.kind == EventKind.USER_TEXT
        and payload_bool(event.payload, "replaces_task", False)
    )
    if epoch_changed:
        session.current_epoch += 1
        session.candidate_plan = ""
        session.plan_version += 1
    else:
        pass

    kind = event.kind
    if kind == EventKind.USER_STOP:
        session.takeover_owner = TakeoverOwner.NONE
        session.pending_action_id = None
    elif kind == EventKind.USER_STEER:
        text = payload_optional_str(event.payload, "text") or ""
        if text:
            session.user_goal = f"{session.user_goal}\n{text}".strip()
        else:
            pass
        session.takeover_owner = TakeoverOwner.AGENT
    elif kind == EventKind.MOUSE_USER_TAKEOVER:
        session.takeover_owner = TakeoverOwner.HUMAN
        session.pending_action_id = None
    elif kind == EventKind.USER_TEXT:
        text = payload_optional_str(event.payload, "text") or ""
        if epoch_changed or not session.user_goal:
            session.user_goal = text
        elif text:
            session.user_goal = f"{session.user_goal}\n{text}".strip()
        else:
            pass
        session.takeover_owner = TakeoverOwner.AGENT
    elif kind == EventKind.SCREEN_DELTA or kind == EventKind.SCREEN_FRAME:
        summary = payload_optional_str(event.payload, "summary")
        if summary is not None:
            session.screen_summary = summary
        else:
            pass
        visible_app = payload_optional_str(event.payload, "visible_app")
        if visible_app is not None:
            session.visible_app = visible_app
        else:
            pass
        screen_hash = payload_optional_str(event.payload, "screen_hash")
        if screen_hash is not None:
            session.screen_hash = screen_hash
        else:
            pass
        observation_id = payload_optional_str(event.payload, "observation_id")
        if observation_id is not None:
            session.observation_id = observation_id
        else:
            pass
    elif kind == EventKind.PLAN_PROPOSED:
        session.candidate_plan = payload_str(event.payload, "plan")
    elif kind == EventKind.PLAN_COMMITTED:
        session.committed_plan = payload_str(event.payload, "plan")
        session.candidate_plan = ""
    elif (
        kind == EventKind.ACTION_PROPOSED
        or kind == EventKind.ACTION_CONFIRMED
        or kind == EventKind.ACTION_EXECUTING
    ):
        session.pending_action_id = payload_optional_str(event.payload, "action_id")
    elif kind == EventKind.TOOL_RESULT:
        session.last_action_result = payload_optional_str(event.payload, "output")
        action_id = payload_optional_str(event.payload, "action_id")
        if action_id is None or session.pending_action_id == action_id:
            session.pending_action_id = None
        else:
            pass
    elif kind == EventKind.OUTPUT_INTERRUPTED:
        session.heard_audio_prefix = (
            payload_optional_str(event.payload, "heard_audio_prefix")
            or session.heard_audio_prefix
        )
    else:
        pass

    session.state_version += 1
    return epoch_changed


class SessionStore:
    """Async-lock protected store of working states plus append-only event logs."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.sessions: dict[str, SessionState] = {}
        self.logs: dict[str, list[Event]] = {}

    async def create_session(
        self, session_id: str, instructions: str = ""
    ) -> SessionState:
        async with self.lock:
            if session_id in self.sessions:
                raise ValueError(f"Session {session_id} already exists")
            else:
                pass
            state = SessionState(session_id=session_id, instructions=instructions)
            self.sessions[session_id] = state
            self.logs[session_id] = []
            return state.snapshot()

    async def get_snapshot(self, session_id: str) -> SessionState:
        async with self.lock:
            state = self.sessions.get(session_id)
            if state is None:
                raise KeyError(f"Unknown session {session_id}")
            else:
                return state.snapshot()

    async def apply_event(self, event: Event) -> tuple[SessionState, bool, Event]:
        async with self.lock:
            state = self.sessions.get(event.session_id)
            if state is None:
                raise KeyError(f"Unknown session {event.session_id}")
            else:
                pass
            stamped = replace(
                event, epoch=state.current_epoch, state_version=state.state_version
            )
            epoch_changed = reduce_session(state, stamped)
            self.logs.setdefault(event.session_id, []).append(stamped)
            return state.snapshot(), epoch_changed, stamped

    async def set_instructions(self, session_id: str, instructions: str) -> None:
        async with self.lock:
            state = self.require_session(session_id)
            state.instructions = instructions
            state.state_version += 1

    async def put_item(
        self,
        session_id: str,
        record: ItemRecord,
        previous_item_id: str | None = None,
    ) -> SessionState:
        async with self.lock:
            state = self.require_session(session_id)
            state.upsert_item(record, previous_item_id)
            state.state_version += 1
            return state.snapshot()

    async def remove_item(
        self, session_id: str, item_id: str
    ) -> tuple[SessionState, bool]:
        async with self.lock:
            state = self.require_session(session_id)
            removed = state.delete_item(item_id)
            if removed:
                state.state_version += 1
            else:
                pass
            return state.snapshot(), removed

    async def truncate_item(
        self, session_id: str, item_id: str, audio_end_ms: float
    ) -> tuple[SessionState, bool]:
        async with self.lock:
            state = self.require_session(session_id)
            record = state.find_item(item_id)
            if record is None:
                return state.snapshot(), False
            else:
                state.upsert_item(replace(record, truncated_audio_end_ms=audio_end_ms))
                state.state_version += 1
                return state.snapshot(), True

    def read_live(self, session_id: str) -> SessionState:
        """Return the live state for lock-free atomic reads without intervening awaits."""

        return self.require_session(session_id)

    def require_session(self, session_id: str) -> SessionState:
        state = self.sessions.get(session_id)
        if state is None:
            raise KeyError(f"Unknown session {session_id}")
        else:
            return state
