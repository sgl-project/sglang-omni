# SPDX-License-Identifier: Apache-2.0
"""Runtime backend and stream sink protocols plus subscriber output events."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class AgentStreamSink(Protocol):
    """Receives incremental model output from one backend branch."""

    async def emit_text(self, text_delta: str, epoch: int) -> None: ...

    async def emit_action(
        self,
        tool_name: str,
        arguments_json: str,
        action_id: str,
        call_id: str,
        epoch: int,
    ) -> None: ...


class AgentBackend(Protocol):
    """Shared-cache view runtime contract with epoch-tagged branch isolation."""

    async def create_session(self, session_id: str) -> None: ...

    async def create_view(self, view_id: str, parent_view_id: str | None) -> None: ...

    async def append_observation(
        self, view_id: str, observation_id: str, frame_id: str, text: str
    ) -> None: ...

    async def generate(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None: ...

    async def probe(
        self, view_id: str, prompt_text: str, candidates: Sequence[str]
    ) -> dict[str, float]: ...

    async def cancel_stream(self, stream_id: str, epoch: int) -> None: ...

    async def tombstone_view(self, view_id: str, epoch: int) -> None: ...

    async def flush_committed_block(self, view_id: str, state_version: int) -> None: ...

    async def close_session(self, session_id: str) -> None: ...


class OutputEventKind(str, Enum):
    TEXT_DELTA = "text_delta"
    ACTION_COMMITTED = "action_committed"
    ACTION_CONFIRMATION_NEEDED = "action_confirmation_needed"
    ACTION_WITHDRAWN = "action_withdrawn"
    INTERRUPTED = "interrupted"
    TOOL_RESULT = "tool_result"
    VERIFICATION = "verification"
    TURN_COMPLETED = "turn_completed"
    STATUS = "status"


@dataclass(frozen=True, kw_only=True)
class OutputEvent:
    session_id: str
    kind: OutputEventKind
    epoch: int
    text: str = ""
    action_id: str = ""
    call_id: str = ""
    tool_name: str = ""
    arguments_json: str = ""
    status: str = ""
