# SPDX-License-Identifier: Apache-2.0
"""Gather Magenta RT3 peers expected to deliver their next audio frame soon."""

import queue
import time
from dataclasses import dataclass

from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity, find_session_operation
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionScheduler,
    StageSession,
)
from sglang_omni.serve.realtime.types import MS_PER_SECOND

# Note (Yucheng Hu): A peer more than half a frame overdue is likely paused or out of phase.
IDLE_AFTER_OVERDUE_UNITS = 0.5


@dataclass(frozen=True, kw_only=True)
class ExpectedAppend:
    due_seconds: float
    idle_after_seconds: float


class MagentaRT3SessionScheduler(SessionScheduler):
    """Reuse session batching and hold ready frames only for peers due shortly."""

    def __init__(
        self,
        session_hooks: BatchedSessionHooks,
        *,
        max_open_sessions: int,
        gather_window_ms: float,
    ) -> None:
        self.peer_gather_window_seconds = gather_window_ms / MS_PER_SECOND
        self.expected_appends: dict[SessionIdentity, ExpectedAppend] = {}
        super().__init__(session_hooks, max_open_sessions=max_open_sessions)
        assert (
            self.gather_window_seconds == 0.0
        ), "Magenta RT3 owns the peer gather window"

    def register_operation(self, message: IncomingMessage) -> bool:
        accepted = super().register_operation(message)
        if not accepted or not self.peer_gather_window_seconds:
            return accepted
        else:
            pass
        with self.session_table_lock:
            arrival = self.arrivals_by_request_id.get(message.request_id)
            if (
                arrival is None
                or arrival.operation != "append"
                or arrival.session_identity not in self.open_sessions
            ):
                return accepted
            else:
                pass
            payload = message.data
            assert isinstance(payload, StagePayload)
            operation = find_session_operation(payload.request.metadata)
            if operation is None or operation.chunk is None:
                return accepted
            elif operation.chunk.eos:
                self.expected_appends.pop(arrival.session_identity, None)
            else:
                duration_seconds = operation.chunk.duration_ms / MS_PER_SECOND
                due_seconds = time.monotonic() + duration_seconds
                self.expected_appends[arrival.session_identity] = ExpectedAppend(
                    due_seconds=due_seconds,
                    idle_after_seconds=due_seconds
                    + IDLE_AFTER_OVERDUE_UNITS * duration_seconds,
                )
        return accepted

    def close_session(
        self, session_identity: SessionIdentity, session: StageSession
    ) -> None:
        super().close_session(session_identity, session)
        with self.session_table_lock:
            self.expected_appends.pop(session_identity, None)

    def collect_batch(self, first_msg: IncomingMessage) -> list[IncomingMessage]:
        batch = super().collect_batch(first_msg)
        if not self.peer_gather_window_seconds:
            return batch
        else:
            pass
        deadline_seconds = time.monotonic() + self.peer_gather_window_seconds
        while len(batch) < self.max_batch_size:
            batch_request_ids = {message.request_id for message in batch}
            with self.session_table_lock:
                arrivals = [
                    self.arrivals_by_request_id.get(message.request_id)
                    for message in batch
                ]
                if any(
                    arrival is None or arrival.operation != "append"
                    for arrival in arrivals
                ):
                    break
                else:
                    pass
                batch_sessions = {
                    arrival.session_identity
                    for arrival in arrivals
                    if arrival is not None
                }
                now_seconds = time.monotonic()
                expected_sessions = {
                    session_identity
                    for session_identity, expected in self.expected_appends.items()
                    if session_identity in self.open_sessions
                    and expected.due_seconds <= deadline_seconds
                    and now_seconds <= expected.idle_after_seconds
                }
                # Note (Yucheng Hu): Registration advances the prediction before the inbox makes the append visible.
                queued_sessions = {
                    arrival.session_identity
                    for request_id, arrival in self.arrivals_by_request_id.items()
                    if request_id not in batch_request_ids
                    and arrival.operation == "append"
                    and arrival.session_identity in self.open_sessions
                }
            if expected_sessions | queued_sessions <= batch_sessions:
                break
            elif now_seconds >= deadline_seconds:
                break
            else:
                pass
            try:
                message = self.inbox.get(timeout=deadline_seconds - now_seconds)
            except queue.Empty:
                break
            if message.type == "new_request":
                batch.append(message)
            else:
                self.pending_messages.append(message)
        return batch


__all__ = ["MagentaRT3SessionScheduler"]
