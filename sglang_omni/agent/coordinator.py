# SPDX-License-Identifier: Apache-2.0
"""AsyncAgentCoordinator: event, epoch, view, and action-commit orchestration."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping, Sequence

from sglang_omni.agent.arbiter import ModeArbiter
from sglang_omni.agent.backend import AgentBackend, OutputEvent, OutputEventKind
from sglang_omni.agent.event import (
    EPOCH_BUMP_KINDS,
    Event,
    EventBus,
    EventKind,
    Priority,
    make_event,
)
from sglang_omni.agent.modes import Mode
from sglang_omni.agent.session import ItemRecord, SessionState, SessionStore
from sglang_omni.agent.stream_sink import (
    BranchStreamSink,
    RiskClassifier,
    branch_view_id,
    default_risk_classifier,
    default_schema_validator,
    root_view_id,
)
from sglang_omni.agent.transaction import (
    ActionStatus,
    ActionTransaction,
    ActionTransactionManager,
    CommitDecision,
    ToolSchemaValidator,
)

logger = logging.getLogger(__name__)

UUID_HEX_LENGTH = 12


class AsyncAgentCoordinator:
    """Owns session epochs, coroutine streams, view lifecycle, and side-effect commits."""

    def __init__(
        self,
        backend: AgentBackend,
        schema_validator: ToolSchemaValidator | None = None,
        risk_classifier: RiskClassifier | None = None,
    ) -> None:
        self.backend = backend
        self.schema_validator = schema_validator or default_schema_validator
        self.session_validators: dict[str, ToolSchemaValidator] = {}
        self.risk_classifier = risk_classifier or default_risk_classifier
        self.sessions = SessionStore()
        self.bus = EventBus()
        self.transactions = ActionTransactionManager()
        self.arbiter = ModeArbiter()
        self.subscribers: dict[str, list[asyncio.Queue[OutputEvent]]] = {}
        self.stream_counters: dict[str, int] = {}
        self.stream_tasks: dict[str, asyncio.Task[None]] = {}
        self.session_streams: dict[str, set[str]] = {}
        self.active_branch_views: dict[str, set[str]] = {}

    def set_session_schema_validator(
        self, session_id: str, validator: ToolSchemaValidator
    ) -> None:
        self.session_validators[session_id] = validator

    def validator_for(self, session_id: str) -> ToolSchemaValidator:
        return self.session_validators.get(session_id, self.schema_validator)

    async def append_context_text(self, session_id: str, text: str, label: str) -> None:
        await self.backend.append_observation(
            root_view_id(session_id), label, label, text
        )

    def broadcast(self, output: OutputEvent) -> None:
        for queue in self.subscribers.get(output.session_id, []):
            queue.put_nowait(output)

    def subscribe_output(self, session_id: str) -> asyncio.Queue[OutputEvent]:
        queue: asyncio.Queue[OutputEvent] = asyncio.Queue()
        self.subscribers.setdefault(session_id, []).append(queue)
        return queue

    def unsubscribe_output(
        self, session_id: str, queue: asyncio.Queue[OutputEvent]
    ) -> None:
        queues = self.subscribers.get(session_id, [])
        if queue in queues:
            queues.remove(queue)
        else:
            pass

    async def create_session(
        self, session_id: str, instructions: str = ""
    ) -> SessionState:
        state = await self.sessions.create_session(session_id, instructions)
        await self.backend.create_session(session_id)
        await self.backend.create_view(root_view_id(session_id), None)
        self.active_branch_views.setdefault(session_id, set())
        self.session_streams.setdefault(session_id, set())
        return state

    async def create_view(self, view_id: str, parent_view_id: str | None) -> None:
        await self.backend.create_view(view_id, parent_view_id)

    async def append_observation(
        self,
        session_id: str,
        observation_id: str,
        frame_id: str,
        summary: str,
        text: str,
        visible_app: str | None = None,
        screen_hash: str | None = None,
    ) -> SessionState:
        payload: dict[str, object] = {
            "observation_id": observation_id,
            "frame_id": frame_id,
            "summary": summary,
        }
        if visible_app is not None:
            payload["visible_app"] = visible_app
        else:
            pass
        if screen_hash is not None:
            payload["screen_hash"] = screen_hash
        else:
            pass
        state, _ = await self.emit_typed_event(
            self.stamped_event(session_id, EventKind.SCREEN_DELTA, Priority.P1, payload)
        )
        await self.backend.append_observation(
            root_view_id(session_id), observation_id, frame_id, text
        )
        return state

    async def emit_typed_event(self, event: Event) -> tuple[SessionState, bool]:
        state, epoch_changed, stamped = await self.sessions.apply_event(event)
        await self.bus.publish(stamped)
        if epoch_changed:
            session_id = state.session_id
            old_views = sorted(self.active_branch_views.get(session_id, set()))
            cancelled_streams = await self.arbiter.cancel_tasks(
                session_id=session_id, older_than_epoch=state.current_epoch
            )
            changed_txns = await self.transactions.handle_epoch_change(
                session_id, state.current_epoch
            )
            self.broadcast(
                OutputEvent(
                    session_id=session_id,
                    kind=OutputEventKind.INTERRUPTED,
                    epoch=state.current_epoch,
                    status="epoch_bumped",
                )
            )
            for view_id in old_views:
                await self.backend.tombstone_view(view_id, state.current_epoch - 1)
            self.active_branch_views[session_id] = set()
            for stream_id in cancelled_streams:
                await self.backend.cancel_stream(stream_id, state.current_epoch - 1)
            for txn in changed_txns:
                if txn.status in (ActionStatus.UNKNOWN, ActionStatus.ABORTED):
                    self.broadcast(
                        OutputEvent(
                            session_id=session_id,
                            kind=OutputEventKind.ACTION_WITHDRAWN,
                            epoch=state.current_epoch,
                            action_id=txn.action_id,
                            call_id=txn.call_id,
                            status=txn.status.value,
                            text=txn.reason,
                        )
                    )
                else:
                    pass
        else:
            pass
        return state, epoch_changed

    async def cancel_stream(self, stream_id: str, epoch: int) -> None:
        await self.arbiter.cancel_tasks(task_id=stream_id)
        await self.backend.cancel_stream(stream_id, epoch)

    async def tombstone_view(self, view_id: str, epoch: int) -> None:
        await self.backend.tombstone_view(view_id, epoch)
        for views in self.active_branch_views.values():
            views.discard(view_id)

    async def flush_committed_block(self, view_id: str, state_version: int) -> None:
        await self.backend.flush_committed_block(view_id, state_version)

    async def probe_view(
        self, view_id: str, prompt_text: str, candidates: Sequence[str]
    ) -> dict[str, float]:
        return await self.backend.probe(view_id, prompt_text, candidates)

    def stamped_event(
        self,
        session_id: str,
        kind: EventKind,
        priority: Priority,
        payload: Mapping[str, object] | None = None,
        causal_parent: str | None = None,
    ) -> Event:
        return make_event(
            session_id=session_id,
            kind=kind,
            priority=priority,
            epoch=1,
            state_version=0,
            timestamp_ns=time.time_ns(),
            causal_parent=causal_parent,
            payload=payload,
        )

    async def interrupt(
        self, session_id: str, kind: EventKind = EventKind.USER_STOP, text: str = ""
    ) -> SessionState:
        if kind not in EPOCH_BUMP_KINDS:
            raise ValueError(f"Event kind {kind.value} is not an interruption kind")
        else:
            pass
        payload: dict[str, object] = {"text": text} if text else {}
        state, _ = await self.emit_typed_event(
            self.stamped_event(session_id, kind, Priority.P0, payload)
        )
        return state

    async def submit_user_input(
        self, session_id: str, text: str, replaces_task: bool | None = None
    ) -> str:
        running_streams = [
            stream_id
            for stream_id in self.session_streams.get(session_id, set())
            if stream_id in self.stream_tasks
        ]
        replace_running = (
            bool(running_streams) if replaces_task is None else replaces_task
        )
        _, _ = await self.emit_typed_event(
            self.stamped_event(
                session_id,
                EventKind.USER_TEXT,
                Priority.P1,
                {"text": text, "replaces_task": replace_running},
            )
        )
        snapshot = await self.sessions.get_snapshot(session_id)
        next_number = self.stream_counters.get(session_id, 0) + 1
        self.stream_counters[session_id] = next_number
        stream_id = f"{session_id}:stream:{next_number}"
        task = asyncio.create_task(
            self.run_branch_turn(session_id, stream_id, text, snapshot.current_epoch)
        )
        self.stream_tasks[stream_id] = task
        self.session_streams.setdefault(session_id, set()).add(stream_id)
        self.arbiter.register_task(
            session_id, stream_id, task, Mode.PLAN, snapshot.current_epoch
        )
        return stream_id

    async def run_branch_turn(
        self, session_id: str, stream_id: str, input_text: str, epoch: int
    ) -> None:
        view_id = branch_view_id(session_id, stream_id)
        try:
            snapshot = await self.sessions.get_snapshot(session_id)
            if snapshot.current_epoch != epoch:
                return
            else:
                pass
            await self.backend.create_view(view_id, root_view_id(session_id))
            self.active_branch_views.setdefault(session_id, set()).add(view_id)
            sink = BranchStreamSink(self, session_id, view_id)
            await self.backend.generate(view_id, input_text, epoch, sink)
            final_snapshot = await self.sessions.get_snapshot(session_id)
            if final_snapshot.current_epoch == epoch:
                self.broadcast(
                    OutputEvent(
                        session_id=session_id,
                        kind=OutputEventKind.TURN_COMPLETED,
                        epoch=epoch,
                    )
                )
                await self.backend.flush_committed_block(
                    view_id, final_snapshot.state_version
                )
            else:
                logger.debug(
                    f"Branch {stream_id} finished on stale epoch {epoch}; not committing"
                )
        except asyncio.CancelledError:
            raise
        finally:
            self.active_branch_views.get(session_id, set()).discard(view_id)
            self.session_streams.get(session_id, set()).discard(stream_id)
            self.stream_tasks.pop(stream_id, None)
            self.arbiter.unregister_task(stream_id)

    async def confirm_action(self, session_id: str, action_id: str) -> CommitDecision:
        state = await self.sessions.get_snapshot(session_id)
        confirmed = await self.transactions.confirm(action_id, state.current_epoch)
        if not confirmed.accepted:
            return confirmed
        else:
            pass
        fresh_state = await self.sessions.get_snapshot(session_id)
        decision = await self.transactions.commit_and_dispatch(
            action_id,
            self.sessions,
            time.monotonic_ns(),
            self.validator_for(session_id),
        )
        txn = self.transactions.get(action_id)
        if decision.accepted and txn is not None:
            self.broadcast(
                OutputEvent(
                    session_id=session_id,
                    kind=OutputEventKind.ACTION_COMMITTED,
                    epoch=fresh_state.current_epoch,
                    action_id=action_id,
                    call_id=txn.call_id,
                    tool_name=txn.tool_name,
                    arguments_json=json.dumps(dict(txn.arguments)),
                    status=decision.status.value,
                )
            )
        else:
            pass
        return decision

    async def receive_tool_result(
        self, session_id: str, call_id: str, output: str, is_error: bool = False
    ) -> ActionTransaction:
        txn = await self.transactions.record_tool_result(call_id, output, is_error)
        await self.append_context_text(
            session_id, f"Tool result ({call_id}):\n{output}", f"result_{call_id}"
        )
        await self.emit_typed_event(
            self.stamped_event(
                session_id,
                EventKind.TOOL_RESULT,
                Priority.P1,
                {"action_id": txn.action_id, "call_id": call_id, "output": output},
            )
        )
        self.broadcast(
            OutputEvent(
                session_id=session_id,
                kind=OutputEventKind.TOOL_RESULT,
                epoch=txn.epoch,
                action_id=txn.action_id,
                call_id=call_id,
                text=output,
                status=txn.status.value,
            )
        )
        return txn

    async def record_verification(
        self, session_id: str, action_id: str, passed: bool, detail: str = ""
    ) -> ActionTransaction:
        txn = await self.transactions.record_verification(action_id, passed, detail)
        kind = (
            EventKind.VERIFICATION_PASSED if passed else EventKind.VERIFICATION_FAILED
        )
        await self.emit_typed_event(
            self.stamped_event(session_id, kind, Priority.P1, {"action_id": action_id})
        )
        self.broadcast(
            OutputEvent(
                session_id=session_id,
                kind=OutputEventKind.VERIFICATION,
                epoch=txn.epoch,
                action_id=action_id,
                status=txn.status.value,
                text=detail,
            )
        )
        return txn

    async def record_item(
        self, session_id: str, record: ItemRecord, previous_item_id: str | None = None
    ) -> SessionState:
        return await self.sessions.put_item(session_id, record, previous_item_id)

    async def delete_item(
        self, session_id: str, item_id: str
    ) -> tuple[SessionState, bool]:
        return await self.sessions.remove_item(session_id, item_id)

    async def truncate_item(
        self, session_id: str, item_id: str, audio_end_ms: float
    ) -> tuple[SessionState, bool]:
        return await self.sessions.truncate_item(session_id, item_id, audio_end_ms)

    async def wait_stream(self, stream_id: str) -> None:
        task = self.stream_tasks.get(stream_id)
        if task is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                logger.debug(f"Stream {stream_id} was cancelled")
        else:
            pass

    async def close_session(self, session_id: str) -> None:
        await self.arbiter.cancel_tasks(session_id=session_id)
        await self.arbiter.clear_session_work(session_id)
        await self.backend.close_session(session_id)
        self.active_branch_views.pop(session_id, None)
        self.session_streams.pop(session_id, None)
        self.subscribers.pop(session_id, None)
        self.session_validators.pop(session_id, None)
