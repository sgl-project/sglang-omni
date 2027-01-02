"""State kept for one long-lived pipeline connection.

Note (chenyang): These definitions could be hard to understand.

A stage is one segment of the pipeline that a unit passes through. Just as
we defined for Qwen3 Omni, thinker, talker, and the completion head are
stages. A stage receives a request, runs that request through its scheduler,
and routes the result to the next stage. When the session starts, the
coordinator picks one fixed worker for each stage and stores those owners on
the session. After that, every unit of the session runs only on those
workers.

A session is one long-lived connection. A session ID identifies it. State
stays across the many short requests/units of that connection, so a later
unit reuses what earlier units left behind: perception state, AR state such as
the KV cache and token history, and encoder or codec state. When a unit
finishes, that unit's own resources are released. The session state stays.
Closing the session releases that state and returns the session's capacity.

An operation is one action sent for a session: open, append, fragment,
close, control or read. append is the unit above, and it follows the stages
from one to the next. open, fragment, close, control and read each target
one stage. open visits the stages from upstream to downstream and creates
that stage's session state. close visits them from downstream to upstream
and releases the state. control delivers an event such as an interrupt to
the stage's hooks; a preempting control cancels the session's in-flight
appends as soon as it arrives, and the appends queued behind it still run.
read attaches to the session on arrival and stays open until the close
answers it: the chunks the hooks emit outside an append stream on it. A
chunk over the session's max_chunk_bytes reaches the first stage as
fragments followed by the append of the last one: the stage holds the
fragments, restores the chunk for that append and hands the restored chunk
to the stages after it. On one stage, all other operations share one
arrival order.

A cursor is one stage's record of the operations that have arrived for one
session. It keeps them in arrival order, and it keeps the place that may
start next. Each stage has its own cursor for that session. An operation
that enters the inbox takes the next place. The stage runs it only when
that place is due. Chunks emitted during an append go back to the caller on
that append; chunks emitted at any other time go back on the session's read.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Protocol

from sglang_omni.admission import QueueFullError
from sglang_omni.profiler.duplex_events import (
    capture_session_stage_start,
    emit_session_stage_started,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    ResourceUsage,
    SessionIdentity,
    SessionOperation,
    SessionOperationKind,
    TimedChunk,
    find_session_operation,
    join_fragments,
)
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

DEFAULT_MAX_OPEN_SESSIONS = 64
DEFAULT_MAX_CONCURRENCY = 4
NODE_STAGE_MAX_OPEN_SESSIONS = 16
DEFAULT_MAX_STATE_BYTES_PER_SESSION = 1 << 30


class ChunkEmitter(Protocol):
    def __call__(self, chunk: TimedChunk) -> None: ...


class OperationRegistrar(Protocol):
    def __call__(self, message: IncomingMessage) -> bool: ...


class StageCompute(Protocol):
    def __call__(self, payload: StagePayload) -> StagePayload: ...


@dataclass(kw_only=True)
class SessionContext:
    session_identity: SessionIdentity
    cancelled: threading.Event
    emit: ChunkEmitter


class SessionHooks:
    """A stage's callbacks for one session: open, append, control, close, and usage."""

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        raise NotImplementedError

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        """Take the session's output stream for chunks emitted outside an append; a stage that emits only inside appends lets it pass."""

    def attach_output_error_handler(
        self, session_identity: SessionIdentity, fail: Callable[[BaseException], None]
    ) -> None:
        """Report a background producer failure on the session's output read."""

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        raise NotImplementedError

    def close(self, session_identity: SessionIdentity) -> None:
        raise NotImplementedError

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Handle a control event; a stage without control semantics lets it pass."""

    async def reply_admission(
        self, session_identity: SessionIdentity, event: TimedChunk
    ) -> None:
        """Apply a private reply-admission event outside ordinary session ordering."""
        raise NotImplementedError

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return ResourceUsage()

    def warm_up_serving_thread(self) -> None:
        """Build per-thread state, such as cuDNN convolution plans, on the scheduler thread before the stage reports ready."""


@dataclass(frozen=True, kw_only=True)
class SessionAppend:
    chunk: TimedChunk
    payload: StagePayload
    context: SessionContext


class BatchedSessionHooks(SessionHooks):
    """Hooks that run one unit of each ready session in one call.

    gather_window_ms is how long an idle stage waits for more appends when
    fewer sessions are ready than open; 0 runs with what is ready.
    gather_gap_ms ends that wait early once no further session has joined
    the appends worth batching for that long; 0 keeps the whole window.
    """

    gather_window_ms: float = 0.0
    gather_gap_ms: float = 0.0

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        """Run one unit for each of several distinct sessions, in order."""
        raise NotImplementedError

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        """Whether waiting for other sessions' appends can batch this one's work."""
        return True


@dataclass(kw_only=True)
class StageSession:
    is_open: bool = False
    output_read: StagePayload | None = None
    # note (luojiaxuan): the fragments held for the chunk the next append restores; all of one turn.
    fragments: list[TimedChunk] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def take_fragments(self, chunk: TimedChunk) -> list[TimedChunk]:
        """Release the held fragments, returning the ones chunk continues.

        The coordinator sends a chunk's fragments in a row and stops them
        once their turn is interrupted, and an interrupted turn sends no more
        input. So held fragments of another turn than chunk's are what an
        interrupt left of a chunk, and are dropped.
        """
        fragments = [
            fragment for fragment in self.fragments if fragment.turn == chunk.turn
        ]
        self.fragments = []
        return fragments


@dataclass(frozen=True, kw_only=True)
class OperationArrival:
    """Arrival position of one accepted operation inside its session."""

    session_identity: SessionIdentity
    operation: SessionOperationKind
    sequence: int


@dataclass(kw_only=True)
class SessionOperationCursor:
    """Arrival cursor for one session. An operation starts when its sequence is runnable."""

    next_sequence: int = 0
    runnable_sequence: int = 0
    completed_sequences: set[int] = field(default_factory=set)


class SessionInbox(queue.Queue[IncomingMessage]):
    def __init__(self, register: OperationRegistrar) -> None:
        super().__init__()
        self.register = register

    def put(
        self,
        message: IncomingMessage,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        if message.type == "new_request" and not self.register(message):
            return
        else:
            super().put(message, block, timeout)


class SessionScheduler(SimpleScheduler[StagePayload, StagePayload]):
    """Opt-in scheduler for persistent hooks, with bounded stage admission.

    batch_sessions=False hands batched hooks one session's append per call,
    still one call at a time and without a gather window.
    """

    def __init__(
        self,
        session_hooks: SessionHooks,
        *,
        compute_fn: StageCompute | None = None,
        max_open_sessions: int = DEFAULT_MAX_OPEN_SESSIONS,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        max_state_bytes_per_session: int = DEFAULT_MAX_STATE_BYTES_PER_SESSION,
        batch_sessions: bool = True,
    ) -> None:
        self.session_hooks = session_hooks
        self.request_compute = compute_fn
        self.max_open_sessions = max_open_sessions
        self.max_state_bytes_per_session = max_state_bytes_per_session
        self.open_sessions: dict[SessionIdentity, StageSession] = {}
        self.append_cancel_events: dict[str, threading.Event] = {}
        self.session_table_lock = threading.Lock()
        self.is_shutting_down = False
        self.arrivals_by_request_id: dict[str, OperationArrival] = {}
        self.cursors_by_session: dict[SessionIdentity, SessionOperationCursor] = {}
        self.operation_finished: threading.Condition = threading.Condition(
            self.session_table_lock
        )
        if isinstance(session_hooks, BatchedSessionHooks) and batch_sessions:
            # Note (Junnan Li): One hook call runs every session whose append is ready, so the batch replaces the concurrent workers.
            batch_compute_fn = self.compute_batch
            max_batch_size = max_open_sessions
            max_concurrency = 1
            gather_window_seconds = session_hooks.gather_window_ms / 1000
            gather_gap_seconds = session_hooks.gather_gap_ms / 1000
        elif isinstance(session_hooks, BatchedSessionHooks):
            # note (luojiaxuan): Batched hooks implement only append_batch, and their state assumes one call at a time.
            batch_compute_fn = self.compute_batch
            max_batch_size = 1
            max_concurrency = 1
            gather_window_seconds = 0.0
            gather_gap_seconds = 0.0
        else:
            batch_compute_fn = None
            max_batch_size = 1
            # note (Junnan Li): Each call runs one operation, so there is nothing to gather.
            gather_window_seconds = 0.0
            gather_gap_seconds = 0.0
        super().__init__(
            self.compute,
            batch_compute_fn=batch_compute_fn,
            max_batch_size=max_batch_size,
            max_concurrency=max_concurrency,
            abort_callback=self.cancel_operation,
            shutdown_callback=self.release_sessions_on_scheduler_stop,
        )
        self.inbox = SessionInbox(self.register_operation)
        self.gather_window_seconds = gather_window_seconds
        self.gather_gap_seconds = gather_gap_seconds
        self.can_exit_on_arrival_gap = 0 < gather_gap_seconds < gather_window_seconds
        # note (Junnan Li): Operations that arrived while the previous call ran are batched as they are; only a call that starts from an idle stage waits.
        self.is_backlogged = False
        self.batch_gathers_peers = True

    def warm_up_serving_thread(self) -> None:
        self.session_hooks.warm_up_serving_thread()

    async def apply_reply_admission(
        self, session_identity: SessionIdentity, event: TimedChunk
    ) -> None:
        with self.session_table_lock:
            session = self.open_sessions.get(session_identity)
            if session is None or not session.is_open:
                raise ValueError("unknown or stale session open index")
            else:
                pass
        await self.session_hooks.reply_admission(session_identity, event)

    def register_operation(self, message: IncomingMessage) -> bool:
        """Take the operation's place in its session's arrival order; returns whether it is queued to run.

        A read of an open session without a reader attaches instead of
        queueing: the session answers it when it closes.
        """
        try:
            session_operation = find_session_operation(message.data.request.metadata)
        except ValueError:
            # Note (Junnan Li): put() runs on the stage loop; compute reports the malformed operation.
            # TODO (chenyang): This error handling is a bit rough here.
            return True
        if session_operation is None:
            return True
        else:
            session_identity = session_operation.session_identity
            with self.session_table_lock:
                session = self.open_sessions.get(session_identity)
                if (
                    session_operation.operation == "read"
                    and session is not None
                    and session.output_read is None
                ):
                    session.output_read = message.data
                    return False
                else:
                    pass
                cursor = self.cursors_by_session.setdefault(
                    session_identity, SessionOperationCursor()
                )
                self.arrivals_by_request_id[message.request_id] = OperationArrival(
                    session_identity=session_identity,
                    operation=session_operation.operation,
                    sequence=cursor.next_sequence,
                )
                cursor.next_sequence += 1
                if session_operation.should_preempt:
                    for request_id, arrival in self.arrivals_by_request_id.items():
                        cancel_event = self.append_cancel_events.get(request_id)
                        if (
                            arrival.session_identity == session_identity
                            and cancel_event is not None
                        ):
                            cancel_event.set()
                        else:
                            pass
                else:
                    pass
            return True

    def finish_operation(self, request_id: str) -> None:
        with self.operation_finished:
            arrival = self.arrivals_by_request_id.pop(request_id, None)
            if arrival is None:
                return
            else:
                cursor = self.cursors_by_session.get(arrival.session_identity)
                if cursor is None:
                    return
                else:
                    # Note (Junnan Li): An aborted operation can finish before its predecessors ran.
                    cursor.completed_sequences.add(arrival.sequence)
                    while cursor.runnable_sequence in cursor.completed_sequences:
                        cursor.completed_sequences.discard(cursor.runnable_sequence)
                        cursor.runnable_sequence += 1
                    if cursor.runnable_sequence == cursor.next_sequence:
                        self.cursors_by_session.pop(arrival.session_identity)
                    else:
                        pass
                    self.operation_finished.notify_all()

    def consume_if_aborted(self, request_id: str) -> bool:
        aborted = super().consume_if_aborted(request_id)
        with self.session_table_lock:
            arrival = self.arrivals_by_request_id.get(request_id)
            is_close_operation = arrival is not None and arrival.operation == "close"
        if aborted and is_close_operation:
            # Note (Junnan Li): A timed-out close is request-aborted; skipping it would leak the state.
            return False
        elif aborted:
            self.finish_operation(request_id)
            return aborted
        else:
            return aborted

    def compute(self, payload: StagePayload) -> StagePayload:
        session_operation = find_session_operation(payload.request.metadata)
        if session_operation is None:
            if self.request_compute is None:
                raise ValueError("this stage has no compute_fn for ordinary requests")
            else:
                return self.request_compute(payload)
        else:
            session_identity = session_operation.session_identity
            try:
                with self.operation_finished:
                    # Note (Junnan Li): A request-level abort may already have consumed the arrival.
                    arrival = self.arrivals_by_request_id.get(payload.request_id)
                    if arrival is not None:
                        session_identity = arrival.session_identity
                        sequence = arrival.sequence
                        self.operation_finished.wait_for(
                            lambda: (
                                (
                                    cursor := self.cursors_by_session.get(
                                        session_identity
                                    )
                                )
                                is None
                                or cursor.runnable_sequence >= sequence
                            )
                        )
                    else:
                        session_identity = session_operation.session_identity
                return self.compute_session(payload, session_operation)
            finally:
                self.settle_operation(payload.request_id, session_identity)

    def settle_operation(
        self, request_id: str, session_identity: SessionIdentity
    ) -> None:
        # Note (Junnan Li): stop skips a session whose hook is running; it is closed here.
        with self.session_table_lock:
            session = (
                self.open_sessions.get(session_identity)
                if self.is_shutting_down
                else None
            )
        if session is not None:
            with session.lock:
                self.close_session(session_identity, session)
        else:
            pass
        self.finish_operation(request_id)

    def run_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        """Emit each operation's own result or error, so a failed unit fails only itself."""
        if self.batch_fn is None:
            super().run_batch(batch, loop)
            return
        else:
            pass
        batch = [
            message
            for index, message in enumerate(batch)
            if index == 0 or not self.consume_if_aborted(message.request_id)
        ]
        try:
            results = self.compute_batch([message.data for message in batch])
        finally:
            # note (ruoyu): A batch that was not held cost no window, so work queued behind it is not a backlog.
            self.is_backlogged = self.batch_gathers_peers and not self.inbox.empty()
        for message, result in zip(batch, results, strict=True):
            if self.consume_if_aborted(message.request_id):
                continue
            elif isinstance(result, Exception):
                self.emit_error(message.request_id, result, self.outbox)
            else:
                self.emit_result(message.request_id, result, self.outbox)

    def collect_batch(self, first_msg: IncomingMessage) -> list[IncomingMessage]:
        """Take every ready operation; from an idle stage, wait up to the hooks' gather window for more appends.

        The wait ends at the window, once the batch holds an append of every
        open session, or when an operation other than an append is in the
        batch. Under a configured gather gap it also ends once no further
        session has joined the appends worth batching for that gap. Messages
        keep their inbox order, so the cursor contract above is untouched.
        """
        batch = super().collect_batch(first_msg)
        if self.can_exit_on_arrival_gap:
            # note (Zheyuan Lin): The window only needs to know that some message gathers, but the gap needs the distinct sessions, so only this path gives up the short circuit.
            gathering_sessions = {
                session_identity
                for session_identity in (
                    self.gathering_session_identity(message) for message in batch
                )
                if session_identity is not None
            }
            self.batch_gathers_peers = bool(gathering_sessions)
        else:
            gathering_sessions = set()
            self.batch_gathers_peers = self.gather_window_seconds == 0 or any(
                self.gathers_peers(message) for message in batch
            )
        if self.gather_window_seconds == 0 or self.is_backlogged:
            return batch
        elif not self.batch_gathers_peers:
            return batch
        else:
            pass
        gather_start_seconds = time.monotonic()
        deadline = gather_start_seconds + self.gather_window_seconds
        # note (Zheyuan Lin): Messages already ready carry no arrival time of their own, so the gap runs from the window's start rather than from before it.
        last_gathering_arrival_seconds = gather_start_seconds
        while len(batch) < self.max_batch_size:
            with self.session_table_lock:
                arrivals = [
                    self.arrivals_by_request_id.get(message.request_id)
                    for message in batch
                ]
                open_session_count = len(self.open_sessions)
            if any(
                arrival is None or arrival.operation != "append" for arrival in arrivals
            ):
                break
            elif (
                len({arrival.session_identity for arrival in arrivals})
                >= open_session_count
            ):
                break
            else:
                pass
            if self.can_exit_on_arrival_gap and gathering_sessions:
                wait_until_seconds = min(
                    deadline,
                    last_gathering_arrival_seconds + self.gather_gap_seconds,
                )
            else:
                wait_until_seconds = deadline
            remaining = wait_until_seconds - time.monotonic()
            if remaining <= 0:
                break
            else:
                pass
            try:
                message = self.inbox.get(timeout=remaining)
            except queue.Empty:
                break
            if message.type == "new_request":
                batch.append(message)
                # note (Zheyuan Lin): gathering_session_identity takes the session table lock, so it cannot run inside the block that reads the open sessions.
                if self.can_exit_on_arrival_gap:
                    session_identity = self.gathering_session_identity(message)
                    if (
                        session_identity is not None
                        and session_identity not in gathering_sessions
                    ):
                        gathering_sessions.add(session_identity)
                        last_gathering_arrival_seconds = time.monotonic()
                    else:
                        pass
                else:
                    pass
            else:
                self.pending_messages.append(message)
        return batch

    def gathers_peers(self, message: IncomingMessage) -> bool:
        """Whether holding the batch for more appends can batch this message's work."""
        return self.gathering_session_identity(message) is not None

    def gathering_session_identity(
        self, message: IncomingMessage
    ) -> SessionIdentity | None:
        """The session of an append whose work more appends can batch, else None."""
        with self.session_table_lock:
            arrival = self.arrivals_by_request_id.get(message.request_id)
        if arrival is None or arrival.operation != "append":
            return None
        else:
            # note (ruoyu): An accepted append parsed this metadata in register_operation, so it cannot raise here.
            session_operation = find_session_operation(message.data.request.metadata)
            assert isinstance(self.session_hooks, BatchedSessionHooks)
            assert session_operation is not None and session_operation.chunk is not None
            if self.session_hooks.gathers_peers(message.data, session_operation.chunk):
                return arrival.session_identity
            else:
                return None

    def compute_batch(
        self, payloads: list[StagePayload]
    ) -> list[StagePayload | Exception]:
        """Run operations in arrival order per session, sharing hooks across sessions.

        Each round takes the first remaining operation of every session. The
        round's appends go to the hooks in one call; its opens, closes and
        ordinary requests run one at a time.
        """
        results: dict[str, StagePayload | Exception] = {}
        pending = list(payloads)
        while pending:
            # Note (Junnan Li): The inbox is FIFO and batches run one at a time, so earlier operations of a session finished before this batch or come earlier in it.
            round_sessions: set[SessionIdentity] = set()
            appends: list[tuple[StagePayload, SessionOperation]] = []
            alone: list[StagePayload] = []
            later: list[StagePayload] = []
            for payload in pending:
                with self.session_table_lock:
                    arrival = self.arrivals_by_request_id.get(payload.request_id)
                if arrival is None:
                    alone.append(payload)
                elif arrival.session_identity in round_sessions:
                    later.append(payload)
                else:
                    round_sessions.add(arrival.session_identity)
                    session_operation = SessionOperation.from_dict(
                        payload.request.metadata[SESSION_METADATA_KEY]
                    )
                    if session_operation.operation == "append":
                        appends.append((payload, session_operation))
                    else:
                        alone.append(payload)
            for payload in alone:
                try:
                    results[payload.request_id] = self.compute(payload)
                except Exception as exc:
                    results[payload.request_id] = exc
            if appends:
                results.update(self.compute_appends(appends))
            else:
                pass
            pending = later
        return [results[payload.request_id] for payload in payloads]

    def cancel_operation(self, request_id: str) -> None:
        with self.session_table_lock:
            cancel_event = self.append_cancel_events.get(request_id)
            if cancel_event is not None:
                cancel_event.set()
            else:
                pass

    def release_sessions_on_scheduler_stop(self) -> None:
        """Release every session still open when this stage's scheduler stops.

        Note (chenyang):

        release_sessions_on_scheduler_stop is used when a stage/scheduler stops.
        In this time, all the sessions that are still open should be closed.
        """
        with self.session_table_lock:
            self.is_shutting_down = True
            for cancel_event in self.append_cancel_events.values():
                cancel_event.set()
            open_sessions = list(self.open_sessions.items())
        errors: list[Exception] = []
        for session_identity, session in open_sessions:
            if session.lock.acquire(blocking=False):
                try:
                    self.close_session(session_identity, session)
                except Exception as exc:
                    errors.append(exc)
                finally:
                    session.lock.release()
            else:
                pass
        if errors:
            raise RuntimeError("session shutdown cleanup failed") from errors[0]
        else:
            pass

    def close_session(
        self, session_identity: SessionIdentity, session: StageSession
    ) -> None:
        """Release one session's state on this stage.

        Note (chenyang):

        close_session is used when a session is closed. The other sessions
        on the stage/scheduler should not be affected.
        """
        if session.is_open:
            self.session_hooks.close(session_identity)
            session.is_open = False
        else:
            pass
        with self.session_table_lock:
            self.open_sessions.pop(session_identity, None)
            reader = session.output_read
            session.output_read = None
        if reader is not None:
            reader.data = {"closed": True}
            self.emit_result(reader.request_id, reader, self.outbox)
        else:
            pass

    def emit_output(self, session_identity: SessionIdentity, chunk: TimedChunk) -> None:
        """Stream a chunk emitted outside an append on the session's read, from any thread."""
        with self.session_table_lock:
            session = self.open_sessions.get(session_identity)
            reader = None if session is None else session.output_read
        if reader is None:
            raise RuntimeError("session has no output reader")
        else:
            self.outbox.put(
                OutgoingMessage(
                    request_id=reader.request_id,
                    type="stream",
                    data=chunk.to_dict(),
                    metadata={"modality": chunk.modality},
                )
            )

    def fail_output(
        self, session_identity: SessionIdentity, error: BaseException
    ) -> None:
        with self.session_table_lock:
            session = self.open_sessions.get(session_identity)
            reader = None if session is None else session.output_read
        if reader is not None:
            self.emit_error(reader.request_id, error, self.outbox)
        else:
            pass

    def check_usage(self, session_identity: SessionIdentity) -> None:
        """Fail only the session whose state outgrew its own budget.

        The check runs after the open or append that grew the state, so a
        session may exceed its budget by that one step before it fails; other
        sessions are not affected.
        """
        if (
            self.session_hooks.usage(session_identity).bytes
            > self.max_state_bytes_per_session
        ):
            raise QueueFullError()
        else:
            pass

    def open_session(
        self, session_identity: SessionIdentity, request: OmniRequest
    ) -> None:
        session = StageSession()
        session.lock.acquire()
        with self.session_table_lock:
            if self.is_shutting_down:
                session.lock.release()
                raise RuntimeError("session scheduler is stopping")
            elif session_identity in self.open_sessions:
                session.lock.release()
                raise ValueError("session already opened")
            elif len(self.open_sessions) >= self.max_open_sessions:
                session.lock.release()
                raise QueueFullError()
            else:
                self.open_sessions[session_identity] = session
        try:
            self.session_hooks.open(session_identity, request)
            session.is_open = True
            self.session_hooks.attach_output_error_handler(
                session_identity, partial(self.fail_output, session_identity)
            )
            self.session_hooks.attach_output_stream(
                session_identity, partial(self.emit_output, session_identity)
            )
            self.check_usage(session_identity)
            if self.is_shutting_down:
                raise RuntimeError("session scheduler is stopping")
            else:
                pass
        except BaseException:
            self.close_session(session_identity, session)
            raise
        finally:
            session.lock.release()

    def compute_session(
        self, payload: StagePayload, session_operation: SessionOperation
    ) -> StagePayload:
        session_identity = session_operation.session_identity
        operation = session_operation.operation
        if operation == "open":
            self.open_session(session_identity, payload.request)
            payload.data = {"opened": True}
            return payload
        else:
            with self.session_table_lock:
                session = self.open_sessions.get(session_identity)
            if session is None:
                if operation == "close":
                    payload.data = {"closed": True}
                    return payload
                else:
                    raise ValueError("unknown session open index")
            else:
                with session.lock:
                    if operation == "close":
                        self.close_session(session_identity, session)
                        payload.data = {"closed": True}
                        return payload
                    elif self.is_shutting_down:
                        raise RuntimeError("session scheduler is stopping")
                    elif operation == "read":
                        raise ValueError("session already has an output reader")
                    elif operation == "fragment":
                        fragment = session_operation.chunk
                        assert (
                            fragment is not None
                        ), "fragment operation carries no chunk"
                        session.fragments = [
                            *session.take_fragments(fragment),
                            fragment,
                        ]
                        payload.data = {"held": True}
                        return payload
                    elif operation == "control":
                        assert (
                            session_operation.chunk is not None
                        ), "control operation carries no event"
                        self.session_hooks.control(
                            session_identity, session_operation.chunk
                        )
                        payload.data = {"controlled": True}
                        return payload
                    else:
                        append = self.start_append(payload, session_operation, session)
                        try:
                            emit_session_stage_started(
                                request_id=payload.request_id,
                                session_identity=session_identity,
                                input_chunk=append.chunk,
                            )
                            updated_payload = self.session_hooks.append(
                                append.chunk, append.payload, append.context
                            )
                            self.check_usage(session_identity)
                            return updated_payload
                        except BaseException:
                            # note (Junnan Li): A later unit of this session may already be queued; closing keeps it off the state this unit left behind.
                            self.close_session(session_identity, session)
                            raise
                        finally:
                            with self.session_table_lock:
                                self.append_cancel_events.pop(payload.request_id, None)

    def start_append(
        self,
        payload: StagePayload,
        session_operation: SessionOperation,
        session: StageSession,
    ) -> SessionAppend:
        input_chunk = session_operation.chunk
        assert input_chunk is not None, "append operation carries no chunk"
        fragments = session.take_fragments(input_chunk)
        if fragments:
            input_chunk = join_fragments([*fragments, input_chunk])
            # note (luojiaxuan): the stages after this one read the append's chunk from the operation it carries.
            payload.request = replace(
                payload.request,
                metadata={
                    **payload.request.metadata,
                    SESSION_METADATA_KEY: replace(
                        session_operation, chunk=input_chunk
                    ).to_dict(),
                },
            )
        else:
            pass
        cancel_event = threading.Event()
        with self.session_table_lock:
            self.append_cancel_events[payload.request_id] = cancel_event
        if self.is_aborted(payload.request_id):
            cancel_event.set()
        else:
            pass

        def emit_chunk(chunk: TimedChunk) -> None:
            if not cancel_event.is_set():
                self.outbox.put(
                    OutgoingMessage(
                        request_id=payload.request_id,
                        type="stream",
                        data=chunk.to_dict(),
                        metadata={"modality": chunk.modality},
                    )
                )
            else:
                pass

        return SessionAppend(
            chunk=input_chunk,
            payload=payload,
            context=SessionContext(
                session_identity=session_operation.session_identity,
                cancelled=cancel_event,
                emit=emit_chunk,
            ),
        )

    def compute_appends(
        self, appends: list[tuple[StagePayload, SessionOperation]]
    ) -> dict[str, StagePayload | Exception]:
        """Run one unit of each of several distinct sessions in one hook call."""
        results: dict[str, StagePayload | Exception] = {}
        started: list[SessionAppend] = []
        started_sessions: list[StageSession] = []

        def fail(append: SessionAppend, session: StageSession, exc: Exception) -> None:
            # note (Junnan Li): A later unit of this session may already be queued; closing keeps it off the state this unit left behind.
            self.close_session(append.context.session_identity, session)
            results[append.payload.request_id] = exc

        try:
            with ExitStack() as held_locks:
                for payload, session_operation in appends:
                    with self.session_table_lock:
                        session = self.open_sessions.get(
                            session_operation.session_identity
                        )
                    if session is None:
                        results[payload.request_id] = ValueError(
                            "unknown session open index"
                        )
                    else:
                        held_locks.enter_context(session.lock)
                        if self.is_shutting_down:
                            results[payload.request_id] = RuntimeError(
                                "session scheduler is stopping"
                            )
                        else:
                            started.append(
                                self.start_append(payload, session_operation, session)
                            )
                            started_sessions.append(session)
                if started:
                    try:
                        batch_observation = capture_session_stage_start()
                        if batch_observation is not None:
                            run_id, batch_start_ns = batch_observation
                            for append in started:
                                emit_session_stage_started(
                                    request_id=append.payload.request_id,
                                    session_identity=append.context.session_identity,
                                    input_chunk=append.chunk,
                                    timestamp_ns=batch_start_ns,
                                    expected_run_id=run_id,
                                )
                        else:
                            pass
                        updated_payloads = self.session_hooks.append_batch(started)
                    except Exception as exc:
                        for append, session in zip(
                            started, started_sessions, strict=True
                        ):
                            fail(append, session, exc)
                    else:
                        for append, session, updated_payload in zip(
                            started, started_sessions, updated_payloads, strict=True
                        ):
                            try:
                                self.check_usage(append.context.session_identity)
                                results[append.payload.request_id] = updated_payload
                            except Exception as exc:
                                fail(append, session, exc)
                else:
                    pass
        except Exception as exc:
            for payload, _ in appends:
                results.setdefault(payload.request_id, exc)
        finally:
            with self.session_table_lock:
                for append in started:
                    self.append_cancel_events.pop(append.payload.request_id, None)
            for payload, session_operation in appends:
                self.settle_operation(
                    payload.request_id, session_operation.session_identity
                )
        return results
