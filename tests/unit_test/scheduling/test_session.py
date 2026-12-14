# SPDX-License-Identifier: Apache-2.0
"""Session value validation and stage state ownership without worker processes."""

import json
import queue
import threading
from array import array
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import msgpack
import pytest
import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    Req,
    ReqKvInfo,
    ScheduleBatch,
)
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams, MatchResult
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.admission import ContextExhaustedError, QueueFullError
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    MSGPACK_BIN32_HEADER_GROWTH,
    SESSION_METADATA_KEY,
    OutputChunk,
    ResourceUsage,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
    fragment_chunk,
    wire_size,
)
from sglang_omni.scheduling import omni_scheduler as omni_scheduler_module
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionBridge,
    ARSessionPreparation,
    BridgeSession,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)
from tests.unit_test.fixtures.ar_session import ar_session_scheduler
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import (
    compute_registered,
    operation_metadata,
)
from tests.unit_test.fixtures.tiny_speculative_session import run_tiny_engine


@dataclass
class RecordedState:
    session_id: str
    byte_count: int = 0


class Hooks(SessionHooks):
    def __init__(self, name: str, events: queue.Queue[tuple[object, ...]]) -> None:
        self.name = name
        self.events = events
        self.states: dict[SessionIdentity, RecordedState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.events.put(("open", self.name, session_identity.id))
        self.states[session_identity] = RecordedState(session_identity.id)

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity)
        self.events.put(("close", self.name, state.session_id))


def test_open_usage_failure_releases_state():

    class BrokenUsage(Hooks):
        def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
            raise RuntimeError("usage failed")

    events = queue.Queue()
    scheduler = SessionScheduler(BrokenUsage("source", events))
    request = OmniRequest(
        None, metadata=operation_metadata("open", SessionIdentity("one"))
    )
    with pytest.raises(RuntimeError, match="usage failed"):
        compute_registered(scheduler, StagePayload("one-open", request, {}))
    assert events.get_nowait()[0] == "open"
    assert events.get_nowait()[0] == "close"
    with pytest.raises(RuntimeError, match="usage failed"):
        compute_registered(scheduler, StagePayload("one-open-again", request, {}))


def test_state_budget_is_per_session():

    class SizedHooks(Hooks):
        def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
            self.states[session_identity] = RecordedState(
                session_identity.id, byte_count=2
            )

        def append(
            self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
        ) -> StagePayload:
            self.states[context.session_identity].byte_count += 1
            return payload

        def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
            return ResourceUsage(bytes=self.states[session_identity].byte_count)

    events = queue.Queue()
    scheduler = SessionScheduler(
        SizedHooks("source", events), max_state_bytes_per_session=3
    )

    def invoke(sid, operation):
        request = OmniRequest(
            None,
            metadata=operation_metadata(
                operation, SessionIdentity(sid), TimedChunk("audio", 0, 20, 0, b"x")
            ),
        )
        return compute_registered(scheduler, StagePayload(sid + operation, request, {}))

    invoke("one", "open")
    invoke("two", "open")
    invoke("one", "append")
    with pytest.raises(QueueFullError):
        invoke("one", "append")
    # note (Junnan Li): The failed session is released at once, so a unit queued behind it cannot run.
    with pytest.raises(ValueError, match="unknown session"):
        invoke("one", "append")
    # note (Junnan Li): Session two stays within its own budget while session one outgrows it.
    invoke("two", "append")
    scheduler.stop()
    closed = sorted(events.get_nowait()[2] for _ in range(events.qsize()))
    assert closed == ["one", "two"]


def operation_payload(
    request_id: str,
    operation: str,
    session_identity: SessionIdentity,
    chunk: TimedChunk | None = None,
    *,
    should_preempt: bool = False,
) -> StagePayload:
    metadata = operation_metadata(
        operation, session_identity, chunk, should_preempt=should_preempt
    )
    return StagePayload(request_id, OmniRequest(None, metadata=metadata), {})


def test_a_read_attaches_on_arrival_streams_emitted_chunks_and_is_answered_by_the_close():
    emitters = {}

    class EmittingHooks(Hooks):
        def attach_output_stream(self, session_identity: SessionIdentity, emit) -> None:
            emitters[session_identity] = emit

    scheduler = SessionScheduler(EmittingHooks("source", queue.Queue()))
    identity = SessionIdentity("one")
    chunk = control_chunk("speech.stopped")
    compute_registered(scheduler, operation_payload("open", "open", identity))
    with pytest.raises(RuntimeError, match="no output reader"):
        emitters[identity](chunk)
    read = operation_payload("read", "read", identity)
    scheduler.inbox.put(IncomingMessage("read", "new_request", read))
    assert scheduler.inbox.empty() and not scheduler.arrivals_by_request_id
    emitters[identity](chunk)
    streamed = scheduler.outbox.get_nowait()
    assert (streamed.request_id, streamed.type) == ("read", "stream")
    assert TimedChunk.from_dict(streamed.data) == chunk
    with pytest.raises(ValueError, match="already has an output reader"):
        compute_registered(scheduler, operation_payload("again", "read", identity))
    compute_registered(scheduler, operation_payload("close", "close", identity))
    answered = scheduler.outbox.get_nowait()
    assert (answered.request_id, answered.type) == ("read", "result")
    assert answered.data.data == {"closed": True}
    with pytest.raises(RuntimeError, match="no output reader"):
        emitters[identity](chunk)


def test_malformed_operation_fails_inside_the_request_boundary():

    scheduler = SessionScheduler(Hooks("source", queue.Queue()))
    worker = threading.Thread(target=scheduler.start)
    worker.start()
    try:
        request = OmniRequest(None, metadata={"omni_session": {"operation": "append"}})
        scheduler.inbox.put(
            IncomingMessage("bad", "new_request", StagePayload("bad", request, {}))
        )
        output = scheduler.outbox.get(timeout=5)
        assert output.request_id == "bad"
        assert output.type == "error"
        assert isinstance(output.data, ValueError)
        request = OmniRequest(
            None, metadata=operation_metadata("open", SessionIdentity("ok"))
        )
        scheduler.inbox.put(
            IncomingMessage("open", "new_request", StagePayload("open", request, {}))
        )
        assert scheduler.outbox.get(timeout=5).type == "result"
    finally:
        scheduler.stop()
        worker.join(timeout=5)


@pytest.mark.parametrize("configured", [False, True])
def test_ordinary_request_uses_handler_or_reports_scoped_error(configured):

    def compute(payload: StagePayload) -> StagePayload:
        payload.data = {"ordinary": True}
        return payload

    kwargs = {"compute_fn": compute} if configured else {}
    scheduler = SessionScheduler(Hooks("source", queue.Queue()), **kwargs)
    worker = threading.Thread(target=scheduler.start)
    worker.start()
    try:
        payload = StagePayload("ordinary", OmniRequest(None), {})
        scheduler.inbox.put(IncomingMessage("ordinary", "new_request", payload))
        output = scheduler.outbox.get(timeout=5)
        assert output.request_id == "ordinary"
        if configured:
            assert output.type == "result"
            assert output.data.data == {"ordinary": True}
        else:
            assert output.type == "error"
            assert isinstance(output.data, ValueError)
            assert "ordinary requests" in str(output.data)
        request = OmniRequest(
            None, metadata=operation_metadata("open", SessionIdentity("after-ordinary"))
        )
        scheduler.inbox.put(
            IncomingMessage("open", "new_request", StagePayload("open", request, {}))
        )
        assert scheduler.outbox.get(timeout=5).type == "result"
    finally:
        scheduler.stop()
        worker.join(timeout=5)
    assert not worker.is_alive()


@pytest.mark.parametrize("size", [255, 256, 65535, 65536])
def test_binary_chunk_wire_size_matches_msgpack(size, monkeypatch):

    chunk = TimedChunk("audio", 0, 80, 0, b"x" * size, format="pcm16")
    output = OutputChunk(
        SessionIdentity("session"),
        0,
        0,
        **{key: value for key, value in asdict(chunk).items() if key != "seq"},
    )
    pack = msgpack.packb
    values = [asdict(chunk), asdict(output)]
    expected = [len(pack(value, use_bin_type=True)) for value in values]
    encoded_payloads = []

    def record(value, **kwargs):
        encoded_payloads.append(len(value["payload"]))
        return pack(value, **kwargs)

    monkeypatch.setattr(msgpack, "packb", record)
    assert [wire_size(value) for value in values] == expected
    assert all(size == 0 for size in encoded_payloads)


class RecordingHooks(Hooks):
    """Records the chunk each append hands the hooks."""

    def __init__(self) -> None:
        super().__init__("source", queue.Queue())
        self.appended: list[TimedChunk] = []

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.appended.append(chunk)
        return payload


def unit(turn: int, size: int) -> TimedChunk:
    return TimedChunk(
        "control",
        0,
        0,
        0,
        {"pcm": bytes(range(256)) * (size // 256), "carried_turns": []},
        format="unit",
        turn=turn,
    )


def run_operation(
    scheduler: SessionScheduler, operation: str, chunk: TimedChunk | None = None
) -> StagePayload:
    request_id = f"{operation}-{chunk.seq if chunk is not None else 0}"
    request = OmniRequest(
        None, metadata=operation_metadata(operation, SessionIdentity("one"), chunk)
    )
    return compute_registered(scheduler, StagePayload(request_id, request, {}))


def test_a_chunk_splits_into_fragments_within_max_chunk_bytes():
    chunk = unit(1, 10_000)
    fragments = list(fragment_chunk(chunk, 7, 1024))
    assert [fragment.seq for fragment, _ in fragments] == list(
        range(7, 7 + len(fragments))
    )
    assert [continues for _, continues in fragments] == [True] * (
        len(fragments) - 1
    ) + [False]
    assert all(wire_size(fragment.to_dict()) <= 1024 for fragment, _ in fragments)
    assert {fragment.turn for fragment, _ in fragments} == {1}
    assert b"".join(fragment.payload for fragment, _ in fragments) == msgpack.packb(
        chunk.to_dict(), use_bin_type=True
    )


def test_a_limit_with_no_room_past_the_fragment_envelope_fails():
    """A limit no larger than a fragment's envelope split the chunk into empty fragments forever."""
    chunk = unit(1, 10_000)
    envelope_bytes = (
        wire_size(replace(chunk, seq=7, payload=b"").to_dict())
        + MSGPACK_BIN32_HEADER_GROWTH
    )
    with pytest.raises(ValueError, match="no room for a fragment's payload"):
        next(fragment_chunk(chunk, 7, envelope_bytes))
    fragment, _ = next(fragment_chunk(chunk, 7, envelope_bytes + 1))
    assert len(fragment.payload) == 1


def test_the_first_stage_restores_a_chunk_from_its_fragments_for_the_append():
    hooks = RecordingHooks()
    scheduler = SessionScheduler(hooks)
    run_operation(scheduler, "open")
    chunk = unit(1, 10_000)
    *leading, (last, _) = fragment_chunk(chunk, 0, 1024)
    for fragment, _ in leading:
        run_operation(scheduler, "fragment", fragment)
    assert hooks.appended == []
    result = run_operation(scheduler, "append", last)
    restored = replace(chunk, seq=last.seq)
    assert hooks.appended == [restored]
    # note (luojiaxuan): the stages after this one read the restored chunk from the operation the append carries.
    carried = SessionOperation.from_dict(result.request.metadata[SESSION_METADATA_KEY])
    assert carried.chunk == restored
    small = replace(unit(2, 256), seq=last.seq + 1)
    run_operation(scheduler, "append", small)
    assert hooks.appended[-1] == small


def test_fragments_an_interrupt_cut_short_give_way_to_the_next_turn():
    hooks = RecordingHooks()
    scheduler = SessionScheduler(hooks)
    run_operation(scheduler, "open")
    cut, _ = next(fragment_chunk(unit(1, 10_000), 0, 1024))
    run_operation(scheduler, "fragment", cut)
    plain = replace(unit(2, 256), seq=1)
    run_operation(scheduler, "append", plain)
    assert hooks.appended == [plain]
    run_operation(scheduler, "fragment", replace(cut, seq=2))
    chunk = unit(3, 10_000)
    *leading, (last, _) = fragment_chunk(chunk, 3, 1024)
    for fragment, _ in leading:
        run_operation(scheduler, "fragment", fragment)
    run_operation(scheduler, "append", last)
    assert hooks.appended[-1] == replace(chunk, seq=last.seq)


class BlockingHooks(Hooks):
    def __init__(self) -> None:
        super().__init__("source", queue.Queue())
        self.entered = threading.Event()
        self.release = threading.Event()

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        self.events.put(("append", payload.request_id))
        if payload.request_id == "first":
            self.entered.set()
            self.release.wait(5)
        return payload


def session_stage_payload(
    request_id: str, operation: Literal["open", "append", "close"]
) -> StagePayload:
    return StagePayload(
        request_id,
        OmniRequest(
            None,
            metadata=operation_metadata(
                operation,
                SessionIdentity("session"),
                TimedChunk("audio", 0, 20, 0, b"x"),
            ),
        ),
        {},
    )


def test_session_operations_run_in_arrival_order_even_when_one_is_aborted():
    hooks = BlockingHooks()
    scheduler = SessionScheduler(hooks, max_concurrency=3)
    compute_registered(scheduler, session_stage_payload("open", "open"))
    payloads = [
        session_stage_payload(request_id, "append")
        for request_id in ("first", "second", "third")
    ]
    for payload in payloads:
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
    messages = [scheduler.inbox.get_nowait() for _ in payloads]
    threads = [threading.Thread(target=scheduler.compute, args=(messages[0].data,))]
    threads[0].start()
    assert hooks.entered.wait(5)
    scheduler.abort("second")
    assert scheduler.consume_if_aborted("second")
    threads.append(threading.Thread(target=scheduler.compute, args=(messages[2].data,)))
    threads[1].start()
    threads[1].join(0.2)
    assert threads[1].is_alive(), "third operation ran before the first finished"
    hooks.release.set()
    for thread in threads:
        thread.join(5)
    assert not any(thread.is_alive() for thread in threads)
    order = []
    while not hooks.events.empty():
        event = hooks.events.get_nowait()
        if event[0] == "append":
            order.append(event[1])
    assert order == ["first", "third"]
    assert not scheduler.cursors_by_session and not scheduler.arrivals_by_request_id


def test_later_operation_does_not_start_before_the_session_lock() -> None:
    hooks = BlockingHooks()
    scheduler = SessionScheduler(hooks, max_concurrency=3)
    started: list[tuple[str, Literal["open", "append", "close"]]] = []
    compute_session = scheduler.compute_session

    def record_compute_session(
        payload: StagePayload, session_operation: SessionOperation
    ) -> StagePayload:
        started.append((payload.request_id, session_operation.operation))
        return compute_session(payload, session_operation)

    scheduler.compute_session = record_compute_session
    compute_registered(scheduler, session_stage_payload("open", "open"))
    payloads = [
        session_stage_payload(request_id, "append")
        for request_id in ("first", "second", "third")
    ]
    for payload in payloads:
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
    messages = [scheduler.inbox.get_nowait() for _ in payloads]
    first = threading.Thread(target=scheduler.compute, args=(messages[0].data,))
    first.start()
    assert hooks.entered.wait(5)
    scheduler.abort("second")
    assert scheduler.consume_if_aborted("second")
    third = threading.Thread(target=scheduler.compute, args=(messages[2].data,))
    third.start()
    third.join(0.2)
    assert started == [("open", "open"), ("first", "append")]
    hooks.release.set()
    for thread in (first, third):
        thread.join(5)
    assert started == [("open", "open"), ("first", "append"), ("third", "append")]


class PreemptibleHooks(Hooks):
    """An append that runs until its cancel event is set; controls are recorded."""

    def __init__(self) -> None:
        super().__init__("source", queue.Queue())
        self.entered = threading.Event()

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        self.entered.set()
        was_cancelled = context.cancelled.wait(5)
        self.events.put(("append", payload.request_id, was_cancelled))
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        self.events.put(("control", session_identity.id, event.payload["type"]))


def control_stage_payload(request_id: str, *, should_preempt: bool) -> StagePayload:
    return operation_payload(
        request_id,
        "control",
        SessionIdentity("session"),
        control_chunk("interrupt", turn=1),
        should_preempt=should_preempt,
    )


def start_compute(
    scheduler: SessionScheduler, payload: StagePayload
) -> threading.Thread:
    """Register one operation and compute it on its own thread."""
    scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
    thread = threading.Thread(
        target=scheduler.compute, args=(scheduler.inbox.get_nowait().data,)
    )
    thread.start()
    return thread


def test_control_reaches_the_hooks_in_arrival_order_and_preempt_cancels_the_in_flight_append():
    hooks = PreemptibleHooks()
    scheduler = SessionScheduler(hooks, max_concurrency=2)
    compute_registered(scheduler, session_stage_payload("open", "open"))
    unit = start_compute(scheduler, session_stage_payload("unit", "append"))
    assert hooks.entered.wait(5)
    stop = start_compute(scheduler, control_stage_payload("stop", should_preempt=True))
    for thread in (unit, stop):
        thread.join(5)
    assert not any(thread.is_alive() for thread in (unit, stop))
    recorded = [hooks.events.get_nowait() for _ in range(hooks.events.qsize())]
    assert recorded[1:] == [
        ("append", "unit", True),
        ("control", "session", "interrupt"),
    ]
    assert not scheduler.append_cancel_events
    quiet = compute_registered(
        scheduler, control_stage_payload("quiet", should_preempt=False)
    )
    assert quiet.data == {"controlled": True}
    assert hooks.events.get_nowait() == ("control", "session", "interrupt")


def test_close_runs_after_its_request_is_aborted():

    events = queue.Queue()
    scheduler = SessionScheduler(Hooks("source", events))

    def message(rid, operation):
        request = OmniRequest(
            None, metadata=operation_metadata(operation, SessionIdentity("s"))
        )
        return IncomingMessage(rid, "new_request", StagePayload(rid, request, {}))

    scheduler.inbox.put(message("open", "open"))
    scheduler.inbox.put(message("late", "close"))
    scheduler.abort("late")
    worker = threading.Thread(target=scheduler.start)
    worker.start()
    try:
        assert events.get(timeout=5)[0] == "open"
        assert events.get(timeout=5)[0] == "close"
    finally:
        scheduler.stop()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert not scheduler.open_sessions and not scheduler.arrivals_by_request_id


def test_operation_finished_by_abort_before_running_does_not_wait():

    class AppendHooks(Hooks):
        def append(
            self,
            chunk: TimedChunk,
            payload: StagePayload,
            context: SessionContext,
        ) -> StagePayload:
            state = self.states[context.session_identity]
            self.events.put(("append", self.name, state.session_id))
            return payload

    events = queue.Queue()
    scheduler = SessionScheduler(AppendHooks("source", events), max_concurrency=2)

    compute_registered(scheduler, session_stage_payload("open", "open"))
    payload = session_stage_payload("late", "append")
    scheduler.inbox.put(IncomingMessage("late", "new_request", payload))
    message = scheduler.inbox.get_nowait()
    # Note (Junnan Li): A request-level abort consumed the ticket first; the command still runs.
    scheduler.abort("late")
    assert scheduler.consume_if_aborted("late")
    errors = []

    def run():
        try:
            scheduler.compute(message.data)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), "command waited for a number that was already served"
    assert not errors, errors
    seen = []
    while not events.empty():
        seen.append(events.get_nowait()[0])
    assert seen == ["open", "append"]
    assert not scheduler.cursors_by_session and not scheduler.arrivals_by_request_id


def test_context_exhaustion_releases_append_unit() -> None:
    request_id = "append-1"
    identity = SessionIdentity("session-1")
    request = SimpleNamespace(
        rid=request_id,
        origin_input_ids=[1] * 8191,
        origin_input_ids_unpadded=[1] * 8191,
        sampling_params=SimpleNamespace(max_new_tokens=1),
    )
    unit = SessionUnit(
        request_id=request_id,
        session_identity=identity,
        stages=("thinker",),
        chunk=TimedChunk("audio", 0, 1000, 0, b""),
        session_request=request,
    )
    scheduler = Mock(spec=OmniScheduler)
    scheduler.enable_overlap = False
    scheduler.scheduler_thread_id = None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.deferred_request_payloads = {}
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.pending_stream_ingress = {}
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.early_request_builds = False
    scheduler.waiting_queue = []
    scheduler.mark_running_request_aborted.return_value = False
    scheduler.mark_request_finished_immediately.return_value = []
    scheduler.init_req_max_new_tokens = Mock()
    scheduler.max_req_input_len = 8190
    scheduler.model_config = SimpleNamespace(context_len=8192)
    scheduler.active_session_unit = MethodType(
        OmniScheduler.active_session_unit, scheduler
    )
    scheduler.normalize_req_token_arrays = OmniScheduler.normalize_req_token_arrays
    scheduler.prepare_request_limits = MethodType(
        OmniScheduler.prepare_request_limits, scheduler
    )
    scheduler.abort = MethodType(OmniScheduler.abort, scheduler)
    scheduler.session_controller = Mock()
    bridge = ARSessionBridge(scheduler, Mock())
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity, unit=unit)
    bridge.units_by_request_id[request_id] = unit
    bridge.create_session_request = Mock()
    bridge.check_session_capacity = Mock(return_value=None)
    scheduler.session_bridge = bridge

    OmniScheduler.enqueue_built_request(
        scheduler,
        SimpleNamespace(request_id=request_id),
        False,
        SimpleNamespace(req=request, enforce_request_limits=True),
    )

    error = scheduler.emit_request_error.call_args.args[1]
    assert isinstance(error, ContextExhaustedError)
    assert str(error).startswith("context_exhausted:")
    assert "8192" in str(error)
    assert not bridge.units_by_request_id
    assert bridge.sessions[identity.id].unit is None
    scheduler.session_controller.get.return_value.abort_req.assert_called_once()


def speculative_admission_scheduler(
    enable_plain_fallback: bool = False,
) -> OmniScheduler[SGLangARRequestData]:
    """An AR scheduler with a DFlash draft and an 8191-token request limit."""
    scheduler = ar_session_scheduler()
    scheduler._pending_chunked_abort_req = (
        None  # noqa: leading-underscore  # upstream scheduler contract
    )
    scheduler.prompt_cache_epoch = 0
    scheduler.max_queued_requests = None
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.sliding_window_size = None
    scheduler.chunked_prefill_size = None
    scheduler.max_new_tokens_limit = None
    scheduler.max_req_len = 8191
    scheduler.max_req_input_len = 8190
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 16384
    scheduler.model_config = SimpleNamespace(context_len=8192, vocab_size=128)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.draft_algorithm = SpeculativeAlgorithm.DFLASH
    scheduler.enable_plain_fallback = enable_plain_fallback
    scheduler.model_runner = SimpleNamespace(
        speculative_verifies_repetition_penalty=False,
        speculative_ignores_request_seed=False,
    )
    kv_pool = MHATokenToKVPool(16384, 1, torch.float32, 1, 4, 1, "cpu", False)
    scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        16384, torch.float32, "cpu", kv_pool, False
    )
    scheduler.req_to_token_pool = SimpleNamespace(free_slots=[0, 1, 2, 3])
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.tree_cache = SimpleNamespace(
        session_records=lambda: {},
        evictable_size=lambda: 0,
        supports_prefix_sharing=lambda: True,
        window_checkpoint_interval=lambda: 0,
    )
    scheduler.session_controller = Mock()
    scheduler.session_bridge = None
    return scheduler


@pytest.mark.parametrize(
    ("input_length", "requested_new_tokens", "expected_new_tokens"),
    [
        (7700, 2048, 476),
        (8173, 2048, 3),
        (8174, 2048, None),
    ],
)
def test_speculative_session_append_clamps_by_reserve_and_exhausts_context(
    monkeypatch: pytest.MonkeyPatch,
    input_length: int,
    requested_new_tokens: int,
    expected_new_tokens: int | None,
) -> None:
    """Speculative session appends clamp max_new_tokens by the draft reserve and emit ContextExhaustedError once input plus reserve no longer fits."""
    monkeypatch.setattr(omni_scheduler_module, "get_decode_reserve", lambda: 16)
    request_id = "append-spec"
    identity = SessionIdentity("session-spec")
    sampling_params = SamplingParams(
        temperature=0.0,
        max_new_tokens=requested_new_tokens,
        min_new_tokens=0,
    )
    request = Req(
        rid=request_id,
        origin_input_text="",
        origin_input_ids=[1] * input_length,
        sampling_params=sampling_params,
        vocab_size=128,
    )
    request.tokenizer = None
    unit = SessionUnit(
        request_id=request_id,
        session_identity=identity,
        stages=("thinker",),
        chunk=TimedChunk("audio", 0, 1000, 0, b""),
        session_request=request,
    )
    scheduler = speculative_admission_scheduler()
    bridge = ARSessionBridge(scheduler, Mock(), speculative_reserve_tokens=16)
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity, unit=unit)
    bridge.units_by_request_id[request_id] = unit
    bridge.create_session_request = Mock()
    scheduler.session_bridge = bridge

    req_data = SGLangARRequestData(
        req=request,
        enforce_request_limits=True,
        max_new_tokens=requested_new_tokens,
    )
    with get_context().override_server_args():
        OmniScheduler.enqueue_built_request(
            scheduler,
            StagePayload(request_id, OmniRequest(None), {}),
            False,
            req_data,
        )

    if expected_new_tokens is None:
        assert not scheduler.waiting_queue
        output = scheduler.outbox.get_nowait()
        assert output.type == "error"
        assert isinstance(output.data, ContextExhaustedError)
        assert str(output.data).startswith("context_exhausted:")
        assert "limit 8174" in str(output.data)
        assert not bridge.units_by_request_id
        assert bridge.sessions[identity.id].unit is None
        scheduler.session_controller.get.return_value.abort_req.assert_called_once()
    else:
        assert scheduler.outbox.empty()
        assert list(scheduler.waiting_queue) == [request]
        assert request.sampling_params.max_new_tokens == expected_new_tokens
        assert req_data.max_new_tokens == expected_new_tokens
        assert unit.is_enqueued is True


@pytest.mark.parametrize(
    ("enable_plain_fallback", "input_length", "expected_new_tokens"),
    [(False, 7700, 476), (True, 7700, 492), (False, 8174, None)],
)
def test_speculative_request_outside_a_session_leaves_the_draft_reserve(
    monkeypatch: pytest.MonkeyPatch,
    enable_plain_fallback: bool,
    input_length: int,
    expected_new_tokens: int | None,
) -> None:
    """A request outside a session gets a budget that leaves the draft reserve, unless plain fallback takes it."""
    monkeypatch.setattr(omni_scheduler_module, "get_decode_reserve", lambda: 16)
    scheduler = speculative_admission_scheduler(enable_plain_fallback)
    request = Req(
        rid="spec-request",
        origin_input_text="",
        origin_input_ids=[1] * input_length,
        sampling_params=SamplingParams(
            temperature=0.0, max_new_tokens=1_000_000, min_new_tokens=0
        ),
        vocab_size=128,
    )
    request.tokenizer = None
    req_data = SGLangARRequestData(
        req=request, enforce_request_limits=True, max_new_tokens=1_000_000
    )

    with get_context().override_server_args():
        OmniScheduler.enqueue_built_request(
            scheduler,
            StagePayload("spec-request", OmniRequest(None), {}),
            False,
            req_data,
        )

    if expected_new_tokens is None:
        assert not scheduler.waiting_queue
        output = scheduler.outbox.get_nowait()
        assert output.type == "error"
        assert "exceeds the maximum allowed length (8173 tokens)" in str(output.data)
    else:
        assert scheduler.outbox.empty()
        assert list(scheduler.waiting_queue) == [request]
        assert request.sampling_params.max_new_tokens == expected_new_tokens


@pytest.mark.parametrize(
    "ending",
    [
        "complete",
        "batch_error",
        "terminal_error",
        "abort",
        "abort_waiter",
        "late_waiter",
        "close",
        "queue_full",
    ],
)
def test_continuation_resolves_deferred_append(ending: str) -> None:
    """A failed continuation silently dropped the next append after answering the first."""
    scheduler = ar_session_scheduler()
    scheduler.request_build_executor = None
    scheduler.max_running_requests = 1
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
    identity = SessionIdentity("continuation")
    adapter = Mock(spec=ARSessionAdapter)
    adapter.prepare_unit.return_value = ARSessionPreparation()
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity)
    chunk = TimedChunk("audio", 0, 80, 0, b"pcm")
    operation = SessionOperation("append", identity, ("thinker", "talker"), chunk)
    first = StagePayload(
        "first",
        OmniRequest(None, metadata={SESSION_METADATA_KEY: operation.to_dict()}),
        {},
    )
    adapter.early_result.return_value = first
    assert scheduler.route_session_input(first)
    request = Req(
        rid="first",
        origin_input_text="",
        origin_input_ids=[1],
        sampling_params=SamplingParams(max_new_tokens=1),
        vocab_size=128,
    )
    request_data = SGLangARRequestData(req=request, stage_payload=first)
    request.omni_data = request_data
    request._omni_terminal_claimed = (
        False  # noqa: leading-underscore  # scheduler request state
    )
    unit = bridge.units_by_request_id["first"]
    unit.session_request = request
    unit.is_enqueued = True
    batch = ScheduleBatch(reqs=[request], forward_mode=ForwardMode.DECODE)
    scheduler.running_batch = batch
    scheduler.emit_stream_output(
        SchedulerOutput([SchedulerRequest("first", data=request_data)], batch),
        ModelRunnerOutput(outputs={"first": RequestOutput("first")}),
    )
    message = scheduler.outbox.get_nowait()
    assert (message.type, message.data) == ("result", first)
    waiting = operation_payload("waiting", "append", identity, replace(chunk, seq=1))
    error = RuntimeError("continuation failed")
    if ending == "queue_full":
        scheduler.max_queued_requests = 1
        scheduler.backlogged_request_build_payloads.append(
            replace(waiting, request_id="other")
        )
        rejected = replace(waiting, request_id="rejected")
        scheduler.process_input_requests([rejected])
        message = scheduler.outbox.get_nowait()
        assert (message.request_id, message.type) == ("rejected", "error")
        assert isinstance(message.data, QueueFullError)
        assert unit.waiting_request_id is None
        assert bridge.sessions[identity.id].unit is unit
        scheduler.abort("other")
    else:
        pass
    if ending != "late_waiter":
        scheduler.process_input_requests([waiting])
        assert scheduler.queued_admission_count() == 1
        assert not scheduler.take_deferred_request_payloads()
    else:
        pass
    if ending in ("batch_error", "late_waiter"):
        scheduler.handle_batch_failure(batch, error)
    elif ending == "close":
        scheduler.process_input_requests(
            [operation_payload("close", "close", identity)]
        )
        closed = scheduler.outbox.get_nowait()
        assert (closed.request_id, closed.type, closed.data.data) == (
            "close",
            "result",
            {"closed": True},
        )
        assert "waiting" in scheduler.aborted_request_ids
        assert not bridge.sessions and not bridge.units_by_request_id
        assert not scheduler.take_deferred_request_payloads()
        assert scheduler.queued_admission_count() == 0
        assert scheduler.outbox.empty()
        return
    elif ending == "abort":
        scheduler.abort("first")
    else:
        if ending == "terminal_error":
            adapter.finish_continuation.side_effect = error
        elif ending == "abort_waiter":
            scheduler.abort("waiting")
            assert scheduler.queued_admission_count() == 0
            assert not scheduler.deferred_request_payloads
        else:
            pass
        request.finish_outside_step(FINISH_LENGTH(length=1))
        with get_context().override_server_args():
            scheduler.stream_output([request])
        adapter.finish_continuation.assert_called_once_with(request_data)
    if ending in ("complete", "queue_full"):
        assert scheduler.take_deferred_request_payloads() == [waiting]
        assert scheduler.route_session_input(waiting)
    else:
        assert not scheduler.deferred_request_payloads
        assert not scheduler.take_deferred_request_payloads()
        assert not bridge.units_by_request_id
        assert bridge.sessions[identity.id].unit is None
    if ending in ("batch_error", "terminal_error"):
        message = scheduler.outbox.get_nowait()
        assert (message.request_id, message.type, message.data) == (
            "waiting",
            "error",
            error,
        )
    else:
        pass
    assert scheduler.queued_admission_count() == 0
    assert not scheduler.dirty_deferred_request_ids
    if ending in ("batch_error", "terminal_error", "late_waiter"):
        later = replace(waiting, request_id="later")
        scheduler.process_input_requests([later])
        rejected = scheduler.outbox.get_nowait()
        assert (rejected.request_id, rejected.type) == ("later", "error")
        assert "continuation failed" in str(rejected.data)
        reopened = replace(identity, open_index=2)
        adapter.open.return_value = None
        scheduler.process_input_requests(
            [
                operation_payload("close", "close", identity),
                operation_payload("reopen", "open", reopened),
            ]
        )
        assert scheduler.outbox.get_nowait().data.data == {"closed": True}
        assert scheduler.outbox.get_nowait().data.data == {"opened": True}
        with pytest.raises(ValueError, match="stale"):
            scheduler.route_session_input(waiting)
        assert scheduler.route_session_input(
            operation_payload("fresh", "append", reopened, chunk)
        )
    else:
        pass
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("failure_stage", ["open", "prefill", "close_during_prefill"])
def test_failed_ar_open_releases_session_for_reopen(
    failure_stage: Literal["open", "prefill", "close_during_prefill"],
) -> None:
    """An opening failure left the session id and the only native slot occupied."""
    identity = SessionIdentity("session-1")
    scheduler = ar_session_scheduler()
    scheduler.max_running_requests = 1
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
    adapter = Mock(spec=ARSessionAdapter)
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    opening = operation_payload("open-1", "open", identity)
    opening_chunk = TimedChunk("audio", 0, 0, 0, b"")
    if failure_stage == "open":
        adapter.open.side_effect = ValueError("invalid prompt")
        with pytest.raises(ValueError, match="invalid prompt"):
            OmniScheduler.route_session_input(scheduler, opening)
        adapter.open.side_effect = None
    else:
        adapter.open.return_value = opening_chunk
        assert OmniScheduler.route_session_input(scheduler, opening)
        if failure_stage == "close_during_prefill":
            closing = operation_payload("close-1", "close", identity)
            assert not OmniScheduler.route_session_input(scheduler, closing)
            assert scheduler.outbox.get_nowait().data.data == {"closed": True}
        else:
            error = ValueError("prefill rejected")
            bridge.create_session_request = Mock(side_effect=error)
            OmniScheduler.enqueue_built_request(scheduler, opening, False, Mock())
            message = scheduler.outbox.get_nowait()
            assert (message.request_id, message.type, message.data) == (
                "open-1",
                "error",
                error,
            )
    adapter.close.assert_called_once_with(identity)
    scheduler.session_controller.close.assert_called_once()
    assert not bridge.units_by_request_id
    adapter.open.return_value = opening_chunk
    reopened = operation_payload("open-2", "open", replace(identity, open_index=2))
    assert OmniScheduler.route_session_input(scheduler, reopened)
    bridge.complete("open-2")
    assert bridge.sessions[identity.id].session_identity.open_index == 2


def test_an_ar_stage_holds_the_read_takes_a_control_and_answers_the_read_at_close():
    identity = SessionIdentity("session-1")
    scheduler = Mock(spec=OmniScheduler)
    scheduler.max_running_requests = 4
    scheduler.session_controller = Mock()
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
    scheduler.session_controller.get.return_value = None
    scheduler.tree_cache = SimpleNamespace(session_records=lambda: {})
    scheduler.outbox = queue.Queue()
    scheduler.aborted_request_ids = set()
    adapter = Mock()
    scheduler.session_bridge = ARSessionBridge(scheduler, adapter)
    event = control_chunk("interrupt")

    def route(request_id: str, operation: str, **fields) -> list[tuple[str, dict]]:
        payload = operation_payload(request_id, operation, identity, **fields)
        assert not OmniScheduler.route_session_input(scheduler, payload)
        answered = []
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            answered.append((message.request_id, message.data.data))
        return answered

    assert route("open", "open") == [("open", {"opened": True})]
    assert route("read", "read") == []
    assert route("control", "control", chunk=event) == [
        ("control", {"controlled": True})
    ]
    adapter.control.assert_called_once_with(identity, event)
    assert route("preempt", "control", chunk=event, should_preempt=True) == [
        ("preempt", {"controlled": True})
    ]
    assert route("close", "close") == [
        ("read", {"closed": True}),
        ("close", {"closed": True}),
    ]


@pytest.mark.parametrize("should_preempt", [False, True])
def test_ar_session_control_preserves_session(should_preempt: bool) -> None:
    identity = SessionIdentity("voicechat")
    event = TimedChunk("control", 0, 0, 0, {"responses": []}, format="tool_response")
    scheduler = Mock(spec=OmniScheduler)
    scheduler.aborted_request_ids = set()
    scheduler.outbox = queue.Queue()
    scheduler.session_controller = Mock()
    adapter = ARSessionAdapter()
    adapter.control = Mock(wraps=adapter.control)
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    session = BridgeSession(session_identity=identity)
    bridge.sessions[identity.id] = session
    bridge.accept(
        StagePayload("append", OmniRequest(None), {}),
        SessionOperation("append", identity, ("thinker",), event),
    )
    payload = StagePayload(
        "control",
        OmniRequest(
            None,
            metadata=operation_metadata(
                "control", identity, event, should_preempt=should_preempt
            ),
        ),
        {},
    )
    assert not OmniScheduler.route_session_input(scheduler, payload)
    assert scheduler.outbox.get_nowait().data.data == {"controlled": True}
    adapter.control.assert_called_once_with(identity, event)
    assert bridge.sessions[identity.id] is session
    assert (session.unit is None) == should_preempt
    assert scheduler.abort.call_count == int(should_preempt)
    for invalid_identity in (
        SessionIdentity("missing"),
        SessionIdentity(identity.id, 2),
    ):
        with pytest.raises(ValueError, match="unknown|stale"):
            bridge.apply_operation(
                payload,
                SessionOperation("control", invalid_identity, ("thinker",), event),
            )


def test_ar_bridge_binds_the_native_request_and_hands_an_aborted_unit_to_the_adapter() -> (
    None
):
    identity = SessionIdentity("native")
    adapter = ARSessionAdapter()
    adapter.bind_request = Mock()
    order: list[str] = []
    adapter.on_abort = Mock(side_effect=lambda identity, unit: order.append("model"))
    scheduler = Mock(max_req_len=100)
    scheduler.model_config.vocab_size = 100
    native = scheduler.session_controller.get.return_value
    native.session_id = identity.id
    native.turns = {}
    native.abort_req.side_effect = lambda: order.append("native")
    native_request = Mock(origin_input_ids=[10, 20, 30], to_finish=None)
    native.create_req.return_value = native_request
    bridge = ARSessionBridge(scheduler, adapter)
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity)
    payload = StagePayload("unit", OmniRequest(None), {})
    unit = bridge.accept(
        payload,
        SessionOperation(
            "append", identity, ("thinker",), TimedChunk("text", 0, 0, 0, {})
        ),
    )
    request = Req("unit", "", [30], SamplingParams(max_new_tokens=1), vocab_size=100)
    request.tokenizer = Mock()
    request_data = SGLangARRequestData(req=request)
    bridge.create_session_request(payload, request_data)
    assert request_data.req is native_request
    assert unit.native_offset == 2 and unit.prompt_length == 1
    adapter.bind_request.assert_called_once_with(identity, request_data, unit)
    bridge.release_append_unit("unit")
    adapter.on_abort.assert_called_once_with(identity, unit)
    assert order == ["model", "native"]
    assert bridge.sessions[identity.id].unit is None


def test_a_session_history_at_its_capacity_fills_the_request_row_exactly() -> None:
    """A session cuts its history two tokens before the request size check requires."""
    identity = SessionIdentity("native")
    adapter = ARSessionAdapter()
    adapter.bind_request = Mock()
    adapter.plan_history_cut = Mock(return_value=None)
    scheduler = Mock(max_req_len=100)
    scheduler.model_config.vocab_size = 100
    native = scheduler.session_controller.get.return_value
    native.session_id = identity.id
    native.turns = {}
    native.create_req.return_value = Mock(origin_input_ids=[10, 20, 30], to_finish=None)
    bridge = ARSessionBridge(scheduler, adapter)
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity)
    payload = StagePayload("unit", OmniRequest(None), {})
    bridge.accept(
        payload,
        SessionOperation(
            "append", identity, ("thinker",), TimedChunk("text", 0, 0, 0, {})
        ),
    )
    request = Req("unit", "", [30], SamplingParams(max_new_tokens=4), vocab_size=100)
    request.tokenizer = Mock()
    bridge.create_session_request(payload, SGLangARRequestData(req=request))
    history_capacity = adapter.plan_history_cut.call_args.args[3]

    size_check = SimpleNamespace(
        draft_worker=None,
        max_req_len=100,
        max_total_num_tokens=1024,
        page_size=1,
        token_to_kv_pool_allocator=None,
        model_config=SimpleNamespace(context_len=128),
    )
    with get_context().override_server_args():
        errors = [
            OmniScheduler.request_kv_capacity_error(
                size_check,
                Req(
                    "joined",
                    "",
                    [0] * (history_length + 1),
                    SamplingParams(max_new_tokens=4),
                    vocab_size=100,
                ),
            )
            for history_length in (history_capacity, history_capacity + 1)
        ]
    assert errors[0] is None
    assert errors[1] is not None


def test_session_kv_snapshot_reports_the_window_cursor_of_a_sliding_window_session(
    tmp_path: Path,
) -> None:
    """A completed unit's KV snapshot on a sliding-window session reports the window eviction cursor the session record holds, not 0."""
    identity = SessionIdentity("sliding-window")
    kv_pool = SWAKVPool(
        size=64,
        size_swa=32,
        page_size=1,
        dtype=torch.float32,
        head_num=1,
        head_dim=4,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = SWATokenToKVPoolAllocator(
        size=64,
        size_swa=32,
        page_size=1,
        dtype=torch.float32,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    record = ReqKvInfo(req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20)
    record.set_evicted_seqlen("swa", 12)
    scheduler = Mock()
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.tree_cache = SimpleNamespace(
        session_records=lambda: {identity.id: record},
        evictable_size=lambda: 0,
    )
    bridge = ARSessionBridge(scheduler, ARSessionAdapter())
    unit = SessionUnit(
        request_id="unit",
        session_identity=identity,
        stages=("thinker",),
        chunk=TimedChunk("audio", 0, 1000, 0, b""),
    )
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity, unit=unit)
    bridge.units_by_request_id["unit"] = unit
    event_dir = tmp_path / "events"
    recorder = get_recorder()
    recorder.stop(wait=True)
    recorder.start("session-kv-snapshot", str(event_dir), "thinker")
    try:
        bridge.complete("unit")
    finally:
        recorder.stop(wait=True)

    [snapshot] = [
        event["metadata"]
        for path in sorted(event_dir.glob("events_*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
        for event in [json.loads(line)]
        if event["event_name"] == "session_kv_snapshot"
    ]
    assert snapshot["session_logical_length"] == 20
    assert snapshot["session_swa_evicted_length"] == 12
    assert snapshot["session_window_kv_positions"] == 8


def test_drafts_run_only_while_no_unit_runs_and_any_input_stops_them() -> None:
    """A unit's result lets its session open one draft unit once no unit runs; a draft streams nothing and its output goes to the adapter, and any session's input cancels every running draft."""
    first, second = SessionIdentity("first"), SessionIdentity("second")
    adapter = ARSessionAdapter()
    adapter.result = Mock(return_value=StagePayload("sent", OmniRequest(None), {}))
    adapter.build_draft = Mock(
        side_effect=lambda identity, payload, chunk: SGLangARRequestData(
            req=Req(
                payload.request_id,
                "",
                array("q", [1]),
                SamplingParams(max_new_tokens=16),
                vocab_size=NATIVE_VOCAB_SIZE,
            )
        )
    )
    adapter.keep_draft = Mock()
    native_sessions = {
        identity.id: Session(0, identity.id, streaming=True)
        for identity in (first, second)
    }
    scheduler = Mock()
    scheduler.max_req_len = 1024
    scheduler.session_controller.get.side_effect = native_sessions.__getitem__
    bridge = ARSessionBridge(scheduler, adapter)
    for identity in (first, second):
        bridge.sessions[identity.id] = BridgeSession(session_identity=identity)

    def append(identity: SessionIdentity, input_seq: int) -> SessionUnit:
        return bridge.accept(
            StagePayload(f"{identity.id}-{input_seq}", OmniRequest(None), {}),
            SessionOperation(
                "append",
                identity,
                ("thinker",),
                TimedChunk("audio", input_seq * 1000, 1000, input_seq, b""),
            ),
        )

    def finish(
        unit: SessionUnit, request_data: SGLangARRequestData
    ) -> StagePayload | None:
        result = bridge.result(unit, request_data)
        bridge.complete(unit.request_id)
        return result

    first_unit = append(first, 0)
    second_unit = append(second, 0)
    assert (
        finish(first_unit, SGLangARRequestData(req=Mock()))
        is adapter.result.return_value
    )
    assert bridge.start_drafts() == []

    finish(second_unit, SGLangARRequestData(req=Mock()))
    [(_, first_draft_data), (_, second_draft_data)] = bridge.start_drafts()
    first_draft = bridge.sessions[first.id].unit
    second_draft = bridge.sessions[second.id].unit
    assert first_draft.is_draft and second_draft.is_draft
    adapter.stream = Mock(return_value=(TimedChunk("audio", 0, 1000, 0, b"draft"),))
    assert (
        list(
            bridge.stream_messages(
                first_draft.request_id, first_draft_data, output=Mock()
            )
        )
        == []
    )
    adapter.stream.assert_not_called()
    first_draft_data.output_ids = [7, 8]
    assert finish(first_draft, first_draft_data) is None

    append(first, 1)

    adapter.keep_draft.assert_called_once_with(first, [7, 8])
    assert bridge.sessions[second.id].unit is None


NATIVE_SESSION_ID = "native"
NATIVE_VOCAB_SIZE = 1000
FIRST_UNIT_IDS = [1, 2, 3]
FIRST_UNIT_OUTPUT_IDS = [4, 5, 6]
SECOND_UNIT_IDS = [10, 11]
SECOND_UNIT_OUTPUT_IDS = [20, 21, 22, 23]
THIRD_UNIT_IDS = [30, 31]
# The second unit's KV past its finish: committed one less than generated (the clock lag), one row over-allocated.
COMMITTED_PAST_PROMPT = 4
ALLOCATED_PAST_PROMPT = 5


def tokenized_unit(request_id: str, input_ids: list[int]) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=request_id,
        input_text=None,
        input_ids=array("q", input_ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=16),
        session_params=SessionParams(id=NATIVE_SESSION_ID),
        stream=False,
        logprob_start_len=-1,
        return_logprob=False,
        return_sampling_mask=False,
        lora_id=None,
        custom_logit_processor=None,
        require_reasoning=False,
        return_hidden_states=False,
        return_routed_experts=False,
        routed_experts_start_len=0,
        priority=None,
        routing_key=None,
        extra_key=None,
        cache_salt=None,
        http_worker_ipc=None,
        top_logprobs_num=0,
        token_ids_logprob=None,
    )


def finish_unit(session: Session, request: Req, output_ids: list[int]) -> None:
    """Generate output_ids on a native request and finish it as the scheduler does, the fill ids lagging the last token."""
    request.output_ids.extend(output_ids[:-1])
    request.refresh_fill_ids()
    request.output_ids.extend(output_ids[-1:])
    request.finished_len = len(request.output_ids)
    session.finish_req(request)


def spoken_native_session() -> tuple[Session, int]:
    """A streaming session after two finished units, with the second unit's prompt length."""
    session = Session(0, NATIVE_SESSION_ID, streaming=True)
    first = session.create_req(
        tokenized_unit("unit-0", FIRST_UNIT_IDS), None, NATIVE_VOCAB_SIZE
    )
    finish_unit(session, first, FIRST_UNIT_OUTPUT_IDS)
    second = session.create_req(
        tokenized_unit("unit-1", SECOND_UNIT_IDS), None, NATIVE_VOCAB_SIZE
    )
    prompt_length = len(second.origin_input_ids)
    finish_unit(session, second, SECOND_UNIT_OUTPUT_IDS)
    return session, prompt_length


def audio_span(start: int, end: int) -> EmbeddingSpan:
    """The retained span of a unit's audio placeholders at [start, end) of the native sequence."""
    return EmbeddingSpan(start=start, end=end, input_embeds=torch.zeros(end - start, 1))


# The retained spans of the two units' audio: the first unit's placeholders at [1, 3), the second's at [7, 8).
FIRST_UNIT_AUDIO_SPAN = audio_span(1, 3)
SECOND_UNIT_AUDIO_SPAN = audio_span(7, 8)


def rewinding_bridge(
    session: Session,
    record: ReqKvInfo,
    kept_token_count: int,
    embedding_spans: list[EmbeddingSpan],
) -> tuple[ARSessionBridge, SessionUnit, StagePayload]:
    """A bridge over the native session, its KV record and its retained spans, with an adapter that asks to keep kept_token_count tokens."""
    identity = SessionIdentity(NATIVE_SESSION_ID)
    adapter = ARSessionAdapter()
    adapter.prepare_unit = Mock(
        return_value=ARSessionPreparation(kept_token_count=kept_token_count)
    )
    scheduler = Mock()
    scheduler.session_controller.get.return_value = session
    scheduler.tree_cache.session_records.return_value = {identity.id: record}
    bridge = ARSessionBridge(scheduler, adapter)
    bridge.sessions[identity.id] = BridgeSession(
        session_identity=identity, embedding_spans=list(embedding_spans)
    )
    payload = StagePayload("unit", OmniRequest(None), {})
    unit = bridge.accept(
        payload,
        SessionOperation(
            "append", identity, ("thinker",), TimedChunk("audio", 2000, 1000, 2, b"")
        ),
    )
    return bridge, unit, payload


def rewound_third_unit(
    session: Session, record: ReqKvInfo
) -> tuple[Req, MatchResult, list[tuple[int, int]]]:
    """Append the third unit to the rewound native session and match its prefix on a streaming session over the record; returns the request, the match and the KV ranges the match freed."""
    third = session.create_req(
        tokenized_unit("unit-2", THIRD_UNIT_IDS), None, NATIVE_VOCAB_SIZE
    )
    third.refresh_fill_ids()
    freed: list[tuple[int, int]] = []
    streaming = StreamingSession(
        SimpleNamespace(
            page_size=1, free_kv_row=lambda kv, ranges: freed.extend(ranges)
        )
    )
    streaming.slots[NATIVE_SESSION_ID] = SessionSlot(kv=record)
    match = streaming.try_match_prefix(
        MatchPrefixParams(key=third.full_untruncated_fill_ids[:-1], req=third)
    )
    return third, match, freed


def running_draft_bridge(
    kept_token_count: int | None,
) -> tuple[ARSessionBridge, SessionUnit, StreamingSession, list[tuple[int, int]]]:
    """Run a draft on a real native session and its borrowed KV record, with allocation represented by a free-range recorder."""
    session, prompt_length = spoken_native_session()
    history_token_count = prompt_length + len(SECOND_UNIT_OUTPUT_IDS)
    record = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=history_token_count - 1,
        kv_allocated_len=history_token_count - 1,
    )
    freed: list[tuple[int, int]] = []
    cache = SimpleNamespace(
        page_size=1,
        free_kv_row=lambda kv, ranges: freed.extend(ranges),
        unlock=Mock(),
        req_to_token_pool=SimpleNamespace(free=Mock()),
        token_to_kv_pool_allocator=SimpleNamespace(storage=None, state_slots=None),
    )
    streaming = StreamingSession(cache)
    streaming.slots[NATIVE_SESSION_ID] = SessionSlot(kv=record)
    cache.release_session = streaming.release_session

    def release_request_kv_cache(request: Req) -> None:
        """Stand in for the scheduler's release: an aborted turn hands its record back and the row goes free."""
        if not streaming.try_cache_finished_req(request):
            cache.free_kv_row(
                request.kv,
                [(request.kv.cache_protected_len, request.kv.kv_allocated_len)],
            )
            request.kv.mark_kv_released()
        else:
            pass

    cache.session_records = lambda: {
        session_id: slot.kv for session_id, slot in streaming.slots.items()
    }
    draft = session.create_req(
        tokenized_unit("unit-1-draft", [40, 41]), None, NATIVE_VOCAB_SIZE
    )
    draft.refresh_fill_ids()
    streaming.try_match_prefix(
        MatchPrefixParams(key=draft.full_untruncated_fill_ids[:-1], req=draft)
    )
    draft.output_ids.extend(range(50, 57))
    draft.refresh_fill_ids()
    draft.output_ids.append(57)
    draft.skip_radix_cache_insert = True
    draft.omni_data = None
    record.set_row_len(len(draft.origin_input_ids) + len(draft.output_ids) - 1)
    adapter = ARSessionAdapter()
    adapter.prepare_unit = Mock(
        return_value=ARSessionPreparation(kept_token_count=kept_token_count)
    )
    scheduler = Mock()
    scheduler.waiting_queue = []
    scheduler.session_controller.get.return_value = session
    scheduler.tree_cache = cache
    scheduler.release_request_kv_cache.side_effect = release_request_kv_cache
    bridge = ARSessionBridge(scheduler, adapter)
    identity = SessionIdentity(NATIVE_SESSION_ID)
    unit = SessionUnit(
        request_id=draft.rid,
        session_identity=identity,
        stages=("thinker",),
        chunk=TimedChunk("audio", 2000, 1000, 2, b""),
        session_request=draft,
        is_prepared=True,
        is_enqueued=True,
        is_draft=True,
        native_offset=history_token_count,
        prompt_length=2,
        embedding_spans=[audio_span(history_token_count, history_token_count + 1)],
    )
    bridge.sessions[identity.id] = BridgeSession(
        session_identity=identity,
        unit=unit,
        embedding_spans=[FIRST_UNIT_AUDIO_SPAN, SECOND_UNIT_AUDIO_SPAN],
    )
    bridge.units_by_request_id[unit.request_id] = unit
    return bridge, unit, streaming, freed


def next_real_unit_after_draft(
    bridge: ARSessionBridge, draft_unit: SessionUnit, streaming: StreamingSession
) -> tuple[Req, MatchResult | None]:
    """Append the real input and match the history left by draft cleanup."""
    payload = StagePayload("unit-2", OmniRequest(None), {})
    next_unit = bridge.accept(
        payload,
        SessionOperation(
            "append",
            draft_unit.session_identity,
            ("thinker",),
            TimedChunk("audio", 2000, 1000, 2, b""),
        ),
    )
    assert bridge.prepare_unit(next_unit, payload) is False
    session = bridge.bridge_scheduler.session_controller.get(NATIVE_SESSION_ID)
    third = session.create_req(
        tokenized_unit("unit-2", THIRD_UNIT_IDS), None, NATIVE_VOCAB_SIZE
    )
    third.refresh_fill_ids()
    match = streaming.try_match_prefix(
        MatchPrefixParams(key=third.full_untruncated_fill_ids[:-1], req=third)
    )
    return third, match


DRAFT_OUTCOMES = (
    "preempted",
    "completed",
    "completed-during-drain",
    "retracted",
    "failed-forward",
)


@pytest.mark.parametrize(
    ("outcome", "kept_token_count"),
    [
        *(pytest.param(outcome, None, id=outcome) for outcome in DRAFT_OUTCOMES),
        pytest.param("preempted", len(FIRST_UNIT_IDS), id="earlier-unit-cut"),
    ],
)
def test_draft_cleanup_keeps_the_next_real_unit_runnable_and_reuses_its_history(
    outcome: str, kept_token_count: int | None
) -> None:
    """However a draft ends, the next real unit extends the real history, with a pending user cut applied; a draft that ran to its end, was preempted or was retracted leaves its cached history reusable, a retracted draft hands its output to the adapter and leaves its session closable, and a draft whose forward failed leaves none of its unwritten KV behind."""
    bridge, draft_unit, streaming, freed = running_draft_bridge(kept_token_count)
    draft = draft_unit.session_request
    assert draft is not None
    drafted_token_ids = list(draft.output_ids)
    kept_token_ids: list[int] = []

    def save_draft(session_identity: SessionIdentity, output_ids: list[int]) -> None:
        assert session_identity == draft_unit.session_identity
        kept_token_ids.extend(output_ids)

    def complete_draft() -> None:
        draft.finished_len = len(draft.output_ids)
        draft.finish_outside_step(FINISH_LENGTH(draft.finished_len))
        assert streaming.try_cache_finished_req(draft)
        draft_data = SGLangARRequestData(req=draft)
        assert bridge.result(draft_unit, draft_data) is None
        bridge.complete(draft_unit.request_id, draft_data)

    bridge.adapter.keep_draft = save_draft
    if outcome == "completed":
        complete_draft()
    elif outcome == "completed-during-drain":
        bridge.bridge_scheduler.synchronize_launched_decode.side_effect = complete_draft
    elif outcome == "retracted":
        # note (bianyutong): Native retraction commits the running draft before putting it back in the queue.
        assert streaming.try_cache_finished_req(draft)
        draft.reset_for_retract()
        bridge.bridge_scheduler.waiting_queue = [draft]
    elif outcome == "failed-forward":
        # note (bianyutong): Prefill allocation advances the KV lengths before the forward writes; handle_batch_failure marks the request to finish, then aborts it.
        del draft.output_ids[:]
        draft.refresh_fill_ids()
        draft.kv.set_row_len(len(draft.full_untruncated_fill_ids))
        draft.to_finish = FINISH_ABORT()
        bridge.cancel(draft.rid)
    else:
        pass

    third, match = next_real_unit_after_draft(bridge, draft_unit, streaming)

    retained_ids = [
        *FIRST_UNIT_IDS,
        *FIRST_UNIT_OUTPUT_IDS,
        *SECOND_UNIT_IDS,
        *SECOND_UNIT_OUTPUT_IDS,
    ][:kept_token_count]
    assert third.to_finish is None
    assert list(third.origin_input_ids) == [*retained_ids, *THIRD_UNIT_IDS]
    assert list(third.full_untruncated_fill_ids) == list(third.origin_input_ids)
    if outcome == "failed-forward":
        assert match is None
        assert freed
    else:
        assert match is not None
        assert match.device_prefix_len == len(retained_ids)
        assert all(start >= len(retained_ids) for start, end in freed)
    assert bridge.sessions[NATIVE_SESSION_ID].embedding_spans == [
        span
        for span in (FIRST_UNIT_AUDIO_SPAN, SECOND_UNIT_AUDIO_SPAN)
        if span.end <= len(retained_ids)
    ]
    if outcome == "retracted":
        assert draft.finished()
        assert kept_token_ids == drafted_token_ids
    else:
        pass


@pytest.mark.parametrize(
    ("available_tokens", "kept_draft_tokens", "has_capacity"),
    [(9, 3, True), (8, 0, True), (5, 0, False)],
    ids=["fits-with-the-draft", "fits-without-the-draft", "rejected"],
)
def test_session_capacity_spends_remaining_kv_on_optional_draft_tokens(
    available_tokens: int, kept_draft_tokens: int, has_capacity: bool
) -> None:
    """A draft takes the KV left after the real input and its full output budget; when that is short, the draft goes and the input is judged on its own."""
    identity = SessionIdentity("capacity")
    prompt_token_ids = list(range(8))
    request = Req(
        "real",
        "",
        array("q", [*prompt_token_ids, 20, 21, 22]),
        SamplingParams(max_new_tokens=4),
        vocab_size=NATIVE_VOCAB_SIZE,
    )
    request.refresh_fill_ids()
    request_data = SGLangARRequestData(req=request)
    retained = ReqKvInfo(req_pool_idx=0, kv_committed_len=6, kv_allocated_len=6)
    scheduler = Mock()
    scheduler.max_req_len = 64
    scheduler.req_to_token_pool.free_slots = [1, 2]
    scheduler.token_to_kv_pool_allocator.available_size.return_value = available_tokens
    scheduler.tree_cache.session_records.return_value = {identity.id: retained}
    scheduler.tree_cache.evictable_size.return_value = 0
    scheduler.tree_cache.page_size = 1
    scheduler.token_to_kv_pool_allocator.page_size = 1
    adapter = ARSessionAdapter()

    def drop_draft(candidate: SGLangARRequestData) -> int:
        assert candidate is request_data
        del candidate.req.origin_input_ids[len(prompt_token_ids) :]
        candidate.req.refresh_fill_ids()
        return 3

    adapter.drop_draft = drop_draft
    bridge = ARSessionBridge(scheduler, adapter)
    unit = SessionUnit(
        request_id=request.rid,
        session_identity=identity,
        stages=("thinker",),
        chunk=TimedChunk("audio", 0, 1000, 0, b""),
        session_request=request,
        prompt_length=len(request.origin_input_ids),
    )
    bridge.units_by_request_id = {request.rid: unit}

    error = bridge.check_session_capacity(request.rid, request_data)

    assert (error is None) is has_capacity
    assert list(request.origin_input_ids[:8]) == prompt_token_ids
    assert len(request.origin_input_ids) == 8 + kept_draft_tokens
    assert unit.prompt_length == len(request.origin_input_ids)


def test_ar_bridge_rewind_hands_the_next_unit_the_kept_prompt_and_frees_the_rest() -> (
    None
):
    """A unit prepared with the last unit's prompt length as the kept token count: the next native request's prompt is that prompt plus the new ids, without the dropped output, its prefix match reuses exactly the kept tokens, the KV rows past them are freed, and both units' spans stay retained."""
    session, prompt_length = spoken_native_session()
    record = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=prompt_length + COMMITTED_PAST_PROMPT,
        kv_allocated_len=prompt_length + ALLOCATED_PAST_PROMPT,
    )
    bridge, unit, payload = rewinding_bridge(
        session,
        record,
        prompt_length,
        [FIRST_UNIT_AUDIO_SPAN, SECOND_UNIT_AUDIO_SPAN],
    )

    assert bridge.prepare_unit(unit, payload) is False
    third, match, freed = rewound_third_unit(session, record)

    assert third.to_finish is None
    assert list(third.origin_input_ids) == [
        *FIRST_UNIT_IDS,
        *FIRST_UNIT_OUTPUT_IDS,
        *SECOND_UNIT_IDS,
        *THIRD_UNIT_IDS,
    ]
    assert list(third.full_untruncated_fill_ids) == list(third.origin_input_ids)
    assert match.device_prefix_len == prompt_length
    assert freed == [(prompt_length, prompt_length + ALLOCATED_PAST_PROMPT)]
    assert (record.kv_committed_len, record.kv_allocated_len) == (
        prompt_length,
        prompt_length,
    )
    bridge.bridge_scheduler.session_controller.close.assert_not_called()


def test_ar_bridge_rewind_below_the_last_prompt_keeps_that_prefix_and_drops_the_spans_past_it() -> (
    None
):
    """A unit prepared with an earlier unit's prompt length as the kept token count: the next native request's prompt is that prefix plus the new ids, without the earlier unit's output or the later unit, its prefix match reuses exactly the kept tokens and frees the rest, the session's committed lengths move to the kept count, and only the spans inside the kept prefix stay retained."""
    session, prompt_length = spoken_native_session()
    record = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=prompt_length + COMMITTED_PAST_PROMPT,
        kv_allocated_len=prompt_length + ALLOCATED_PAST_PROMPT,
    )
    kept_token_count = len(FIRST_UNIT_IDS)
    bridge, unit, payload = rewinding_bridge(
        session,
        record,
        kept_token_count,
        [FIRST_UNIT_AUDIO_SPAN, SECOND_UNIT_AUDIO_SPAN],
    )

    assert bridge.prepare_unit(unit, payload) is False
    third, match, freed = rewound_third_unit(session, record)

    assert third.to_finish is None
    assert list(third.origin_input_ids) == [*FIRST_UNIT_IDS, *THIRD_UNIT_IDS]
    assert list(third.full_untruncated_fill_ids) == list(third.origin_input_ids)
    assert match.device_prefix_len == kept_token_count
    assert freed == [(kept_token_count, prompt_length + ALLOCATED_PAST_PROMPT)]
    assert (record.kv_committed_len, record.kv_allocated_len) == (
        kept_token_count,
        kept_token_count,
    )
    assert (
        session.committed_origin_len,
        session.committed_unpadded_len,
        session.committed_fill_len,
    ) == (kept_token_count, kept_token_count, kept_token_count)
    assert bridge.sessions[NATIVE_SESSION_ID].embedding_spans == [FIRST_UNIT_AUDIO_SPAN]


@pytest.mark.parametrize(
    "kept_token_count",
    [9, 0, 2],
    ids=["inside_the_last_output", "nothing_kept", "inside_an_embedding_span"],
)
def test_ar_bridge_refuses_a_rewind_that_does_not_land_between_units(
    kept_token_count: int,
) -> None:
    """A kept token count past the last unit's prompt, at zero, or inside a retained embedding span is refused, and the native session, its KV record and its spans stay as they were."""
    session, prompt_length = spoken_native_session()
    record = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=prompt_length + COMMITTED_PAST_PROMPT,
        kv_allocated_len=prompt_length + ALLOCATED_PAST_PROMPT,
    )
    embedding_spans = [FIRST_UNIT_AUDIO_SPAN, SECOND_UNIT_AUDIO_SPAN]
    bridge, unit, payload = rewinding_bridge(
        session, record, kept_token_count, embedding_spans
    )

    with pytest.raises(ValueError):
        bridge.prepare_unit(unit, payload)

    [last_request] = session.turns.values()
    assert list(last_request.output_ids) == SECOND_UNIT_OUTPUT_IDS
    assert session.committed_origin_len == prompt_length
    assert record.kv_committed_len == prompt_length + COMMITTED_PAST_PROMPT
    assert bridge.sessions[NATIVE_SESSION_ID].embedding_spans == embedding_spans


@pytest.mark.accelerator
def test_cancelling_a_queued_turn_leaves_the_session_row_with_its_slot(
    tmp_path: Path,
) -> None:
    """A turn cancelled while queued after a refused admission leaves the slot's row held and the free rows unchanged, and the close returns every row and slot."""
    observations = run_tiny_engine(tmp_path, "run_tiny_session_cancel", "queued")
    assert observations == {
        "was_queued": True,
        "slot_keeps_its_row": True,
        "free_rows_unchanged": True,
        "pools_restored": True,
    }


@pytest.mark.accelerator
def test_cancelling_a_running_turn_takes_it_out_of_every_list(tmp_path: Path) -> None:
    """A running turn cancelled leaves every request list, and its row and slots are freed once."""
    observations = run_tiny_engine(tmp_path, "run_tiny_session_cancel", "running")
    assert observations == {
        "was_running": True,
        "in_no_list": True,
        "pools_restored": True,
    }


@pytest.mark.accelerator
def test_closing_a_session_after_cancelling_its_retracted_turn_is_not_deferred(
    tmp_path: Path,
) -> None:
    """A turn retracted under KV pressure and then cancelled is finished, so its session closes at once."""
    observations = run_tiny_engine(tmp_path, "run_tiny_session_cancel", "retracted")
    assert observations == {
        "was_retracted": True,
        "close_not_deferred": True,
        "pools_restored": True,
    }
