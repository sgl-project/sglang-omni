# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from sglang_omni.pipeline.stage.runtime import Stage
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import AdminOperation, OmniRequest, StagePayload
from sglang_omni.proto.admin import ADMIN_FLUSH_CACHE
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import RequestArrivalHook
from sglang_omni.scheduling.stage_cache import (
    StageCacheRegistry,
    StageOutputCache,
    stage_cache_scope,
)
from sglang_omni.scheduling.streaming_simple_scheduler import StreamingSimpleScheduler
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeRelay,
    RecordingStageControlPlane,
)


def make_payload(request_id: str, *, stream: bool = False) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs=[], params={"stream": stream}),
        data={"request_id": request_id},
    )


class StreamingSchedulerUnderTest(StreamingSimpleScheduler):
    def __init__(
        self,
        *,
        max_batch_size: int = 4,
        max_batch_wait_ms: int = 0,
        batch_wait_when_idle: bool = True,
        request_arrival_hook: RequestArrivalHook | None = None,
    ) -> None:
        self.single_calls: list[str] = []
        self.batch_calls: list[list[str]] = []
        self.stream_state: set[str] = set()
        super().__init__(
            self.compute,
            batch_compute_fn=self.compute_batch,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
            batch_wait_when_idle=batch_wait_when_idle,
            request_arrival_hook=request_arrival_hook,
        )

    def is_streaming_payload(self, payload: StagePayload) -> bool:
        return bool(payload.request.params.get("stream", False))

    def on_streaming_new_request(self, request_id: str, payload: StagePayload) -> None:
        del payload
        self.stream_state.add(request_id)

    def on_stream_chunk(
        self, request_id: str, item: StreamItem
    ) -> list[OutgoingMessage]:
        self.stream_state.add(request_id)
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data={"chunk": item.data},
                metadata={"modality": "test"},
            )
        ]

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage]:
        return [
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data={"done": request_id},
            )
        ]

    def clear_stream_state(self, request_id: str) -> None:
        self.stream_state.discard(request_id)

    def compute(self, payload: StagePayload) -> StagePayload:
        self.single_calls.append(payload.request_id)
        payload.data = {"single": payload.request_id}
        return payload

    def compute_batch(self, payloads: list[StagePayload]) -> list[StagePayload]:
        self.batch_calls.append([payload.request_id for payload in payloads])
        for payload in payloads:
            payload.data = {"batch": payload.request_id}
        return payloads


def drain_results(scheduler: StreamingSimpleScheduler) -> list[OutgoingMessage]:
    messages: list[OutgoingMessage] = []
    while True:
        try:
            messages.append(scheduler.outbox.get_nowait())
        except queue.Empty:
            return messages


def test_streaming_simple_scheduler_batches_non_streaming_requests() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=3)
    first = IncomingMessage("a", "new_request", make_payload("a"))
    scheduler.inbox.put(IncomingMessage("", "wakeup"))
    scheduler.inbox.put(IncomingMessage("b", "new_request", make_payload("b")))
    scheduler.inbox.put(IncomingMessage("c", "new_request", make_payload("c")))

    batch = scheduler.collect_new_request_batch(first)
    scheduler.handle_new_request_batch(batch)

    assert scheduler.batch_calls == [["a", "b", "c"]]
    assert [msg.request_id for msg in drain_results(scheduler)] == ["a", "b", "c"]


def test_non_streaming_batch_skips_done_before_later_payloads() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=3)
    first = IncomingMessage("a", "new_request", make_payload("a"))
    messages = [
        IncomingMessage("b", "stream_done"),
        IncomingMessage("b", "new_request", make_payload("b")),
        IncomingMessage("c", "stream_done"),
        IncomingMessage("c", "new_request", make_payload("c")),
    ]
    scheduler.pending_messages.extend(messages[:2])
    for msg in messages[2:]:
        scheduler.inbox.put(msg)

    batch = scheduler.collect_new_request_batch(first)
    scheduler.handle_new_request_batch(batch)
    while scheduler.pending_messages:
        scheduler.handle_message(scheduler.next_message(), None)

    assert scheduler.batch_calls == [["a", "b", "c"]]
    assert [msg.request_id for msg in drain_results(scheduler)] == ["a", "b", "c"]
    assert not scheduler.pending_messages
    assert not scheduler.pending_done


def test_non_streaming_batch_preserves_pending_cost_boundary() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=4)
    scheduler.request_cost_fn = lambda payload: payload.data["cost"]
    scheduler.max_batch_cost = 3
    requests = []
    for rid, cost in (("a", 1), ("b", 2), ("c", 3), ("d", 1), ("e", 1)):
        payload = make_payload(rid)
        payload.data["cost"] = cost
        requests.append(IncomingMessage(rid, "new_request", payload))
    done = IncomingMessage("b", "stream_done")
    scheduler.pending_messages.extend([done, *requests[1:4]])
    scheduler.inbox.put(requests[4])

    batch = scheduler.collect_new_request_batch(requests[0])

    assert batch == requests[:2]
    assert list(scheduler.pending_messages) == [done, *requests[2:4]]
    assert scheduler.inbox.qsize() == 1
    scheduler.handle_new_request_batch(batch)
    while scheduler.pending_messages or not scheduler.inbox.empty():
        scheduler.handle_message(scheduler.next_message(), None)

    assert scheduler.batch_calls == [["a", "b"], ["d", "e"]]
    assert scheduler.single_calls == ["c"]
    assert [msg.request_id for msg in drain_results(scheduler)] == [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]
    assert not scheduler.pending_done


def test_non_streaming_batch_stops_at_pending_active_stream_done() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=3)
    scheduler.handle_streaming_new_request(
        "stream", make_payload("stream", stream=True)
    )
    first = IncomingMessage("a", "new_request", make_payload("a"))
    done = IncomingMessage("stream", "stream_done")
    pending = IncomingMessage("b", "new_request", make_payload("b"))
    newer = IncomingMessage("c", "new_request", make_payload("c"))
    scheduler.pending_messages.extend([done, pending])
    scheduler.inbox.put(newer)

    assert scheduler.collect_new_request_batch(first) == [first]
    assert list(scheduler.pending_messages) == [done, pending]
    assert scheduler.inbox.get_nowait() is newer


def test_streaming_simple_scheduler_keeps_streaming_request_out_of_batch() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=3)
    first = IncomingMessage("a", "new_request", make_payload("a"))
    scheduler.inbox.put(
        IncomingMessage("stream", "new_request", make_payload("stream", stream=True))
    )
    scheduler.inbox.put(IncomingMessage("b", "new_request", make_payload("b")))

    batch = scheduler.collect_new_request_batch(first)

    assert [msg.request_id for msg in batch] == ["a"]
    assert scheduler.next_message().request_id == "stream"
    assert scheduler.next_message().request_id == "b"


def test_streaming_simple_scheduler_done_before_payload_finalizes_later() -> None:
    scheduler = StreamingSchedulerUnderTest()

    scheduler.handle_stream_done("req")
    scheduler.handle_streaming_new_request("req", make_payload("req", stream=True))

    out = scheduler.outbox.get_nowait()
    assert out.type == "result"
    assert out.data == {"done": "req"}
    assert "req" not in scheduler.pending_done
    assert "req" not in scheduler.stream_state


def test_streaming_simple_scheduler_ignores_late_non_streaming_done() -> None:
    scheduler = StreamingSchedulerUnderTest()

    scheduler.handle_new_request_batch(
        [IncomingMessage("req", "new_request", make_payload("req", stream=False))]
    )
    scheduler.handle_stream_done("req")

    assert scheduler.outbox.get_nowait().type == "result"
    assert "req" not in scheduler.pending_done


def test_streaming_simple_scheduler_abort_clears_all_stream_state() -> None:
    scheduler = StreamingSchedulerUnderTest()
    scheduler.stream_payloads["req"] = make_payload("req", stream=True)
    scheduler.pending_done.add("req")
    scheduler.stream_state.add("req")

    scheduler.abort("req")

    assert "req" not in scheduler.stream_payloads
    assert "req" not in scheduler.pending_done
    assert "req" not in scheduler.stream_state
    assert "req" in scheduler.aborted_request_ids


def test_idle_abort_runs_cleanup_on_serving_thread() -> None:
    """An idle scheduler must wake to release resources off the stage event loop."""
    waiting = threading.Event()
    released: list[tuple[str, threading.Thread]] = []

    class IdleScheduler(StreamingSchedulerUnderTest):
        def next_message(self) -> IncomingMessage | None:
            waiting.set()
            return self.inbox.get() if self.running else None

    def release(request_id: str) -> None:
        released.append((request_id, threading.current_thread()))
        scheduler.stop()

    scheduler = IdleScheduler()
    scheduler.abort_callback = release
    scheduler.handle_streaming_new_request("req", make_payload("req", stream=True))
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        assert waiting.wait(timeout=5)
        scheduler.abort("req")
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        scheduler.stop()
        scheduler.inbox.put(IncomingMessage("", "wakeup"))
        worker.join(timeout=5)
    assert released == [("req", worker)]
    assert not scheduler.stream_state and not scheduler.stream_payloads


def test_completion_cleanup_preserves_concurrent_abort() -> None:
    """A cancellation racing completion must still reject late payloads and done."""
    scheduler = StreamingSchedulerUnderTest()
    payload = make_payload("req", stream=True)
    scheduler.handle_streaming_new_request("req", payload)
    with ThreadPoolExecutor(max_workers=1) as stage:
        with scheduler.state_lock:
            stage.submit(scheduler.abort, "req").result(timeout=5)
            scheduler.clear_request_state("req")
    assert scheduler.is_aborted("req")
    scheduler.drain_abort_cleanup()
    scheduler.handle_streaming_new_request("req", payload)
    scheduler.handle_stream_done("req")
    assert not scheduler.stream_state and not scheduler.stream_payloads
    assert not scheduler.pending_done and scheduler.outbox.empty()


def test_streaming_simple_scheduler_keeps_queued_control_message_out_of_batch() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=3)
    first = IncomingMessage("a", "new_request", make_payload("a"))
    chunk = StreamItem(chunk_id=0, data="x", from_stage="source")
    scheduler.inbox.put(IncomingMessage("stream", "stream_chunk", chunk))
    scheduler.inbox.put(IncomingMessage("b", "new_request", make_payload("b")))

    batch = scheduler.collect_new_request_batch(first)

    assert [msg.request_id for msg in batch] == ["a"]
    next_msg = scheduler.next_message()
    assert next_msg.request_id == "stream"
    assert next_msg.type == "stream_chunk"
    assert scheduler.next_message().request_id == "b"


def make_chunk(request_id: str, value: str) -> IncomingMessage:
    return IncomingMessage(
        request_id, "stream_chunk", StreamItem(chunk_id=0, data=value, from_stage="src")
    )


def raw_chunk(request_id: str, value: object) -> IncomingMessage:
    return IncomingMessage(request_id, "stream_chunk", value)


class BatchStreamingScheduler(StreamingSchedulerUnderTest):
    can_batch_stream_chunks = True

    def __init__(self, **kw: int) -> None:
        self.pump_batches: list[list[str]] = []
        super().__init__(**kw)

    def on_stream_chunk_batch(self, items):
        self.pump_batches.append([rid for rid, _ in items])
        for request_id, item in items:
            if self.is_aborted(request_id):
                continue
            self.outbox.put(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data={"chunk": item.data},
                    metadata={"modality": "test"},
                )
            )


class DefaultBatchScheduler(StreamingSchedulerUnderTest):
    can_batch_stream_chunks = True


class DistinctBatchStreamingScheduler(BatchStreamingScheduler):
    stream_chunk_batch_distinct_requests = True


def test_stream_chunk_batch_opt_out_dispatches_one_at_a_time() -> None:
    scheduler = StreamingSchedulerUnderTest(max_batch_size=4)
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    assert [m.request_id for m in drain_results(scheduler)] == ["a"]
    assert scheduler.inbox.get_nowait().request_id == "b"


def test_stream_chunk_batch_coalesces_queued_chunks_into_one_pump() -> None:
    scheduler = BatchStreamingScheduler(max_batch_size=4)
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.inbox.put(IncomingMessage("", "wakeup"))
    scheduler.inbox.put(make_chunk("c", "z"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    assert scheduler.pump_batches == [["a", "b", "c"]]
    assert [m.data["chunk"] for m in drain_results(scheduler)] == ["x", "y", "z"]


@pytest.mark.parametrize("cap", [3, 4])
def test_stream_chunk_batch_coalesces_pending_before_inbox(cap: int) -> None:
    scheduler = BatchStreamingScheduler(max_batch_size=cap)
    chunks = [make_chunk(rid, rid) for rid in ("a", "b", "c", "d", "e")]
    scheduler.pending_messages.extend(chunks[1:3])
    for msg in chunks[3:]:
        scheduler.inbox.put(msg)

    scheduler.handle_message(chunks[0], None)

    assert scheduler.pump_batches == [[msg.request_id for msg in chunks[:cap]]]
    assert [m.data["chunk"] for m in drain_results(scheduler)] == [
        msg.data.data for msg in chunks[:cap]
    ]
    assert [scheduler.next_message() for _ in chunks[cap:]] == chunks[cap:]


def test_stream_chunk_batch_can_stop_before_duplicate_request() -> None:
    scheduler = DistinctBatchStreamingScheduler(max_batch_size=4)
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.inbox.put(make_chunk("a", "second"))
    scheduler.inbox.put(make_chunk("c", "z"))

    scheduler.handle_message(make_chunk("a", "first"), None)

    assert scheduler.pump_batches == [["a", "b"]]
    assert scheduler.next_message().data.data == "second"
    assert scheduler.next_message().request_id == "c"


def test_stream_chunk_batch_stops_at_non_chunk_and_pushes_back() -> None:
    scheduler = BatchStreamingScheduler(max_batch_size=4)
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.inbox.put(IncomingMessage("c", "new_request", make_payload("c")))
    scheduler.inbox.put(make_chunk("d", "w"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    assert scheduler.pump_batches == [["a", "b"]]
    assert scheduler.next_message().request_id == "c"
    assert scheduler.next_message().request_id == "d"


def test_stream_chunk_batch_skips_aborted_requests() -> None:
    scheduler = BatchStreamingScheduler(max_batch_size=4)
    scheduler.abort("b")
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.inbox.put(make_chunk("c", "z"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    assert scheduler.pump_batches == [["a", "c"]]
    assert [m.request_id for m in drain_results(scheduler)] == ["a", "c"]


def test_stream_chunk_batch_default_hook_emits_per_chunk_in_order() -> None:
    scheduler = DefaultBatchScheduler(max_batch_size=4)
    scheduler.inbox.put(make_chunk("b", "y"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    assert [m.data["chunk"] for m in drain_results(scheduler)] == ["x", "y"]


class RaisingDefaultBatchScheduler(StreamingSchedulerUnderTest):
    can_batch_stream_chunks = True

    def on_stream_chunk(self, request_id, item):
        if request_id == "bad":
            raise ValueError("boom")
        return super().on_stream_chunk(request_id, item)


def test_stream_chunk_batch_default_hook_isolates_failing_item() -> None:
    scheduler = RaisingDefaultBatchScheduler(max_batch_size=4)
    scheduler.inbox.put(make_chunk("bad", "y"))
    scheduler.inbox.put(make_chunk("c", "z"))
    scheduler.handle_message(make_chunk("a", "x"), None)
    out = drain_results(scheduler)
    assert [m.request_id for m in out if m.type == "stream"] == ["a", "c"]
    assert any(m.request_id == "bad" and m.type == "error" for m in out)
    assert scheduler.is_aborted("bad")


def test_stream_chunk_batch_validates_items_before_hook() -> None:
    scheduler = BatchStreamingScheduler(max_batch_size=4)
    scheduler.inbox.put(raw_chunk("bad", "not-a-stream-item"))
    scheduler.inbox.put(make_chunk("c", "z"))

    scheduler.handle_message(make_chunk("a", "x"), None)

    out = drain_results(scheduler)
    assert scheduler.pump_batches == [["a", "c"]]
    assert [m.request_id for m in out if m.type == "stream"] == ["a", "c"]
    assert any(m.request_id == "bad" and m.type == "error" for m in out)
    assert scheduler.is_aborted("bad")


def test_stream_chunk_batch_filters_request_aborted_during_validation() -> None:
    scheduler = DefaultBatchScheduler(max_batch_size=4)
    scheduler.inbox.put(raw_chunk("bad", "not-a-stream-item"))
    scheduler.inbox.put(make_chunk("c", "z"))

    scheduler.handle_message(make_chunk("bad", "x"), None)

    out = drain_results(scheduler)
    assert [m.request_id for m in out if m.type == "stream"] == ["c"]
    assert any(m.request_id == "bad" and m.type == "error" for m in out)
    assert scheduler.is_aborted("bad")
    assert "bad" not in scheduler.stream_state


class ReadyStepScheduler(StreamingSchedulerUnderTest):
    def __init__(self, **kw: int) -> None:
        self.events: list[str] = []
        self.ready = False
        super().__init__(**kw)

    def has_ready_work(self) -> bool:
        return self.ready

    def run_ready_step(self) -> None:
        self.events.append("step")
        self.ready = False
        self.stop()

    def on_stream_chunk(
        self, request_id: str, item: StreamItem
    ) -> list[OutgoingMessage]:
        self.events.append(f"chunk:{request_id}")
        return super().on_stream_chunk(request_id, item)


def test_serving_loop_drains_pending_then_inbox_before_the_ready_step() -> None:
    scheduler = ReadyStepScheduler()
    scheduler.ready = True
    scheduler.pending_messages.append(make_chunk("a", "x"))
    scheduler.inbox.put(make_chunk("b", "y"))

    scheduler.start()

    assert scheduler.events == ["chunk:a", "chunk:b", "step"]
    assert not scheduler.pending_messages
    assert scheduler.inbox.empty()


class DeferredDoneScheduler(StreamingSchedulerUnderTest):
    def on_stream_done(self, request_id: str) -> None:
        del request_id
        return None


def test_stream_done_returning_none_defers_completion() -> None:
    scheduler = DeferredDoneScheduler()
    scheduler.handle_streaming_new_request("req", make_payload("req", stream=True))

    scheduler.handle_stream_done("req")

    assert "req" in scheduler.stream_state
    assert "req" in scheduler.stream_payloads
    assert "req" not in scheduler.pending_done
    assert drain_results(scheduler) == []

    scheduler.complete_stream_request(
        "req", [OutgoingMessage("req", "result", {"done": "req"})]
    )

    assert [msg.data for msg in drain_results(scheduler)] == [{"done": "req"}]
    assert "req" not in scheduler.stream_state
    assert "req" not in scheduler.stream_payloads


def test_batch_wait_starts_only_after_a_second_request_arrives() -> None:
    """An idle worker dispatches immediately, while a backlog opens a batch window."""
    arrivals: list[str] = []

    def record_arrival(payload: StagePayload) -> None:
        arrivals.append(payload.request_id)

    class ArrivalQueue(queue.Queue[IncomingMessage]):
        def get(
            self, block: bool = True, timeout: float | None = None
        ) -> IncomingMessage:
            if timeout and timeout > 0:
                return IncomingMessage("late", "new_request", make_payload("late"))
            else:
                return super().get(block=False)

    scheduler = StreamingSchedulerUnderTest(
        max_batch_size=3,
        max_batch_wait_ms=5000,
        batch_wait_when_idle=False,
        request_arrival_hook=record_arrival,
    )
    scheduler.inbox = ArrivalQueue()
    scheduler.enqueue(IncomingMessage("a", "new_request", make_payload("a")))
    scheduler.enqueue(IncomingMessage("", "wakeup"))
    first = scheduler.inbox.get_nowait()
    assert scheduler.collect_new_request_batch(first) == [first]

    for request_id in ("b", "c"):
        scheduler.enqueue(
            IncomingMessage(request_id, "new_request", make_payload(request_id))
        )
    batch = scheduler.collect_new_request_batch(scheduler.inbox.get_nowait())
    assert [message.request_id for message in batch] == ["b", "c", "late"]
    assert arrivals == ["a", "b", "c"]


def test_flush_refuses_streaming_simple_scheduler_after_abort() -> None:
    """An aborted request still computing on the serving thread blocks cache flush."""
    stage_registry = StageCacheRegistry()
    with stage_cache_scope(stage_registry):
        cache: StageOutputCache[bytes] = StageOutputCache(
            max_size=4, max_bytes=64, name="vocoder_prompts"
        )
    started = threading.Event()
    proceed = threading.Event()
    cleaned: list[str] = []

    def compute_payload(payload: StagePayload) -> StagePayload:
        started.set()
        assert proceed.wait(timeout=5)
        cache.put("item", payload.request_id.encode("utf-8"))
        return payload

    scheduler = StreamingSimpleScheduler(
        compute_payload,
        abort_callback=cleaned.append,
    )
    stage = Stage(
        name="code2wav",
        role="single",
        get_next=lambda request_id, output: None,
        gpu_id=None,
        endpoints={},
        control_plane=RecordingStageControlPlane(),
        relay=FakeRelay(),
        scheduler=scheduler,
        stage_caches=stage_registry,
    )
    stage.active_requests.add("cancelled")
    scheduler.enqueue(
        IncomingMessage(
            request_id="cancelled",
            type="new_request",
            data=make_payload("cancelled"),
        )
    )
    scheduler_thread = threading.Thread(target=scheduler.start)
    scheduler_thread.start()
    try:
        assert started.wait(timeout=5)
        stage.on_abort("cancelled")
        assert not stage.active_requests
        assert scheduler.has_pending_cache_writes()
        refused = asyncio.run(
            stage.run_admin_operation(
                AdminOperation(op_id="busy", action=ADMIN_FLUSH_CACHE)
            )
        )
        assert not refused.success
        assert "scheduler" in refused.message
        proceed.set()
        deadline = time.monotonic() + 5.0
        while scheduler.has_pending_cache_writes() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not scheduler.has_pending_cache_writes()
    finally:
        proceed.set()
        scheduler.stop()
        scheduler.inbox.put(IncomingMessage(request_id="", type="wakeup"))
        scheduler_thread.join(timeout=5)
        assert not scheduler_thread.is_alive()

    assert cleaned == ["cancelled"]
    assert cache.get("item") == b"cancelled"
    cleared = asyncio.run(
        stage.run_admin_operation(
            AdminOperation(op_id="idle", action=ADMIN_FLUSH_CACHE)
        )
    )
    assert cleared.success
    assert cache.get("item") is None
