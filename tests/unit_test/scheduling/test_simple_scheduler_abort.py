# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU unit tests for SimpleScheduler abort handling."""

from __future__ import annotations

import queue
import threading
from contextlib import contextmanager
from typing import Iterator

from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler


def request(request_id: str) -> IncomingMessage:
    return IncomingMessage(request_id=request_id, type="new_request", data=request_id)


@contextmanager
def running(scheduler: SimpleScheduler) -> Iterator[None]:
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        yield
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


def drain(outbox: queue.Queue[OutgoingMessage], count: int) -> list[OutgoingMessage]:
    outputs = [outbox.get(timeout=2.0) for _ in range(count)]
    try:
        outputs.append(outbox.get(timeout=0.2))
    except queue.Empty:
        pass
    return outputs


def test_abort_cap_evicts_oldest_entries_and_preserves_newest() -> None:
    sched: SimpleScheduler[int, int] = SimpleScheduler(lambda x: x)
    total = 10005
    for idx in range(total):
        sched.abort(f"req-{idx}")

    # Crossing 10,000 evicts the oldest 5,001 (req-0..req-5000); req-5001..req-10004 remain.
    for idx in range(5001):
        assert not sched.is_aborted(f"req-{idx}")
    for idx in range(5001, total):
        assert sched.is_aborted(f"req-{idx}")


def test_reaborting_older_id_refreshes_it_past_cap_eviction() -> None:
    sched: SimpleScheduler[int, int] = SimpleScheduler(lambda x: x)
    sched.abort("req-keep")
    for idx in range(9999):
        sched.abort(f"req-{idx}")
    # Re-aborting moves req-keep to the newest end before the cap triggers.
    sched.abort("req-keep")
    sched.abort("req-trigger")

    assert sched.is_aborted("req-keep")
    assert sched.is_aborted("req-trigger")
    assert not sched.is_aborted("req-0")


def test_freshly_aborted_request_at_cap_is_skipped_by_scheduler() -> None:
    executed: list[int] = []
    cleaned: list[str] = []

    def compute(value: int) -> int:
        executed.append(value)
        return value

    sched: SimpleScheduler[int, int] = SimpleScheduler(
        compute,
        abort_callback=cleaned.append,
    )
    for idx in range(10000):
        sched.abort(f"old-{idx}")
    # The 10,001st abort triggers cap trimming; fresh-req must survive and skip compute.
    sched.abort("fresh-req")
    sched.inbox.put(IncomingMessage(request_id="fresh-req", type="new_request", data=1))
    sched.inbox.put(IncomingMessage(request_id="live-req", type="new_request", data=2))

    worker = threading.Thread(target=sched.start, daemon=True)
    worker.start()
    try:
        result = sched.outbox.get(timeout=2.0)
    finally:
        sched.stop()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert result.request_id == "live-req"
    assert result.type == "result"
    assert result.data == 2
    assert executed == [2]
    assert "fresh-req" in cleaned
    assert not sched.is_aborted("fresh-req")


def test_requests_aborted_before_compute_skip_the_batch_and_free_their_slots() -> None:
    batches: list[list[str]] = []

    def batch_compute(payloads: list[str]) -> list[str]:
        batches.append(list(payloads))
        return [payload.upper() for payload in payloads]

    scheduler = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=batch_compute,
        max_batch_size=2,
        max_batch_wait_ms=50,
    )
    for request_id in ("a", "b", "c", "d"):
        scheduler.enqueue(request(request_id))
    scheduler.abort("b")
    scheduler.abort("c")

    with running(scheduler):
        outputs = drain(scheduler.outbox, count=2)

    assert batches == [["a", "d"]]
    assert [(out.request_id, out.data) for out in outputs] == [("a", "A"), ("d", "D")]
    assert not scheduler.aborted


def test_abort_during_the_batch_wait_window_drops_the_request() -> None:
    scheduler = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: list(payloads),
        max_batch_size=4,
        max_batch_wait_ms=10,
    )
    scheduler.inbox.put(request("b"))
    scheduler.abort("a")

    batch = scheduler.collect_batch(request("a"))

    assert [msg.request_id for msg in batch] == ["b"]
    assert not scheduler.aborted


def test_abort_during_compute_still_suppresses_the_result() -> None:
    scheduler = SimpleScheduler(
        lambda payload: payload, max_batch_size=2, max_batch_wait_ms=50
    )

    def batch_compute(payloads: list[str]) -> list[str]:
        scheduler.abort("b")
        return [payload.upper() for payload in payloads]

    scheduler.batch_fn = batch_compute
    scheduler.enqueue(request("a"))
    scheduler.enqueue(request("b"))

    with running(scheduler):
        outputs = drain(scheduler.outbox, count=1)

    assert [(out.request_id, out.data) for out in outputs] == [("a", "A")]
    assert not scheduler.aborted
