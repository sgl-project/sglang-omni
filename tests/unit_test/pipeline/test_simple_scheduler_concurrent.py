# SPDX-License-Identifier: Apache-2.0
"""Tests for SimpleScheduler max_concurrency dispatch path.

Kept in a separate file from test_scheduler.py because that module imports
torch at top level (for OmniScheduler / StageOutputCache tests). These
tests only exercise the SimpleScheduler scheduling layer and have no torch
dependency.
"""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Callable
from typing import Any

import pytest

from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler


def run_scheduler(
    scheduler: SimpleScheduler,
    messages: list[IncomingMessage],
    *,
    output_count: int,
    before_collect: Callable[[], None] | None = None,
) -> list[Any]:
    """Inlined copy of tests.unit_test.pipeline.helpers.run_scheduler to avoid
    the torch transitive import in helpers.py.

    Note (Chenchen, Chenyang):
    This is a copy of tests.unit_test.pipeline.helpers.run_scheduler to avoid
    the torch transitive import in helpers.py.
    """
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        for message in messages:
            scheduler.inbox.put(message)
        if before_collect is not None:
            before_collect()
        return [scheduler.outbox.get(timeout=2.0) for _ in range(output_count)]
    finally:
        scheduler.stop()
        thread.join(timeout=2.0)


def test_idle_workers_release_completed_request() -> None:
    """Concurrent workers retained the previous input and consumed result until more work arrived."""
    input_released = threading.Event()
    result_released = threading.Event()
    scheduler = SimpleScheduler(set.copy, max_concurrency=2)
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        payload = {"audio"}
        weakref.finalize(payload, input_released.set)
        scheduler.enqueue(IncomingMessage("first", "new_request", payload))
        result = scheduler.outbox.get(timeout=2.0).data
        assert result == payload
        weakref.finalize(result, result_released.set)
        del payload, result
        assert input_released.wait(timeout=2.0)
        assert result_released.wait(timeout=2.0)
    finally:
        scheduler.stop()
        thread.join(timeout=2.0)


def test_stop_runs_shutdown_callback_once() -> None:
    shutdowns: list[None] = []
    scheduler = SimpleScheduler(
        lambda payload: payload,
        shutdown_callback=lambda: shutdowns.append(None),
    )

    scheduler.stop()
    scheduler.stop()

    assert shutdowns == [None]


@pytest.mark.parametrize("concurrency", [1, 2])
def test_stop_before_start_keeps_queued_work_out_of_compute(concurrency: int) -> None:
    """A late start dispatched work after the stage had shut down."""
    computed: list[str] = []

    def compute(value: str) -> str:
        computed.append(value)
        scheduler.stop()
        return value

    scheduler = SimpleScheduler(compute, max_concurrency=concurrency)
    scheduler.inbox.put(IncomingMessage("req", "new_request", "queued"))
    scheduler.stop()
    scheduler.start()

    assert not computed
    assert scheduler.outbox.empty()
    assert not scheduler.running


def test_stop_during_batch_collection_skips_dispatch() -> None:
    """A batch could reach compute after its cost check triggered shutdown."""
    batches: list[list[str]] = []

    def cost(payload: str) -> int:
        if payload == "last":
            scheduler.stop()
        else:
            pass
        return 1

    def compute_batch(payloads: list[str]) -> list[str]:
        batches.append(payloads)
        return payloads

    scheduler = SimpleScheduler(
        lambda value: value,
        batch_compute_fn=compute_batch,
        request_cost_fn=cost,
        max_batch_size=2,
        max_batch_cost=2,
    )
    for request_id in ("first", "last"):
        scheduler.inbox.put(IncomingMessage(request_id, "new_request", request_id))
    scheduler.start()

    assert not batches
    assert scheduler.outbox.empty()
    assert not scheduler.has_pending_cache_writes()


def test_max_concurrency_runs_sync_fn_in_parallel() -> None:
    """Two sync compute_fn invocations must be in flight simultaneously
    when max_concurrency=2, not serialized."""
    started: list[str] = []
    lock = threading.Lock()
    both_started = threading.Event()
    release = threading.Event()

    def compute(payload: str) -> str:
        with lock:
            started.append(payload)
            if len(started) == 2:
                both_started.set()
        assert release.wait(timeout=2.0)
        return payload.upper()

    def wait_for_both_started() -> None:
        try:
            assert both_started.wait(timeout=2.0)
        finally:
            release.set()

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [
            IncomingMessage("req-1", "new_request", "a"),
            IncomingMessage("req-2", "new_request", "b"),
        ],
        output_count=2,
        before_collect=wait_for_both_started,
    )

    assert {out.request_id for out in outputs} == {"req-1", "req-2"}
    assert {out.data for out in outputs} == {"A", "B"}


def test_max_concurrency_runs_async_fn_in_parallel() -> None:
    """async compute_fn must also run concurrently (worker thread spins
    its own event loop so sync chunks inside the coroutine do not pin the
    scheduler's loop)."""
    started: list[str] = []
    lock = threading.Lock()
    both_started = threading.Event()
    release = threading.Event()

    async def compute(payload: str) -> str:
        with lock:
            started.append(payload)
            if len(started) == 2:
                both_started.set()
        assert release.wait(timeout=2.0)
        return payload.upper()

    def wait_for_both_started() -> None:
        try:
            assert both_started.wait(timeout=2.0)
        finally:
            release.set()

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [
            IncomingMessage("req-1", "new_request", "a"),
            IncomingMessage("req-2", "new_request", "b"),
        ],
        output_count=2,
        before_collect=wait_for_both_started,
    )

    assert {out.request_id for out in outputs} == {"req-1", "req-2"}
    assert {out.data for out in outputs} == {"A", "B"}


def test_max_concurrency_runs_compute_on_max_concurrency_threads() -> None:
    """Concurrent compute ran on whichever thread of the loop's default executor was free, so a long-lived stage spread its work over a growing set of threads, each keeping its own CUDA library state."""
    compute_threads: set[int] = set()
    lock = threading.Lock()
    both_running = threading.Barrier(2)

    def compute(payload: int) -> int:
        with lock:
            compute_threads.add(threading.get_ident())
        both_running.wait(timeout=2.0)
        return payload

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [IncomingMessage(f"req-{index}", "new_request", index) for index in range(40)],
        output_count=40,
    )

    assert sorted(out.data for out in outputs) == list(range(40))
    assert len(compute_threads) == 2


def test_max_concurrency_reports_worker_errors() -> None:
    """Per-request exceptions in the concurrent path land as outbox errors
    tagged with the originating request_id."""

    def compute(payload: str) -> str:
        raise RuntimeError(payload)

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [
            IncomingMessage("req-1", "new_request", "boom-1"),
            IncomingMessage("req-2", "new_request", "boom-2"),
        ],
        output_count=2,
    )

    assert {out.request_id for out in outputs} == {"req-1", "req-2"}
    assert all(
        out.type == "error" and isinstance(out.data, RuntimeError) for out in outputs
    )


def test_max_concurrency_awaits_coroutine_returned_by_sync_callable() -> None:
    """Sync wrappers that return coroutines must emit the awaited result."""

    async def compute_async(payload: str) -> str:
        await asyncio.sleep(0)
        return payload.upper()

    def compute(payload: str):
        return compute_async(payload)

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [IncomingMessage("req-await", "new_request", "payload")],
        output_count=1,
    )

    assert outputs[0].request_id == "req-await"
    assert outputs[0].type == "result"
    assert outputs[0].data == "PAYLOAD"


def test_max_concurrency_reports_errors_from_returned_coroutines() -> None:
    """Returned coroutine exceptions must become per-request error rows."""

    async def compute_async(payload: str) -> str:
        await asyncio.sleep(0)
        raise RuntimeError(payload)

    def compute(payload: str):
        return compute_async(payload)

    outputs = run_scheduler(
        SimpleScheduler(compute, max_concurrency=2),
        [IncomingMessage("req-await-error", "new_request", "boom")],
        output_count=1,
    )

    assert outputs[0].request_id == "req-await-error"
    assert outputs[0].type == "error"
    assert isinstance(outputs[0].data, RuntimeError)


def test_max_concurrency_with_batch_fn_is_rejected() -> None:
    """max_concurrency > 1 and batch_compute_fn are mutually exclusive
    construction options."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        SimpleScheduler(
            lambda payload: payload,
            batch_compute_fn=lambda payloads: payloads,
            max_batch_size=2,
            max_concurrency=4,
        )


def test_default_max_concurrency_is_one_for_backcompat() -> None:
    """Without max_concurrency, behavior matches the historical serial path."""
    started: list[str] = []
    lock = threading.Lock()
    release = threading.Event()

    def compute(payload: str) -> str:
        with lock:
            started.append(payload)
        assert release.wait(timeout=2.0)
        return payload

    def release_after_first_started() -> None:
        # Give the scheduler thread a moment to start the first request.
        deadline = threading.Event()
        deadline.wait(0.1)
        # Only one should have started; the second is still queued.
        with lock:
            assert len(started) == 1, f"expected serial dispatch, got {started}"
        release.set()

    outputs = run_scheduler(
        SimpleScheduler(compute),  # default max_concurrency=1
        [
            IncomingMessage("req-1", "new_request", "first"),
            IncomingMessage("req-2", "new_request", "second"),
        ],
        output_count=2,
        before_collect=release_after_first_started,
    )

    assert [out.request_id for out in outputs] == ["req-1", "req-2"]
