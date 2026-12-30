# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for ThreadedSimpleScheduler abort bookkeeping and worker thread names."""

from __future__ import annotations

import queue
import sys
import threading
import time
import weakref
from concurrent.futures import Future
from concurrent.futures.thread import BrokenThreadPool
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import pytest

from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.threaded_simple_scheduler import (
    _ABORTED_REQUEST_ID_LIMIT,
    CountingInbox,
    ThreadedSimpleScheduler,
)


def request(
    request_id: str, data=None, message_type: str = "new_request"
) -> IncomingMessage:
    return IncomingMessage(request_id=request_id, type=message_type, data=data)


@contextmanager
def running(scheduler: ThreadedSimpleScheduler) -> Iterator[None]:
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        yield
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)
        assert not thread.is_alive()


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("condition was not met before timeout")
        time.sleep(0.01)


@pytest.mark.parametrize("abort_before_enqueue", [True, False])
def test_abort_suppresses_unseen_or_queued_request(
    abort_before_enqueue: bool,
) -> None:
    executed: list[str] = []
    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.append(payload) or payload, max_concurrency=1
    )

    if abort_before_enqueue:
        scheduler.abort("drop")
    scheduler.inbox.put(request("drop", "must-not-run"))
    if not abort_before_enqueue:
        scheduler.abort("drop")
    scheduler.inbox.put(request("live", "must-run"))

    with running(scheduler):
        result = scheduler.outbox.get(timeout=2.0)
        assert (result.request_id, result.data) == ("live", "must-run")
        with pytest.raises(queue.Empty):
            scheduler.outbox.get(timeout=0.2)

    assert executed == ["must-run"]
    assert not scheduler.has_tombstone("drop")


def test_non_request_message_is_not_tracked_as_queued() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=1)
    scheduler.inbox.put(request("stream-only", "chunk", "stream_chunk"))

    assert not scheduler.inbox.is_reachable("stream-only")
    scheduler.abort("stream-only")

    assert "stream-only" not in scheduler.queued_aborts
    assert "stream-only" in scheduler.speculative_aborts


def test_abort_cancels_pending_future() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=1)
    future: Future = Future()
    scheduler.pending["running"] = future
    future.add_done_callback(lambda fut: scheduler.finish("running", fut))

    scheduler.abort("running")

    assert future.cancelled()
    assert "running" not in scheduler.pending
    assert future not in scheduler.aborted_futures
    assert not scheduler.has_tombstone("running")


def test_enqueue_promotes_speculative_abort_beyond_cap_reach() -> None:
    executed: list[str] = []
    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.append(payload) or payload, max_concurrency=1
    )
    scheduler.abort("victim")
    assert "victim" in scheduler.speculative_aborts

    scheduler.enqueue(request("victim", "must-not-run"))

    assert "victim" in scheduler.queued_aborts
    assert "victim" not in scheduler.speculative_aborts

    for i in range(_ABORTED_REQUEST_ID_LIMIT):
        scheduler.abort(f"newer-{i}")
    assert "victim" in scheduler.queued_aborts

    with running(scheduler):
        scheduler.inbox.put(request("live", "must-run"))
        result = scheduler.outbox.get(timeout=5.0)
        assert (result.request_id, result.data) == ("live", "must-run")
        with pytest.raises(queue.Empty):
            scheduler.outbox.get(timeout=0.2)

    assert executed == ["must-run"]
    assert not scheduler.has_tombstone("victim")


def test_enqueue_migration_is_atomic_with_inbox_put() -> None:
    put_registered = threading.Event()
    release_put = threading.Event()
    executed: list[str] = []

    class PausingInbox(CountingInbox):
        def put(self, *args, **kwargs):
            super().put(*args, **kwargs)
            put_registered.set()
            assert release_put.wait(timeout=5.0)

    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.append(payload) or payload, max_concurrency=1
    )
    scheduler.inbox = PausingInbox()
    scheduler.abort("victim")

    enqueue_thread = threading.Thread(
        target=scheduler.enqueue,
        args=(request("victim", "must-not-run"),),
        daemon=True,
    )
    enqueue_thread.start()
    assert put_registered.wait(timeout=5.0)

    acquired = scheduler.lock.acquire(blocking=False)
    try:
        assert not acquired, (
            "enqueue must hold the scheduler lock across inbox.put so cap "
            "reclamation cannot evict a marker before it is promoted"
        )
    finally:
        if acquired:
            scheduler.lock.release()
        release_put.set()
    enqueue_thread.join(timeout=5.0)
    assert not enqueue_thread.is_alive()

    assert "victim" in scheduler.queued_aborts
    for i in range(_ABORTED_REQUEST_ID_LIMIT):
        scheduler.abort(f"newer-{i}")
    assert "victim" in scheduler.queued_aborts

    with running(scheduler):
        scheduler.inbox.put(request("live", "must-run"))
        result = scheduler.outbox.get(timeout=5.0)
        assert (result.request_id, result.data) == ("live", "must-run")
        with pytest.raises(queue.Empty):
            scheduler.outbox.get(timeout=0.2)

    assert executed == ["must-run"]
    assert not scheduler.has_tombstone("victim")


def test_queued_aborts_past_cap_are_not_evicted() -> None:
    executed: list[str] = []
    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.append(payload) or payload, max_concurrency=1
    )
    total = _ABORTED_REQUEST_ID_LIMIT + 100
    for i in range(total):
        request_id = f"req-{i}"
        scheduler.inbox.put(request(request_id, request_id))
        scheduler.abort(request_id)

    assert len(scheduler.queued_aborts) == total
    assert not scheduler.speculative_aborts

    with running(scheduler):
        wait_until(lambda: not scheduler.queued_aborts, timeout=10.0)

    assert executed == []


def test_claimed_abort_survives_speculative_eviction() -> None:
    claimed = threading.Event()
    release_get = threading.Event()
    executed = threading.Event()

    class PausingInbox(CountingInbox):
        def get(self, *args, **kwargs):
            item = super().get(*args, **kwargs)
            claimed.set()
            assert release_get.wait(timeout=5.0)
            return item

    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.set() or payload, max_concurrency=1
    )
    scheduler.inbox = PausingInbox()
    scheduler.inbox.put(request("claimed", "must-not-run"))

    with running(scheduler):
        try:
            assert claimed.wait(timeout=5.0)
            scheduler.abort("claimed")
            for i in range(_ABORTED_REQUEST_ID_LIMIT):
                scheduler.abort(f"newer-{i}")
            release_get.set()

            wait_until(lambda: not scheduler.inbox.claimed_counts)
            with pytest.raises(queue.Empty):
                scheduler.outbox.get(timeout=0.3)
            assert not executed.is_set()
            assert not scheduler.has_tombstone("claimed")
        finally:
            release_get.set()


def test_abort_for_reused_id_survives_old_future_completion() -> None:
    started = threading.Event()
    release = threading.Event()
    executed: list[str] = []

    def compute(payload: str) -> str:
        executed.append(payload)
        if payload == "old":
            started.set()
            assert release.wait(timeout=5.0)
        return payload

    scheduler = ThreadedSimpleScheduler(compute, max_concurrency=1)
    with running(scheduler):
        try:
            scheduler.inbox.put(request("reused", "old"))
            assert started.wait(timeout=5.0)
            scheduler.abort("reused")
            scheduler.abort("reused")
            assert scheduler.has_tombstone("reused")

            release.set()
            wait_until(lambda: not scheduler.aborted_futures)
            assert scheduler.has_tombstone("reused")

            scheduler.inbox.put(request("reused", "new"))
            scheduler.inbox.put(request("live", "live"))
            assert scheduler.outbox.get(timeout=5.0).data == "live"
            assert executed == ["old", "live"]
            assert not scheduler.has_tombstone("reused")
        finally:
            release.set()


def test_stale_aborted_future_does_not_clear_newer_abort() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=2)
    old_future: Future = Future()
    new_future: Future = Future()
    assert old_future.set_running_or_notify_cancel()
    assert new_future.set_running_or_notify_cancel()

    scheduler.pending["reused"] = old_future
    old_future.add_done_callback(lambda fut: scheduler.finish("reused", fut))
    new_future.add_done_callback(lambda fut: scheduler.finish("reused", fut))

    scheduler.abort("reused")
    scheduler.pending["reused"] = new_future
    scheduler.abort("reused")
    old_future.set_result("old-result")
    new_future.set_result("new-result")

    with pytest.raises(queue.Empty):
        scheduler.outbox.get_nowait()
    assert not scheduler.aborted_futures


def test_stale_finish_keeps_newer_pending_future() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=2)
    old_future: Future = Future()
    new_future: Future = Future()
    scheduler.pending["reused"] = new_future

    old_future.set_result("old-result")
    scheduler.finish("reused", old_future)

    assert scheduler.pending["reused"] is new_future
    assert scheduler.outbox.get(timeout=2.0).data == "old-result"


def test_speculative_aborts_are_fifo_bounded() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=1)
    request_ids = [f"req-{i}" for i in range(_ABORTED_REQUEST_ID_LIMIT)]
    for request_id in request_ids:
        scheduler.abort(request_id)

    scheduler.abort("overflow")

    assert list(scheduler.speculative_aborts) == request_ids[5001:] + ["overflow"]


def test_running_abort_survives_speculative_eviction() -> None:
    started = threading.Event()
    release = threading.Event()

    def compute(payload: str) -> str:
        started.set()
        assert release.wait(timeout=5.0)
        return payload

    scheduler = ThreadedSimpleScheduler(compute, max_concurrency=1)
    with running(scheduler):
        try:
            scheduler.inbox.put(request("running", "must-not-return"))
            assert started.wait(timeout=5.0)
            scheduler.abort("running")
            for i in range(_ABORTED_REQUEST_ID_LIMIT + 1):
                scheduler.abort(f"newer-{i}")
            release.set()

            wait_until(lambda: not scheduler.aborted_futures)
            with pytest.raises(queue.Empty):
                scheduler.outbox.get(timeout=0.2)
        finally:
            release.set()


def test_dispatch_fn_owns_admission_and_cancellation() -> None:
    futures: dict[str, Future] = {}

    def dispatch(payload):
        future: Future = Future()
        futures[payload] = future
        return future

    scheduler = ThreadedSimpleScheduler(
        None, max_concurrency=None, dispatch_fn=dispatch
    )
    for index in range(20):
        scheduler.inbox.put(request(f"r{index}", f"r{index}"))

    with running(scheduler):
        wait_until(lambda: len(futures) == 20)
        with pytest.raises(queue.Empty):
            scheduler.outbox.get(timeout=0.1)
        futures["r3"].set_result("done")
        result = scheduler.outbox.get(timeout=2.0)
        assert (result.type, result.request_id, result.data) == ("result", "r3", "done")
        scheduler.abort("r5")
        assert futures["r5"].cancelled()
        futures["r7"].set_exception(RuntimeError("engine failure"))
        error = scheduler.outbox.get(timeout=2.0)
        assert (error.type, error.request_id) == ("error", "r7")
        assert "engine failure" in str(error.data)
        with pytest.raises(queue.Empty):
            scheduler.outbox.get(timeout=0.1)
    assert not scheduler.has_tombstone("r5")


def test_idle_scheduler_releases_input_and_result() -> None:
    """An idle scheduler must release the last payload and its consumed result without another request."""
    input_released = threading.Event()
    result_released = threading.Event()

    class Payload(str):
        pass

    def compute(payload: Payload) -> Payload:
        result = Payload(payload.upper())
        weakref.finalize(payload, input_released.set)
        weakref.finalize(result, result_released.set)
        return result

    scheduler = ThreadedSimpleScheduler(compute, max_concurrency=1)
    with running(scheduler):
        scheduler.enqueue(request("first", Payload("hello")))
        assert scheduler.outbox.get(timeout=2.0).data == "HELLO"
        assert input_released.wait(timeout=2.0)
        assert result_released.wait(timeout=2.0)

        cancelled_released = threading.Event()
        cancelled = Payload("cancelled")
        weakref.finalize(cancelled, cancelled_released.set)
        scheduler.abort("cancelled")
        scheduler.enqueue(request("cancelled", cancelled))
        del cancelled
        assert cancelled_released.wait(timeout=2.0)
        assert scheduler.outbox.empty()


def test_compute_pool_threads_carry_the_compute_pool_name() -> None:
    expected_name = "compute-pool_0"
    names: list[str] = []
    scheduler = ThreadedSimpleScheduler(
        lambda payload: names.append(threading.current_thread().name) or payload,
        max_concurrency=1,
    )
    scheduler.inbox.put(request("named", "payload"))

    with running(scheduler):
        scheduler.outbox.get(timeout=2.0)

    assert names == [expected_name], names


@pytest.mark.skipif(sys.platform != "linux", reason="comm names live in /proc")
def test_compute_pool_threads_carry_the_name_in_proc_comm() -> None:
    expected_name = "compute-pool_0"
    comms: list[str] = []

    def record_comm(payload: str) -> str:
        comm = Path(f"/proc/self/task/{threading.get_native_id()}/comm")
        comms.append(comm.read_text().strip())
        return payload

    scheduler = ThreadedSimpleScheduler(record_comm, max_concurrency=1)
    scheduler.inbox.put(request("named", "payload"))

    with running(scheduler):
        scheduler.outbox.get(timeout=2.0)

    assert comms == [expected_name], comms


def test_dispatch_fn_exception_propagates_and_cleans_up_state() -> None:
    def failing_dispatch(payload: str) -> Future:
        raise RuntimeError(f"closed engine loop for {payload}")

    scheduler = ThreadedSimpleScheduler(
        None, max_concurrency=None, dispatch_fn=failing_dispatch
    )
    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    scheduler.enqueue(request("r1", "first"))
    scheduler.enqueue(request("r2", "second"))
    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "closed engine loop for first" in str(errors[0])
        assert not scheduler.running
        assert not scheduler.pending
        assert not scheduler.inbox.claimed_counts
        assert not scheduler.has_pending_cache_writes()
        with pytest.raises(queue.Empty):
            scheduler.outbox.get_nowait()
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)


def test_broken_thread_pool_propagates_from_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_initializer() -> None:
        raise RuntimeError("worker init failed")

    scheduler = ThreadedSimpleScheduler(
        lambda payload: f"ok:{payload}",
        max_concurrency=1,
        thread_initializer=failing_initializer,
    )
    assert scheduler.executor is not None
    original_shutdown = scheduler.executor.shutdown
    shutdown_calls: list[tuple[bool, bool]] = []

    def tracking_shutdown(wait: bool = True, *, cancel_futures: bool = False) -> None:
        shutdown_calls.append((wait, cancel_futures))
        original_shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(scheduler.executor, "shutdown", tracking_shutdown)
    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        scheduler.enqueue(request("r1", "first"))
        first_error = scheduler.outbox.get(timeout=2.0)
        assert (first_error.type, first_error.request_id) == ("error", "r1")
        assert isinstance(first_error.data, BrokenThreadPool)

        scheduler.enqueue(request("r2", "second"))
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], BrokenThreadPool)
        assert not scheduler.running
        assert not scheduler.pending
        assert not scheduler.inbox.claimed_counts
        with pytest.raises(queue.Empty):
            scheduler.outbox.get_nowait()
        assert shutdown_calls == [(False, True)]
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)


def test_worker_thread_start_failure_propagates_and_shuts_down_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []
    scheduler = ThreadedSimpleScheduler(
        lambda payload: executed.append(payload) or payload,
        max_concurrency=1,
    )
    assert scheduler.executor is not None
    original_shutdown = scheduler.executor.shutdown
    shutdown_calls: list[tuple[bool, bool]] = []

    def tracking_shutdown(wait: bool = True, *, cancel_futures: bool = False) -> None:
        shutdown_calls.append((wait, cancel_futures))
        original_shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(scheduler.executor, "shutdown", tracking_shutdown)
    original_start = threading.Thread.start

    def failing_worker_start(self: threading.Thread) -> None:
        if self.name.startswith("compute-pool"):
            raise RuntimeError("cannot start worker thread")
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", failing_worker_start)
    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    scheduler.enqueue(request("r1", "first"))
    scheduler.enqueue(request("r2", "second"))
    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "cannot start worker thread" in str(errors[0])
        assert executed == []
        assert not scheduler.running
        assert not scheduler.pending
        assert not scheduler.inbox.claimed_counts
        with pytest.raises(queue.Empty):
            scheduler.outbox.get_nowait()
        assert shutdown_calls == [(False, True)]
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("use_dispatch_fn", [False, True])
def test_stop_before_start_exits_without_deadlocking_or_running_work(
    use_dispatch_fn: bool,
) -> None:
    executed: list[str] = []

    def dispatch(payload: str) -> Future:
        executed.append(payload)
        future: Future = Future()
        future.set_result(payload)
        return future

    if use_dispatch_fn:
        scheduler = ThreadedSimpleScheduler(
            None, max_concurrency=None, dispatch_fn=dispatch
        )
    else:
        scheduler = ThreadedSimpleScheduler(
            lambda payload: executed.append(payload) or payload,
            max_concurrency=1,
        )

    scheduler.inbox.put(request("r1", "must-not-run"))
    scheduler.stop()

    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        thread.join(timeout=1.0)
        assert not thread.is_alive()
        assert errors == []
        assert executed == []
        assert not scheduler.running
        with pytest.raises(queue.Empty):
            scheduler.outbox.get_nowait()
        if scheduler.executor is not None:
            with pytest.raises(RuntimeError):
                scheduler.executor.submit(lambda: None)
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)


@pytest.mark.parametrize("use_dispatch_fn", [False, True])
def test_stop_after_claim_skips_dispatch_and_releases_claim(
    use_dispatch_fn: bool,
) -> None:
    claimed = threading.Event()
    release_get = threading.Event()
    executed: list[str] = []

    class PausingInbox(CountingInbox):
        def get(self, *args, **kwargs):
            item = super().get(*args, **kwargs)
            if item.type == "new_request":
                claimed.set()
                assert release_get.wait(timeout=5.0)
            return item

    def closed_loop_dispatch(payload: str) -> Future:
        executed.append(payload)
        raise RuntimeError(f"dispatched after stop: {payload}")

    if use_dispatch_fn:
        scheduler = ThreadedSimpleScheduler(
            None, max_concurrency=None, dispatch_fn=closed_loop_dispatch
        )
    else:
        scheduler = ThreadedSimpleScheduler(
            lambda payload: executed.append(payload) or payload,
            max_concurrency=1,
        )
    scheduler.inbox = PausingInbox()
    scheduler.inbox.put(request("r1", "must-not-run"))

    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        assert claimed.wait(timeout=5.0)
        scheduler.stop()
        release_get.set()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert errors == []
        assert executed == []
        assert not scheduler.running
        assert not scheduler.inbox.claimed_counts
        with pytest.raises(queue.Empty):
            scheduler.outbox.get_nowait()
    finally:
        release_get.set()
        scheduler.stop()
        thread.join(timeout=5.0)


def test_start_after_stop_exits_immediately() -> None:
    scheduler = ThreadedSimpleScheduler(lambda payload: payload, max_concurrency=1)
    with running(scheduler):
        scheduler.enqueue(request("r1", "ok"))
        assert scheduler.outbox.get(timeout=2.0).data == "ok"

    errors: list[BaseException] = []

    def run_start() -> None:
        try:
            scheduler.start()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_start, daemon=True)
    thread.start()
    try:
        thread.join(timeout=1.0)
        assert not thread.is_alive()
        assert errors == []
        assert not scheduler.running
    finally:
        scheduler.stop()
        thread.join(timeout=5.0)
