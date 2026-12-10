# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import threading
from types import SimpleNamespace

from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.types import DeferredAdmission


class StubScheduler:
    admit_or_defer_built_request = OmniScheduler.admit_or_defer_built_request
    drain_request_admission_results = OmniScheduler.drain_request_admission_results

    def __init__(self) -> None:
        self.request_admission_lock = threading.RLock()
        self.pending_request_admissions: dict = {}
        self.aborted_request_ids: set[str] = set()
        self.admitted: list[str] = []
        self.errors: list[tuple[str, Exception]] = []

    def enqueue_built_request(
        self,
        payload,
        pending_stream_done,
        req_data,
        *,
        request_admission_lock_held=False,
    ) -> None:
        del pending_stream_done, request_admission_lock_held
        self.admitted.append(req_data.req.rid)

    def emit_request_error(self, request_id: str, exc: Exception) -> None:
        self.errors.append((request_id, exc))

    def abort(self, request_id: str) -> None:
        self.aborted_request_ids.add(request_id)
        self.pending_request_admissions.pop(request_id, None)


def make_deferred(request_id: str):  # noqa: ANN202
    future: concurrent.futures.Future[None] = concurrent.futures.Future()
    payload = SimpleNamespace(request_id=request_id)
    value = SimpleNamespace(req=SimpleNamespace(rid=request_id))
    return payload, value, future, DeferredAdmission(value=value, ready=future)


def test_request_waits_outside_lm_queue_until_dependency_completes() -> None:
    scheduler = StubScheduler()
    payload, _, future, deferred = make_deferred("r1")

    scheduler.admit_or_defer_built_request(payload, False, deferred)
    assert scheduler.admitted == []
    assert list(scheduler.pending_request_admissions) == ["r1"]

    future.set_result(None)
    scheduler.drain_request_admission_results()
    assert scheduler.admitted == ["r1"]
    assert scheduler.pending_request_admissions == {}


def test_aborted_deferred_request_is_never_admitted() -> None:
    scheduler = StubScheduler()
    payload, _, future, deferred = make_deferred("r1")
    scheduler.admit_or_defer_built_request(payload, False, deferred)

    scheduler.aborted_request_ids.add("r1")
    future.set_result(None)
    scheduler.drain_request_admission_results()

    assert scheduler.admitted == []
    assert scheduler.pending_request_admissions == {}
    assert not future.cancelled()


def test_failed_dependency_emits_error_without_admission() -> None:
    scheduler = StubScheduler()
    payload, _, future, deferred = make_deferred("r1")
    scheduler.admit_or_defer_built_request(payload, False, deferred)

    future.set_exception(RuntimeError("encode failed"))
    scheduler.drain_request_admission_results()

    assert scheduler.admitted == []
    assert len(scheduler.errors) == 1
    assert scheduler.errors[0][0] == "r1"
    assert "encode failed" in str(scheduler.errors[0][1])
    assert "r1" in scheduler.aborted_request_ids


class WaitPolicyScheduler:
    request_build_queue_fits_workers = OmniScheduler.request_build_queue_fits_workers

    def __init__(
        self,
        *,
        workers: int = 8,
        pending: int = 0,
        backlog: int = 0,
        has_executor: bool = True,
    ) -> None:
        self.request_admission_lock = threading.RLock()
        self.request_build_max_workers = workers
        self.request_build_executor = object() if has_executor else None
        self.pending_request_builds = {f"p{i}": None for i in range(pending)}
        self.backlogged_request_build_payloads = [object() for _ in range(backlog)]


def test_request_build_queue_fits_workers_when_builds_fit_in_pool() -> None:
    scheduler = WaitPolicyScheduler(workers=8, pending=8, backlog=0)
    assert scheduler.request_build_queue_fits_workers() is True

    scheduler = WaitPolicyScheduler(workers=8, pending=1, backlog=0)
    assert scheduler.request_build_queue_fits_workers() is True


def test_defer_admission_when_build_backlog_exceeds_workers() -> None:
    scheduler = WaitPolicyScheduler(workers=8, pending=8, backlog=1)
    assert scheduler.request_build_queue_fits_workers() is False

    scheduler = WaitPolicyScheduler(workers=8, pending=9, backlog=0)
    assert scheduler.request_build_queue_fits_workers() is False


def test_keep_deferred_admission_without_build_executor() -> None:
    scheduler = WaitPolicyScheduler(workers=1, pending=0, backlog=0, has_executor=False)
    assert scheduler.request_build_queue_fits_workers() is False


class IdleScheduler:
    sleep_during_idle = OmniScheduler.sleep_during_idle
    wait_for_admission_wakeup = OmniScheduler.wait_for_admission_wakeup

    def __init__(self, *, wake_on_admission_ready: bool) -> None:
        self.request_admission_lock = threading.RLock()
        self.pending_request_builds: dict = {}
        self.pending_request_admissions: dict = {}
        self.admission_wake_event = (
            threading.Event() if wake_on_admission_ready else None
        )
        self.admission_wake_watched: dict = {}

    def hold(self, request_id: str):  # noqa: ANN202
        payload, _, future, deferred = make_deferred(request_id)
        self.pending_request_admissions[request_id] = (payload, False, deferred)
        return future


def test_admission_wake_is_off_by_default_and_keeps_polling(monkeypatch) -> None:
    import inspect

    from sglang_omni.scheduling import omni_scheduler

    default = (
        inspect.signature(OmniScheduler.__init__)
        .parameters["wake_on_admission_ready"]
        .default
    )
    assert default is False
    scheduler = IdleScheduler(wake_on_admission_ready=False)
    scheduler.hold("r1")
    sleeps: list[float] = []
    monkeypatch.setattr(omni_scheduler.time, "sleep", sleeps.append)

    scheduler.sleep_during_idle()

    assert sleeps == [0.0001]


def test_admission_wake_returns_when_deferred_future_completes(monkeypatch) -> None:
    import time

    from sglang_omni.scheduling import omni_scheduler

    # A long safety-net timeout shows the completion, not the timeout, wakes the loop.
    monkeypatch.setattr(omni_scheduler, "_ADMISSION_WAKE_TIMEOUT_S", 30.0)
    scheduler = IdleScheduler(wake_on_admission_ready=True)
    future = scheduler.hold("r1")
    timer = threading.Timer(0.02, future.set_result, args=(None,))
    start = time.monotonic()
    timer.start()
    try:
        scheduler.sleep_during_idle()
    finally:
        timer.join()
    assert time.monotonic() - start < 5.0
    assert future.done()
    # The finished future is not held past the wait that saw it complete.
    assert scheduler.admission_wake_watched == {}

    # A future that finished before the scheduler parked wakes it at once.
    scheduler.pending_request_admissions.clear()
    scheduler.hold("r2").set_result(None)
    scheduler.admission_wake_event.clear()
    start = time.monotonic()
    scheduler.sleep_during_idle()
    assert time.monotonic() - start < 5.0


def test_admission_wake_returns_on_new_inbox_message(monkeypatch) -> None:
    import time

    from sglang_omni.scheduling import omni_scheduler

    monkeypatch.setattr(omni_scheduler, "_ADMISSION_WAKE_TIMEOUT_S", 30.0)
    scheduler = IdleScheduler(wake_on_admission_ready=True)
    scheduler.hold("r1")
    inbox = omni_scheduler.AdmissionWakeQueue(scheduler.admission_wake_event)
    timer = threading.Timer(0.02, inbox.put, args=("msg",))
    start = time.monotonic()
    timer.start()
    try:
        scheduler.sleep_during_idle()
    finally:
        timer.join()
    assert time.monotonic() - start < 5.0
    assert inbox.get_nowait() == "msg"


def test_admission_wake_timeout_bounds_unsignaled_wait() -> None:
    import time

    scheduler = IdleScheduler(wake_on_admission_ready=True)
    scheduler.hold("r1")
    start = time.monotonic()
    scheduler.sleep_during_idle()
    assert time.monotonic() - start < 1.0
    assert not scheduler.admission_wake_event.is_set()
    # Each pending future is watched once, and finished ones are dropped.
    scheduler.sleep_during_idle()
    assert len(scheduler.admission_wake_watched) == 1
    scheduler.pending_request_admissions.clear()
    scheduler.hold("r2")
    scheduler.sleep_during_idle()
    assert len(scheduler.admission_wake_watched) == 1
    # Once nothing waits, the watched futures are released.
    import queue

    scheduler.pending_request_admissions.clear()
    scheduler.tp_size = 1
    scheduler.inbox = queue.Queue()
    scheduler.inbox.put("msg")
    scheduler.sleep_during_idle()
    assert scheduler.admission_wake_watched == {}
    assert scheduler.idle_wait_message == "msg"


def test_cohere_config_turns_admission_wake_on() -> None:
    from sglang_omni.models.cohere_asr_v2.config import CohereAsrV2PipelineConfig

    stage = CohereAsrV2PipelineConfig.model_fields["stages"].default[0]
    assert stage.factory.model_extra["wake_on_admission_ready"] is True
