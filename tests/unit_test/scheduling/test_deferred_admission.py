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


def test_already_failed_dependency_emits_error_without_admission() -> None:
    scheduler = StubScheduler()
    payload, _, future, deferred = make_deferred("r1")
    future.set_exception(RuntimeError("cached attachment failed"))

    scheduler.admit_or_defer_built_request(payload, False, deferred)
    scheduler.drain_request_admission_results()

    assert scheduler.admitted == []
    assert len(scheduler.errors) == 1
    assert scheduler.errors[0][0] == "r1"
    assert "cached attachment failed" in str(scheduler.errors[0][1])
    assert "r1" in scheduler.aborted_request_ids


class WaitPolicyScheduler:
    pending_build_count = OmniScheduler.pending_build_count
    request_build_queue_fits_workers = OmniScheduler.request_build_queue_fits_workers

    def __init__(
        self,
        *,
        workers: int = 8,
        pending: int = 0,
        early_builds: int = 0,
        backlog: int = 0,
        has_executor: bool = True,
    ) -> None:
        self.request_admission_lock = threading.RLock()
        self.request_build_max_workers = workers
        self.request_build_executor = object() if has_executor else None
        self.pending_request_builds = {f"p{i}": None for i in range(pending)}
        self.early_request_builds = early_builds > 0
        self.early_request_build_futures = {f"e{i}": None for i in range(early_builds)}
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


def test_early_builds_count_toward_worker_capacity() -> None:
    scheduler = WaitPolicyScheduler(workers=8, pending=7, early_builds=1)
    assert scheduler.request_build_queue_fits_workers() is True

    scheduler = WaitPolicyScheduler(workers=8, pending=7, early_builds=2)
    assert scheduler.request_build_queue_fits_workers() is False


def test_keep_deferred_admission_without_build_executor() -> None:
    scheduler = WaitPolicyScheduler(workers=1, pending=0, backlog=0, has_executor=False)
    assert scheduler.request_build_queue_fits_workers() is False
