# SPDX-License-Identifier: Apache-2.0
"""Tests for SimpleScheduler batch coalescing window admission.

Kept out of test_scheduler.py for the same reason as
test_simple_scheduler_concurrent.py: that module imports torch at top level.
"""

from __future__ import annotations

import threading
import time
import weakref
from typing import Any
from unittest.mock import Mock

import pytest

from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

WINDOW_MS = 200


def msg(request_id: str) -> IncomingMessage:
    return IncomingMessage(type="new_request", request_id=request_id, data=request_id)


def batching_scheduler(**kwargs: Any) -> SimpleScheduler:
    return SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: list(payloads),
        max_batch_size=32,
        max_batch_wait_ms=WINDOW_MS,
        **kwargs,
    )


def run(
    scheduler: SimpleScheduler, messages: list[IncomingMessage], output_count: int
) -> tuple[list[Any], float]:
    """Return the results plus the milliseconds spent dispatching them.

    Note (wenyao): enqueue before start and stop the clock at the last result,
    or the scheduler's 100ms idle and shutdown polls swamp the window.
    """
    for message in messages:
        scheduler.inbox.put(message)
    thread = threading.Thread(target=scheduler.start, daemon=True)
    start = time.monotonic()
    thread.start()
    try:
        results = [scheduler.outbox.get(timeout=5.0) for _ in range(output_count)]
        return results, (time.monotonic() - start) * 1000
    finally:
        scheduler.stop()
        thread.join(timeout=2.0)


def test_idle_stage_does_not_wait_out_the_coalescing_window() -> None:
    scheduler = batching_scheduler(batch_wait_when_idle=False)
    _, elapsed_ms = run(scheduler, [msg("r1")], output_count=1)
    assert (
        elapsed_ms < WINDOW_MS / 2
    ), f"lone request waited {elapsed_ms:.1f}ms of the {WINDOW_MS}ms window"


def test_idle_batch_wait_remains_the_default_contract() -> None:
    scheduler = batching_scheduler()
    _, elapsed_ms = run(scheduler, [msg("r1")], output_count=1)
    assert (
        elapsed_ms >= WINDOW_MS / 2
    ), f"default batch wait dispatched after only {elapsed_ms:.1f}ms"


def test_backlog_still_coalesces_into_one_batch() -> None:
    seen_batches: list[int] = []
    scheduler = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: (
            seen_batches.append(len(payloads)) or list(payloads)
        ),
        max_batch_size=32,
        max_batch_wait_ms=WINDOW_MS,
        batch_wait_when_idle=False,
    )
    run(scheduler, [msg(f"r{i}") for i in range(8)], output_count=8)
    assert seen_batches, "batch compute never ran"
    assert max(seen_batches) > 1, f"backlog was not coalesced: {seen_batches}"


def test_late_arrival_joins_batch_once_a_backlog_exists() -> None:
    seen_batches: list[int] = []

    def batch_fn(payloads: list[Any]) -> list[Any]:
        seen_batches.append(len(payloads))
        return list(payloads)

    scheduler = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=batch_fn,
        max_batch_size=32,
        max_batch_wait_ms=WINDOW_MS,
        batch_wait_when_idle=False,
    )
    scheduler.inbox.put(msg("r1"))
    scheduler.inbox.put(msg("r2"))
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        time.sleep(WINDOW_MS / 4 / 1000)
        scheduler.inbox.put(msg("r3"))
        results = [scheduler.outbox.get(timeout=5.0) for _ in range(3)]
    finally:
        scheduler.stop()
        thread.join(timeout=2.0)
    assert len(results) == 3
    assert max(seen_batches) >= 3, f"straggler did not join: {seen_batches}"


def test_a_waiting_scheduler_does_not_hold_the_payload_that_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next message can take long to come, and a payload can be large."""
    # note (Yanchuan): pytest keeps log records, and this one holds the traceback of the failure.
    monkeypatch.setattr("sglang_omni.scheduling.simple_scheduler.logger", Mock())
    scheduler = SimpleScheduler(lambda payload: 1 / 0)
    payload = threading.Event()
    payload_reference = weakref.ref(payload)
    scheduler.inbox.put(IncomingMessage("last", "new_request", payload))
    del payload

    def next_message() -> IncomingMessage:
        if scheduler.inbox.empty():
            assert scheduler.outbox.get_nowait().type == "error"
            assert payload_reference() is None
            scheduler.stop()
        else:
            pass
        return scheduler.inbox.get()

    monkeypatch.setattr(scheduler, "next_message", next_message)
    scheduler.start()
