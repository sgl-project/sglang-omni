# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU unit tests for SimpleScheduler FIFO abort eviction."""

from __future__ import annotations

import threading

from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler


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
