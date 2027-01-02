# SPDX-License-Identifier: Apache-2.0
"""Gather window of batched session hooks: an idle stage waits briefly for more appends."""

import asyncio
import queue
import time

import pytest

from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import SessionAppend, SessionScheduler
from tests.unit_test.scheduling.test_session_batch import (
    RecordingHooks,
    SequentialHooks,
    message,
    opens,
)

WINDOW_SECONDS = 0.03
HOOK_SECONDS = 0.01
GAP_SECONDS = 0.005
# Wide enough that one refresh carries the gap past the window.
WIDE_GAP_SECONDS = 0.025


class WindowHooks(RecordingHooks):
    gather_window_ms = WINDOW_SECONDS * 1000


class IdleSessionHooks(WindowHooks):
    """Appends of session a carry no work, so waiting for peers cannot batch them."""

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return not payload.request_id.startswith("a")


class GapHooks(WindowHooks):
    gather_gap_ms = GAP_SECONDS * 1000


class ListeningPeerGapHooks(GapHooks):
    """Appends of session c carry no work, so they cannot refresh the gap."""

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return not payload.request_id.startswith("c")


class WideGapHooks(WindowHooks):
    gather_gap_ms = WIDE_GAP_SECONDS * 1000


class GapAtWindowHooks(WindowHooks):
    gather_gap_ms = WINDOW_SECONDS * 1000


class ZeroWindowGapHooks(RecordingHooks):
    gather_window_ms = 0.0
    gather_gap_ms = GAP_SECONDS * 1000


class ScriptedInbox:
    """Inbox whose messages arrive at scripted times on a clock the test advances."""

    def __init__(self) -> None:
        self.now_seconds = 0.0
        self.arrivals: list[tuple[float, IncomingMessage]] = []
        self.timeouts: list[float] = []

    def get(self, timeout: float) -> IncomingMessage:
        self.timeouts.append(timeout)
        if self.arrivals and self.arrivals[0][0] <= self.now_seconds + timeout:
            self.now_seconds = max(self.now_seconds, self.arrivals[0][0])
            return self.arrivals.pop(0)[1]
        else:
            self.now_seconds += timeout
            raise queue.Empty

    def get_nowait(self) -> IncomingMessage:
        if self.empty():
            raise queue.Empty
        else:
            return self.arrivals.pop(0)[1]

    def empty(self) -> bool:
        return not self.arrivals or self.arrivals[0][0] > self.now_seconds


class TimedWindowHooks(WindowHooks):
    """Each batched call takes HOOK_SECONDS on the scripted clock."""

    def __init__(self, inbox: ScriptedInbox) -> None:
        super().__init__()
        self.inbox = inbox

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        self.inbox.now_seconds += HOOK_SECONDS
        return super().append_batch(appends)


def script_arrivals(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: SessionScheduler,
    inbox: ScriptedInbox,
    session_ids: str,
    arrivals: list[tuple[str, float]],
) -> None:
    """Open the sessions, then make the scripted arrivals the scheduler's inbox and clock."""
    for queued in opens(*session_ids):
        scheduler.register_operation(queued)
        scheduler.compute(queued.data)
    for request_id, seconds in arrivals:
        operation, _, session_id = request_id.rpartition("-")
        if operation:
            queued = message(request_id, operation, session_id)
        else:
            queued = message(request_id, "append", request_id[0])
        scheduler.register_operation(queued)
        inbox.arrivals.append((seconds, queued))
    scheduler.inbox = inbox
    monkeypatch.setattr(time, "monotonic", lambda: inbox.now_seconds)


def run_next_batch(scheduler: SessionScheduler, inbox: ScriptedInbox) -> list[str]:
    """Move the clock to the next arrival, then collect a batch and run it through run_batch."""
    inbox.now_seconds = max(inbox.now_seconds, inbox.arrivals[0][0])
    batch = scheduler.collect_batch(inbox.get_nowait())
    loop = asyncio.new_event_loop()
    try:
        scheduler.run_batch(batch, loop)
    finally:
        loop.close()
    return [queued.request_id for queued in batch]


def collect_one_batch(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: SessionScheduler,
    session_ids: str,
    arrivals: list[tuple[str, float]],
) -> tuple[float, list[str]]:
    """Collect the first batch, returning the scripted clock at dispatch and the batch's request ids."""
    inbox = ScriptedInbox()
    script_arrivals(monkeypatch, scheduler, inbox, session_ids, arrivals)
    inbox.now_seconds = max(inbox.now_seconds, inbox.arrivals[0][0])
    batch = scheduler.collect_batch(inbox.get_nowait())
    return inbox.now_seconds, [queued.request_id for queued in batch]


def run_batches(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: SessionScheduler,
    session_ids: str,
    arrivals: list[tuple[str, float]],
) -> list[list[str]]:
    inbox = ScriptedInbox()
    script_arrivals(monkeypatch, scheduler, inbox, session_ids, arrivals)
    batches: list[list[str]] = []
    while inbox.arrivals:
        batches.append(run_next_batch(scheduler, inbox))
    return batches


@pytest.mark.parametrize(
    "hooks_class, session_ids, arrivals, batches, waits",
    [
        (WindowHooks, "abc", [("a0", 0), ("b0", 0.005)], [["a0", "b0"]], 2),
        (WindowHooks, "abc", [("a0", 0), ("b0", 0.05)], [["a0"], ["b0"]], 2),
        (WindowHooks, "ab", [("open-c", 0), ("a0", 0)], [["open-c", "a0"]], 0),
        (WindowHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0", "b0"]], 1),
        (SequentialHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 0),
        (RecordingHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 0),
        (IdleSessionHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 1),
        (IdleSessionHooks, "ab", [("b0", 0), ("a0", 0.005)], [["b0", "a0"]], 1),
    ],
    ids=[
        "appends-inside-the-window-share-one-call",
        "append-after-the-window-runs-in-a-second-call",
        "open-is-not-held",
        "wait-ends-once-every-open-session-has-an-append",
        "unbatched-hooks-never-wait",
        "zero-window-never-waits",
        "appends-without-work-are-not-held",
        "an-append-with-work-still-gathers-idle-peers",
    ],
)
def test_idle_stage_gathers_appends_within_the_window(
    monkeypatch, hooks_class, session_ids, arrivals, batches, waits
):
    scheduler = SessionScheduler(hooks_class(), max_concurrency=1)
    assert run_batches(monkeypatch, scheduler, session_ids, arrivals) == batches
    assert len(scheduler.inbox.timeouts) == waits


def test_hooks_without_session_batches_never_wait(monkeypatch):
    scheduler = SessionScheduler(WindowHooks(), batch_sessions=False)
    arrivals = [("a0", 0), ("b0", 0.005)]
    assert run_batches(monkeypatch, scheduler, "ab", arrivals) == [["a0"], ["b0"]]
    assert scheduler.inbox.timeouts == []


def test_an_ordinary_request_in_the_batch_is_neither_held_nor_fatal(monkeypatch):
    """A message without session metadata has no arrival; the batch runs without waiting."""
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(IdleSessionHooks(), max_concurrency=1)
    script_arrivals(monkeypatch, scheduler, inbox, "ab", [])
    plain = IncomingMessage(
        "plain-0", "new_request", StagePayload("plain-0", OmniRequest(None), {})
    )
    scheduler.register_operation(plain)
    inbox.arrivals.append((0.0, plain))

    assert run_next_batch(scheduler, inbox) == ["plain-0"]
    assert inbox.timeouts == []


class IdleTimedHooks(TimedWindowHooks):
    """Appends of session a carry no work, and every batched call takes HOOK_SECONDS."""

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return not payload.request_id.startswith("a")


def test_an_unheld_batch_does_not_make_the_next_append_skip_its_wait(monkeypatch):
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(IdleTimedHooks(inbox))
    arrivals = [("a0", 0), ("b0", HOOK_SECONDS / 2), ("c0", 0.1)]
    script_arrivals(monkeypatch, scheduler, inbox, "abc", arrivals)

    assert run_next_batch(scheduler, inbox) == ["a0"]
    assert not scheduler.is_backlogged
    assert inbox.timeouts == []

    assert run_next_batch(scheduler, inbox) == ["b0"]
    assert len(inbox.timeouts) == 1


def test_work_arriving_during_a_hook_skips_the_next_wait_until_the_queue_drains(
    monkeypatch,
):
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(TimedWindowHooks(inbox))
    arrivals = [("a0", 0), ("b0", WINDOW_SECONDS + HOOK_SECONDS / 2), ("c0", 0.1)]
    script_arrivals(monkeypatch, scheduler, inbox, "abc", arrivals)

    assert run_next_batch(scheduler, inbox) == ["a0"]
    assert scheduler.is_backlogged
    assert len(inbox.timeouts) == 1

    assert run_next_batch(scheduler, inbox) == ["b0"]
    assert not scheduler.is_backlogged
    assert len(inbox.timeouts) == 1

    assert run_next_batch(scheduler, inbox) == ["c0"]
    assert len(inbox.timeouts) == 2


@pytest.mark.parametrize(
    "hooks_class, session_ids, arrivals, dispatch_seconds, batch",
    [
        (
            WindowHooks,
            "abc",
            [("a0", 0), ("b0", 0.002)],
            WINDOW_SECONDS,
            ["a0", "b0"],
        ),
        (
            GapHooks,
            "abc",
            [("a0", 0), ("b0", 0.002)],
            0.002 + GAP_SECONDS,
            ["a0", "b0"],
        ),
        (
            GapHooks,
            "abcd",
            [("a0", 0), ("b0", 0.002), ("c0", 0.005)],
            0.005 + GAP_SECONDS,
            ["a0", "b0", "c0"],
        ),
        (
            GapHooks,
            "abc",
            [("a0", 0), ("b0", 0.002), ("c0", 0.005)],
            0.005,
            ["a0", "b0", "c0"],
        ),
        (GapHooks, "abc", [("a0", 0)], GAP_SECONDS, ["a0"]),
        (
            WideGapHooks,
            "abc",
            [("a0", 0), ("b0", 0.01)],
            WINDOW_SECONDS,
            ["a0", "b0"],
        ),
        (
            ListeningPeerGapHooks,
            "abcd",
            [("a0", 0), ("b0", 0.002), ("c0", 0.005)],
            0.002 + GAP_SECONDS,
            ["a0", "b0", "c0"],
        ),
        (
            GapHooks,
            "abcd",
            [("a0", 0), ("b0", 0.002), ("a1", 0.005)],
            0.002 + GAP_SECONDS,
            ["a0", "b0", "a1"],
        ),
        (
            GapHooks,
            "abc",
            [("a0", 0), ("b0", 0.002), ("c0", 0.009)],
            0.002 + GAP_SECONDS,
            ["a0", "b0"],
        ),
        (
            GapAtWindowHooks,
            "abc",
            [("a0", 0), ("b0", 0.002)],
            WINDOW_SECONDS,
            ["a0", "b0"],
        ),
        (ZeroWindowGapHooks, "abc", [("a0", 0), ("b0", 0.002)], 0.0, ["a0"]),
    ],
    ids=[
        "without-a-gap-the-whole-window-is-waited-out",
        "two-sessions-and-a-quiet-gap-dispatch-early",
        "a-session-joining-inside-the-gap-extends-the-wait",
        "every-open-session-present-still-ends-the-wait-first",
        "a-lone-gathering-session-exits-at-the-gap",
        "the-gap-never-outlasts-the-window",
        "a-listening-append-does-not-refresh-the-gap",
        "a-second-append-of-one-session-does-not-refresh-the-gap",
        "a-session-arriving-after-the-gap-waits-for-the-next-batch",
        "a-gap-at-the-window-leaves-the-window-in-charge",
        "a-zero-window-ignores-the-gap",
    ],
)
def test_gather_gap_ends_the_wait_once_arrivals_stop(
    monkeypatch, hooks_class, session_ids, arrivals, dispatch_seconds, batch
):
    scheduler = SessionScheduler(hooks_class(), max_concurrency=1)
    dispatched_at, collected = collect_one_batch(
        monkeypatch, scheduler, session_ids, arrivals
    )
    assert dispatched_at == pytest.approx(dispatch_seconds)
    assert collected == batch


def test_two_open_sessions_still_take_the_gap_exit(monkeypatch):
    """One conversation talking while the other stays silent is the case the gap is for."""
    scheduler = SessionScheduler(GapHooks(), max_concurrency=1, max_open_sessions=2)
    assert scheduler.can_exit_on_arrival_gap
    dispatched_at, collected = collect_one_batch(
        monkeypatch, scheduler, "ab", [("a0", 0)]
    )
    assert dispatched_at == pytest.approx(GAP_SECONDS)
    assert collected == ["a0"]


def test_two_open_sessions_without_a_gap_wait_out_the_window(monkeypatch):
    scheduler = SessionScheduler(WindowHooks(), max_concurrency=1, max_open_sessions=2)
    dispatched_at, collected = collect_one_batch(
        monkeypatch, scheduler, "ab", [("a0", 0)]
    )
    assert dispatched_at == pytest.approx(WINDOW_SECONDS)
    assert collected == ["a0"]


def test_a_backlogged_stage_does_not_wait_for_a_gap(monkeypatch):
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(GapHooks(), max_concurrency=1)
    script_arrivals(monkeypatch, scheduler, inbox, "abc", [("a0", 0), ("b0", 0.002)])
    scheduler.is_backlogged = True

    batch = scheduler.collect_batch(inbox.get_nowait())
    assert [queued.request_id for queued in batch] == ["a0"]
    assert inbox.timeouts == []
