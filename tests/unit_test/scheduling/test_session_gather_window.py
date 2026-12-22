# SPDX-License-Identifier: Apache-2.0
"""Gather window of batched session hooks: an idle stage waits briefly for more appends."""

import asyncio
import queue
import time

import pytest

from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import (
    AppendArrival,
    OperationRegistrar,
    SessionAppend,
    SessionScheduler,
)
from tests.unit_test.scheduling.test_session_batch import (
    RecordingHooks,
    SequentialHooks,
    message,
    opens,
)

WINDOW_SECONDS = 0.03
HOOK_SECONDS = 0.01
UNIT_MS = 40.0
STREAM_WINDOW_MS = 10.0


class WindowHooks(RecordingHooks):
    gather_window_ms = WINDOW_SECONDS * 1000


class IdleSessionHooks(WindowHooks):
    """Appends of session a carry no work, so waiting for peers cannot batch them."""

    def gathers_peers(self, payload: StagePayload, chunk: TimedChunk) -> bool:
        return not payload.request_id.startswith("a")


class NamedPeerHooks(WindowHooks):
    """The window waits for sessions a and b, whether they are open or not."""

    def sessions_to_wait_for(
        self,
        latest_arrivals: dict[SessionIdentity, AppendArrival | None],
        now_seconds: float,
        deadline_seconds: float,
    ) -> set[SessionIdentity]:
        return {SessionIdentity("a"), SessionIdentity("b")}


class ArrivalRecordingHooks(WindowHooks):
    """Records what the scheduler hands the hooks, and waits for no session."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict[SessionIdentity, AppendArrival | None]] = []

    def sessions_to_wait_for(
        self,
        latest_arrivals: dict[SessionIdentity, AppendArrival | None],
        now_seconds: float,
        deadline_seconds: float,
    ) -> set[SessionIdentity]:
        self.seen.append(dict(latest_arrivals))
        return set()


class ScriptedInbox:
    """Inbox on a clock the test advances: a message reaches the stage at its scripted time, where it is registered as SessionInbox.put does, and is handed out from then on."""

    def __init__(self) -> None:
        self.now_seconds = 0.0
        self.register: OperationRegistrar | None = None
        self.registrations: list[tuple[float, IncomingMessage]] = []
        self.arrivals: list[tuple[float, IncomingMessage]] = []
        self.timeouts: list[float] = []

    def schedule(
        self,
        queued: IncomingMessage,
        seconds: float,
        visible_after_seconds: float = 0.0,
    ) -> None:
        """Register queued at seconds; the inbox hands it out visible_after_seconds later."""
        self.registrations.append((seconds, queued))
        self.registrations.sort(key=lambda registration: registration[0])
        self.arrivals.append((seconds + visible_after_seconds, queued))
        self.arrivals.sort(key=lambda arrival: arrival[0])

    def register_reached(self) -> None:
        """Register every message whose time has come, each at its own time on the clock."""
        assert self.register is not None, "script_arrivals sets the registrar"
        now_seconds = self.now_seconds
        while self.registrations and self.registrations[0][0] <= now_seconds:
            seconds, queued = self.registrations.pop(0)
            self.now_seconds = seconds
            self.register(queued)
        self.now_seconds = now_seconds

    def get(self, timeout: float) -> IncomingMessage:
        if timeout < 0:
            raise ValueError("'timeout' must be a non-negative number")
        else:
            pass
        self.timeouts.append(timeout)
        if self.arrivals and self.arrivals[0][0] <= self.now_seconds + timeout:
            self.now_seconds = max(self.now_seconds, self.arrivals[0][0])
            self.register_reached()
            return self.arrivals.pop(0)[1]
        else:
            self.now_seconds += timeout
            self.register_reached()
            raise queue.Empty

    def get_nowait(self) -> IncomingMessage:
        self.register_reached()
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


class DueWindowHooks(TimedWindowHooks):
    """Waits for peers whose next unit is due by the deadline, including after a busy step."""

    gather_window_ms = STREAM_WINDOW_MS
    should_gather_when_backlogged = True

    def sessions_to_wait_for(
        self,
        latest_arrivals: dict[SessionIdentity, AppendArrival | None],
        now_seconds: float,
        deadline_seconds: float,
    ) -> set[SessionIdentity]:
        awaited_sessions: set[SessionIdentity] = set()
        for session_identity, latest_arrival in latest_arrivals.items():
            if latest_arrival is None or latest_arrival.eos:
                pass
            else:
                unit_seconds = latest_arrival.duration_ms / 1000.0
                due_seconds = latest_arrival.arrival_seconds + unit_seconds
                if (
                    due_seconds <= deadline_seconds
                    and now_seconds <= due_seconds + 0.5 * unit_seconds
                ):
                    awaited_sessions.add(session_identity)
                else:
                    pass
        return awaited_sessions


def scripted_message(request_id: str) -> IncomingMessage:
    """open-a, close-a and control-a are those operations of session a; any other id, like a1, is unit 1 of session a, UNIT_MS long."""
    operation, _, session_id = request_id.rpartition("-")
    if operation == "control":
        session_operation = SessionOperation(
            operation="control",
            session_identity=SessionIdentity(session_id),
            stages=("speech",),
            chunk=TimedChunk("control", 0.0, 0.0, 0, b""),
        )
    elif operation == "open":
        return message(request_id, "open", session_id)
    elif operation == "close":
        return message(request_id, "close", session_id)
    else:
        sequence = int(request_id[1:])
        session_operation = SessionOperation(
            operation="append",
            session_identity=SessionIdentity(request_id[0]),
            stages=("speech",),
            chunk=TimedChunk("audio", sequence * UNIT_MS, UNIT_MS, sequence, b"x"),
        )
    request = OmniRequest(
        None, metadata={SESSION_METADATA_KEY: session_operation.to_dict()}
    )
    return IncomingMessage(
        request_id, "new_request", StagePayload(request_id, request, {})
    )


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
        inbox.schedule(scripted_message(request_id), seconds)
    inbox.register = scheduler.register_operation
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


def run_batches(
    monkeypatch: pytest.MonkeyPatch,
    scheduler: SessionScheduler,
    inbox: ScriptedInbox,
    session_ids: str,
    arrivals: list[tuple[str, float]],
) -> list[list[str]]:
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
        (
            WindowHooks,
            "abcd",
            [("a0", 0), ("b0", WINDOW_SECONDS), ("c0", WINDOW_SECONDS)],
            [["a0", "b0"], ["c0"]],
            1,
        ),
        (SequentialHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 0),
        (RecordingHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 0),
        (IdleSessionHooks, "ab", [("a0", 0), ("b0", 0.005)], [["a0"], ["b0"]], 1),
        (IdleSessionHooks, "ab", [("b0", 0), ("a0", 0.005)], [["b0", "a0"]], 1),
        (NamedPeerHooks, "abcd", [("a0", 0), ("b0", 0.005)], [["a0", "b0"]], 1),
        (NamedPeerHooks, "ac", [("a0", 0)], [["a0"]], 0),
    ],
    ids=[
        "appends-inside-the-window-share-one-call",
        "append-after-the-window-runs-in-a-second-call",
        "open-is-not-held",
        "wait-ends-once-every-open-session-has-an-append",
        "wait-ends-at-the-deadline-with-more-appends-ready",
        "unbatched-hooks-never-wait",
        "zero-window-never-waits",
        "appends-without-work-are-not-held",
        "an-append-with-work-still-gathers-idle-peers",
        "wait-ends-once-the-sessions-the-hooks-name-have-an-append",
        "a-session-the-hooks-name-that-is-not-open-is-not-waited-for",
    ],
)
def test_idle_stage_gathers_appends_within_the_window(
    monkeypatch, hooks_class, session_ids, arrivals, batches, waits
):
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(hooks_class(), max_concurrency=1)
    assert run_batches(monkeypatch, scheduler, inbox, session_ids, arrivals) == batches
    assert len(inbox.timeouts) == waits


@pytest.mark.parametrize(
    "session_ids, arrivals, batches, waits",
    [
        ("ab", [("a0", 0), ("a1", 0.04)], [["a0"], ["a1"]], 0),
        (
            "ab",
            [("a0", 0), ("b0", 0.005), ("a1", 0.04), ("b1", 0.045)],
            [["a0"], ["b0"], ["a1", "b1"]],
            1,
        ),
        (
            "ab",
            [("a0", 0), ("b0", 0.015), ("a1", 0.04), ("b1", 0.055)],
            [["a0"], ["b0"], ["a1"], ["b1"]],
            0,
        ),
        (
            "ab",
            [
                ("a0", 0),
                ("b0", 0.005),
                ("control-b", 0.02),
                ("a1", 0.04),
                ("b1", 0.045),
            ],
            [["a0"], ["b0"], ["control-b"], ["a1", "b1"]],
            1,
        ),
        (
            "abc",
            [
                ("a0", 0),
                ("b0", 0),
                ("c0", 0),
                ("a1", 0.04),
                ("b1", 0.041),
                ("c1", 0.041),
            ],
            [["a0", "b0", "c0"], ["a1", "b1", "c1"]],
            2,
        ),
        (
            "abc",
            [("a0", 0), ("b0", 0.012), ("a1", 0.04), ("c1", 0.045), ("b1", 0.052)],
            [["a0"], ["b0"], ["a1"], ["c1", "b1"]],
            1,
        ),
    ],
    ids=[
        "a-session-that-sent-no-unit-is-not-waited-for",
        "a-stream-due-within-the-window-is-waited-for",
        "a-stream-due-after-the-window-is-not-waited-for",
        "a-control-does-not-move-a-stream-due-time",
        "units-that-reach-the-stage-together-share-one-call",
        "a-call-after-a-busy-step-waits-for-a-stream-due-within-the-window",
    ],
)
def test_streams_are_waited_for_when_their_next_unit_is_due_within_the_window(
    monkeypatch, session_ids, arrivals, batches, waits
):
    """The due-window wait set through the scheduler: due is a unit after the latest unit, judged on the scheduler's clock."""
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(DueWindowHooks(inbox))
    assert run_batches(monkeypatch, scheduler, inbox, session_ids, arrivals) == batches
    assert len(inbox.timeouts) == waits


def test_a_unit_registered_before_the_inbox_hands_it_out_is_waited_for(
    monkeypatch,
):
    """A peer's unit is registered, moving its due time a unit on, just before the inbox hands it out; the step used to run without it."""
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(DueWindowHooks(inbox))
    script_arrivals(
        monkeypatch, scheduler, inbox, "ab", [("a0", 0), ("b0", 0), ("a1", 0.04)]
    )
    inbox.schedule(scripted_message("b1"), 0.04, visible_after_seconds=0.0001)

    assert run_next_batch(scheduler, inbox) == ["a0", "b0"]
    assert run_next_batch(scheduler, inbox) == ["a1", "b1"]


def test_hooks_without_session_batches_never_wait(monkeypatch):
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(WindowHooks(), batch_sessions=False)
    arrivals = [("a0", 0), ("b0", 0.005)]
    assert run_batches(monkeypatch, scheduler, inbox, "ab", arrivals) == [
        ["a0"],
        ["b0"],
    ]
    assert inbox.timeouts == []


def test_an_ordinary_request_in_the_batch_is_neither_held_nor_fatal(monkeypatch):
    """A message without session metadata has no arrival; the batch runs without waiting."""
    inbox = ScriptedInbox()
    scheduler = SessionScheduler(IdleSessionHooks(), max_concurrency=1)
    script_arrivals(monkeypatch, scheduler, inbox, "ab", [])
    plain = IncomingMessage(
        "plain-0", "new_request", StagePayload("plain-0", OmniRequest(None), {})
    )
    inbox.schedule(plain, 0.0)

    assert run_next_batch(scheduler, inbox) == ["plain-0"]
    assert inbox.timeouts == []


def test_hooks_see_each_open_session_latest_append_with_its_arrival_time(
    monkeypatch,
):
    """An append is stamped when it reaches the stage; a closed session is forgotten and one without appends has none."""
    inbox = ScriptedInbox()
    hooks = ArrivalRecordingHooks()
    scheduler = SessionScheduler(hooks)
    script_arrivals(monkeypatch, scheduler, inbox, "abcd", [])
    appends: dict[str, IncomingMessage] = {}
    for request_id, seconds in [("a0", 1.0), ("b0", 1.5), ("a1", 2.0)]:
        inbox.now_seconds = seconds
        appends[request_id] = message(
            request_id, "append", request_id[0], int(request_id[1])
        )
        scheduler.register_operation(appends[request_id])
    for request_id in ("a0", "b0"):
        scheduler.finish_operation(request_id)
    close = message("close-c", "close", "c")
    scheduler.register_operation(close)
    scheduler.compute(close.data)

    assert scheduler.collect_batch(appends["a1"]) == [appends["a1"]]
    assert inbox.timeouts == []
    assert hooks.seen == [
        {
            SessionIdentity("a"): AppendArrival(
                arrival_seconds=2.0, duration_ms=1000, eos=False
            ),
            SessionIdentity("b"): AppendArrival(
                arrival_seconds=1.5, duration_ms=1000, eos=False
            ),
            SessionIdentity("d"): None,
        }
    ]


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
