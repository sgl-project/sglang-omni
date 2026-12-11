# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import queue
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")

from sglang_omni.proto.session import Cohort, find_session_operation
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.scheduling.test_session_gather_window import run_next_batch
from tests.unit_test.scheduling.test_session_tick_batch import (
    NS_PER_SECOND,
    scripted_scheduler,
    slot,
    tick_message,
)

STEP_MS = 10.0
STEP_END_S = 1.0
RELEASE_TICK = slot(0, 9)


class StubLM:
    """The scheduler state a step's unit results pass through."""

    with_step_cost = OmniScheduler.with_step_cost
    emit_request_error = OmniScheduler.emit_request_error

    def __init__(self, failing_sessions: tuple[str, ...] = ()) -> None:
        self.outbox: queue.Queue[OutgoingMessage] = queue.Queue()
        self.lm_step_ms: float | None = STEP_MS
        self.step_unit_results: list[OutgoingMessage] | None = None
        self.is_entry_rank = True
        self.failing_sessions = failing_sessions
        self.session_bridge = SimpleNamespace(
            take_stepped_results=self.take_stepped_results,
            end_stepped=lambda session_id: [f"{session_id}0"],
        )

    def take_stepped_results(self, session_id: str):
        if session_id in self.failing_sessions:
            raise ValueError(f"bad unit of {session_id}")
        else:
            return [(f"{session_id}0", tick_message(session_id, RELEASE_TICK).data)]

    def abort(self, request_id: str) -> None:
        pass

    def stream(self, session_id: str) -> None:
        OmniScheduler.stream_stepped_output(
            self,
            SimpleNamespace(rid=f"{session_id}0", finished=lambda: False),
            session_id,
        )

    def run_step(self, session_ids: list[str]) -> list[OutgoingMessage]:
        """The messages one step leaves in the outbox, in order."""
        unit_results: list[OutgoingMessage] = []
        self.step_unit_results = unit_results
        for session_id in session_ids:
            self.stream(session_id)
        self.step_unit_results = None
        OmniScheduler.put_step_unit_results(
            self, SimpleNamespace(forward_iter=42), unit_results
        )
        return [self.outbox.get_nowait() for _ in range(self.outbox.qsize())]


def result_tick(message: OutgoingMessage) -> Cohort | None:
    return find_session_operation(message.data.request.metadata).tick


def next_stage_batches(
    monkeypatch: pytest.MonkeyPatch,
    results: list[OutgoingMessage],
    arrival_seconds: list[float],
) -> tuple[list[list[str]], float]:
    """The batches the next stage runs when the results reach it at these times,
    and when the first one ran."""
    scheduler, inbox = scripted_scheduler(
        monkeypatch,
        [
            (message.request_id[:-1], seconds, result_tick(message))
            for message, seconds in zip(results, arrival_seconds, strict=True)
        ],
    )
    first_batch = run_next_batch(scheduler, inbox)
    first_ran_s = inbox.now_seconds
    batches = [first_batch]
    while inbox.arrivals:
        batches.append(run_next_batch(scheduler, inbox))
    return batches, first_ran_s


@pytest.fixture
def step_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "monotonic_ns", lambda: round(STEP_END_S * NS_PER_SECOND))


def test_a_steps_unit_results_run_as_one_batch_at_the_next_stage(
    monkeypatch: pytest.MonkeyPatch, step_end: None
) -> None:
    results = StubLM().run_step(["a", "b", "c"])
    batches, _ = next_stage_batches(monkeypatch, results, [1.0, 1.001, 1.004])
    assert batches == [["a0", "b0", "c0"]]


def test_a_result_later_than_a_step_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch, step_end: None
) -> None:
    results = StubLM().run_step(["a", "b", "c"])
    batches, first_ran_s = next_stage_batches(monkeypatch, results, [1.0, 1.001, 1.05])
    assert batches == [["a0", "b0"], ["c0"]]
    assert first_ran_s == pytest.approx(STEP_END_S + STEP_MS / 1000)


def test_a_failed_unit_fails_alone_and_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch, step_end: None
) -> None:
    sent = StubLM(failing_sessions=("b",)).run_step(["a", "b", "c"])
    assert [(message.request_id, message.type) for message in sent] == [
        ("b0", "error"),
        ("a0", "result"),
        ("c0", "result"),
    ]
    batches, first_ran_s = next_stage_batches(monkeypatch, sent[1:], [1.0, 1.001])
    assert batches == [["a0", "c0"]]
    assert first_ran_s == pytest.approx(1.001)


def test_results_keep_their_tick_until_a_step_cost_is_measured(step_end: None) -> None:
    lm = StubLM()
    lm.lm_step_ms = None
    assert [result_tick(message) for message in lm.run_step(["a", "b"])] == [
        RELEASE_TICK,
        RELEASE_TICK,
    ]


def test_a_unit_result_outside_a_step_leaves_at_once() -> None:
    lm = StubLM()
    lm.stream("a")
    assert lm.outbox.get_nowait().request_id == "a0"
