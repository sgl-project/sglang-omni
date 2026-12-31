# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime thinker's admission order: the turn question first, the speaker's clause second, the thought last."""

import queue
from types import SimpleNamespace

import pytest
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult

from sglang_omni.models.sophon_realtime import thinker_scheduler
from sglang_omni.models.sophon_realtime.thinker_scheduler import (
    SPEAKER,
    THOUGHT,
    TURN_QUESTION,
    SophonThinkerScheduler,
    request_rank,
    thought_waits,
)
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


def request(is_turn_question=False, opens_reply=False):
    return SimpleNamespace(
        omni_data=SimpleNamespace(
            is_turn_question=is_turn_question, opens_reply=opens_reply
        )
    )


def test_the_turn_question_ranks_first_and_the_thought_last() -> None:
    assert request_rank(request(is_turn_question=True)) == TURN_QUESTION
    assert request_rank(request(opens_reply=True)) == SPEAKER
    assert request_rank(request()) == THOUGHT
    assert request_rank(SimpleNamespace()) == THOUGHT


def test_the_thought_waits_for_the_others_but_not_longer_than_its_yield() -> None:
    now = [10.0]
    thought = request()
    question = request(is_turn_question=True)

    def clock():
        return now[0]

    assert thought_waits(thought, [question], 0.35, clock)
    now[0] += 0.2
    assert thought_waits(thought, [question], 0.35, clock)
    # Nothing goes before it: it goes in.
    assert not thought_waits(thought, [request()], 0.35, clock)
    now[0] += 0.2
    # Past its yield it goes in whatever waits.
    assert not thought_waits(thought, [question], 0.35, clock)
    # Off, or not a thought: never held.
    assert not thought_waits(request(), [question], 0.0, clock)
    assert not thought_waits(question, [request(opens_reply=True)], 0.35, clock)


class AdmittingAdder:
    def __init__(self, running_batch: SimpleNamespace) -> None:
        self.running_batch = running_batch

    def add_one_req(self, request: SimpleNamespace) -> str:
        return "admitted"


def thinker_scheduler_rank(rank: int, tp_size: int) -> SophonThinkerScheduler:
    scheduler = object.__new__(SophonThinkerScheduler)
    scheduler.thought_yield_s = 0.6
    scheduler.adder_classes = {}
    scheduler.tp_size = tp_size
    scheduler.device = "cpu"
    scheduler.tp_group = SimpleNamespace(rank=rank, ranks=list(range(tp_size)))
    scheduler.tp_cpu_group = None
    scheduler.is_entry_rank = rank == 0
    scheduler.idle_wait_message = None
    scheduler.inbox = queue.Queue()
    scheduler.waiting_queue = [request()]
    return scheduler


def test_tensor_parallel_ranks_admit_the_thought_in_the_same_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_clock_s = [0.0]
    first_rank_messages: list[IncomingMessage] = []
    broadcast_sizes: list[int] = []

    def broadcast_from_first_rank(messages, rank, group, src):
        if rank == src:
            broadcast_sizes.append(len(messages))
            first_rank_messages[:] = messages
        return list(first_rank_messages)

    def admit_waiting(self, running_batch):
        adder = self.get_prefill_adder_class()(running_batch)
        return [adder.add_one_req(waiting) for waiting in self.waiting_queue]

    monkeypatch.setattr(omni_scheduler, "broadcast_pyobj", broadcast_from_first_rank)
    monkeypatch.setattr(thinker_scheduler.time, "monotonic", lambda: local_clock_s[0])
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_waiting)
    monkeypatch.setattr(
        OmniScheduler, "get_prefill_adder_class", lambda self: AdmittingAdder
    )
    running_batch = SimpleNamespace(reqs=[request(is_turn_question=True)])
    schedulers = [thinker_scheduler_rank(rank, tp_size=2) for rank in range(2)]
    abort = IncomingMessage(request_id="gone", type="abort")
    schedulers[0].inbox.put(abort)

    def run_pass(rank_clocks_s):
        received, decisions = [], []
        for scheduler, clock_s in zip(schedulers, rank_clocks_s):
            local_clock_s[0] = clock_s
            received.append(scheduler.recv_scheduler_messages())
            decisions.append(scheduler.get_new_batch_prefill(running_batch))
        return received, decisions

    assert run_pass([10.0, 500.0]) == ([[abort]] * 2, [[AddReqResult.CONTINUE]] * 2)
    assert run_pass([10.59, 500.61]) == ([[]] * 2, [[AddReqResult.CONTINUE]] * 2)
    assert run_pass([10.61, 500.61]) == ([[]] * 2, [["admitted"]] * 2)
    for scheduler in schedulers:
        scheduler.waiting_queue.clear()
    assert run_pass([10.7, 500.7]) == ([[]] * 2, [[]] * 2)
    assert broadcast_sizes == [2, 1, 1, 0]


def test_a_single_gpu_thinker_reads_its_own_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(thinker_scheduler.time, "monotonic", lambda: 42.0)
    scheduler = thinker_scheduler_rank(0, tp_size=1)
    scheduler.waiting_queue.clear()

    assert scheduler.recv_scheduler_messages() == []
    assert scheduler.admission_time_s == 42.0
