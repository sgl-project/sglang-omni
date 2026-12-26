# SPDX-License-Identifier: Apache-2.0
"""Answers that a session writes in the background, through the scheduler's event loop on SGLang's own request rows, KV slots and recurrent states: what they read, what the client gets, and that every ending gives everything back."""

from collections.abc import Iterator
from itertools import product
from unittest.mock import Mock

import pytest
from sglang.srt.environ import envs

from sglang_omni.proto.session import TimedChunk
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge
from tests.unit_test.fixtures.answering_session import (
    AnsweringAdapter,
    answer_ends,
    end_of_input,
    errors,
    open_session,
    operation_payload,
    results,
    run_until_idle,
    running_answers,
    step,
    take_messages,
)
from tests.unit_test.fixtures.session_scheduler import run_pass
from tests.unit_test.fixtures.sharing_session import (
    assert_every_history_is_intact,
    assert_only_live_histories_hold_memory,
    hybrid_answering_scheduler,
)

ENDINGS = ["broken", "refused", "overdue", "dropped", "closed", "left"]
both_histories = pytest.mark.parametrize("answer_history", ["shared", "recomputed"])
shared_history = pytest.mark.parametrize("answer_history", ["shared"])


@pytest.fixture
def scheduler(
    monkeypatch: pytest.MonkeyPatch, answer_history: str
) -> Iterator[OmniScheduler]:
    with hybrid_answering_scheduler(monkeypatch, answer_history) as session_scheduler:
        yield session_scheduler


@both_histories
def test_an_answer_runs_beside_later_steps_and_the_end_of_input_waits_for_it(
    scheduler: OmniScheduler, answer_history: str
) -> None:
    """A shared answer prefills one token on the history its step left, though the next steps rewrite the state and replace the history. Its six tokens and its end go to the session's read."""
    open_session(scheduler)
    run_pass(scheduler, step(scheduler, "session-1", is_answered=True))
    run_pass(scheduler, step(scheduler, "session-2", token_ids=[6, 7]))
    assert_every_history_is_intact(scheduler)
    run_pass(scheduler, step(scheduler, "session-3", token_ids=[8, 9], is_rebuilt=True))
    run_pass(scheduler, end_of_input())
    while running_answers(scheduler):
        assert "end" not in results(scheduler.outbox.queue)
        assert_every_history_is_intact(scheduler)
        run_pass(scheduler)
    run_pass(scheduler)

    messages = take_messages(scheduler)
    assert answer_ends(messages) == [(1, "length")]
    assert [message.request_id for message in messages].count("read-session") == 7
    assert results(messages) == ["session-1", "session-2", "session-3", "end"]
    assert not errors(messages)
    prefills = scheduler.model_runner.prefills_by_request_id
    is_shared = answer_history == "shared"
    assert prefills["session-1-answer"] == [(2, 1) if is_shared else (0, 3)]
    assert prefills["session-2"] == [(2, 3)] and prefills["session-3"] == [(0, 2)]
    assert_only_live_histories_hold_memory(scheduler)


@both_histories
def test_the_oldest_answer_makes_room_for_one_over_the_limit(
    scheduler: OmniScheduler,
) -> None:
    """The session and three answers hold every row and state slot, so the oldest has to go before the fourth starts."""
    open_session(scheduler)
    for number in range(1, 5):
        run_pass(scheduler, step(scheduler, f"session-{number}", is_answered=True))
    run_pass(scheduler)
    assert scheduler.model_runner.batches[-1] == ["session-4-answer"]
    assert_every_history_is_intact(scheduler)
    run_until_idle(scheduler)

    lengths = [(turn, "length") for turn in (2, 3, 4)]
    assert answer_ends(take_messages(scheduler)) == [(1, "evicted"), *lengths]


@both_histories
@pytest.mark.parametrize("cause", ["cancelled", "kv"])
def test_an_answer_ends_without_the_other_one_and_the_step(
    scheduler: OmniScheduler, answer_history: str, cause: str
) -> None:
    """A control that cancels an answer leaves the running step, even when it is sent to preempt. An answer that loses its KV starts over, unless it is shared: that one never had the embeddings of its history."""
    open_session(scheduler)
    run_pass(scheduler, step(scheduler, "session-1", is_answered=True))
    run_pass(scheduler, step(scheduler, "session-2", is_answered=True))
    if cause == "cancelled":
        run_pass(scheduler, step(scheduler, "session-3", sampled_count=3))
        event = TimedChunk("control", 0, 0, 0, {"cancelled_answer": "session-1-answer"})
        cancel = operation_payload(
            "cancel", "control", chunk=event, should_preempt=True
        )
        run_pass(scheduler, cancel)
        assert scheduler.session_bridge.sessions["session"].unit is not None
    else:
        run_pass(scheduler)
        allocator = scheduler.token_to_kv_pool_allocator
        held_slots = allocator.alloc(allocator.available_size() - 1)
        run_pass(scheduler)
        allocator.free(held_slots)
        run_pass(scheduler, step(scheduler, "session-3"))
    assert_every_history_is_intact(scheduler)
    run_until_idle(scheduler)

    messages = take_messages(scheduler)
    if cause == "cancelled":
        assert answer_ends(messages) == [(1, "cancelled"), (2, "length")]
    else:
        second_end = "capacity" if answer_history == "shared" else "length"
        assert sorted(answer_ends(messages)) == [(1, "length"), (2, second_end)]
    assert "session-3" in results(messages) and not errors(messages)
    assert_only_live_histories_hold_memory(scheduler)


@pytest.mark.parametrize(
    ("answer_history", "ending"),
    [("shared", "uncopied"), *product(["shared", "recomputed"], ENDINGS)],
)
def test_what_ends_a_session_ends_its_answers_once_and_frees_them(
    scheduler: OmniScheduler, ending: str
) -> None:
    """The engine is paused where nothing else would release an answer. The other session goes on."""
    open_session(scheduler, "other")
    open_session(scheduler)
    run_pass(scheduler, step(scheduler, "session-1", is_answered=True))
    run_pass(scheduler, step(scheduler, "session-2", is_answered=True), end_of_input())
    if ending == "refused":
        scheduler.abort("session-2-answer")
    elif ending == "uncopied":
        states = scheduler.req_to_token_pool.mamba_pool
        states.copy_from = Mock(side_effect=MemoryError())
    elif ending == "left":
        scheduler.inbox.put(IncomingMessage("read-session", "abort"))
    else:
        run_pass(scheduler)
    take_messages(scheduler)
    if ending == "broken":
        chunk = TimedChunk("text", 0, 0, 0, {"event": "text"})
        adapter = scheduler.session_bridge.adapter
        adapter.stream_answer = Mock(side_effect=[[chunk], KeyError(), *[[]] * 9])
    elif ending == "dropped":
        scheduler.abort_all_requests()
    elif ending == "closed":
        scheduler.pause_state.pause()
        run_pass(scheduler, operation_payload("close", "close"))
    elif ending == "overdue":
        scheduler.pause_state.pause()
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1e-9):
            run_pass(scheduler)
    else:
        pass
    run_pass(scheduler)

    messages = take_messages(scheduler)
    failed = [message.request_id for message in messages if message.type == "error"]
    if ending in ("closed", "left"):
        # note (Yanchuan): no answer starts for a client that left, and the second one had not.
        turns = [1, 2] if ending == "closed" else [1]
        assert answer_ends(messages) == [(turn, "cancelled") for turn in turns]
        assert "end" in results(messages) and not failed
    else:
        assert sorted(failed) == ["end", "read-session"] and not answer_ends(messages)
        # note (Yanchuan): the read takes nothing after an error, so the text of the first answer goes ahead of what the second one raises.
        assert ending != "broken" or messages[0].type == "stream"
        run_pass(scheduler, step(scheduler, "session-3"))
        run_pass(scheduler, operation_payload("close", "close"))
        messages = take_messages(scheduler)
        assert set(errors(messages)) == {"session-3"} and "close" in results(messages)
    assert_only_live_histories_hold_memory(scheduler)
    scheduler.pause_state.resume()
    run_pass(scheduler, step(scheduler, "other-1"))
    assert results(take_messages(scheduler)) == ["other-1"]


@pytest.mark.parametrize(
    ("answer_history", "is_overdue"),
    [("shared", False), ("recomputed", False), ("recomputed", True)],
)
def test_an_answer_without_room_does_not_hold_up_the_sessions(
    scheduler: OmniScheduler, is_overdue: bool
) -> None:
    """Sessions keep their KV, so an answer refused while nothing runs would wait for good, ahead of every next step. One over its time limit has failed its session already and is only released."""
    open_session(scheduler, "other")
    open_session(scheduler)
    long_step = step(scheduler, "session-1", is_answered=True, token_ids=[3] * 9)
    run_pass(scheduler, long_step)
    if is_overdue:
        for _ in range(2):
            run_pass(scheduler)
        with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(1e-9):
            run_pass(scheduler, step(scheduler, "other-0"))
        scheduler.retract_running_requests()
        assert len(scheduler.waiting_queue) == 1 and not running_answers(scheduler)
    else:
        pass
    allocator = scheduler.token_to_kv_pool_allocator
    held_slots = allocator.alloc(allocator.available_size() - 7)
    run_pass(scheduler, step(scheduler, "other-1"))
    run_until_idle(scheduler)

    messages = take_messages(scheduler)
    assert answer_ends(messages) == ([] if is_overdue else [(1, "capacity")])
    assert set(errors(messages)) == ({"read-session"} if is_overdue else set())
    assert "other-1" in results(messages)
    allocator.free(held_slots)
    assert_only_live_histories_hold_memory(scheduler)


@shared_history
@pytest.mark.parametrize(
    ("free_kv_slot_count", "free_state_slot_count", "first_batch"),
    [
        (100, 2, ["a-1-answer", "b-1-answer", "a-2", "b-2"]),
        (12, 2, ["a-1-answer"]),
        (100, 0, ["a-2", "b-2"]),
    ],
)
def test_two_sessions_come_through_when_their_answers_find_little_room(
    scheduler: OmniScheduler,
    free_kv_slot_count: int,
    free_state_slot_count: int,
    first_batch: list[str],
) -> None:
    """With every row taken, the answers and steps run on the rows they hold. An answer that is matched but not admitted keeps the state it was lent, and one that gets no state slot ends and takes nothing."""
    open_session(scheduler, "a")
    open_session(scheduler, "b")
    first_steps = [step(scheduler, name, is_answered=True) for name in ("a-1", "b-1")]
    run_pass(scheduler, *first_steps)
    allocator = scheduler.token_to_kv_pool_allocator
    states = allocator.state_slots
    held_kv = allocator.alloc(allocator.available_size() - free_kv_slot_count)
    held_states = states.alloc(states.available_size() - free_state_slot_count)
    run_pass(scheduler, step(scheduler, "a-2"), step(scheduler, "b-2"))
    assert scheduler.model_runner.batches[-1] == first_batch
    assert_every_history_is_intact(scheduler)
    allocator.free(held_kv)
    states.free(held_states)
    while scheduler.active_request_ids():
        run_pass(scheduler)
        assert_every_history_is_intact(scheduler)

    messages = take_messages(scheduler)
    end = (1, "length" if free_state_slot_count else "capacity")
    assert answer_ends(messages, "a") == answer_ends(messages, "b") == [end]
    assert {"a-2", "b-2"} <= {*results(messages)} and not errors(messages)
    assert_only_live_histories_hold_memory(scheduler)


@shared_history
@pytest.mark.parametrize("second_loss", ["rebuilt", "failed"])
def test_a_session_keeps_one_history_besides_its_own(
    scheduler: OmniScheduler, second_loss: str
) -> None:
    """The engine has memory for two, so the answers on the older one end when the session starts a third. A history that a failed step lets go of stays for its answers as a replaced one does."""
    is_rebuilt = second_loss == "rebuilt"
    open_session(scheduler)
    run_pass(scheduler, step(scheduler, "session-1", is_answered=True))
    run_pass(scheduler, step(scheduler, "session-2", is_answered=True, is_rebuilt=True))
    if not is_rebuilt:
        run_pass(scheduler)
        failing_step = step(scheduler, "session-3")
        scheduler.model_runner.token_ids_by_request_id.pop("session-3")
        run_pass(scheduler, failing_step)
        assert running_answers(scheduler) == ["session-1-answer", "session-2-answer"]
        assert_every_history_is_intact(scheduler)
    else:
        pass
    run_pass(scheduler, step(scheduler, "session-4", is_rebuilt=is_rebuilt))
    assert_every_history_is_intact(scheduler)
    run_until_idle(scheduler)

    messages = take_messages(scheduler)
    second_end = "length" if is_rebuilt else "capacity"
    assert answer_ends(messages) == [(1, "capacity"), (2, second_end)]
    assert "session-4" in results(messages)
    assert_only_live_histories_hold_memory(scheduler)


def test_an_adapter_without_answers_runs_on_the_plain_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AnsweringAdapter, "max_answers_per_session", 0)
    with hybrid_answering_scheduler(monkeypatch, "recomputed") as scheduler:
        assert type(scheduler.session_bridge) is ARSessionBridge
        open_session(scheduler)
        run_pass(scheduler, step(scheduler, "session-1", is_answered=True))
        run_pass(scheduler, end_of_input())
        assert scheduler.model_runner.batches == [["session-1"]]
        assert results(take_messages(scheduler)) == ["session-1", "end"]
