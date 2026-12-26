# SPDX-License-Identifier: Apache-2.0
"""Music3 CFG admission across input and full-song KV limits."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.runtime_context import get_context, get_schedule

from sglang_omni.models.minimax_music3.scheduler import MiniMaxMusic3Scheduler
from sglang_omni.models.minimax_music3.serial_offload import SerialOffloadCoordinator
from sglang_omni.models.minimax_music3.sglang_request_builder import (
    MiniMaxMusic3SGLangRequestData,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.fixtures.minimax_music3_scheduler import (
    admit_prefill,
    order_queue,
    paired_requests,
)

pytest_plugins = ("tests.unit_test.fixtures.minimax_music3_scheduler",)


def test_long_song_admission_keeps_cfg_pairs_and_full_decode_room(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three long-song pairs formerly admitted five rows and then exhausted KV."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    requests = paired_requests([697, 697, 1544], 9001)
    move(requests, scheduler.waiting_queue)
    plan = scheduler.get_new_batch_prefill(ScheduleBatch(reqs=[], batch_is_full=False))

    assert plan.batch_to_run.reqs == requests[:2]
    assert list(scheduler.waiting_queue) == requests[2:]
    # Worst-case completion of both admitted rows must fit without retraction.
    for request in plan.batch_to_run.reqs:
        total_tokens = (
            len(request.origin_input_ids) + request.sampling_params.max_new_tokens
        )
        allocated = scheduler.token_to_kv_pool_allocator.alloc(
            -(-total_tokens // scheduler.page_size) * scheduler.page_size
        )
        assert allocated is not None


def test_short_requests_still_share_one_prefill_batch(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pair safety must not impose serial generation when eight requests fit."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    requests = paired_requests([128] * 8, 751)
    move(requests, scheduler.waiting_queue)
    plan = scheduler.get_new_batch_prefill(ScheduleBatch(reqs=[], batch_is_full=False))

    assert plan.batch_to_run.reqs == requests
    assert list(scheduler.waiting_queue) == []


@pytest.mark.parametrize(
    ("prefill_max_requests", "batch_rows"),
    [(None, 6), (2, 2), (3, 2), (5, 4)],
)
def test_prefill_request_cap_keeps_pairs_across_batches(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    prefill_max_requests: int | None,
    batch_rows: int,
) -> None:
    """An odd prefill request cap split a CFG pair inside the real adder."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    requests = paired_requests([128] * 3, 10)
    move(requests, scheduler.waiting_queue)
    with get_context().override_server_args(prefill_max_requests=prefill_max_requests):
        for offset in range(0, len(requests), batch_rows):
            plan = scheduler.get_new_batch_prefill(
                ScheduleBatch(reqs=[], batch_is_full=False)
            )
            assert plan.batch_to_run.reqs == requests[offset : offset + batch_rows]
            assert list(scheduler.waiting_queue) == requests[offset + batch_rows :]
            assert get_schedule().prefill_max_requests == prefill_max_requests
    assert list(scheduler.waiting_queue) == []


@pytest.mark.parametrize("scheduler", [16], indirect=True)
def test_serial_offload_owns_the_pair_selected_after_sorting(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offload ownership must follow the selected pair, not the unsorted queue head."""
    coordinator = SerialOffloadCoordinator()
    coordinator.register_ar(torch.nn.Linear(2, 2), torch.device("cpu"))
    monkeypatch.setattr(
        "sglang_omni.models.minimax_music3.scheduler.get_coordinator",
        lambda: coordinator,
    )
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    order_queue(scheduler, policy="fcfs", by_priority=True)
    requests = paired_requests([128, 128], 10)
    for index, request in enumerate(requests):
        request.priority = index // 2
        request.time_stats.wait_queue_entry_time = float(index // 2 + 1)
    move(requests, scheduler.waiting_queue)
    plan = scheduler.get_new_batch_prefill(ScheduleBatch(reqs=[], batch_is_full=False))
    assert plan.batch_to_run.reqs == requests[2:]
    assert list(scheduler.waiting_queue) == requests[:2]
    coordinator.begin_dit_handoff(requests[2].rid)
    plan = scheduler.get_new_batch_prefill(ScheduleBatch(reqs=[], batch_is_full=False))
    assert plan.batch_to_run is None
    assert list(scheduler.waiting_queue) == requests[:2]


def test_sorted_pairs_wait_for_running_kv_then_resume(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sorting must preserve full decode reservations and the deferred queue."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    order_queue(scheduler, policy="fcfs", by_priority=True)
    running_requests = paired_requests([697], 9001)
    allocated_pages = []
    for request, request_id in zip(running_requests, ("running", "running-cfg")):
        request.rid = request_id
        request.output_ids = [1] * 4500
        token_count = len(request.origin_input_ids) + len(request.output_ids) - 1
        allocated_pages.append(
            scheduler.token_to_kv_pool_allocator.alloc(
                -(-token_count // scheduler.page_size) * scheduler.page_size
            )
        )
    requests = paired_requests([847, 847], 9001)
    for index, request in enumerate(requests):
        request.priority = index // 2
        request.time_stats.wait_queue_entry_time = float(index // 2 + 1)
    move(requests, scheduler.waiting_queue)
    running_batch = ScheduleBatch(reqs=running_requests, batch_is_full=False)
    plan = scheduler.get_new_batch_prefill(running_batch)
    assert plan.batch_to_run is None
    assert list(scheduler.waiting_queue) == requests[2:] + requests[:2]
    for pages in allocated_pages:
        scheduler.token_to_kv_pool_allocator.free(pages)
    running_batch.reqs = []
    plan = scheduler.get_new_batch_prefill(running_batch)
    assert plan.batch_to_run.reqs == requests[2:]
    assert list(scheduler.waiting_queue) == requests[:2]


@pytest.mark.parametrize("scheduler", [16], indirect=True)
def test_prefill_exception_restores_queue_budget_and_releases_new_owner(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted prefill must restore deferred pairs, budget, and ownership."""
    requests = paired_requests([128, 128], 10)
    move(requests, scheduler.waiting_queue)
    scheduler.max_prefill_tokens = 100
    coordinator = SerialOffloadCoordinator()
    coordinator.register_ar(torch.nn.Linear(2, 2), torch.device("cpu"))
    monkeypatch.setattr(
        "sglang_omni.models.minimax_music3.scheduler.get_coordinator",
        lambda: coordinator,
    )

    def stop_after_ordering(
        scheduler: MiniMaxMusic3Scheduler, running_batch: ScheduleBatch
    ) -> NextBatchPlan:
        scheduler.waiting_queue.reorder(
            scheduler.schedule_planner.calc_priority(
                scheduler.waiting_queue, running_batch.reqs
            )
        )
        assert coordinator.owner_request_id == requests[0].rid
        raise RuntimeError("Prefill interrupted")

    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", stop_after_ordering)
    running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    with pytest.raises(RuntimeError, match="Prefill interrupted"):
        scheduler.get_new_batch_prefill(running_batch)
    assert list(scheduler.waiting_queue) == requests
    assert scheduler.max_prefill_tokens == 100
    assert coordinator.owner_request_id is None


@pytest.mark.parametrize(
    ("scheduler", "existing_owner"),
    [(16, False), (128, False), (16, True)],
    indirect=["scheduler"],
)
def test_rejected_prefill_preserves_prior_ownership(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    existing_owner: bool,
) -> None:
    """A pair rejected by the adder retained AR ownership and blocked later requests."""
    coordinator = SerialOffloadCoordinator()
    coordinator.register_ar(torch.nn.Linear(2, 2), torch.device("cpu"))
    monkeypatch.setattr(
        "sglang_omni.models.minimax_music3.scheduler.get_coordinator",
        lambda: coordinator,
    )
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    requests = paired_requests([128, 128], 10)
    move(requests, scheduler.waiting_queue)
    scheduler.max_prefill_tokens = 100
    if existing_owner:
        assert coordinator.try_acquire_ar(requests[0].rid)
    else:
        pass
    expected_owner = coordinator.owner_request_id
    allocated_pages: list[torch.Tensor] = []
    verdicts: list[AddReqResult] = []
    add_one_request = PrefillAdder.add_one_req

    def consume_capacity_before_admission(
        adder: PrefillAdder,
        req: Req,
        has_chunked_req: bool,
        truncation_align_size: int | None,
    ) -> AddReqResult:
        assert coordinator.owner_request_id == requests[0].rid
        allocator = scheduler.token_to_kv_pool_allocator
        allocation = allocator.alloc(allocator.available_size())
        assert allocation is not None
        allocated_pages.append(allocation)
        verdict = add_one_request(adder, req, has_chunked_req, truncation_align_size)
        verdicts.append(verdict)
        return verdict

    running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    with monkeypatch.context() as admission_patch:
        admission_patch.setattr(
            PrefillAdder, "add_one_req", consume_capacity_before_admission
        )
        plan = scheduler.get_new_batch_prefill(running_batch)
    assert verdicts == [AddReqResult.NO_TOKEN]
    assert plan.batch_to_run is None
    assert list(scheduler.waiting_queue) == requests
    assert scheduler.max_prefill_tokens == 100
    assert coordinator.owner_request_id == expected_owner
    for allocation in allocated_pages:
        scheduler.token_to_kv_pool_allocator.free(allocation)
    if existing_owner:
        assert (
            scheduler.get_new_batch_prefill(running_batch).batch_to_run.reqs
            == requests[:2]
        )
        return
    else:
        pass
    scheduler.abort(requests[0].rid)
    assert list(scheduler.waiting_queue) == requests[2:]
    plan = scheduler.get_new_batch_prefill(running_batch)
    assert plan.batch_to_run.reqs == requests[2:]
    assert list(scheduler.waiting_queue) == []
    assert coordinator.owner_request_id == requests[2].rid


@pytest.mark.parametrize("input_budget", [100, 512])
def test_input_budget_never_splits_a_pair_and_is_restored(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    input_budget: int,
) -> None:
    """The first oversize pair and subsequent page-aligned cap must remain atomic."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    scheduler.max_prefill_tokens = input_budget
    requests = paired_requests([127, 127], 10)
    move(requests, scheduler.waiting_queue)
    plan = scheduler.get_new_batch_prefill(ScheduleBatch(reqs=[], batch_is_full=False))

    assert plan.batch_to_run.reqs == requests[:2]
    assert list(scheduler.waiting_queue) == requests[2:]
    assert scheduler.max_prefill_tokens == input_budget


@pytest.mark.parametrize(
    ("pool_size", "prefill_max_requests", "expected_error"),
    [
        (16000, None, "full CFG pair"),
        (29056, None, None),
        (29056, 1, "prefill_max_requests"),
    ],
)
def test_enqueue_checks_pair_capacity_before_queueing_both_rows(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    prefill_max_requests: int | None,
    expected_error: str | None,
) -> None:
    """Real enqueue must reject impossible pairs before either row is queued."""
    abort = Mock()
    monkeypatch.setattr(scheduler, "abort", abort)
    cond, uncond = paired_requests([697], 9001)
    payload = StagePayload(cond.rid, OmniRequest(inputs=None), None)
    req_data = MiniMaxMusic3SGLangRequestData(
        req=cond,
        enforce_request_limits=False,
        cfg_uncond=MiniMaxMusic3SGLangRequestData(req=uncond, is_cfg_uncond=True),
    )
    with get_context().override_server_args(prefill_max_requests=prefill_max_requests):
        scheduler.enqueue_built_request(payload, False, req_data)

    assert req_data.decode_path == "plain"
    if expected_error is not None:
        assert list(scheduler.waiting_queue) == []
        message = scheduler.outbox.get_nowait()
        assert message.request_id == cond.rid and message.type == "error"
        assert isinstance(message.data, ValueError)
        assert expected_error in str(message.data)
        abort.assert_called_once_with(cond.rid)
    else:
        assert list(scheduler.waiting_queue) == [cond, uncond]
        abort.assert_not_called()
        allocated = scheduler.token_to_kv_pool_allocator.alloc(
            20000 // scheduler.page_size * scheduler.page_size
        )
        assert allocated is not None
        assert scheduler.request_kv_capacity_error(cond) is None
        monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
        running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        assert scheduler.get_new_batch_prefill(running_batch).batch_to_run is None
        assert list(scheduler.waiting_queue) == [cond, uncond]
        scheduler.token_to_kv_pool_allocator.free(allocated)
        assert scheduler.get_new_batch_prefill(running_batch).batch_to_run.reqs == [
            cond,
            uncond,
        ]
        assert list(scheduler.waiting_queue) == []
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("scheduler", [16], indirect=True)
def test_capacity_callback_forwards_parent_admission_context(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve the shared capacity decision and both inputs that inform it."""
    request = paired_requests([697], 9001)[0]
    error = f"Parent rejected {request.rid}"
    parent_check = Mock(return_value=error)
    monkeypatch.setattr(OmniScheduler, "request_kv_capacity_error", parent_check)
    assert (
        scheduler.request_kv_capacity_error(
            request,
            session_capacity_checked=True,
            decode_path="spec",
        )
        == error
    )
    parent_check.assert_called_once_with(
        request,
        session_capacity_checked=True,
        decode_path="spec",
    )


@pytest.mark.parametrize("scheduler", [16], indirect=True)
def test_queue_limit_rejects_the_entire_second_song(
    scheduler: MiniMaxMusic3Scheduler,
) -> None:
    scheduler.max_queued_requests = 3
    rows = paired_requests([128, 128], 10)
    for primary, twin in (rows[:2], rows[2:]):
        request_data = MiniMaxMusic3SGLangRequestData(
            req=primary,
            enforce_request_limits=False,
            cfg_uncond=MiniMaxMusic3SGLangRequestData(req=twin, is_cfg_uncond=True),
        )
        scheduler.enqueue_built_request(
            StagePayload(primary.rid, OmniRequest(inputs=None), None),
            False,
            request_data,
        )

    assert list(scheduler.waiting_queue) == rows[:2]
    error = scheduler.outbox.get_nowait()
    assert error.request_id == rows[2].rid
    assert error.type == "error"
    assert scheduler.outbox.empty()


def test_prefill_never_returns_the_first_row_of_a_rejected_pair(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a partial plan when the real adder accepts only the primary row."""
    monkeypatch.setattr(OmniScheduler, "get_new_batch_prefill", admit_prefill)
    rows = paired_requests([128, 128], 10)
    move(rows, scheduler.waiting_queue)
    allocator = scheduler.token_to_kv_pool_allocator
    add_one_request = PrefillAdder.add_one_req
    admission_results: list[tuple[str, AddReqResult]] = []
    allocation: torch.Tensor | None = None

    def spend_capacity_before_twin(
        adder: PrefillAdder,
        request: Req,
        has_chunked_req: bool,
        truncation_align_size: int | None,
    ) -> AddReqResult:
        nonlocal allocation
        if request is rows[1]:
            allocation = allocator.alloc(allocator.available_size())
            assert allocation is not None
        else:
            pass
        result = add_one_request(adder, request, has_chunked_req, truncation_align_size)
        admission_results.append((request.rid, result))
        return result

    empty_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(PrefillAdder, "add_one_req", spend_capacity_before_twin)
            plan = scheduler.get_new_batch_prefill(empty_batch)
    finally:
        if allocation is not None:
            allocator.free(allocation)
        else:
            pass
    assert admission_results == [
        (rows[0].rid, AddReqResult.CONTINUE),
        (rows[1].rid, AddReqResult.NO_TOKEN),
    ]
    assert plan.batch_to_run is None
    assert list(scheduler.waiting_queue) == rows[2:]
    assert scheduler.aborted_request_ids == {row.rid for row in rows[:2]}
    error = scheduler.outbox.get_nowait()
    assert error.request_id == rows[0].rid
    assert error.type == "error"
    assert scheduler.outbox.empty()
    assert scheduler.get_new_batch_prefill(empty_batch).batch_to_run.reqs == rows[2:]


@pytest.mark.parametrize("scheduler", [16], indirect=True)
@pytest.mark.parametrize("has_pending_decode", [False, True])
def test_decode_shortfall_ends_both_rows_without_requeue(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    has_pending_decode: bool,
) -> None:
    """An async override bypassed Music3's pair-safe decode failure path."""
    rows = paired_requests([128], 10)
    batch = ScheduleBatch(reqs=rows, batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.async_pending = Mock() if has_pending_decode else None

    def clear_pending_decode() -> None:
        scheduler.async_pending = None

    resolve_pending_decode = Mock(side_effect=clear_pending_decode)
    monkeypatch.setattr(scheduler, "resolve_pending_async", resolve_pending_decode)
    monkeypatch.setattr(batch, "check_decode_mem", lambda: False)

    assert scheduler.update_running_batch(batch).is_empty()
    assert resolve_pending_decode.call_count == int(has_pending_decode)
    assert list(scheduler.waiting_queue) == []
    assert scheduler.aborted_request_ids == {row.rid for row in rows}
    error = scheduler.outbox.get_nowait()
    assert error.request_id == rows[0].rid
    assert "KV capacity" in str(error.data)
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("scheduler", [16], indirect=True)
@pytest.mark.parametrize("has_decode_memory", [False, True])
def test_pending_decode_only_drains_when_kv_capacity_requires_it(
    scheduler: MiniMaxMusic3Scheduler,
    monkeypatch: pytest.MonkeyPatch,
    has_decode_memory: bool,
) -> None:
    """KV pressure must resolve a pair's pending last frame before aborting it."""
    rows = paired_requests([128], 10)
    batch = ScheduleBatch(reqs=rows, batch_is_full=True)
    scheduler.running_batch = batch
    scheduler.async_pending = Mock()
    pending_decode = scheduler.async_pending
    scheduler.new_token_ratio_tracker = Mock()
    monkeypatch.setattr(batch, "check_decode_mem", lambda: has_decode_memory)
    monkeypatch.setattr(batch, "prepare_for_decode", Mock())

    def finish_pending_pair() -> None:
        for row in rows:
            row.finished_reason = FINISH_LENGTH(length=10)
        scheduler.async_pending = None

    monkeypatch.setattr(scheduler, "resolve_pending_async", finish_pending_pair)

    assert scheduler.update_running_batch(batch) is batch
    if has_decode_memory:
        assert batch.reqs == rows
        assert scheduler.async_pending is pending_decode
        batch.prepare_for_decode.assert_called_once()
    else:
        assert batch.is_empty()
        assert scheduler.async_pending is None
        batch.prepare_for_decode.assert_not_called()
    assert scheduler.aborted_request_ids == set()
    assert list(scheduler.waiting_queue) == []
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("scheduler", [16], indirect=True)
def test_retract_pause_leaves_running_song_available_to_decode(
    scheduler: MiniMaxMusic3Scheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = paired_requests([128], 10)
    batch = ScheduleBatch(reqs=rows, batch_is_full=False)
    scheduler.running_batch = batch
    scheduler.pause_state = PauseState()
    monkeypatch.setattr(batch, "check_decode_mem", lambda: True)
    monkeypatch.setattr(batch, "prepare_for_decode", lambda: None)
    scheduler.new_token_ratio_tracker = Mock()

    result = scheduler.admin_pause_generation({"mode": "retract"})

    assert result["success"] is False
    assert "cannot replay audio feedback" in result["message"]
    assert not scheduler.pause_state.paused
    assert scheduler.update_running_batch(batch).reqs == rows
    assert list(scheduler.waiting_queue) == []
    assert scheduler.outbox.empty()
