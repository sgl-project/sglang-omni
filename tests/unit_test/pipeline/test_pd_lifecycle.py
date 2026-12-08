# SPDX-License-Identifier: Apache-2.0
"""PD ownership, backpressure, and routing regressions without model weights or GPU kernels."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler as UpstreamScheduler
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context

import sglang_omni.platforms as platforms
from sglang_omni.admission import AdminDroppedRequestError, QueueFullError
from sglang_omni.comm import KVPageTransfer
from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.proto import (
    KVPoolLayout,
    KVTransferPrepareMessage,
    OmniRequest,
    StagePayload,
    SubmitMessage,
)
from sglang_omni.scheduling import pd_scheduler
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pd_scheduler import (
    InflightTransfer,
    OmniDecodeScheduler,
    OmniPrefillScheduler,
    validate_pd_runtime,
)
from sglang_omni.scheduling.pd_utils import (
    DECODE_KV_OVERSIZE_ERROR_PREFIX,
    PDAbort,
    PDRelease,
    SGLangKVLease,
    req_from_continuation,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.serve.openai_errors import generation_error_status_code
from tests.unit_test.fixtures.pd_fakes import (
    KVAllocator,
    ReqPool,
    make_continuation,
    make_decode_scheduler,
    make_message,
    make_pool,
    make_prefill_scheduler,
    make_slots,
    make_transfer,
    prefill_req,
    rebuilt_req,
    start_kv_pair,
)
from tests.unit_test.pipeline.helpers import make_stage


def prefill_handoff_batch(scheduler: OmniPrefillScheduler):
    req = prefill_req()
    scheduler.req_to_token_pool.alloc([req])
    scheduler.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :3] = torch.tensor(
        [1, 2, 3]
    )
    batch = SimpleNamespace(reqs=[req], batch_is_full=True)
    scheduler.first_emit_done.add(req.rid)
    scheduler.prefill_start_done.add(req.rid)
    scheduler.prefill_end_done.add(req.rid)
    return req, batch


def test_prefill_ack_releases_once_on_the_scheduler_thread(monkeypatch) -> None:
    scheduler = make_prefill_scheduler()
    released: list[tuple[object, int]] = []
    scheduler.release_request_kv_cache = lambda req: released.append(
        (req, threading.get_ident())
    )
    monkeypatch.setattr(UpstreamScheduler, "is_fully_idle", lambda self, **kwargs: True)
    req = SimpleNamespace(rid="request-1")
    scheduler.pd_in_flight["transfer-1"] = req
    lease = SGLangKVLease("transfer-1", scheduler)

    assert scheduler.is_fully_idle() is False
    assert scheduler.is_fully_idle(for_health_check=True) is True
    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda _: lease.release(), range(4)))
    assert released == []
    assert scheduler.is_fully_idle() is False

    wakeup = scheduler.inbox.get_nowait()
    assert wakeup.type == "wakeup"
    assert scheduler.inbox.empty()

    scheduler.drain_pd_events()
    scheduler.drain_pd_events()
    assert released == [(req, threading.get_ident())]
    assert scheduler.is_fully_idle() is True


def test_off_thread_abort_and_stop_route_through_inbox() -> None:
    scheduler = make_decode_scheduler()
    scheduler.scheduler_thread_id = threading.get_ident() + 1

    scheduler.abort("req-offthread")
    scheduler.stop()

    first = scheduler.inbox.get_nowait()
    second = scheduler.inbox.get_nowait()
    assert (first.type, first.request_id) == ("abort", "req-offthread")
    assert (second.type, second.request_id) == ("stop", "")
    assert scheduler.stop_requested is True
    assert "req-offthread" not in scheduler.aborted_request_ids

    scheduler.is_entry_rank = False
    scheduler.enqueue_pd_event(PDAbort("t-1", "req-2", "non-entry"))
    scheduler.abort("req-2")
    scheduler.stop()
    assert scheduler.inbox.empty()


def upstream_idle_by_waiting_queue(
    self: object, for_health_check: bool = False, ignore_waiting: bool = False
) -> bool:
    assert isinstance(for_health_check, bool)
    return ignore_waiting or len(self.waiting_queue) == 0


def test_paused_flush_skips_the_waiting_queue_on_prefill_only(monkeypatch) -> None:
    monkeypatch.setattr(
        UpstreamScheduler, "is_fully_idle", upstream_idle_by_waiting_queue
    )
    prefill = make_prefill_scheduler()
    prefill.waiting_queue = [SimpleNamespace(rid="retracted")]
    decode = make_decode_scheduler()
    decode.waiting_queue = [SimpleNamespace(rid="admitted")]

    assert prefill.is_fully_idle(ignore_waiting=True) is True
    assert decode.is_fully_idle(ignore_waiting=True) is False
    decode.waiting_queue = []
    assert decode.is_fully_idle(ignore_waiting=True) is True


def test_prefill_handoff_runs_terminal_cleanup_and_closes_bookkeeping(
    monkeypatch,
) -> None:
    model_path_end = Mock()
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_end",
        model_path_end,
    )
    monkeypatch.setattr(UpstreamScheduler, "is_fully_idle", lambda self, **kwargs: True)
    finished_callback = Mock()
    scheduler = make_prefill_scheduler(request_finished_callback=finished_callback)
    req, batch = prefill_handoff_batch(scheduler)

    scheduler.handoff_prefilled_requests(batch, {id(req)})

    message = scheduler.outbox.get_nowait()
    assert message.type == "kv_transfer"
    assert message.request_id == req.rid
    assert message.data.transfer_id == f"{req.rid}:pd:prefill:1"
    assert message.data.target_pool_id == "decode:kv"
    assert message.data.source_page_indices == (1, 2, 3)
    finished_callback.assert_called_once_with(req.rid)
    model_path_end.assert_called_once_with(req.rid, status="success")
    scheduler.release_request_kv_cache.assert_not_called()
    assert scheduler.is_fully_idle() is False
    assert req.omni_data is None
    assert req.rid in scheduler.completed_request_ids
    assert req.rid not in scheduler.first_emit_done
    assert req.rid not in scheduler.prefill_start_done
    assert req.rid not in scheduler.prefill_end_done
    assert batch.reqs == []
    assert not batch.batch_is_full


def test_prefill_handoff_cleanup_failure_emits_error_and_releases_kv(
    monkeypatch,
) -> None:
    model_path_end = Mock()
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_end",
        model_path_end,
    )
    monkeypatch.setattr(UpstreamScheduler, "is_fully_idle", lambda self, **kwargs: True)
    cleanup_error = RuntimeError("terminal cleanup failed")
    finished_callback = Mock(side_effect=cleanup_error)
    scheduler = make_prefill_scheduler(request_finished_callback=finished_callback)
    req, batch = prefill_handoff_batch(scheduler)

    scheduler.handoff_prefilled_requests(batch, {id(req)})

    message = scheduler.outbox.get_nowait()
    assert message.type == "error"
    assert message.request_id == req.rid
    assert message.data is cleanup_error
    assert scheduler.outbox.empty()
    finished_callback.assert_called_once_with(req.rid)
    model_path_end.assert_called_once_with(req.rid, status="error")
    scheduler.release_request_kv_cache.assert_called_once_with(req)
    assert scheduler.is_fully_idle() is True
    assert req.omni_data is None
    assert req.rid in scheduler.completed_request_ids
    assert batch.reqs == []
    assert not batch.batch_is_full


def test_prefill_backpressure_caps_handoffs_and_pauses_on_chunked_req(
    monkeypatch,
) -> None:
    scheduler = make_prefill_scheduler(max_in_flight_handoffs=2)
    monkeypatch.setattr(
        OmniScheduler,
        "get_num_allocatable_reqs",
        lambda self, running_bs, **kwargs: 5,
    )

    assert (
        scheduler.is_async_prefill_batch(SimpleNamespace(reqs=[prefill_req()])) is False
    )
    assert scheduler.get_num_allocatable_reqs(0) == 2

    scheduler.pd_in_flight["t1"] = prefill_req(rid="r1")
    assert scheduler.get_num_allocatable_reqs(0) == 1

    scheduler.pd_in_flight["t2"] = prefill_req(rid="r2")
    assert scheduler.get_num_allocatable_reqs(0) == 0

    scheduler.pd_in_flight.clear()
    scheduler.chunked_req = prefill_req(rid="chunked")
    assert scheduler.get_num_allocatable_reqs(0) == 0


def test_prefill_abort_releases_parked_chunked_req() -> None:
    scheduler = make_prefill_scheduler()
    req = prefill_req(rid="chunked-1")
    scheduler.chunked_req = req
    scheduler.last_batch = SimpleNamespace(
        reqs=[req], batch_is_full=True, chunked_req=req
    )

    scheduler.on_pd_abort("chunked-1")

    assert scheduler.chunked_req is None
    assert req.skip_radix_cache_insert is True
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert req.omni_data is None
    scheduler.release_request_kv_cache.assert_called_once_with(req)
    assert scheduler.last_batch.reqs == []
    assert scheduler.last_batch.batch_is_full is False
    assert scheduler.last_batch.chunked_req is None


def test_prefill_active_ids_and_abort_all_cover_parked_chunked_req_and_inflight() -> (
    None
):
    scheduler = make_prefill_scheduler()
    parked = prefill_req(rid="chunked-parked")
    handoff = prefill_req(rid="handed-off")
    scheduler.chunked_req = parked
    scheduler.last_batch = None
    scheduler.pd_in_flight["t-handoff"] = handoff

    # Both parked chunked_req (even with last_batch=None) and pd_in_flight are active.
    assert scheduler.active_request_ids() == ["chunked-parked", "handed-off"]

    dropped = scheduler.abort_all_requests()
    assert dropped == ["chunked-parked"]
    assert scheduler.chunked_req is None
    assert parked.omni_data is None
    scheduler.release_request_kv_cache.assert_called_once_with(parked)
    # In-flight handoff KV remains pinned and does not receive a duplicate error.
    assert "t-handoff" in scheduler.pd_in_flight
    error_msg = scheduler.outbox.get_nowait()
    assert (error_msg.type, error_msg.request_id) == ("error", "chunked-parked")
    assert isinstance(error_msg.data, AdminDroppedRequestError)
    assert scheduler.outbox.empty()


def test_a_failing_prefill_release_does_not_strand_the_rest_of_the_queue(
    monkeypatch,
) -> None:
    scheduler = make_prefill_scheduler()
    released: list[str] = []
    monkeypatch.setattr(UpstreamScheduler, "is_fully_idle", lambda self, **kwargs: True)

    def release(req: SimpleNamespace) -> None:
        if req.rid == "bad":
            raise RuntimeError("release failed")
        released.append(req.rid)

    scheduler.release_request_kv_cache = release
    for rid in ("first", "bad", "last"):
        transfer_id = f"transfer-{rid}"
        scheduler.pd_in_flight[transfer_id] = SimpleNamespace(rid=rid)
        scheduler.pd_events.put(PDRelease(transfer_id=transfer_id))

    scheduler.drain_pd_events()
    assert released == ["first", "last"]
    assert list(scheduler.pd_in_flight) == ["transfer-bad"]
    assert scheduler.is_fully_idle() is False


def test_decode_lifecycle_prealloc_commit_and_single_thread_release(
    monkeypatch,
) -> None:
    async def run() -> None:
        scheduler = make_decode_scheduler(kv_capacity=16, req_capacity=4)
        released: list[tuple[str, int]] = []
        base_release = scheduler.release_request_kv_cache

        def tracked_release(req) -> None:
            released.append((req.rid, threading.get_ident()))
            base_release(req)

        scheduler.release_request_kv_cache = tracked_release
        monkeypatch.setattr(
            UpstreamScheduler,
            "is_fully_idle",
            lambda self, **kwargs: not self.waiting_queue,
        )
        monkeypatch.setattr(
            UpstreamScheduler,
            "get_next_disagg_decode_batch_to_run",
            lambda self, running_batch: SimpleNamespace(
                running_batch=running_batch, batch_to_run=None
            ),
            raising=False,
        )

        assert scheduler.is_fully_idle() is True
        message = make_message()
        reserve_task = asyncio.create_task(
            scheduler.pd_receiver.reserve(message, timeout_s=5.0)
        )
        await asyncio.sleep(0)

        scheduler.drain_pd_events()
        assert scheduler.is_fully_idle() is False
        assert scheduler.is_fully_idle(for_health_check=True) is True

        scheduler.try_prealloc_pending()
        destination = await asyncio.wait_for(reserve_task, 5.0)
        assert destination.pool_id == "decode:kv"
        assert len(destination.page_indices) == 3
        assert scheduler.token_to_kv_pool_allocator.available_size() == 13
        assert scheduler.req_to_token_pool.available_size() == 3

        scheduler.pd_receiver.commit(message, destination)
        scheduler.get_next_batch_to_run()
        assert [req.rid for req in scheduler.waiting_queue] == ["request-1"]
        assert scheduler.outbox.get_nowait().type == "admitted"
        assert scheduler.is_fully_idle() is False

        def abort(self, request_id, **kwargs):
            self.aborted_request_ids.add(request_id)
            self.waiting_queue = [
                req for req in self.waiting_queue if req.rid != request_id
            ]

        monkeypatch.setattr(OmniScheduler, "abort", abort)
        scheduler.abort("request-1")
        assert released == [("request-1", threading.get_ident())]
        assert scheduler.token_to_kv_pool_allocator.available_size() == 16
        assert scheduler.req_to_token_pool.available_size() == 4
        assert scheduler.is_fully_idle() is True

    asyncio.run(run())


def test_decode_dynamic_runway_fifo_and_zero_active_bypass() -> None:
    async def run() -> None:
        # 1) Zero-active bypass: seq_len=9 + 1 == capacity 10 even with runway_cap=4.
        solo = make_decode_scheduler(
            kv_capacity=10,
            max_context_len=10,
            num_reserved_decode_tokens=4,
        )
        solo_msg = make_message(
            request_id="solo",
            transfer_id="t-solo",
            prompt_ids=tuple(range(9)),
            max_new_tokens=16,
        )
        solo_task = asyncio.create_task(
            solo.pd_receiver.reserve(solo_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        solo.drain_pd_events()
        solo.try_prealloc_pending()
        solo_dest = await asyncio.wait_for(solo_task, 5.0)
        assert len(solo_dest.page_indices) == 9

        # 2) Active request + FIFO non-starvation:
        # Capacity=12, runway_cap=4. Active req holds 4 slots (free=8) with remaining=15 -> runway=4.
        # Head candidate needs seq_len=3, remaining=15 -> required = 3 + 4 + 4 = 11 > 8 (blocked).
        # Second candidate needs seq_len=1, remaining=0 -> would need 1 + 4 + 0 = 5 <= 8,
        # but MUST wait behind FIFO head.
        sched = make_decode_scheduler(
            kv_capacity=12,
            max_context_len=12,
            num_reserved_decode_tokens=4,
        )
        active_msg = make_message(
            request_id="active",
            transfer_id="t-active",
            prompt_ids=(1, 2, 3, 4),
            max_new_tokens=16,
        )
        active_task = asyncio.create_task(
            sched.pd_receiver.reserve(active_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        active_dest = await asyncio.wait_for(active_task, 5.0)
        sched.pd_receiver.commit(active_msg, active_dest)
        sched.drain_pd_events()
        assert len(sched.waiting_queue) == 1
        assert sched.token_to_kv_pool_allocator.available_size() == 8

        head_msg = make_message(
            request_id="head",
            transfer_id="t-head",
            prompt_ids=(1, 2, 3),
            max_new_tokens=16,
        )
        small_msg = make_message(
            request_id="small",
            transfer_id="t-small",
            prompt_ids=(9,),
            max_new_tokens=1,
        )
        head_task = asyncio.create_task(
            sched.pd_receiver.reserve(head_msg, timeout_s=5.0)
        )
        small_task = asyncio.create_task(
            sched.pd_receiver.reserve(small_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        await asyncio.sleep(0)
        assert not head_task.done()
        assert not small_task.done()
        assert [item.request_id for item in sched.pd_prealloc_queue.values()] == [
            "head",
            "small",
        ]

        # Free active request -> free=12:
        # Head admitted (zero active -> needs 4 <= 12, allocates 3, free=9).
        # Small admitted next (active=[head], runway=4, small_rem=0 -> needs 1 + 4 + 0 = 5 <= 9).
        active_req = sched.waiting_queue.pop(0)
        sched.release_request_kv_cache(active_req)
        sched.try_prealloc_pending()

        head_dest = await asyncio.wait_for(head_task, 5.0)
        small_dest = await asyncio.wait_for(small_task, 5.0)
        assert len(head_dest.page_indices) == 3
        assert len(small_dest.page_indices) == 1

    asyncio.run(run())


def test_decode_oversize_request_fails_fast_with_http_400_without_blocking_fifo() -> (
    None
):
    async def run() -> None:
        sched = make_decode_scheduler(kv_capacity=8, max_context_len=8)
        oversize = make_message(
            request_id="huge",
            transfer_id="t-huge",
            prompt_ids=tuple(range(8)),
            max_new_tokens=2,
        )
        normal = make_message(
            request_id="normal",
            transfer_id="t-normal",
            prompt_ids=(1, 2, 3),
            max_new_tokens=2,
        )
        huge_task = asyncio.create_task(
            sched.pd_receiver.reserve(oversize, timeout_s=5.0)
        )
        normal_task = asyncio.create_task(
            sched.pd_receiver.reserve(normal, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()

        with pytest.raises(
            ValueError, match=DECODE_KV_OVERSIZE_ERROR_PREFIX
        ) as exc_info:
            await asyncio.wait_for(huge_task, 5.0)
        assert generation_error_status_code(exc_info.value) == 400
        normal_dest = await asyncio.wait_for(normal_task, 5.0)
        assert len(normal_dest.page_indices) == 3

    asyncio.run(run())


def test_decode_prealloc_evicts_radix_cache_when_needed() -> None:
    async def run() -> None:
        sched = make_decode_scheduler(
            kv_capacity=10,
            max_context_len=10,
            evictable_tokens=4,
        )
        # Drain raw free slots from 10 down to 2 so eviction must reclaim 2 slots for seq_len=4.
        sched.token_to_kv_pool_allocator.alloc(8)
        assert sched.token_to_kv_pool_allocator.available_size() == 2

        msg = make_message(
            request_id="evict-req",
            transfer_id="t-evict",
            prompt_ids=(1, 2, 3, 4),
            max_new_tokens=2,
        )
        task = asyncio.create_task(sched.pd_receiver.reserve(msg, timeout_s=5.0))
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()

        dest = await asyncio.wait_for(task, 5.0)
        assert len(dest.page_indices) == 4
        assert sched.tree_cache.evict_calls == [2]

    asyncio.run(run())


@pytest.mark.parametrize("entry_point", ["get_next_batch_to_run", "sleep_during_idle"])
def test_decode_filters_finished_running_reqs_before_prealloc(
    monkeypatch,
    entry_point: str,
) -> None:
    async def run() -> None:
        sched = make_decode_scheduler(
            kv_capacity=6,
            max_context_len=6,
            num_reserved_decode_tokens=4,
        )
        finished = rebuilt_req(prefill_req(rid="done-req", max_new_tokens=16))
        finished.finished_reason = FINISH_LENGTH(16)
        sched.running_batch.reqs.append(finished)

        # Candidate needs seq_len=5, remaining=15. Without filtering finished,
        # active_reqs would be non-empty -> required = 5 + 4 + 4 = 13 > 6 (deadlock!).
        # With unconditional filter_running_batch(), zero-active bypass admits 5 + 1 == 6.
        msg = make_message(
            request_id="waiting-req",
            transfer_id="t-wait",
            prompt_ids=(1, 2, 3, 4, 5),
            max_new_tokens=16,
        )
        task = asyncio.create_task(sched.pd_receiver.reserve(msg, timeout_s=5.0))
        await asyncio.sleep(0)

        monkeypatch.setattr(
            UpstreamScheduler,
            "get_next_disagg_decode_batch_to_run",
            lambda self, running_batch: SimpleNamespace(
                running_batch=running_batch, batch_to_run=None
            ),
            raising=False,
        )
        monkeypatch.setattr(OmniScheduler, "sleep_during_idle", lambda self: None)

        getattr(sched, entry_point)()
        dest = await asyncio.wait_for(task, 5.0)
        assert len(dest.page_indices) == 5
        assert sched.running_batch.reqs == []
        assert sched.running_batch.filter_calls == 1

    asyncio.run(run())


def test_decode_pause_rejects_retract_and_rejects_queued_preallocs_with_503(
    monkeypatch,
) -> None:
    async def run() -> None:
        sched = make_decode_scheduler()
        retract_res = sched.admin_pause_generation({"mode": "retract"})
        assert retract_res["success"] is False
        assert "retract" in retract_res["error"]

        queued_msg = make_message(request_id="queued", transfer_id="t-queued")
        queued_task = asyncio.create_task(
            sched.pd_receiver.reserve(queued_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()

        def pause_super(self, payload):
            self._engine_paused = True  # noqa: leading-underscore
            return {"success": True, "message": "paused", "data": {}, "error": None}

        monkeypatch.setattr(OmniScheduler, "admin_pause_generation", pause_super)
        res = sched.admin_pause_generation({"mode": "abort"})
        assert res["success"] is True

        with pytest.raises(QueueFullError, match="paused") as exc_info:
            await asyncio.wait_for(queued_task, 5.0)
        assert generation_error_status_code(exc_info.value) == 503

        incoming_msg = make_message(request_id="incoming", transfer_id="t-incoming")
        incoming_task = asyncio.create_task(
            sched.pd_receiver.reserve(incoming_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        with pytest.raises(QueueFullError, match="paused"):
            await asyncio.wait_for(incoming_task, 5.0)

    asyncio.run(run())


def test_decode_prealloc_handles_none_max_new_tokens() -> None:
    async def run() -> None:
        sched = make_decode_scheduler(kv_capacity=16, req_capacity=4)
        base_cont = make_continuation()
        none_params = dict(base_cont.sampling_params)
        none_params["max_new_tokens"] = None
        patched_cont = replace(base_cont, sampling_params=none_params)
        bad_msg = replace(
            make_message(request_id="req-none", transfer_id="transfer-1"),
            request_id=patched_cont.request_id,
            metadata={"decode_continuation": patched_cont.encode()},
        )
        good_msg = make_message(request_id="req-good", transfer_id="transfer-good")
        bad_task = asyncio.create_task(
            sched.pd_receiver.reserve(bad_msg, timeout_s=5.0)
        )
        good_task = asyncio.create_task(
            sched.pd_receiver.reserve(good_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        # Must reject only the malformed item without crashing the scheduler loop
        # or leaking slots, while admitting the valid request behind it.
        sched.try_prealloc_pending()
        with pytest.raises((TypeError, ValueError)):
            await asyncio.wait_for(bad_task, 5.0)
        good_dest = await asyncio.wait_for(good_task, 5.0)
        assert len(good_dest.page_indices) == 3
        assert sched.token_to_kv_pool_allocator.available_size() == 13
        assert sched.req_to_token_pool.available_size() == 3

    asyncio.run(run())


def test_decode_admin_drop_preserves_inflight_kv_until_late_commit() -> None:
    async def run() -> None:
        sched = make_decode_scheduler(kv_capacity=16, req_capacity=4)
        waiting_msg = make_message(request_id="waiting", transfer_id="t-waiting")
        waiting_task = asyncio.create_task(
            sched.pd_receiver.reserve(waiting_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        waiting_dest = await asyncio.wait_for(waiting_task, 5.0)
        sched.pd_receiver.commit(waiting_msg, waiting_dest)
        sched.drain_pd_events()
        assert sched.outbox.get_nowait().type == "admitted"

        inflight_msg = make_message(request_id="inflight", transfer_id="t-inflight")
        inflight_task = asyncio.create_task(
            sched.pd_receiver.reserve(inflight_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        inflight_dest = await asyncio.wait_for(inflight_task, 5.0)

        queued_msg = make_message(request_id="queued", transfer_id="t-queued")
        queued_task = asyncio.create_task(
            sched.pd_receiver.reserve(queued_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()

        # Exercise the real OmniScheduler.abort_all_requests() path.
        dropped = sched.abort_all_requests()
        assert dropped == ["inflight", "queued", "waiting"]

        with pytest.raises(AdminDroppedRequestError):
            await asyncio.wait_for(queued_task, 5.0)

        # Waiting request is immediately dropped and emits one AdminDroppedRequestError.
        waiting_err = sched.outbox.get_nowait()
        assert (waiting_err.type, waiting_err.request_id) == ("error", "waiting")
        assert isinstance(waiting_err.data, AdminDroppedRequestError)
        # In-flight DMA request must NOT be aborted or emit an orphan error ahead of PDCommit.
        assert sched.outbox.empty()
        assert "inflight" not in sched.aborted_request_ids
        assert "t-inflight" in sched.pd_inflight_transfers
        assert sched.token_to_kv_pool_allocator.available_size() == 13

        sched.pd_receiver.commit(inflight_msg, inflight_dest)
        sched.drain_pd_events()
        assert "t-inflight" not in sched.pd_inflight_transfers
        assert sched.waiting_queue == []
        assert sched.token_to_kv_pool_allocator.available_size() == 16
        assert sched.req_to_token_pool.available_size() == 4
        msg_admitted = sched.outbox.get_nowait()
        msg_error = sched.outbox.get_nowait()
        assert (msg_admitted.type, msg_admitted.request_id) == ("admitted", "inflight")
        assert (msg_error.type, msg_error.request_id) == ("error", "inflight")
        assert isinstance(msg_error.data, AdminDroppedRequestError)
        assert sched.outbox.empty()

    asyncio.run(run())


def test_decode_on_pd_abort_never_frees_inflight_transfer() -> None:
    async def run() -> None:
        sched = make_decode_scheduler(kv_capacity=16, req_capacity=4)
        inflight_msg = make_message(request_id="r-inflight", transfer_id="t-inflight")
        inflight_task = asyncio.create_task(
            sched.pd_receiver.reserve(inflight_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        await asyncio.wait_for(inflight_task, 5.0)

        waiting_msg = make_message(request_id="r-waiting", transfer_id="t-waiting")
        waiting_task = asyncio.create_task(
            sched.pd_receiver.reserve(waiting_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        waiting_dest = await asyncio.wait_for(waiting_task, 5.0)
        sched.pd_receiver.commit(waiting_msg, waiting_dest)
        sched.drain_pd_events()

        queued_msg = make_message(request_id="r-queued", transfer_id="t-queued")
        queued_task = asyncio.create_task(
            sched.pd_receiver.reserve(queued_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()

        # Aborting r-inflight must NOT release its KV (DMA may still be writing).
        sched.on_pd_abort("r-inflight")
        assert "t-inflight" in sched.pd_inflight_transfers
        assert sched.token_to_kv_pool_allocator.available_size() == 10

        # Aborting r-waiting releases waiting_queue KV immediately.
        sched.on_pd_abort("r-waiting")
        assert sched.token_to_kv_pool_allocator.available_size() == 13

        # Aborting r-queued rejects its queued prealloc future immediately.
        sched.on_pd_abort("r-queued")
        with pytest.raises(RuntimeError, match="was aborted"):
            await asyncio.wait_for(queued_task, 5.0)

    asyncio.run(run())


def with_layout(
    message: KVTransferPrepareMessage, layout: KVPoolLayout
) -> KVTransferPrepareMessage:
    return replace(
        message, source_layout=layout, from_stage="source", to_stage="destination"
    )


def test_decode_same_tick_reserve_cancel_frees_inflight_kv_via_pd_abort(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
    )

    async def run() -> None:
        _, source, destination = await start_kv_pair()
        sched = make_decode_scheduler(kv_capacity=16, req_capacity=4, start_slot=0)
        try:
            pool = make_pool("decode:kv")
            destination.register_kv_pool(pool)
            destination.register_kv_receiver("decode:kv", sched.pd_receiver)
            prepare = with_layout(
                make_message(
                    request_id="race-req",
                    transfer_id="race-transfer",
                ),
                pool.layout,
            )
            destination.launch_kv_prepare(prepare)
            await asyncio.sleep(0)
            sched.drain_pd_events()
            # Resolve prealloc future and cancel via cleanup on the exact same tick.
            sched.try_prealloc_pending()
            destination.cleanup("race-req")

            await asyncio.gather(
                *tuple(destination.kv_prepare_tasks), return_exceptions=True
            )
            sched.drain_pd_events()

            assert "race-transfer" not in destination.inbound_kv
            assert sched.pd_inflight_transfers == {}
            assert sched.token_to_kv_pool_allocator.available_size() == 16
            assert sched.req_to_token_pool.available_size() == 4
        finally:
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_decode_transfer_tombstones_bound_finished_ids_and_reject_duplicates(
    monkeypatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(pd_scheduler, "TRANSFER_TOMBSTONE_LIMIT", 2)
        sched = make_decode_scheduler(kv_capacity=32, req_capacity=8)
        last_msg = None
        for index in range(3):
            msg = make_message(
                request_id=f"req-{index}",
                transfer_id=f"transfer-{index}",
            )
            last_msg = msg
            task = asyncio.create_task(sched.pd_receiver.reserve(msg, timeout_s=5.0))
            await asyncio.sleep(0)
            sched.drain_pd_events()
            sched.try_prealloc_pending()
            dest = await asyncio.wait_for(task, 5.0)
            sched.pd_receiver.commit(msg, dest)
            sched.drain_pd_events()

        assert last_msg is not None
        dup_task = asyncio.create_task(
            sched.pd_receiver.reserve(last_msg, timeout_s=5.0)
        )
        await asyncio.sleep(0)
        sched.drain_pd_events()
        with pytest.raises(RuntimeError, match="duplicate"):
            await asyncio.wait_for(dup_task, 5.0)
        assert list(sched.pd_finished_transfers) == ["transfer-1", "transfer-2"]

    asyncio.run(run())


def test_decode_flush_and_weight_update_check_pd_holds_kv(monkeypatch) -> None:
    async def run() -> None:
        sched = make_decode_scheduler()

        def run_update(self, payload, update_fn, result_data, **kwargs):
            success, message = update_fn(payload)
            return {"success": success, "message": message}

        monkeypatch.setattr(
            OmniScheduler, "run_weight_update_with_lifecycle", run_update
        )
        update = Mock(return_value=(True, "updated"))

        msg = make_message()
        task = asyncio.create_task(sched.pd_receiver.reserve(msg, timeout_s=5.0))
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        dest = await asyncio.wait_for(task, 5.0)

        result = sched.run_weight_update_with_lifecycle({}, update, {})
        assert result == {"success": False, "message": "PD-owned KV is still in flight"}
        update.assert_not_called()

        sched.pd_receiver.abort(msg, dest, RuntimeError("done"))
        result = sched.run_weight_update_with_lifecycle({}, update, {})
        assert result == {"success": True, "message": "updated"}
        update.assert_called_once()

    asyncio.run(run())


def test_decode_discard_pending_closes_receiver_and_frees_inflight() -> None:
    async def run() -> None:
        sched = make_decode_scheduler(kv_capacity=16, req_capacity=4)
        inflight_msg = make_message(request_id="r1", transfer_id="t1")
        t1 = asyncio.create_task(sched.pd_receiver.reserve(inflight_msg, timeout_s=5.0))
        await asyncio.sleep(0)
        sched.drain_pd_events()
        sched.try_prealloc_pending()
        await asyncio.wait_for(t1, 5.0)

        queued_msg = make_message(request_id="r2", transfer_id="t2")
        t2 = asyncio.create_task(sched.pd_receiver.reserve(queued_msg, timeout_s=5.0))
        await asyncio.sleep(0)

        sched.discard_pending_request_admissions()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(t2, 5.0)
        assert sched.pd_inflight_transfers == {}
        assert sched.token_to_kv_pool_allocator.available_size() == 16
        assert sched.req_to_token_pool.available_size() == 4

        late_msg = make_message(request_id="r3", transfer_id="t3")
        t3 = asyncio.create_task(sched.pd_receiver.reserve(late_msg, timeout_s=5.0))
        await asyncio.sleep(0)
        sched.drain_pd_events()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(t3, 5.0)

    asyncio.run(run())


def test_stop_string_requires_and_uses_model_tokenizer() -> None:
    req = prefill_req()
    req.sampling_params.stop_strs = ["END"]
    req.sampling_params.stop_str_max_len = 3
    continuation = make_continuation(req=req)
    pool = ReqPool()
    with pytest.raises(ValueError, match="tokenizer"):
        req_from_continuation(
            continuation,
            make_slots(),
            req_to_token_pool=pool,
            state_restorer=lambda *args: None,
        )
    assert pool.active == {}
    tokenizer = SimpleNamespace(
        eos_token_id=2, additional_stop_token_ids=[], decode=lambda ids: "END"
    )
    restored = req_from_continuation(
        continuation,
        make_slots(),
        req_to_token_pool=pool,
        state_restorer=lambda req, *_: setattr(req, "tokenizer", tokenizer),
    )
    restored.update_finish_state()
    assert restored.finished_reason.to_json()["type"] == "stop"


def test_discarded_stage_transfer_releases_source_lease() -> None:
    transfer = make_transfer()

    make_stage().discard_kv_transfer(transfer)

    transfer.lease.release.assert_called_once_with()

    async def wait_for_release(inactive: KVPageTransfer) -> None:
        while not inactive.lease.release.called:
            await asyncio.sleep(0.01)

    async def run() -> None:
        stage = make_stage()
        stage.running = True
        inactive = make_transfer("inactive")
        stage.scheduler.outbox.put(
            OutgoingMessage(inactive.request_id, "kv_transfer", inactive)
        )
        drain = asyncio.create_task(stage.drain_outbox())
        try:
            await asyncio.wait_for(wait_for_release(inactive), 5)
            inactive.lease.release.assert_called_once_with()
            assert not stage.receive_tasks
        finally:
            stage.running = False
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)

    asyncio.run(run())


def test_slow_ack_does_not_block_outbox_and_early_cancellation_releases() -> None:
    async def run() -> None:
        stage = make_stage()
        stage.running = True
        slow_ack, fast_sent = asyncio.Event(), asyncio.Event()

        async def send_kv_pages(*, request_id, lease, **kwargs):
            try:
                if request_id == "slow":
                    await slow_ack.wait()
                else:
                    fast_sent.set()
            finally:
                lease.release()

        stage.comm.send_kv_pages = send_kv_pages
        transfers = [make_transfer("slow"), make_transfer("fast")]
        for transfer in transfers:
            stage.active_requests.add(transfer.request_id)
            stage.scheduler.outbox.put(
                OutgoingMessage(transfer.request_id, "kv_transfer", transfer)
            )
        drain = asyncio.create_task(stage.drain_outbox())
        try:
            await asyncio.wait_for(fast_sent.wait(), 5)
            transfers[0].lease.release.assert_not_called()
            slow_ack.set()
            await asyncio.gather(*tuple(stage.receive_tasks))
            for transfer in transfers:
                transfer.lease.release.assert_called_once()
            cancelled = make_transfer("cancelled")
            stage.launch_kv_transfer(cancelled)
            task = next(iter(stage.receive_tasks))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            cancelled.lease.release.assert_called_once()
        finally:
            stage.running = False
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)

    asyncio.run(run())


def test_missing_binding_releases_before_comm_takes_ownership() -> None:
    async def run() -> None:
        stage = make_stage(replica_topology={"decode": ["decode@r0", "decode@r1"]})
        transfer = make_transfer()
        stage.active_requests.add(transfer.request_id)
        await stage.send_kv_transfer(transfer)
        transfer.lease.release.assert_called_once()
        assert transfer.request_id not in stage.active_requests
        assert "no replica binding" in stage.control_plane.completions[0].error

    asyncio.run(run())


def test_stage_stop_closes_kv_transfers_before_scheduler_and_discards_late_handoff() -> (
    None
):
    async def run() -> None:
        order: list[str] = []
        stage = make_stage()
        stage.running = True
        late_transfer = make_transfer("late")
        stage.active_requests.add("late")

        original_close_kv = stage.comm.close_kv_transfers
        original_close = stage.comm.close
        original_sched_stop = stage.scheduler.stop

        async def close_kv() -> None:
            if not stage.comm.kv_closed:
                order.append("close_kv_transfers")
            await original_close_kv()

        def sched_stop() -> None:
            order.append("scheduler.stop")
            # Simulate a kv_transfer emitted just before scheduler exit.
            stage.scheduler.outbox.put(
                OutgoingMessage("late", "kv_transfer", late_transfer)
            )
            original_sched_stop()

        async def close_all() -> None:
            order.append("comm.close")
            await original_close()

        stage.comm.close_kv_transfers = close_kv
        stage.comm.close = close_all
        stage.scheduler.stop = sched_stop
        stage.comm.send_kv_pages = AsyncMock()
        stage.outbox_task = asyncio.create_task(stage.drain_outbox())
        await asyncio.sleep(0)

        await stage.stop()

        assert order == ["close_kv_transfers", "scheduler.stop", "comm.close"]
        stage.comm.send_kv_pages.assert_not_awaited()
        late_transfer.lease.release.assert_called_once_with()

    asyncio.run(run())


def test_send_kv_transfer_preserves_readmitted_request_and_crash_tracks_inflight() -> (
    None
):
    async def run() -> None:
        stage = make_stage(replica_topology={"decode": ["decode@r0", "decode@r1"]})
        stage.running = True
        stage.record_replica_bindings("req-1", {"decode": 1})
        stage.active_requests.add("req-1")

        entered = asyncio.Event()
        release_send = asyncio.Event()

        async def failing_send(**kwargs):
            entered.set()
            await release_send.wait()
            kwargs["lease"].release()
            raise RuntimeError("stale kv failure")

        stage.comm.send_kv_pages = failing_send
        transfer = make_transfer("req-1")
        send_task = asyncio.create_task(stage.send_kv_transfer(transfer))
        await asyncio.wait_for(entered.wait(), 5.0)

        # Local stage state was cleared before awaiting send_kv_pages, while
        # active_kv_transfers still tracks the in-flight request.
        assert "req-1" not in stage.active_requests
        assert transfer.transfer_id in stage.active_kv_transfers

        # Re-admit the same request ID with new replica bindings.
        payload = StagePayload(
            request_id="req-1", request=OmniRequest(inputs="hi"), data={}
        )
        await stage.on_submit(
            SubmitMessage(
                request_id="req-1",
                data=payload,
                replica_bindings={"decode": 0},
            )
        )
        assert "req-1" in stage.active_requests
        assert stage.replica_bindings["req-1"] == {"decode": 0}

        # Stale KV failure must NOT fail or clear the re-admitted request.
        release_send.set()
        await asyncio.wait_for(send_task, 5.0)
        assert "req-1" in stage.active_requests
        assert stage.replica_bindings["req-1"] == {"decode": 0}
        assert stage.control_plane.completions == []

        # Also verify stale failure is skipped when reused request already moved
        # into a newer active_kv_transfers entry (no longer in active_requests).
        stage_reused_kv = make_stage(
            replica_topology={"decode": ["decode@r0", "decode@r1"]}
        )
        stage_reused_kv.running = True
        stage_reused_kv.record_replica_bindings("req-1", {"decode": 1})
        stage_reused_kv.active_requests.add("req-1")
        entered2 = asyncio.Event()
        release2 = asyncio.Event()

        async def failing_send2(**kwargs):
            entered2.set()
            await release2.wait()
            kwargs["lease"].release()
            raise RuntimeError("stale kv failure 2")

        stage_reused_kv.comm.send_kv_pages = failing_send2
        old_transfer = make_transfer("req-1", transfer_id="t-old")
        old_task = asyncio.create_task(stage_reused_kv.send_kv_transfer(old_transfer))
        await asyncio.wait_for(entered2.wait(), 5.0)
        stage_reused_kv.active_kv_transfers["t-new"] = "req-1"
        release2.set()
        await asyncio.wait_for(old_task, 5.0)
        assert stage_reused_kv.control_plane.completions == []

        # Now verify handle_scheduler_crash reports an in-flight KV transfer
        # even after active_requests was cleared.
        stage2 = make_stage()
        stage2.running = True
        stage2.active_kv_transfers["t-crash"] = "req-crash"
        await stage2.handle_scheduler_crash(RuntimeError("gpu boom"))
        assert len(stage2.control_plane.completions) == 1
        assert stage2.control_plane.completions[0].request_id == "req-crash"
        assert "gpu boom" in stage2.control_plane.completions[0].error

    asyncio.run(run())


def test_memory_pressure_fails_one_request_without_upstream_rebootstrap() -> None:
    scheduler = make_decode_scheduler()
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=0.5)
    scheduler.enable_skip_finishing_decode = False
    scheduler.tree_cache = SimpleNamespace(req_to_token_pool=SimpleNamespace())
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.server_args = SimpleNamespace()
    scheduler.abort = Mock()
    scheduler.emit_request_error = Mock()
    batch = SimpleNamespace(
        batch_size=lambda: 1,
        filter_batch=lambda *, reqs_to_exclude: None,
        is_empty=lambda: False,
        check_decode_mem=lambda: False,
        retract_decode=lambda: ([SimpleNamespace(rid="full")], 0.5, []),
        prepare_for_decode=Mock(),
    )
    scheduler.update_running_batch(batch)
    scheduler.abort.assert_called_once_with("full")
    assert "cannot resume" in str(scheduler.emit_request_error.call_args.args[1])
    batch.prepare_for_decode.assert_called_once()


def test_non_pd_scheduler_does_not_need_kv_registration() -> None:
    scheduler = SimpleScheduler(lambda payload: payload)
    stage = make_stage(scheduler=scheduler)
    assert stage.scheduler is scheduler
    assert stage.comm.kv_pools == {}


def test_binding_survives_comm_handoff_admission_and_next_stage(monkeypatch) -> None:
    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
    )

    async def run() -> None:
        _, source, destination = await start_kv_pair()
        scheduler = make_decode_scheduler(start_slot=0)
        source.register_kv_pool(make_pool("prefill:kv"))
        destination.register_kv_pool(make_pool("decode:kv"))
        destination.register_kv_receiver("decode:kv", scheduler.pd_receiver)
        topology = {"post": ["post@r0", "post@r1"]}
        prefill = make_stage(name="source", replica_topology=topology)
        prefill.comm = source
        prefill.record_replica_bindings("request-1", {"post": 1})
        dispatched = asyncio.Event()

        async def send_payload(**kwargs):
            dispatched.set()

        dispatcher = SimpleNamespace(send_payload=AsyncMock(side_effect=send_payload))
        decode = make_stage(
            name="destination",
            scheduler=scheduler,
            replica_topology=topology,
            get_next=lambda *_: "post",
            endpoints={"post@r1": "inproc://post1"},
            same_process_targets={"post@r1"},
            local_dispatcher=dispatcher,
        )
        drain = None
        stop_driver = asyncio.Event()

        async def drive_decode_scheduler() -> None:
            while not stop_driver.is_set():
                scheduler.drain_pd_events()
                scheduler.try_prealloc_pending()
                await asyncio.sleep(0.005)

        driver = asyncio.create_task(drive_decode_scheduler())
        try:
            continuation = make_continuation()
            transfer = make_transfer(
                transfer_id=continuation.transfer_id,
                to_stage="destination",
                metadata={"decode_continuation": continuation.encode()},
            )
            await prefill.send_kv_transfer(transfer)
            transfer.lease.release.assert_called_once()
            while not scheduler.waiting_queue:
                await asyncio.sleep(0.005)
            scheduler.outbox.put(
                OutgoingMessage(
                    "request-1",
                    "result",
                    scheduler.waiting_queue[0].omni_data.stage_payload,
                )
            )
            decode.running = True
            drain = asyncio.create_task(decode.drain_outbox())
            await asyncio.wait_for(dispatched.wait(), 5)
            kwargs = dispatcher.send_payload.call_args.kwargs
            assert kwargs["to_stage"] == "post@r1"
            assert kwargs["replica_bindings"] == {"post": 1}
        finally:
            stop_driver.set()
            await driver
            decode.running = False
            if drain is not None:
                drain.cancel()
                await asyncio.gather(drain, return_exceptions=True)
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_replicated_decode_target_uses_bound_instance_and_logical_pool() -> None:
    async def run() -> None:
        stage = make_stage(replica_topology={"decode": ["decode@r0", "decode@r1"]})
        stage.record_replica_bindings("request-1", {"decode": 1})
        transfer = make_transfer()

        async def send(**kwargs):
            kwargs["lease"].release()

        stage.comm.send_kv_pages = AsyncMock(side_effect=send)
        await stage.send_kv_transfer(transfer)
        kwargs = stage.comm.send_kv_pages.call_args.kwargs
        assert kwargs["to_stage"] == "decode@r1"
        assert kwargs["target_pool_id"] == "decode:kv"
        transfer.lease.release.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("scheduler_type", [OmniPrefillScheduler, OmniDecodeScheduler])
@pytest.mark.parametrize("session_enabled", [False, True])
def test_pd_allows_session_flag_without_adapter(
    scheduler_type: type[OmniPrefillScheduler] | type[OmniDecodeScheduler],
    session_enabled: bool,
) -> None:
    scheduler = object.__new__(scheduler_type)
    scheduler.session_adapter = None
    scheduler.req_to_token_pool = ReqPool()
    scheduler.token_to_kv_pool_allocator = KVAllocator()
    scheduler.server_args = SimpleNamespace(
        enable_streaming_session=session_enabled, disable_radix_cache=True
    )
    scheduler.tp_size = 1
    scheduler.page_size = 1
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    scheduler.should_run_top_priority_stream = False
    validate_pd_runtime(scheduler)


@pytest.mark.parametrize("scheduler_type", [OmniPrefillScheduler, OmniDecodeScheduler])
def test_pd_rejects_top_priority_stream(
    scheduler_type: type[OmniPrefillScheduler] | type[OmniDecodeScheduler],
) -> None:
    scheduler = object.__new__(scheduler_type)
    scheduler.session_adapter = None
    scheduler.req_to_token_pool = ReqPool()
    scheduler.token_to_kv_pool_allocator = KVAllocator()
    scheduler.server_args = SimpleNamespace(disable_radix_cache=True)
    scheduler.tp_size = 1
    scheduler.page_size = 1
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    scheduler.should_run_top_priority_stream = True
    with pytest.raises(NotImplementedError, match="top-priority"):
        validate_pd_runtime(scheduler)


@pytest.mark.parametrize("scheduler_type", [OmniPrefillScheduler, OmniDecodeScheduler])
def test_pd_rejects_retained_session_adapter(
    scheduler_type: type[OmniPrefillScheduler] | type[OmniDecodeScheduler],
) -> None:
    scheduler = object.__new__(scheduler_type)
    scheduler.session_adapter = Mock()
    with pytest.raises(NotImplementedError, match="retained-state ownership"):
        validate_pd_runtime(scheduler)


def test_pd_rebuilt_request_releases_real_kv_once() -> None:
    with get_context().override_server_args(
        speculative_algorithm=None, strip_thinking_cache=False
    ):
        allocator = TokenToKVPoolAllocator(8, torch.float32, "cpu", None, False)
        request_pool = ReqToTokenPool(2, 32, "cpu", enable_memory_saver=False)
        cache = UnifiedRadixCache(
            CacheInitParams(
                True,
                request_pool,
                allocator,
                1,
                tree_components=(ComponentType.FULL,),
            )
        )
        scheduler = make_decode_scheduler()
        scheduler.tree_cache = cache
        scheduler.release_request_kv_cache = (
            lambda req: OmniScheduler.release_request_kv_cache(scheduler, req)
        )
        initial_free = allocator.available_size()
        slots = allocator.alloc(3)
        request = req_from_continuation(
            make_continuation(),
            slots,
            req_to_token_pool=request_pool,
            state_restorer=lambda request, payload, resume: None,
        )
        assert allocator.available_size() == initial_free - 3
        assert request_pool.available_size() == 1
        scheduler.pd_inflight_transfers["transfer-1"] = InflightTransfer(
            req=request,
            replica_bindings={},
            page_indices=tuple(int(slot) for slot in slots.tolist()),
        )
        assert scheduler.pd_holds_kv()
        scheduler.pd_events.put(PDAbort("transfer-1", request.rid, "test abort"))
        scheduler.drain_pd_events()
        assert not scheduler.pd_holds_kv()
        assert allocator.available_size() == initial_free
        assert request_pool.available_size() == 2
        assert not request.kv.holds_kv
        scheduler.release_request_kv_cache(request)
        assert allocator.available_size() == initial_free
        assert request_pool.available_size() == 2


@pytest.mark.parametrize("scheduler_type", [OmniPrefillScheduler, OmniDecodeScheduler])
@pytest.mark.parametrize("pool_kind", ["linear", "pure_swa", "hybrid_swa"])
def test_pd_rejects_state_not_carried_by_page_transfer(
    scheduler_type: type[OmniPrefillScheduler] | type[OmniDecodeScheduler],
    pool_kind: str,
) -> None:
    scheduler = object.__new__(scheduler_type)
    scheduler.session_adapter = None
    scheduler.req_to_token_pool = ReqPool()
    scheduler.token_to_kv_pool_allocator = KVAllocator()
    if pool_kind == "linear":
        scheduler.req_to_token_pool = object.__new__(HybridReqToTokenPool)
        message = "linear-attention state"
    else:
        allocator_type = (
            PureSWATokenToKVPoolAllocator
            if pool_kind == "pure_swa"
            else SWATokenToKVPoolAllocator
        )
        scheduler.token_to_kv_pool_allocator = object.__new__(allocator_type)
        message = "sliding-window KV ownership"
    with pytest.raises(NotImplementedError, match=message):
        validate_pd_runtime(scheduler)
