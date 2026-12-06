# SPDX-License-Identifier: Apache-2.0
"""PD ownership and routing regressions, without model weights or GPU kernels."""

import asyncio
import logging
import queue
import threading
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.managers.scheduler import Scheduler as _Upstream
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

from sglang_omni.admission import AdminDroppedRequestError, QueueFullError
from sglang_omni.comm import KVPageTransfer
from sglang_omni.scheduling import pd_receiver, pd_utils
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pd_receiver import DecodeKVReceiver
from sglang_omni.scheduling.pd_scheduler import (
    LeasedPrefillChunkReserveAdder,
    OmniDecodeScheduler,
    OmniPrefillScheduler,
    PrefillChunkReserveAdder,
    validate_pd_runtime,
)
from sglang_omni.scheduling.pd_utils import (
    ReservedKV,
    SGLangKVLease,
    req_from_continuation,
    resolve_allocator_device,
    serialize_kv_allocator,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.serve.openai_errors import generation_error_status_code
from tests.unit_test.pipeline.helpers import make_stage
from tests.unit_test.pipeline.test_pd_utils import (
    KVAllocator,
    ReqPool,
    make_allocation,
    make_continuation,
    make_message,
    make_receiver,
    prefill_req,
    state_builder,
)


@pytest.mark.parametrize("grouped", [False, True])
def test_real_allocator_free_cannot_restore_a_concurrent_reservation(
    monkeypatch, grouped
):
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

    allocator = TokenToKVPoolAllocator(4, torch.float32, "cpu", None, False)
    holder = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    serialize_kv_allocator(allocator)
    assert type(holder.token_to_kv_pool_allocator) is TokenToKVPoolAllocator
    slots = allocator.alloc(1)
    if grouped:
        allocator.free_group_begin()
        allocator.free(slots)
    free_read, resume_free = threading.Event(), threading.Event()
    alloc_started, alloc_done = threading.Event(), threading.Event()
    cat = torch.cat

    def paused_cat(values, *args, **kwargs):
        if len(values) == 2:
            free_read.set()
            assert resume_free.wait(5)
        return cat(values, *args, **kwargs)

    def reserve():
        alloc_started.set()
        result = allocator.alloc(1)
        alloc_done.set()
        return result

    monkeypatch.setattr(torch, "cat", paused_cat)
    with ThreadPoolExecutor(2) as threads:
        free = threads.submit(
            holder.token_to_kv_pool_allocator.free_group_end
            if grouped
            else lambda: holder.token_to_kv_pool_allocator.free_segment(
                slots, start_pos=0
            )
        )
        try:
            assert free_read.wait(5)
            allocation = threads.submit(reserve)
            assert alloc_started.wait(5)
            assert not alloc_done.wait(0.05)
        finally:
            resume_free.set()
        free.result(timeout=5)
        live = allocation.result(timeout=5)
    remaining = allocator.alloc(3)
    assert set(live.tolist()).isdisjoint(remaining.tolist())
    assert sorted(live.tolist() + remaining.tolist()) == [1, 2, 3, 4]


def test_prefill_ack_releases_once_on_the_scheduler_thread(monkeypatch):
    scheduler = object.__new__(OmniPrefillScheduler)
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.pd_outstanding_releases = {"request-1"}
    scheduler.pd_wakeup_lock = threading.Lock()
    scheduler.pd_wakeup_pending = False
    scheduler.max_in_flight_handoffs = 32
    scheduler.inbox = queue.Queue()
    scheduler.running_batch = SimpleNamespace(
        is_empty=lambda: True, batch_is_full=False
    )
    released = []
    scheduler.release_request_kv_cache = lambda req: released.append(
        (req, threading.get_ident())
    )
    monkeypatch.setattr(OmniScheduler, "get_next_batch_to_run", lambda self: None)
    monkeypatch.setattr(_Upstream, "is_fully_idle", lambda self, **kwargs: True)
    req = SimpleNamespace(rid="request-1")
    lease = SGLangKVLease(req, scheduler.pd_due_releases)
    assert scheduler.is_fully_idle() is False
    assert scheduler.is_fully_idle(for_health_check=True) is True
    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda _: lease.release(), range(4)))
    assert released == []
    assert scheduler.is_fully_idle() is False
    scheduler.get_next_batch_to_run()
    scheduler.get_next_batch_to_run()
    assert released == [(req, threading.get_ident())]
    assert scheduler.is_fully_idle() is True


def upstream_idle_by_waiting_queue(self, for_health_check=False, ignore_waiting=False):
    return ignore_waiting or len(self.waiting_queue) == 0


def test_paused_flush_skips_the_waiting_queue_on_prefill_only(monkeypatch):
    monkeypatch.setattr(_Upstream, "is_fully_idle", upstream_idle_by_waiting_queue)
    prefill = object.__new__(OmniPrefillScheduler)
    prefill.pd_outstanding_releases = set()
    prefill.waiting_queue = [SimpleNamespace(rid="retracted")]
    decode = object.__new__(OmniDecodeScheduler)
    decode.pd_lifecycle_lock = threading.RLock()
    decode.pd_admissions = queue.SimpleQueue()
    decode.pd_receiver = SimpleNamespace(
        has_reservations=lambda: False,
        has_waiters=lambda: False,
    )
    decode.pd_outstanding_releases = set()
    decode.waiting_queue = [SimpleNamespace(rid="admitted")]

    assert prefill.is_fully_idle(ignore_waiting=True) is True
    assert decode.is_fully_idle(ignore_waiting=True) is False
    decode.waiting_queue = []
    assert decode.is_fully_idle(ignore_waiting=True) is True


def prefill_scheduler_for_handoff(*, request_finished_callback=None):
    scheduler = object.__new__(OmniPrefillScheduler)
    scheduler.pd_state_builder = state_builder
    scheduler.pd_pool_id = "prefill:kv"
    scheduler.pd_partner_stage = "decode"
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.pd_outstanding_releases = set()
    scheduler.pd_wakeup_lock = threading.Lock()
    scheduler.pd_wakeup_pending = False
    scheduler.max_in_flight_handoffs = 32
    scheduler.req_to_token_pool = ReqPool()
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.is_entry_rank = True
    scheduler.request_finished_callback = request_finished_callback
    scheduler.abort_callback = Mock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.aborted_request_ids = set()
    scheduler.release_request_kv_cache = Mock()
    return scheduler


def prefill_handoff_batch(scheduler):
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


def test_prefill_handoff_runs_terminal_cleanup_and_closes_bookkeeping(
    monkeypatch,
) -> None:
    model_path_end = Mock()
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_end",
        model_path_end,
    )
    monkeypatch.setattr(_Upstream, "is_fully_idle", lambda self, **kwargs: True)
    finished_callback = Mock()
    scheduler = prefill_scheduler_for_handoff(
        request_finished_callback=finished_callback
    )
    req, batch = prefill_handoff_batch(scheduler)

    scheduler.handoff_prefilled_requests(batch, {id(req)})

    message = scheduler.outbox.get_nowait()
    assert message.type == "kv_transfer"
    assert message.request_id == req.rid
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
    monkeypatch.setattr(_Upstream, "is_fully_idle", lambda self, **kwargs: True)
    cleanup_error = RuntimeError("terminal cleanup failed")
    finished_callback = Mock(side_effect=cleanup_error)
    scheduler = prefill_scheduler_for_handoff(
        request_finished_callback=finished_callback
    )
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
    assert req.rid not in scheduler.first_emit_done
    assert req.rid not in scheduler.prefill_start_done
    assert req.rid not in scheduler.prefill_end_done
    assert batch.reqs == []
    assert not batch.batch_is_full


def test_a_failing_release_does_not_strand_the_rest_of_the_queue(monkeypatch):
    scheduler = decode_scheduler()
    released = []
    monkeypatch.setattr(_Upstream, "is_fully_idle", lambda self, **kwargs: True)

    def release(req):
        if req.rid == "bad":
            raise RuntimeError("release failed")
        released.append(req.rid)

    scheduler.release_request_kv_cache = release
    for rid in ("first", "bad", "last"):
        scheduler.pd_outstanding_releases.add(rid)
        scheduler.pd_due_releases.put(SimpleNamespace(rid=rid))
    scheduler.drain_due_releases()
    assert released == ["first", "last"]
    assert scheduler.pd_due_releases.empty()
    assert scheduler.is_fully_idle() is False


@pytest.mark.parametrize("finish", ["commit", "abort"])
def test_receiver_close_retains_copy_pages_until_comm_finishes(finish):
    receiver = make_receiver()
    message = make_message()
    destination = asyncio.run(receiver.reserve(message))
    receiver.close()
    assert receiver.allocator.freed == []
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(receiver.reserve(message))
    if finish == "commit":
        with pytest.raises(RuntimeError, match="live reservation"):
            receiver.commit(message, destination)
    receiver.abort(message, destination, RuntimeError("closed"))
    receiver.abort(message, destination, RuntimeError("late abort"))
    assert len(receiver.allocator.freed) == 1
    assert receiver.admissions.empty()


def test_receiver_rejects_mismatched_pages_and_bounds_finished_ids(monkeypatch):
    receiver = make_receiver()
    message = make_message()
    with pytest.raises(ValueError, match="per prompt token"):
        asyncio.run(receiver.reserve(replace(message, source_page_indices=(1,))))
    assert receiver.allocator.next_slot == 7
    monkeypatch.setattr(pd_receiver, "TRANSFER_TOMBSTONE_LIMIT", 2)
    for index in range(3):
        continuation = replace(make_continuation(), transfer_id=f"transfer-{index}")
        message = replace(
            message,
            transfer_id=continuation.transfer_id,
            metadata={"decode_continuation": continuation.encode()},
        )
        destination = asyncio.run(receiver.reserve(message))
        receiver.commit(message, destination)
    with pytest.raises(RuntimeError, match="duplicate"):
        asyncio.run(receiver.reserve(message))
    assert len(receiver.transfer_tombstones) == 2
    assert "transfer-0" not in receiver.transfer_tombstones
    assert receiver.allocator.freed == []


def decode_scheduler():
    scheduler = object.__new__(OmniDecodeScheduler)
    scheduler.pd_admissions = queue.SimpleQueue()
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.pd_outstanding_releases = set()
    scheduler.pd_wakeup_lock = threading.Lock()
    scheduler.pd_wakeup_pending = False
    scheduler.pd_lifecycle_lock = threading.RLock()
    scheduler.pd_state_restorer = lambda *args: None
    scheduler.request_admission_lock = threading.RLock()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.req_to_token_pool = ReqPool()
    scheduler.token_to_kv_pool_allocator = KVAllocator()
    scheduler.waiting_queue = []
    scheduler.running_batch = None
    scheduler.async_pending = None
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.decode_offload_manager = None
    scheduler.pd_receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        allocator=scheduler.token_to_kv_pool_allocator,
        req_to_token_pool=scheduler.req_to_token_pool,
        admissions=scheduler.pd_admissions,
        resume_schema="test-v1",
        lifecycle_lock=scheduler.pd_lifecycle_lock,
        has_active_requests=scheduler.has_active_requests,
        on_admission_committed=scheduler.notify_pd_wakeup,
        decode_runway_tokens=0,
    )
    return scheduler


def test_decode_kv_remains_live_across_ownership_transitions(monkeypatch):
    scheduler = decode_scheduler()
    scheduler.req_to_token_pool.capacity = 1
    released = []
    scheduler.release_request_kv_cache = lambda req: released.append(
        (req.rid, threading.get_ident())
    )
    monkeypatch.setattr(
        _Upstream,
        "is_fully_idle",
        lambda self, **kwargs: not self.waiting_queue,
    )

    def abort(self, request_id, **kwargs):
        self.aborted_request_ids.add(request_id)
        self.waiting_queue = [
            req for req in self.waiting_queue if req.rid != request_id
        ]

    monkeypatch.setattr(OmniScheduler, "abort", abort)
    monkeypatch.setattr(
        _Upstream,
        "get_next_disagg_decode_batch_to_run",
        lambda self, running_batch: SimpleNamespace(
            running_batch=None, batch_to_run=None
        ),
        raising=False,
    )

    assert scheduler.is_fully_idle() is True
    message = make_message()
    destination = asyncio.run(scheduler.pd_receiver.reserve(message))
    assert scheduler.pd_receiver.reserved_request_rows == 1
    assert scheduler.is_fully_idle() is False
    assert scheduler.is_fully_idle(for_health_check=True) is True

    scheduler.pd_receiver.commit(message, destination)
    assert scheduler.is_fully_idle() is False
    scheduler.drain_decode_admissions()
    assert [req.rid for req in scheduler.waiting_queue] == ["request-1"]
    assert scheduler.pd_receiver.reserved_request_rows == 0
    assert scheduler.outbox.get_nowait().type == "admitted"
    assert scheduler.is_fully_idle() is False

    with ThreadPoolExecutor(1) as threads:
        threads.submit(scheduler.abort, "request-1").result(timeout=5)
    assert released == []
    assert scheduler.is_fully_idle() is False

    scheduler.running_batch = None
    scheduler.get_next_batch_to_run()
    assert released == [("request-1", threading.get_ident())]
    assert scheduler.is_fully_idle() is True


def test_decode_flush_drains_releases_and_gates_new_reservations(monkeypatch):
    scheduler = decode_scheduler()
    req = SimpleNamespace(rid="request-1")
    scheduler.waiting_queue = [req]
    scheduler.release_request_kv_cache = Mock()
    message = make_message()

    def abort(self, request_id, **kwargs):
        self.waiting_queue = [
            req for req in self.waiting_queue if req.rid != request_id
        ]

    monkeypatch.setattr(OmniScheduler, "abort", abort)

    def upstream_flush(self):
        self.release_request_kv_cache.assert_called_once_with(req)
        with pytest.raises(RuntimeError, match="not accepting reservations"):
            asyncio.run(self.pd_receiver.reserve(message))
        return True

    monkeypatch.setattr(_Upstream, "flush_cache", upstream_flush)
    scheduler.abort(req.rid)
    assert scheduler.flush_cache() is True

    destination = asyncio.run(scheduler.pd_receiver.reserve(message))
    scheduler.pd_receiver.abort(message, destination, RuntimeError("test cleanup"))


def test_weight_update_waits_for_pd_kv_and_gates_reservations(monkeypatch):
    scheduler = decode_scheduler()

    def run_update(self, payload, update_fn, result_data, **kwargs):
        success, message = update_fn(payload)
        return {"success": success, "message": message}

    monkeypatch.setattr(OmniScheduler, "run_weight_update_with_lifecycle", run_update)
    update = Mock(return_value=(True, "updated"))
    held_message = make_message()
    held_destination = asyncio.run(scheduler.pd_receiver.reserve(held_message))
    result = scheduler.run_weight_update_with_lifecycle({}, update, {})
    assert result == {"success": False, "message": "PD-owned KV is still in flight"}
    update.assert_not_called()

    scheduler.pd_receiver.abort(
        held_message, held_destination, RuntimeError("test cleanup")
    )
    message = make_message(transfer_id="transfer-2")

    def gated_update(payload):
        with pytest.raises(RuntimeError, match="not accepting reservations"):
            asyncio.run(scheduler.pd_receiver.reserve(message))
        return True, "updated"

    result = scheduler.run_weight_update_with_lifecycle({}, gated_update, {})
    assert result == {"success": True, "message": "updated"}
    destination = asyncio.run(scheduler.pd_receiver.reserve(message))
    scheduler.pd_receiver.abort(message, destination, RuntimeError("test cleanup"))


def test_aborted_committed_admission_frees_pages_and_row_credit_once():
    scheduler = decode_scheduler()
    message = make_message()
    destination = asyncio.run(scheduler.pd_receiver.reserve(message))
    assert scheduler.pd_receiver.reserved_request_rows == 1
    scheduler.pd_receiver.commit(message, destination)
    assert scheduler.token_to_kv_pool_allocator.freed == []
    scheduler.aborted_request_ids.add("request-1")
    scheduler.drain_decode_admissions()
    scheduler.drain_decode_admissions()
    assert len(scheduler.token_to_kv_pool_allocator.freed) == 1
    assert scheduler.pd_receiver.reserved_request_rows == 0
    assert scheduler.waiting_queue == []


def test_transfer_abort_holds_lifecycle_lock_through_slot_release() -> None:
    scheduler = decode_scheduler()
    receiver = scheduler.pd_receiver
    message = make_message()
    destination = asyncio.run(receiver.reserve(message))
    allocator = scheduler.token_to_kv_pool_allocator
    free_slots = allocator.free

    def can_enter_lifecycle() -> bool:
        if not receiver.lock.acquire(blocking=False):
            return False
        else:
            pass
        receiver.lock.release()
        return True

    with ThreadPoolExecutor(1) as observer:

        def free(slots: torch.Tensor) -> None:
            assert not observer.submit(can_enter_lifecycle).result(timeout=5)
            free_slots(slots)

        allocator.free = free
        receiver.abort(message, destination, RuntimeError("copy failed"))
        receiver.abort(message, destination, RuntimeError("duplicate abort"))
    assert [slots.tolist() for slots in allocator.freed] == [
        list(destination.page_indices)
    ]
    assert not receiver.has_reservations()


def test_stop_string_requires_and_uses_model_tokenizer():
    req = prefill_req()
    req.sampling_params.stop_strs = ["END"]
    req.sampling_params.stop_str_max_len = 3
    continuation = replace(
        make_continuation(),
        sampling_params=pd_utils.sampling_params_to_dict(req.sampling_params),
    )
    pool = ReqPool()
    with pytest.raises(ValueError, match="tokenizer"):
        req_from_continuation(
            continuation,
            make_allocation(),
            req_to_token_pool=pool,
            state_restorer=lambda *args: None,
        )
    assert pool.active == {}
    tokenizer = SimpleNamespace(
        eos_token_id=2, additional_stop_token_ids=[], decode=lambda ids: "END"
    )
    restored = req_from_continuation(
        continuation,
        make_allocation(),
        req_to_token_pool=pool,
        state_restorer=lambda req, *_: setattr(req, "tokenizer", tokenizer),
    )
    restored.update_finish_state()
    assert restored.finished_reason.to_json()["type"] == "stop"


def make_transfer(request_id="request-1", **updates):
    return KVPageTransfer(
        **{
            "request_id": request_id,
            "transfer_id": f"{request_id}-transfer",
            "source_pool_id": "prefill:kv",
            "target_pool_id": "decode:kv",
            "source_page_indices": (1, 2, 3),
            "to_stage": "decode",
            "lease": Mock(),
            **updates,
        }
    )


def test_discarded_stage_transfer_releases_source_lease():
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
            assert not stage.kv_transfer_tasks
        finally:
            stage.running = False
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)

    asyncio.run(run())


def test_slow_ack_does_not_block_outbox_and_early_cancellation_releases():
    async def run():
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
        from sglang_omni.scheduling.message import OutgoingMessage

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
            await asyncio.gather(*tuple(stage.kv_transfer_tasks))
            for transfer in transfers:
                transfer.lease.release.assert_called_once()
            cancelled = make_transfer("cancelled")
            stage.launch_kv_transfer(cancelled)
            task = next(iter(stage.kv_transfer_tasks))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            cancelled.lease.release.assert_called_once()
        finally:
            stage.running = False
            drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)

    asyncio.run(run())


def test_missing_binding_releases_before_comm_takes_ownership():
    async def run():
        stage = make_stage(replica_topology={"decode": ["decode@r0", "decode@r1"]})
        transfer = make_transfer()
        stage.active_requests.add(transfer.request_id)
        await stage.send_kv_transfer(transfer)
        transfer.lease.release.assert_called_once()
        assert transfer.request_id not in stage.active_requests
        assert "no replica binding" in stage.control_plane.completions[0].error

    asyncio.run(run())


def test_memory_pressure_fails_one_request_without_upstream_rebootstrap():
    from sglang.srt.disaggregation.utils import DisaggregationMode

    scheduler = decode_scheduler()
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


def test_non_pd_scheduler_does_not_need_kv_registration():
    scheduler = SimpleScheduler(lambda payload: payload)
    stage = make_stage(scheduler=scheduler)
    assert stage.scheduler is scheduler
    assert stage.comm.kv_pools == {}


def test_binding_survives_comm_handoff_admission_and_next_stage(monkeypatch):
    import sglang_omni.platforms as platforms
    from sglang_omni.comm.data_ref import TransportKind
    from sglang_omni.scheduling.message import OutgoingMessage
    from tests.unit_test.pipeline.test_kv_transfer import make_pool, start_pair

    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
    )

    async def run():
        _, source, destination = await start_pair()
        scheduler = decode_scheduler()
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=scheduler.token_to_kv_pool_allocator,
            admissions=scheduler.pd_admissions,
            resume_schema="test-v1",
        )
        receiver.allocator.next_slot = 0
        source.register_kv_pool(make_pool("prefill:kv"))
        destination.register_kv_pool(make_pool("decode:kv"))
        destination.register_kv_receiver("decode:kv", receiver)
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
        try:
            continuation = make_continuation()
            transfer = make_transfer(
                transfer_id=continuation.transfer_id,
                to_stage="destination",
                metadata={"decode_continuation": continuation.encode()},
            )
            await prefill.send_kv_transfer(transfer)
            transfer.lease.release.assert_called_once()
            scheduler.drain_decode_admissions()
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
            decode.running = False
            if drain is not None:
                drain.cancel()
                await asyncio.gather(drain, return_exceptions=True)
            await source.close()
            await destination.close()

    asyncio.run(run())


def test_replicated_decode_target_uses_bound_instance_and_pool():
    async def run():
        stage = make_stage(replica_topology={"decode": ["decode@r0", "decode@r1"]})
        stage.record_replica_bindings("request-1", {"decode": 1})
        transfer = make_transfer()

        async def send(**kwargs):
            kwargs["lease"].release()

        stage.comm.send_kv_pages = AsyncMock(side_effect=send)
        await stage.send_kv_transfer(transfer)
        kwargs = stage.comm.send_kv_pages.call_args.kwargs
        assert kwargs["to_stage"] == "decode@r1"
        assert kwargs["target_pool_id"] == "decode@r1:kv"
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
        scheduler = decode_scheduler()
        scheduler.tree_cache = cache
        initial_free = allocator.available_size()
        slots = allocator.alloc(3)
        request = req_from_continuation(
            make_continuation(),
            ReservedKV(slots=slots, page_indices=tuple(slots.tolist()), seq_len=3),
            req_to_token_pool=request_pool,
            state_restorer=lambda request, payload, resume: None,
        )
        assert allocator.available_size() == initial_free - 3
        assert request_pool.available_size() == 1
        scheduler.defer_pd_kv_release(request)
        assert scheduler.pd_holds_kv()
        scheduler.drain_due_releases()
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


def make_sized_message(
    *,
    request_id: str,
    transfer_id: str,
    num_tokens: int,
    replica_bindings: dict[str, int] | None = None,
):
    continuation = replace(
        make_continuation(),
        request_id=request_id,
        transfer_id=transfer_id,
        origin_input_ids=list(range(10, 10 + num_tokens)),
    )
    metadata: dict[str, object] = {"decode_continuation": continuation.encode()}
    if replica_bindings is not None:
        metadata["replica_bindings"] = replica_bindings
    return replace(
        make_message(transfer_id=transfer_id),
        request_id=request_id,
        transfer_id=transfer_id,
        source_page_indices=tuple(range(1, 1 + num_tokens)),
        metadata=metadata,
    )


def test_receiver_fifo_queues_kv_and_row_credits_without_starving_large_head() -> None:
    """Strict FIFO prevents a smaller trailing transfer from bypassing a blocked head."""

    async def run() -> None:
        allocator = KVAllocator(size=10)
        req_pool = ReqPool(capacity=2)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=allocator,
            req_to_token_pool=req_pool,
            admissions=queue.SimpleQueue(),
            resume_schema="test-v1",
            decode_runway_tokens=0,
        )
        msg1 = make_sized_message(request_id="req-1", transfer_id="t-1", num_tokens=6)
        msg2 = make_sized_message(request_id="req-2", transfer_id="t-2", num_tokens=6)
        msg3 = make_sized_message(request_id="req-3", transfer_id="t-3", num_tokens=2)

        dest1 = await receiver.reserve(msg1, timeout_seconds=5.0)
        assert receiver.reserved_request_rows == 1
        assert allocator.available_size() == 4

        task2 = asyncio.create_task(receiver.reserve(msg2, timeout_seconds=5.0))
        await asyncio.sleep(0)
        task3 = asyncio.create_task(receiver.reserve(msg3, timeout_seconds=5.0))
        await asyncio.sleep(0)

        assert not task2.done()
        # Even though 4 KV pages and 1 row are free, req-3 must wait behind req-2.
        assert not task3.done()

        receiver.abort(msg1, dest1, RuntimeError("release req-1"))
        dest2 = await asyncio.wait_for(task2, timeout=5.0)
        dest3 = await asyncio.wait_for(task3, timeout=5.0)
        assert len(dest2.page_indices) == 6
        assert len(dest3.page_indices) == 2
        assert receiver.reserved_request_rows == 2

        # Row credit exhaustion blocks a 4th request even when 2 KV pages remain.
        msg4 = make_sized_message(request_id="req-4", transfer_id="t-4", num_tokens=2)
        task4 = asyncio.create_task(receiver.reserve(msg4, timeout_seconds=5.0))
        await asyncio.sleep(0)
        assert not task4.done()

        receiver.abort(msg3, dest3, RuntimeError("release req-3"))
        dest4 = await asyncio.wait_for(task4, timeout=5.0)
        assert len(dest4.page_indices) == 2
        assert receiver.reserved_request_rows == 2

        receiver.abort(msg2, dest2, RuntimeError("cleanup"))
        receiver.abort(msg4, dest4, RuntimeError("cleanup"))
        assert receiver.reserved_request_rows == 0
        assert allocator.available_size() == 10

    asyncio.run(run())


def test_receiver_runway_protection_zero_active_bypass_and_async_overrun_wakeup(
    monkeypatch,
) -> None:
    """Zero-active bypass admits prompts near capacity and wakes once async_pending clears."""

    async def run() -> None:
        scheduler = decode_scheduler()
        scheduler.token_to_kv_pool_allocator = KVAllocator(size=1000)
        scheduler.pd_receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=scheduler.token_to_kv_pool_allocator,
            req_to_token_pool=scheduler.req_to_token_pool,
            admissions=scheduler.pd_admissions,
            resume_schema="test-v1",
            lifecycle_lock=scheduler.pd_lifecycle_lock,
            has_active_requests=scheduler.has_active_requests,
            on_admission_committed=scheduler.notify_pd_wakeup,
            decode_runway_tokens=256,
        )

        # Idle decode bypasses the 256-token runway so a 900/1000 prompt fits.
        msg1 = make_sized_message(request_id="req-1", transfer_id="t-1", num_tokens=900)
        dest1 = await scheduler.pd_receiver.reserve(msg1, timeout_seconds=5.0)
        assert len(dest1.page_indices) == 900

        # While req-1 is active, a 50-token request must wait to protect req-1's runway.
        msg2 = make_sized_message(request_id="req-2", transfer_id="t-2", num_tokens=50)
        task2 = asyncio.create_task(
            scheduler.pd_receiver.reserve(msg2, timeout_seconds=5.0)
        )
        await asyncio.sleep(0)
        assert not task2.done()

        # Simulate req-1 finishing while async_pending still holds an overrun step.
        finished_req = SimpleNamespace(finished=lambda: True)
        scheduler.running_batch = SimpleNamespace(reqs=[finished_req])
        scheduler.async_pending = SimpleNamespace(batch=scheduler.running_batch)
        scheduler.pd_receiver.abort(msg1, dest1, RuntimeError("finished req-1"))
        # req-2 fits with runway now (1000 >= 50 + 256).
        dest2 = await asyncio.wait_for(task2, timeout=5.0)
        scheduler.pd_receiver.abort(msg2, dest2, RuntimeError("finished req-2"))

        # Now req-3 needs 900/1000: blocked while async_pending is non-None!
        msg3 = make_sized_message(request_id="req-3", transfer_id="t-3", num_tokens=900)
        task3 = asyncio.create_task(
            scheduler.pd_receiver.reserve(msg3, timeout_seconds=5.0)
        )
        await asyncio.sleep(0)
        assert not task3.done()

        def clear_async_pending(self) -> None:
            self.async_pending = None

        monkeypatch.setattr(OmniScheduler, "resolve_pending_async", clear_async_pending)
        scheduler.resolve_pending_async()
        dest3 = await asyncio.wait_for(task3, timeout=5.0)
        assert len(dest3.page_indices) == 900
        scheduler.pd_receiver.abort(msg3, dest3, RuntimeError("cleanup"))

    asyncio.run(run())


def test_receiver_oversize_fast_fails_400_and_timeout_returns_503() -> None:
    """Permanent oversize rejects with 400; full-queue timeout rejects with 503."""

    async def run() -> None:
        allocator = KVAllocator(size=10)
        req_pool = ReqPool(capacity=2)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=allocator,
            req_to_token_pool=req_pool,
            admissions=queue.SimpleQueue(),
            resume_schema="test-v1",
            decode_runway_tokens=0,
        )
        oversize = make_sized_message(
            request_id="oversize", transfer_id="t-over", num_tokens=11
        )
        with pytest.raises(ValueError) as oversize_exc:
            await receiver.reserve(oversize, timeout_seconds=5.0)
        assert generation_error_status_code(oversize_exc.value) == 400
        assert (
            generation_error_status_code(RuntimeError(str(oversize_exc.value))) == 400
        )

        zero_row_receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=KVAllocator(size=10),
            req_to_token_pool=ReqPool(capacity=0),
            admissions=queue.SimpleQueue(),
            resume_schema="test-v1",
            decode_runway_tokens=0,
        )
        small = make_sized_message(
            request_id="small", transfer_id="t-small", num_tokens=3
        )
        with pytest.raises(ValueError) as zero_row_exc:
            await zero_row_receiver.reserve(small, timeout_seconds=5.0)
        assert generation_error_status_code(zero_row_exc.value) == 400

        holder = make_sized_message(
            request_id="holder", transfer_id="t-hold", num_tokens=10
        )
        holder_dest = await receiver.reserve(holder, timeout_seconds=5.0)
        waiter_msg = make_sized_message(
            request_id="waiter", transfer_id="t-wait", num_tokens=3
        )
        with pytest.raises(QueueFullError) as timeout_exc:
            await receiver.reserve(waiter_msg, timeout_seconds=0.02)
        assert generation_error_status_code(timeout_exc.value) == 503
        assert generation_error_status_code(RuntimeError(str(timeout_exc.value))) == 503
        assert not receiver.has_waiters()
        assert receiver.reserved_request_rows == 1

        receiver.abort(holder, holder_dest, RuntimeError("cleanup"))
        assert receiver.reserved_request_rows == 0
        assert allocator.available_size() == 10

    asyncio.run(run())


def test_receiver_cancel_vs_promotion_race_rolls_back_and_wakes_next() -> None:
    """Cancelling a waiter after promotion rolls back its reservation and wakes the next waiter."""

    async def run() -> None:
        allocator = KVAllocator(size=6)
        req_pool = ReqPool(capacity=1)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=allocator,
            req_to_token_pool=req_pool,
            admissions=queue.SimpleQueue(),
            resume_schema="test-v1",
            decode_runway_tokens=0,
        )
        msg1 = make_sized_message(request_id="req-1", transfer_id="t-1", num_tokens=6)
        msg2 = make_sized_message(request_id="req-2", transfer_id="t-2", num_tokens=6)
        msg3 = make_sized_message(request_id="req-3", transfer_id="t-3", num_tokens=6)

        dest1 = await receiver.reserve(msg1, timeout_seconds=5.0)
        task2 = asyncio.create_task(receiver.reserve(msg2, timeout_seconds=5.0))
        await asyncio.sleep(0)
        task3 = asyncio.create_task(receiver.reserve(msg3, timeout_seconds=5.0))
        await asyncio.sleep(0)

        # Release req-1 (promoting req-2 into reservations via call_soon_threadsafe),
        # then immediately cancel task2 before its scheduled callback runs.
        receiver.abort(msg1, dest1, RuntimeError("release req-1"))
        assert "t-2" in receiver.reservations
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2

        # Rollback of req-2 must free KV + row credit and wake req-3 immediately.
        dest3 = await asyncio.wait_for(task3, timeout=5.0)
        assert len(dest3.page_indices) == 6
        assert "t-2" not in receiver.reservations
        assert "t-3" in receiver.reservations
        assert receiver.reserved_request_rows == 1

        receiver.abort(msg3, dest3, RuntimeError("cleanup"))
        assert receiver.reserved_request_rows == 0
        assert allocator.available_size() == 6

    asyncio.run(run())


def test_receiver_suspend_reservations_re_evaluates_waiters_on_exit() -> None:
    """Waiters that become satisfiable during suspend_reservations wake when suspend exits."""

    async def run() -> None:
        allocator = KVAllocator(size=6)
        receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=allocator,
            req_to_token_pool=ReqPool(capacity=2),
            admissions=queue.SimpleQueue(),
            resume_schema="test-v1",
            decode_runway_tokens=0,
        )
        msg1 = make_sized_message(request_id="req-1", transfer_id="t-1", num_tokens=6)
        msg2 = make_sized_message(request_id="req-2", transfer_id="t-2", num_tokens=6)
        dest1 = await receiver.reserve(msg1, timeout_seconds=5.0)
        task2 = asyncio.create_task(receiver.reserve(msg2, timeout_seconds=5.0))
        await asyncio.sleep(0)

        with receiver.suspend_reservations():
            receiver.abort(msg1, dest1, RuntimeError("release during suspend"))
            await asyncio.sleep(0)
            assert not task2.done()

        dest2 = await asyncio.wait_for(task2, timeout=5.0)
        assert len(dest2.page_indices) == 6
        receiver.abort(msg2, dest2, RuntimeError("cleanup"))

    asyncio.run(run())


def test_decode_weight_update_blocks_on_waiters_and_abort_all_drops_all_states(
    monkeypatch,
) -> None:
    """Waiters block retract weight update; abort_all drops waiters, admissions, and flags live copies."""

    async def run() -> None:
        scheduler = decode_scheduler()
        scheduler.token_to_kv_pool_allocator = KVAllocator(size=6)
        scheduler.req_to_token_pool = ReqPool(capacity=2)
        scheduler.pd_receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=scheduler.token_to_kv_pool_allocator,
            req_to_token_pool=scheduler.req_to_token_pool,
            admissions=scheduler.pd_admissions,
            resume_schema="test-v1",
            lifecycle_lock=scheduler.pd_lifecycle_lock,
            has_active_requests=scheduler.has_active_requests,
            on_admission_committed=scheduler.notify_pd_wakeup,
            decode_runway_tokens=0,
        )
        scheduler.is_entry_rank = True
        monkeypatch.setattr(OmniScheduler, "abort_all_requests", lambda self: [])
        monkeypatch.setattr(OmniScheduler, "active_request_ids", lambda self: [])

        # Committed admission in pd_admissions (3 pages, 1 row credit).
        committed_msg = make_sized_message(
            request_id="committed",
            transfer_id="t-committed",
            num_tokens=3,
            replica_bindings={"post": 1},
        )
        committed_dest = await scheduler.pd_receiver.reserve(
            committed_msg, timeout_seconds=5.0
        )
        scheduler.pd_receiver.commit(committed_msg, committed_dest)

        # In-flight copy in reservations (3 pages, 1 row credit).
        inflight_msg = make_sized_message(
            request_id="inflight", transfer_id="t-inflight", num_tokens=3
        )
        inflight_dest = await scheduler.pd_receiver.reserve(
            inflight_msg, timeout_seconds=5.0
        )

        # Queued waiter waiting on capacity.
        waiter_msg = make_sized_message(
            request_id="waiter", transfer_id="t-waiter", num_tokens=3
        )
        waiter_task = asyncio.create_task(
            scheduler.pd_receiver.reserve(waiter_msg, timeout_seconds=5.0)
        )
        await asyncio.sleep(0)

        assert scheduler.pd_receiver.has_waiters()
        assert scheduler.pd_holds_kv()
        assert "waiter" in scheduler.active_request_ids()

        dropped = scheduler.abort_all_requests()
        assert "committed" in dropped
        assert "waiter" in dropped

        # Waiter is rejected with AdminDroppedRequestError.
        with pytest.raises(AdminDroppedRequestError):
            await waiter_task

        # Committed admission emitted admitted (with replica_bindings) before error.
        outbox_messages = []
        while not scheduler.outbox.empty():
            outbox_messages.append(scheduler.outbox.get_nowait())
        assert [(m.type, m.request_id) for m in outbox_messages] == [
            ("admitted", "committed"),
            ("error", "committed"),
        ]
        assert outbox_messages[0].metadata == {"replica_bindings": {"post": 1}}
        assert isinstance(outbox_messages[1].data, AdminDroppedRequestError)

        # In-flight copy was NOT prematurely freed mid-copy, so pd_holds_kv stays True.
        assert scheduler.pd_receiver.has_reservations()
        assert scheduler.pd_holds_kv()
        assert scheduler.pd_receiver.reserved_request_rows == 1

        # Once copy finishes and calls commit(), it frees pages + credit and raises AdminDroppedRequestError.
        with pytest.raises(AdminDroppedRequestError):
            scheduler.pd_receiver.commit(inflight_msg, inflight_dest)
        assert not scheduler.pd_holds_kv()
        assert scheduler.pd_receiver.reserved_request_rows == 0
        assert scheduler.token_to_kv_pool_allocator.available_size() == 6

    asyncio.run(run())


def test_prefill_max_in_flight_handoffs_bounds_admission_and_validates_positive(
    monkeypatch,
) -> None:
    """Prefill admission cap tracks outstanding leases and rejects non-positive limits."""
    with pytest.raises(ValueError, match="at least 1"):
        OmniPrefillScheduler(
            stage_name="prefill",
            partner_stage="decode",
            state_builder=state_builder,
            max_in_flight_handoffs=0,
        )

    scheduler = prefill_scheduler_for_handoff()
    scheduler.max_in_flight_handoffs = 2
    monkeypatch.setattr(
        OmniScheduler,
        "get_num_allocatable_reqs",
        lambda self, running_bs, **kwargs: 16,
    )

    assert scheduler.get_num_allocatable_reqs(running_bs=0) == 2
    scheduler.pd_outstanding_releases.add("req-1")
    assert scheduler.get_num_allocatable_reqs(running_bs=0) == 1
    assert scheduler.get_num_allocatable_reqs(running_bs=1) == 0
    scheduler.pd_outstanding_releases.add("req-2")
    assert scheduler.get_num_allocatable_reqs(running_bs=0) == 0
    scheduler.pd_outstanding_releases.discard("req-1")
    assert scheduler.get_num_allocatable_reqs(running_bs=0) == 1


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_prefill_chunk_reserve_adder_protects_tail_and_parks_under_lease_pressure(
    ignore_eos: bool,
) -> None:
    """PrefillChunkReserveAdder reserves unscheduled tail tokens and parks safely with 0 free KV."""
    with get_context().override_server_args(
        speculative_algorithm=None,
        strip_thinking_cache=False,
        disable_radix_cache=True,
    ):
        allocator = TokenToKVPoolAllocator(20, torch.float32, "cpu", None, False)
        req_pool = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
        tree_cache = UnifiedRadixCache(
            CacheInitParams(
                True,
                req_pool,
                allocator,
                1,
                tree_components=(ComponentType.FULL,),
            )
        )
        running_batch = SimpleNamespace(
            reqs=[],
            batch_size=lambda: 0,
            is_empty=lambda: True,
        )

        # Pass 1: 12-token prompt chunked at size 4 leaves 8 unscheduled tail tokens.
        long_req = prefill_req(max_new_tokens=1)
        long_req.origin_input_ids = array("q", list(range(12)))
        long_req.sampling_params.ignore_eos = ignore_eos
        long_req.init_next_round_input(tree_cache)
        adder = PrefillChunkReserveAdder(
            page_size=1,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            new_token_ratio=0.0,
            rem_input_tokens=100,
            rem_chunk_tokens=4,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        adder.add_one_req(long_req, has_chunked_req=False, truncation_align_size=None)
        assert adder.new_chunked_req is long_req
        assert long_req.extend_end == 4
        # 4 current chunk + 1 page overhead + 8 unscheduled tail = 13 reserved; remaining <= 7.
        assert adder.memory_budget.remaining_total <= 7
        assert adder.memory_budget.remaining_current <= 7

        # Pass 2: continuing chunked req with 4 already prefixed, chunk limit 4 leaves 4 tail.
        long_req.prefix_len = 4
        long_req.init_next_round_input()
        adder2 = PrefillChunkReserveAdder(
            page_size=1,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            new_token_ratio=0.0,
            rem_input_tokens=100,
            rem_chunk_tokens=10,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        adder2.chunked_req_limit = 4
        remaining = adder2.add_chunked_req(long_req)
        assert remaining is long_req
        assert long_req.extend_end == 8
        # 4 current chunk + 1 overhead + 4 remaining tail = 9 reserved -> remaining <= 11.
        assert adder2.memory_budget.remaining_total <= 11

        # Pass 3 (lease pressure): exhaust all 20 KV pages and verify safe parking.
        pinned = allocator.alloc(20)
        assert allocator.available_size() == 0
        long_req.prefix_len = 8
        long_req.extend_end = 8
        long_req.init_next_round_input()
        leased_adder = LeasedPrefillChunkReserveAdder(
            page_size=1,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            new_token_ratio=0.0,
            rem_input_tokens=100,
            rem_chunk_tokens=4,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        parked = leased_adder.add_chunked_req(long_req)
        assert parked is long_req
        assert long_req.extend_end == 8
        assert leased_adder.can_run_list == []
        assert leased_adder.rem_input_tokens == 0
        assert leased_adder.budget_state() is AddReqResult.OTHER
        allocator.free(pinned)


def test_prefill_off_thread_abort_and_abort_all_clean_parked_chunked_req(
    monkeypatch,
) -> None:
    """Off-thread Prefill abort routes via inbox and scheduler thread frees parked chunked_req."""
    scheduler = prefill_scheduler_for_handoff(request_finished_callback=Mock())
    scheduler.scheduler_thread_id = threading.get_ident()
    scheduler.running_batch = SimpleNamespace(
        reqs=[], batch_is_full=False, filter_batch=lambda: None
    )
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.decode_batch_states = {}
    scheduler.pending_batches = lambda: ()
    scheduler.waiting_queue = []
    scheduler.pending_request_builds = {}
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.early_request_builds = False
    scheduler.early_request_build_futures = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.session_bridge = None
    scheduler.enable_overlap = False
    scheduler.tp_size = 1
    scheduler.aborted_request_id_order = deque()
    scheduler.idle_wait_message = None
    scheduler.poll_request_timeout_aborts = lambda: []
    scheduler.drain_inbox_for_request = lambda request_id: None
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_end", Mock()
    )

    parked = prefill_req()
    scheduler.req_to_token_pool.alloc([parked])
    assert parked.kv.holds_kv
    scheduler.chunked_req = parked
    # Match live event_loop_normal state between chunks where cur_batch and
    # last_batch still reference chunk 1's finished batch.
    prior_chunk_batch = SimpleNamespace(reqs=[parked], batch_is_full=False)
    scheduler.cur_batch = prior_chunk_batch
    scheduler.last_batch = prior_chunk_batch

    def fake_release(req) -> None:
        scheduler.req_to_token_pool.free(req)

    scheduler.release_request_kv_cache = Mock(side_effect=fake_release)

    # Off-thread abort must not touch chunked_req directly; it queues to inbox.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(scheduler.abort, parked.rid).result(timeout=5)
    assert scheduler.chunked_req is parked
    scheduler.release_request_kv_cache.assert_not_called()

    # Scheduler thread drains inbox and cleans up chunked_req once despite stale cur_batch/last_batch.
    assert scheduler.recv_requests() == []
    assert scheduler.chunked_req is None
    scheduler.release_request_kv_cache.assert_called_once_with(parked)
    scheduler.request_finished_callback.assert_not_called()
    scheduler.abort_callback.assert_called_once_with(parked.rid)
    assert parked.omni_data is None

    # Now verify active_request_ids() and abort_all_requests() include parked chunked_req.
    scheduler.cur_batch = None
    scheduler.last_batch = None
    parked2 = prefill_req()
    parked2.rid = "request-2"
    scheduler.req_to_token_pool.alloc([parked2])
    scheduler.chunked_req = parked2
    scheduler.release_request_kv_cache.reset_mock()
    assert "request-2" in scheduler.active_request_ids()
    dropped = scheduler.abort_all_requests()
    assert "request-2" in dropped
    assert scheduler.chunked_req is None
    scheduler.release_request_kv_cache.assert_called_once_with(parked2)
    error_msg = scheduler.outbox.get_nowait()
    assert error_msg.type == "error"
    assert error_msg.request_id == "request-2"
    assert isinstance(error_msg.data, AdminDroppedRequestError)


def test_decode_prebuilt_finish_and_retraction_wake_queued_waiter(monkeypatch) -> None:
    """When get_next_disagg_decode_batch_to_run frees KV and returns None, queued waiters wake."""

    async def run() -> None:
        scheduler = decode_scheduler()
        scheduler.token_to_kv_pool_allocator = KVAllocator(size=10)
        scheduler.req_to_token_pool = ReqPool(capacity=1)
        scheduler.pd_receiver = DecodeKVReceiver(
            pool_id="decode:kv",
            allocator=scheduler.token_to_kv_pool_allocator,
            req_to_token_pool=scheduler.req_to_token_pool,
            admissions=scheduler.pd_admissions,
            resume_schema="test-v1",
            lifecycle_lock=scheduler.pd_lifecycle_lock,
            has_active_requests=scheduler.has_active_requests,
            on_admission_committed=scheduler.notify_pd_wakeup,
            decode_runway_tokens=0,
        )
        # First request holds the single row and 6 KV pages, committed into pd_admissions.
        msg1 = make_sized_message(request_id="req-eos", transfer_id="t-1", num_tokens=6)
        dest1 = await scheduler.pd_receiver.reserve(msg1, timeout_seconds=5.0)
        scheduler.pd_receiver.commit(msg1, dest1)

        # Second request blocks waiting on the single row.
        msg2 = make_sized_message(
            request_id="req-next", transfer_id="t-2", num_tokens=6
        )
        task2 = asyncio.create_task(
            scheduler.pd_receiver.reserve(msg2, timeout_seconds=5.0)
        )
        await asyncio.sleep(0)
        assert not task2.done()

        # Simulate upstream prebuilt stop check (e.g. max_new_tokens=1 or EOS) freeing req-eos
        # inside get_next_disagg_decode_batch_to_run and returning batch_to_run=None.
        def fake_prebuilt_finish(self, running_batch):
            req = self.waiting_queue.pop(0)
            self.req_to_token_pool.free(req)
            self.token_to_kv_pool_allocator.free(torch.tensor(dest1.page_indices))
            return SimpleNamespace(running_batch=running_batch, batch_to_run=None)

        monkeypatch.setattr(
            _Upstream,
            "get_next_disagg_decode_batch_to_run",
            fake_prebuilt_finish,
            raising=False,
        )
        assert scheduler.get_next_batch_to_run() is None
        dest2 = await asyncio.wait_for(task2, timeout=5.0)
        assert len(dest2.page_indices) == 6
        scheduler.pd_receiver.abort(msg2, dest2, RuntimeError("cleanup"))

    asyncio.run(run())


def test_pd_coalesced_wakeup_triggers_from_lease_defer_commit_and_abort(
    monkeypatch,
) -> None:
    """Cross-thread PD producers coalesce wakeup sentinels and recv_requests consumes them."""
    scheduler = decode_scheduler()
    scheduler.is_entry_rank = True
    scheduler.tp_size = 1
    scheduler.idle_wait_message = None
    scheduler.session_bridge = None
    scheduler.poll_request_timeout_aborts = lambda: []
    monkeypatch.setattr(OmniScheduler, "abort", lambda self, request_id, **kwargs: None)

    # Multiple rapid triggers coalesce to one wakeup message until reset_pd_wakeup().
    lease = scheduler.lease_pd_kv(SimpleNamespace(rid="req-lease"))
    lease.release()
    scheduler.defer_pd_kv_release(SimpleNamespace(rid="req-defer"))
    assert scheduler.inbox.qsize() == 1
    first_msg = scheduler.inbox.get_nowait()
    assert first_msg == IncomingMessage(request_id="", type="wakeup")

    # After reset, commit() wakes the decode scheduler immediately.
    scheduler.reset_pd_wakeup()
    message = make_message()
    destination = asyncio.run(scheduler.pd_receiver.reserve(message))
    scheduler.pd_receiver.commit(message, destination)
    assert scheduler.inbox.qsize() == 1
    # recv_requests() consumes the wakeup message cleanly without producing inputs.
    assert scheduler.recv_requests() == []

    # After reset, abort() with a non-empty pd_admissions queue also wakes decode.
    scheduler.reset_pd_wakeup()
    scheduler.abort("request-1")
    assert scheduler.inbox.qsize() == 1
    assert scheduler.inbox.get_nowait().type == "wakeup"


def test_serialize_kv_allocator_isolates_off_thread_free_from_open_free_group() -> None:
    """Off-thread free bypasses another thread's open free_group and restores immediately."""
    allocator = TokenToKVPoolAllocator(6, torch.float32, "cpu", None, False)
    serialize_kv_allocator(allocator)
    slots_a = allocator.alloc(2)
    slots_b = allocator.alloc(2)
    assert allocator.available_size() == 2

    allocator.free_group_begin()
    allocator.free(slots_a)
    # slots_a is buffered inside the owner's free_group (not yet in free_pages).
    assert allocator.available_size() == 2
    assert len(allocator.free_group) == 1

    # Off-thread free must bypass the owner's free_group and return directly to the pool.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(allocator.free, slots_b).result(timeout=5)
    assert allocator.available_size() == 4
    assert len(allocator.free_group) == 1

    allocator.free_group_end()
    assert allocator.free_group is None
    assert allocator.available_size() == 6

    # clear() must also reset free_group ownership cleanly.
    slots_c = allocator.alloc(2)
    allocator.free_group_begin()
    allocator.free(slots_c)
    allocator.clear()
    assert allocator.free_group is None
    assert allocator.available_size() == 6


def test_serialize_kv_allocator_binds_concrete_cuda_device_and_orders_nested_calls(
    monkeypatch,
) -> None:
    """Concrete CUDA device resolution binds cuda:1, syncs outermost GPU ops, and locks host reads."""
    events: list[str] = []

    class FakeCudaEvent:
        def __init__(self) -> None:
            events.append("event_init")

        def record(self, stream) -> None:
            events.append(f"record:{stream.name}")

    class FakeCudaStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, event) -> None:
            events.append(f"wait:{self.name}")

    fake_stream = FakeCudaStream("cuda1-stream")
    active_devices: list[torch.device] = []

    @contextmanager
    def fake_device_context(device: torch.device):
        active_devices.append(torch.device(device))
        events.append(f"enter_device:{device}")
        try:
            yield
        finally:
            events.append(f"exit_device:{device}")

    monkeypatch.setattr(torch.cuda, "device", fake_device_context)
    monkeypatch.setattr(torch.cuda, "Event", FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: fake_stream)

    class FakeAllocator:
        def __init__(self) -> None:
            self.device = "cuda"
            self.free_pages = torch.empty(0)
            self.release_pages = torch.empty(0)
            self.free_group = None

        def available_size(self) -> int:
            events.append("available_size")
            return 8

        def merge_and_sort_free(self) -> None:
            events.append("merge_and_sort_free")

        def alloc(self, count: int) -> int:
            events.append(f"alloc:{count}")
            self.merge_and_sort_free()
            return count

    allocator = FakeAllocator()
    # Explicit concrete device overrides indexless allocator.device == "cuda".
    assert resolve_allocator_device(allocator, torch.device("cuda:1")) == torch.device(
        "cuda:1"
    )
    lock = serialize_kv_allocator(
        allocator,
        sync_cuda_streams=True,
        device=torch.device("cuda:1"),
    )
    assert events == [
        "enter_device:cuda:1",
        "event_init",
        "record:cuda1-stream",
        "exit_device:cuda:1",
    ]
    events.clear()

    # Nested alloc -> merge_and_sort_free waits and records sync_event only once (depth == 0).
    assert allocator.alloc(2) == 2
    assert events == [
        "enter_device:cuda:1",
        "wait:cuda1-stream",
        "alloc:2",
        "enter_device:cuda:1",
        "merge_and_sort_free",
        "exit_device:cuda:1",
        "record:cuda1-stream",
        "exit_device:cuda:1",
    ]
    assert all(dev == torch.device("cuda:1") for dev in active_devices)
    events.clear()

    # Host-only available_size skips CUDA stream sync, but still acquires the lock.
    acquired_inside_available = threading.Event()

    def probe_available() -> int:
        result = allocator.available_size()
        acquired_inside_available.set()
        return result

    with lock:
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(probe_available)
            assert not acquired_inside_available.wait(0.05)
            lock.release()
            try:
                assert future.result(timeout=5) == 8
            finally:
                lock.acquire()
    assert events == ["available_size"]


def test_stage_stop_discards_late_kv_transfer_and_cancels_in_flight_after_drain() -> (
    None
):
    """Stage.stop discards queued transfers once stopping and cancels live kv_transfer_tasks after drain."""

    async def run() -> None:
        stage = make_stage(name="prefill")
        stage.running = True
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def blocking_send(**kwargs) -> None:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                kwargs["lease"].release()
                raise

        stage.comm.send_kv_pages = blocking_send
        live_transfer = make_transfer("live")
        late_transfer = make_transfer("late")
        stage.active_requests.update({"live", "late"})
        stage.launch_kv_transfer(live_transfer)
        await asyncio.wait_for(started.wait(), timeout=5.0)
        assert len(stage.kv_transfer_tasks) == 1

        # Queue a late kv_transfer in outbox, then call stop(): drain must discard it
        # without launching a new task, then stop() cancels live_transfer.
        stage.outbox_waiter = ThreadPoolExecutor(max_workers=1)
        stage.outbox_task = asyncio.create_task(stage.drain_outbox())
        stage.scheduler.outbox.put(
            OutgoingMessage(late_transfer.request_id, "kv_transfer", late_transfer)
        )
        await stage.stop()

        assert cancelled.is_set()
        assert not stage.kv_transfer_tasks
        live_transfer.lease.release.assert_called_once_with()
        late_transfer.lease.release.assert_called_once_with()

    asyncio.run(run())


@pytest.mark.parametrize(
    "error",
    [
        QueueFullError(f"{QueueFullError.MESSAGE} prealloc timeout"),
        RuntimeError(
            "KV transfer requires 50 pages, exceeding decode KV pool capacity 32"
        ),
    ],
    ids=["queue_full_503", "oversize_400"],
)
def test_stage_send_kv_transfer_downgrades_expected_400_and_503_to_warning(
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    """Expected 400/503 KV rejections log as warnings rather than tracebacks."""

    async def run() -> None:
        stage = make_stage(name="prefill")
        stage.running = True
        stage.active_requests.add("request-1")
        stage.comm.send_kv_pages = AsyncMock(side_effect=error)
        transfer = make_transfer("request-1")
        with caplog.at_level(logging.WARNING):
            await stage.send_kv_transfer(transfer)
        assert stage.control_plane.completions[0].request_id == "request-1"
        assert not stage.control_plane.completions[0].success
        assert any(
            record.levelno == logging.WARNING and "rejected" in record.message
            for record in caplog.records
        )
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)

    asyncio.run(run())
