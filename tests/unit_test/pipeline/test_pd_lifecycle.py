# SPDX-License-Identifier: Apache-2.0
"""PD ownership and routing regressions, without model weights or GPU kernels."""

import asyncio
import queue
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler as _Upstream
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.comm import KVPageTransfer
from sglang_omni.scheduling import pd_utils
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import (
    NoOpGrammarManager,
    OmniScheduler,
    UpstreamAbortSender,
)
from sglang_omni.scheduling.pd_scheduler import (
    OmniDecodeScheduler,
    OmniPrefillScheduler,
    validate_pd_runtime,
)
from sglang_omni.scheduling.pd_utils import (
    DecodeAdmission,
    DecodeKVReceiver,
    ReservedKV,
    SGLangKVLease,
    build_kv_pool,
    req_from_continuation,
    serialize_kv_allocator,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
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

    kv_pool = MHATokenToKVPool(
        size=4,
        page_size=1,
        dtype=torch.float32,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(4, torch.float32, "cpu", kv_pool, False)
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


@pytest.fixture
def kv_release_server_args() -> Iterator[None]:
    with get_context().override_server_args(
        speculative_algorithm=None, strip_thinking_cache=False
    ):
        yield


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def is_async_decode_stage(request: pytest.FixtureRequest) -> Iterator[bool]:
    with get_context().override_server_args(
        speculative_algorithm=None,
        strip_thinking_cache=False,
        disable_overlap_schedule=not request.param,
        disaggregation_mode="decode",
        disaggregation_decode_retraction_backup="none",
    ):
        yield request.param


def bind_request_retirer(scheduler: OmniScheduler) -> None:
    scheduler.request_retirer = RequestRetirer(
        tree_cache=scheduler.tree_cache,
        beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        sampling_params_pool=SimpleNamespace(release=lambda req: None),
        send_abort_output=lambda abort_req, req: None,
        stream_output=lambda reqs, return_logprob: None,
    )


def bind_real_kv_pools(scheduler: OmniScheduler) -> None:
    scheduler.req_to_token_pool = ReqToTokenPool(
        2, 32, "cpu", enable_memory_saver=False
    )
    scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        8, torch.float32, "cpu", None, False
    )
    scheduler.tree_cache = UnifiedRadixCache(
        CacheInitParams(
            True,
            scheduler.req_to_token_pool,
            scheduler.token_to_kv_pool_allocator,
            1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    bind_request_retirer(scheduler)


def bind_request_lists(scheduler: OmniScheduler) -> None:
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.grammar_manager = NoOpGrammarManager()
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
    scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
    scheduler.disagg_prefill_bootstrap_queue = None
    scheduler.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
    scheduler.dllm_config = None
    scheduler.disagg_decode_prealloc_queue = None
    scheduler.disagg_decode_transfer_queue = None
    scheduler.hisparse_coordinator = None
    scheduler.uocr_runtime = None
    scheduler.deferred_responses = None
    scheduler.decode_offload_manager = None


def holding_list_kinds(scheduler: OmniScheduler, req: Req) -> list[ListKind]:
    return [
        kind
        for kind, request_list in scheduler.request_lists().items()
        if req in request_list
    ]


def test_prefill_ack_releases_once_on_the_scheduler_thread(monkeypatch):
    scheduler = object.__new__(OmniPrefillScheduler)
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.pd_outstanding_releases = {"request-1"}
    scheduler.running_batch = SimpleNamespace(
        is_empty=lambda: True, batch_is_full=False
    )
    released = []
    scheduler.request_retirer = SimpleNamespace(
        release=lambda req, *, checkpoint: released.append(
            (req, checkpoint, threading.get_ident())
        )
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
    assert released == [(req, False, threading.get_ident())]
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
    decode.pd_deferred_admission = None
    decode.pd_admissions = queue.SimpleQueue()
    decode.pd_receiver = SimpleNamespace(has_reservations=lambda: False)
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
    bind_real_kv_pools(scheduler)
    bind_request_lists(scheduler)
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
    return scheduler


def prefill_handoff_batch(scheduler):
    req = prefill_req()
    scheduler.req_to_token_pool.alloc([req])
    scheduler.req_to_token_pool.write(
        (req.kv.req_pool_idx, slice(0, 3)),
        scheduler.token_to_kv_pool_allocator.alloc(3),
    )
    req.kv.kv_allocated_len = 3
    req.kv.kv_committed_len = 3
    move([req], scheduler.prefill_launched_reqs)
    batch = SimpleNamespace(reqs=[req], batch_is_full=True, chunked_req=None)
    scheduler.first_emit_done.add(req.rid)
    scheduler.prefill_start_done.add(req.rid)
    scheduler.prefill_end_done.add(req.rid)
    return req, batch


@pytest.mark.usefixtures("kv_release_server_args")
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
    assert holding_list_kinds(scheduler, req) == [ListKind.PD_SENDING]
    assert scheduler.token_to_kv_pool_allocator.available_size() == 5
    assert scheduler.is_fully_idle() is False
    assert req.omni_data is None
    assert req.rid in scheduler.completed_request_ids
    assert req.rid not in scheduler.first_emit_done
    assert req.rid not in scheduler.prefill_start_done
    assert req.rid not in scheduler.prefill_end_done
    assert batch.reqs == []
    assert not batch.batch_is_full

    message.data.lease.release()
    scheduler.drain_due_releases()
    assert holding_list_kinds(scheduler, req) == []
    assert scheduler.token_to_kv_pool_allocator.available_size() == 8
    assert scheduler.req_to_token_pool.available_size() == 2
    assert scheduler.is_fully_idle() is True


@pytest.mark.usefixtures("kv_release_server_args")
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
    assert holding_list_kinds(scheduler, req) == []
    assert scheduler.token_to_kv_pool_allocator.available_size() == 8
    assert scheduler.req_to_token_pool.available_size() == 2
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

    def release(req, *, checkpoint):
        if req.rid == "bad":
            raise RuntimeError("release failed")
        released.append(req.rid)

    scheduler.request_retirer = SimpleNamespace(release=release)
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
    destination = receiver.reserve(message)
    receiver.close()
    assert receiver.allocator.freed == []
    with pytest.raises(RuntimeError, match="closed"):
        receiver.reserve(message)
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
        receiver.reserve(replace(message, source_page_indices=(1,)))
    assert receiver.allocator.next_slot == 7
    monkeypatch.setattr(pd_utils, "_TRANSFER_TOMBSTONE_LIMIT", 2)
    for index in range(3):
        continuation = replace(make_continuation(), transfer_id=f"transfer-{index}")
        message = replace(
            message,
            transfer_id=continuation.transfer_id,
            metadata={"decode_continuation": continuation.encode()},
        )
        receiver.commit(message, receiver.reserve(message))
    with pytest.raises(RuntimeError, match="duplicate"):
        receiver.reserve(message)
    assert len(receiver.transfer_tombstones) == 2
    assert "transfer-0" not in receiver.transfer_tombstones
    assert receiver.allocator.freed == []


def decode_scheduler():
    scheduler = object.__new__(OmniDecodeScheduler)
    scheduler.pd_admissions = queue.SimpleQueue()
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.pd_outstanding_releases = set()
    scheduler.pd_deferred_admission = None
    scheduler.pd_lifecycle_lock = threading.RLock()
    scheduler.pd_state_restorer = lambda *args: None
    scheduler.aborted_request_ids = set()
    scheduler.req_to_token_pool = ReqPool()
    scheduler.token_to_kv_pool_allocator = KVAllocator()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.outbox = queue.Queue()
    scheduler.decode_offload_manager = None
    scheduler.pd_receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        allocator=scheduler.token_to_kv_pool_allocator,
        admissions=scheduler.pd_admissions,
        resume_schema="test-v1",
        lifecycle_lock=scheduler.pd_lifecycle_lock,
    )
    return scheduler


def configure_prebuilt_decode(
    scheduler: OmniDecodeScheduler, *, is_async_decode_stage: bool = False
) -> list[Req]:
    allocator = scheduler.token_to_kv_pool_allocator
    scheduler.session_bridge = None
    scheduler.tp_size = 1
    scheduler.is_entry_rank = True
    scheduler.scheduler_thread_id = threading.get_ident()
    scheduler.enable_overlap = False
    scheduler.request_admission_lock = threading.RLock()
    scheduler.aborted_request_id_order = deque()
    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.decode_batch_states = {}
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.inflight_steps = InflightSteps()
    scheduler.pending_request_builds = {}
    scheduler.early_request_builds = False
    scheduler.pending_request_admissions = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.abort_callback = None
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.inbox = queue.Queue()
    scheduler.idle_wait_message = None
    scheduler.scheduler_stage_metrics = None
    scheduler.enable_priority_scheduling = False
    scheduler.max_running_requests = 2
    scheduler.model_config = SimpleNamespace(
        vocab_size=128, token_id_vocab_size=128, is_encoder_decoder=False
    )
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler.kv_checksum_computer = None
    scheduler.ngram_embedding_manager = SimpleNamespace(
        prepare_for_forward=lambda batch, chunked_req: None
    )
    scheduler.future_map = SimpleNamespace(
        stash=lambda request_pool_indices, payload: None
    )
    scheduler.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda batch: batch
    )
    scheduler.sampling_params_pool = SamplingParamsPool(3, 128, torch.device("cpu"))
    if is_async_decode_stage:
        scheduler.device_module = torch.get_device_module("cpu")
        scheduler.running = False
        scheduler.event_loop_async_decode()
    else:
        pass
    streamed = []
    scheduler.batch_result_processor = SimpleNamespace(
        process_batch_result_prebuilt=partial(
            SchedulerBatchResultProcessor.process_batch_result_prebuilt,
            SimpleNamespace(
                token_to_kv_pool_allocator=allocator,
                request_retirer=scheduler.request_retirer,
                output_streamer=SimpleNamespace(
                    stream_output=lambda reqs, return_logprob: streamed.extend(reqs)
                ),
            ),
        )
    )
    return streamed


def test_decode_kv_remains_live_across_ownership_transitions(
    monkeypatch: pytest.MonkeyPatch, is_async_decode_stage: bool
) -> None:
    monkeypatch.setattr(
        _Upstream,
        "is_fully_idle",
        lambda self, **kwargs: not self.waiting_queue,
    )
    scheduler = decode_scheduler()
    bind_real_kv_pools(scheduler)
    bind_request_lists(scheduler)
    request_pool = scheduler.req_to_token_pool
    allocator = scheduler.token_to_kv_pool_allocator
    scheduler.pd_receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        allocator=allocator,
        admissions=scheduler.pd_admissions,
        resume_schema="test-v1",
        lifecycle_lock=scheduler.pd_lifecycle_lock,
    )
    streamed = configure_prebuilt_decode(
        scheduler, is_async_decode_stage=is_async_decode_stage
    )
    released = []
    release = scheduler.request_retirer.release

    def release_on_thread(req, *, checkpoint):
        released.append((req.rid, threading.get_ident()))
        release(req, checkpoint=checkpoint)

    scheduler.request_retirer.release = release_on_thread
    free_slots = allocator.available_size()

    assert scheduler.is_fully_idle() is True
    message = make_message()
    destination = scheduler.pd_receiver.reserve(message)
    assert scheduler.is_fully_idle() is False
    assert scheduler.is_fully_idle(for_health_check=True) is True

    scheduler.pd_receiver.commit(message, destination)
    assert scheduler.is_fully_idle() is False
    held_rows = request_pool.alloc_rows(2)
    scheduler.drain_decode_admissions()
    assert scheduler.outbox.empty()
    assert scheduler.is_fully_idle() is False

    request_pool.free_rows(held_rows)
    scheduler.drain_decode_admissions()
    assert [req.rid for req in scheduler.waiting_queue] == ["request-1"]
    assert scheduler.outbox.get_nowait().type == "admitted"
    assert scheduler.is_fully_idle() is False
    request = next(iter(scheduler.waiting_queue))

    with ThreadPoolExecutor(1) as threads:
        threads.submit(scheduler.abort, "request-1").result(timeout=5)
        threads.submit(scheduler.abort, "request-1").result(timeout=5)
    assert list(scheduler.waiting_queue) == [request]
    assert request.to_finish is None
    assert request.finished_reason is None
    assert scheduler.aborted_request_ids == set()
    assert scheduler.pd_due_releases.empty()
    assert scheduler.pd_outstanding_releases == set()
    assert released == []
    assert allocator.available_size() == free_slots - 3
    assert request_pool.available_size() == 1
    assert scheduler.is_fully_idle() is False

    assert scheduler.recv_requests() == []
    assert isinstance(request.finished_reason, FINISH_ABORT)
    assert released == []
    assert allocator.available_size() == free_slots - 3
    assert request_pool.available_size() == 1
    assert scheduler.get_next_batch_to_run() is None
    assert released == [("request-1", threading.get_ident())]
    assert allocator.available_size() == free_slots
    assert request_pool.available_size() == 2
    assert scheduler.is_fully_idle() is True

    continuation = make_continuation()
    finishing = replace(
        continuation,
        request_id="request-2",
        transfer_id="transfer-2",
        sampling_params={**continuation.sampling_params, "max_new_tokens": 1},
    )
    message = replace(
        make_message(),
        request_id="request-2",
        transfer_id="transfer-2",
        metadata={"decode_continuation": finishing.encode()},
    )
    scheduler.pd_receiver.commit(message, scheduler.pd_receiver.reserve(message))
    assert scheduler.get_next_batch_to_run() is None
    assert scheduler.outbox.get_nowait().type == "admitted"
    assert [req.rid for req in streamed] == ["request-2"]
    assert released == [
        ("request-1", threading.get_ident()),
        ("request-2", threading.get_ident()),
    ]
    assert allocator.available_size() == free_slots
    assert request_pool.available_size() == 2
    assert [
        kind
        for kind, request_list in scheduler.request_lists().items()
        if len(request_list)
    ] == []
    assert scheduler.is_fully_idle() is True

    message = replace(
        make_message(),
        request_id="request-3",
        transfer_id="transfer-3",
        metadata={
            "decode_continuation": replace(
                continuation, request_id="request-3", transfer_id="transfer-3"
            ).encode()
        },
    )
    scheduler.pd_receiver.commit(message, scheduler.pd_receiver.reserve(message))
    scheduler.drain_decode_admissions()
    batch = scheduler.get_new_prebuilt_batch(scheduler.running_batch)
    with get_disagg().override(disaggregation_decode_first_token_stream="admission"):
        scheduler.batch_result_processor.process_batch_result_prebuilt(batch)
    assert [req.rid for req in streamed] == ["request-2", "request-3"]
    assert not batch.reqs[0].finished()


@pytest.mark.parametrize(
    "emit_transferred_token, first_token_stream",
    [(True, "admission"), (False, "first_decode")],
)
@pytest.mark.usefixtures("kv_release_server_args")
def test_decode_publishes_its_role_before_the_scheduler_is_built(
    monkeypatch: pytest.MonkeyPatch,
    emit_transferred_token: bool,
    first_token_stream: str,
) -> None:
    """A scheduler built before the stage publishes its role would take the settings of a server without PD."""

    class SchedulerBuilt(Exception):
        pass

    def build_scheduler(scheduler: OmniScheduler) -> None:
        assert current_disaggregation_mode() is DisaggregationMode.DECODE
        disagg = get_disagg()
        assert disagg.disaggregation_decode_retraction_backup == "none"
        assert disagg.disaggregation_decode_first_token_stream == first_token_stream
        raise SchedulerBuilt

    monkeypatch.setattr(OmniScheduler, "__init__", build_scheduler)
    with pytest.raises(SchedulerBuilt):
        OmniDecodeScheduler(
            stage_name="decode",
            state_restorer=lambda request, payload, resume: None,
            resume_schema="test-v1",
            emit_transferred_token=emit_transferred_token,
        )


def test_decode_flush_drains_releases_and_gates_new_reservations(monkeypatch):
    scheduler = decode_scheduler()
    req = SimpleNamespace(rid="request-1")
    released = []
    scheduler.request_retirer = SimpleNamespace(
        release=lambda req, *, checkpoint: released.append(req)
    )
    message = make_message()

    def upstream_flush(self):
        assert released == [req]
        with pytest.raises(RuntimeError, match="not accepting reservations"):
            self.pd_receiver.reserve(message)
        return True

    monkeypatch.setattr(_Upstream, "flush_cache", upstream_flush)
    scheduler.defer_pd_kv_release(req)
    assert scheduler.flush_cache() is True

    destination = scheduler.pd_receiver.reserve(message)
    scheduler.pd_receiver.abort(message, destination, RuntimeError("test cleanup"))


def test_weight_update_waits_for_pd_kv_and_gates_reservations(monkeypatch):
    scheduler = decode_scheduler()

    def run_update(self, payload, update_fn, result_data, **kwargs):
        success, message = update_fn(payload)
        return {"success": success, "message": message}

    monkeypatch.setattr(OmniScheduler, "run_weight_update_with_lifecycle", run_update)
    update = Mock(return_value=(True, "updated"))
    held_message = make_message()
    held_destination = scheduler.pd_receiver.reserve(held_message)
    result = scheduler.run_weight_update_with_lifecycle({}, update, {})
    assert result == {"success": False, "message": "PD-owned KV is still in flight"}
    update.assert_not_called()

    scheduler.pd_receiver.abort(
        held_message, held_destination, RuntimeError("test cleanup")
    )
    message = make_message(transfer_id="transfer-2")

    def gated_update(payload):
        with pytest.raises(RuntimeError, match="not accepting reservations"):
            scheduler.pd_receiver.reserve(message)
        return True, "updated"

    result = scheduler.run_weight_update_with_lifecycle({}, gated_update, {})
    assert result == {"success": True, "message": "updated"}
    destination = scheduler.pd_receiver.reserve(message)
    scheduler.pd_receiver.abort(message, destination, RuntimeError("test cleanup"))


def test_deferred_admission_abort_frees_committed_pages_once():
    scheduler = decode_scheduler()
    scheduler.req_to_token_pool.capacity = 0
    scheduler.pd_admissions.put(DecodeAdmission(make_continuation(), make_allocation()))
    scheduler.drain_decode_admissions()
    assert scheduler.pd_deferred_admission is not None
    assert scheduler.token_to_kv_pool_allocator.freed == []
    scheduler.aborted_request_ids.add("request-1")
    scheduler.drain_decode_admissions()
    scheduler.drain_decode_admissions()
    assert len(scheduler.token_to_kv_pool_allocator.freed) == 1
    assert list(scheduler.waiting_queue) == []


def test_transfer_abort_holds_lifecycle_lock_through_slot_release() -> None:
    scheduler = decode_scheduler()
    receiver = scheduler.pd_receiver
    message = make_message()
    destination = receiver.reserve(message)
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
            assert not stage.receive_tasks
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


@pytest.mark.usefixtures("is_async_decode_stage")
def test_memory_pressure_fails_one_request_without_upstream_rebootstrap() -> None:
    scheduler = decode_scheduler()
    bind_real_kv_pools(scheduler)
    bind_request_lists(scheduler)
    allocator = scheduler.token_to_kv_pool_allocator
    abort_sender = UpstreamAbortSender(scheduler)
    scheduler.request_retirer.send_abort_output = abort_sender.send_output
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=0.5)
    scheduler.enable_skip_finishing_decode = False
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.abort = Mock()
    scheduler.emit_request_error = Mock()
    requests = []
    for request_id in ("kept", "full"):
        slots = allocator.alloc(3)
        requests.append(
            req_from_continuation(
                replace(make_continuation(), request_id=request_id),
                ReservedKV(slots=slots, page_indices=tuple(slots.tolist()), seq_len=3),
                req_to_token_pool=scheduler.req_to_token_pool,
                state_restorer=lambda request, payload, resume: None,
            )
        )

    def filter_batch(
        *,
        reqs_to_exclude: list[Req] | None = None,
        keep_indices: list[int] | None = None,
    ) -> None:
        if keep_indices is not None:
            batch.reqs = [batch.reqs[index] for index in keep_indices]
        else:
            assert reqs_to_exclude == []

    batch = SimpleNamespace(
        reqs=requests,
        batch_size=lambda: len(batch.reqs),
        filter_batch=filter_batch,
        is_empty=lambda: not batch.reqs,
        check_decode_mem=lambda selected_indices=None: allocator.available_size() > 2,
        prepare_for_decode=Mock(),
    )
    scheduler.update_running_batch(batch)
    assert [request.rid for request in batch.reqs] == ["kept"]
    assert allocator.available_size() == 5
    assert scheduler.abort.call_args.args == ("full",)
    request_id, error = scheduler.emit_request_error.call_args.args
    assert request_id == "full"
    assert "Retry later" in str(error)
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


def test_pd_rejects_a_kv_pool_with_scales() -> None:
    """Decode would read the transferred KV of such a pool with the scales of its own pool."""
    kv_pool = MHATokenToKVPool(4, 1, torch.float32, 1, 8, 1, "cpu", False)
    assert build_kv_pool(kv_pool, pool_id="prefill:kv").pool_id == "prefill:kv"
    kv_pool.k_scale_buffer = [torch.ones(5, 1)]
    with pytest.raises(NotImplementedError, match="scales of a quantized KV cache"):
        build_kv_pool(kv_pool, pool_id="prefill:kv")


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
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        scheduler = decode_scheduler()
        scheduler.tree_cache = cache
        bind_request_retirer(scheduler)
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
