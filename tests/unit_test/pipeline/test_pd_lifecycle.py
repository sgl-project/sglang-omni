# SPDX-License-Identifier: Apache-2.0
"""PD ownership and routing regressions, without model weights or GPU kernels."""

import asyncio
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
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
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.comm import KVPageDestination, KVPageTransfer
from sglang_omni.comm.kv_transfer import KVReceiveResult, KVReservation
from sglang_omni.pipeline.stage.runtime import BATCHED_STREAM_CHUNK_BYTES_LIMIT
from sglang_omni.proto import DataAckMessage
from sglang_omni.scheduling import pd_utils
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import (
    NoOpGrammarManager,
    OmniScheduler,
    SchedulerExecutionError,
)
from sglang_omni.scheduling.pd_scheduler import (
    OmniDecodeScheduler,
    OmniPrefillScheduler,
    validate_pd_runtime,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from tests.unit_test.pipeline.helpers import make_stage
from tests.unit_test.pipeline.test_pd_utils import (
    make_continuation,
    make_message,
    prefill_req,
    state_builder,
)


@pytest.fixture
def kv_release_server_args() -> Iterator[None]:
    with get_context().override_server_args(
        speculative_algorithm=None, strip_thinking_cache=False
    ):
        yield


def bind_request_retirer(scheduler: OmniScheduler) -> None:
    scheduler.request_retirer = RequestRetirer(
        tree_cache=scheduler.tree_cache,
        beam_coordinator=SimpleNamespace(retire_group=lambda req: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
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
    scheduler.enable_overlap = False
    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.request_receiver = SimpleNamespace(has_pending=lambda: False)
    scheduler.enable_hierarchical_cache = False
    scheduler.enable_lmcache = False
    scheduler.enable_unified_cache_external_linker = False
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


def prefill_scheduler_for_handoff(*, request_finished_callback=None):
    scheduler = object.__new__(OmniPrefillScheduler)
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.pd_state_builder = state_builder
    scheduler.pd_pool_id = "prefill:kv"
    scheduler.pd_partner_stage = "decode"
    scheduler.pd_due_releases = queue.SimpleQueue()
    scheduler.inbox = queue.Queue()
    scheduler.bind_transfer("decode", Mock(), 30)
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


def test_prefill_cancel_during_reorder_is_deferred_to_inbox() -> None:
    scheduler = prefill_scheduler_for_handoff()
    scheduler.scheduler_thread_id = threading.get_ident()
    req = prefill_req()
    move([req], scheduler.waiting_queue)
    order = list(scheduler.waiting_queue)
    with ThreadPoolExecutor(1) as threads:
        threads.submit(scheduler.abort, req.rid).result()
    scheduler.waiting_queue.reorder(order)
    message = scheduler.inbox.get_nowait()
    assert (message.request_id, message.type) == (req.rid, "abort")
    assert not scheduler.aborted_request_ids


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
def test_prefill_handoff_closes_request_and_releases_once_after_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path_end = Mock()
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler._emit_model_path_end",
        model_path_end,
    )
    finished_callback = Mock()
    scheduler = prefill_scheduler_for_handoff(
        request_finished_callback=finished_callback
    )
    req, batch = prefill_handoff_batch(scheduler)

    req.time_stats.forward_entry_time = time.perf_counter() - 9
    start = time.monotonic()
    with envs.SGLANG_REQ_RUNNING_TIMEOUT.override(10.0):
        scheduler.handoff_prefilled_requests(batch, {id(req)})

    message = scheduler.pd_submit.call_args.args[0]
    assert start < message.metadata["prepare_deadline"] <= time.monotonic() + 1
    assert message.request_id == req.rid
    assert message.source_page_indices == (1, 2, 3)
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

    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda _: message.lease.release(), range(4)))
    assert scheduler.inbox.get_nowait().type == "wakeup"
    assert scheduler.inbox.empty()
    assert scheduler.token_to_kv_pool_allocator.available_size() == 5
    scheduler.drain_due_releases()
    assert not scheduler.disagg_prefill_transfer_queue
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


def decode_scheduler():
    scheduler = object.__new__(OmniDecodeScheduler)
    bind_real_kv_pools(scheduler)
    bind_request_lists(scheduler)
    scheduler.pd_admissions = queue.SimpleQueue()
    scheduler.pd_resume_schema = "test-v1"
    scheduler.pd_state_restorer = Mock()
    scheduler.aborted_request_ids = set()
    scheduler.outbox = queue.Queue()
    scheduler.init_pd_queues()
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.pause_state = PauseState()
    scheduler.admin_lock = threading.Lock()
    scheduler.is_entry_rank = True
    scheduler.session_bridge = None
    scheduler.scheduler_thread_id = threading.get_ident()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.aborted_request_id_order = deque()
    scheduler.decode_batch_states = {}
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.result_queue = deque()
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
    scheduler.scheduler_stage_metrics = None
    scheduler.enable_priority_scheduling = False
    scheduler.max_running_requests = 2
    scheduler.max_req_len = 8
    scheduler.model_config = SimpleNamespace(vocab_size=128, is_encoder_decoder=False)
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
    return scheduler


def test_decode_commit_error_during_pause_stops_scheduler(monkeypatch) -> None:
    scheduler = decode_scheduler()
    scheduler.resolve_pending_async = lambda: scheduler.process_batch_result(
        scheduler.running_batch, None
    )
    monkeypatch.setattr(
        OmniScheduler,
        "process_batch_result",
        Mock(side_effect=RuntimeError("partial release")),
    )
    with pytest.raises(SchedulerExecutionError, match="commit failed"):
        scheduler.run_admin_action_safely("pause_generation", {"mode": "in_place"})
    assert scheduler.pause_state.paused


@pytest.mark.usefixtures("kv_release_server_args")
@pytest.mark.parametrize("fail_release", [False, True])
def test_decode_pause_abort_cannot_resume_after_failed_release(
    monkeypatch: pytest.MonkeyPatch, fail_release: bool
) -> None:
    """A failed free after dequeue left Decode reporting idle with a lost row and pages."""
    scheduler = decode_scheduler()
    scheduler.admin_queue = queue.Queue()
    scheduler.tp_size = 1
    message = make_message()
    submit(scheduler, message)
    scheduler.finish(KVReceiveResult(message.transfer_id, True))
    scheduler.process_input_requests([])
    allocator = scheduler.token_to_kv_pool_allocator
    assert allocator.available_size() == 5
    assert scheduler.outbox.get_nowait().type == "admitted"

    reply = queue.Queue()
    scheduler.admin_queue.put(("pause_generation", {"mode": "abort"}, reply))
    if fail_release:
        release = Mock(side_effect=RuntimeError("free failed"))
        monkeypatch.setattr(allocator, "free", release)
        with pytest.raises(SchedulerExecutionError):
            scheduler.process_admin_requests()
        release.assert_called_once()
        assert not reply.get_nowait()["success"]
    else:
        scheduler.process_admin_requests()
        assert reply.get_nowait()["success"]
        assert scheduler.outbox.get_nowait().type == "error"
        assert allocator.available_size() == 8
        assert scheduler.req_to_token_pool.available_size() == 2
        assert scheduler.run_admin_action_safely(
            "continue_generation", {"torch_empty_cache": False}
        )["success"]


def submit(scheduler, message):
    reply = Mock()
    scheduler.reserve(KVReservation(message, time.monotonic() + 10, reply))
    scheduler.process_input_requests([])
    scheduler.approve_transfers()
    return reply


@pytest.mark.usefixtures("kv_release_server_args")
def test_decode_kv_remains_live_across_ownership_transitions():
    scheduler = decode_scheduler()
    request_pool = scheduler.req_to_token_pool
    allocator = scheduler.token_to_kv_pool_allocator
    streamed = []
    scheduler.batch_result_processor = SimpleNamespace(
        process_batch_result_prebuilt=partial(
            SchedulerBatchResultProcessor.process_batch_result_prebuilt,
            SimpleNamespace(
                disaggregation_mode=DisaggregationMode.DECODE,
                token_to_kv_pool_allocator=allocator,
                request_retirer=scheduler.request_retirer,
                output_streamer=SimpleNamespace(
                    stream_output=lambda reqs, return_logprob: streamed.extend(reqs)
                ),
            ),
        )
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
    held_rows = request_pool.alloc_rows(2)
    reply = submit(scheduler, message)
    reply.assert_not_called()
    assert scheduler.is_fully_idle() is False
    assert scheduler.is_fully_idle(for_health_check=True) is True
    assert allocator.available_size() == free_slots
    request_pool.free_rows(held_rows)
    scheduler.approve_transfers()
    req = next(iter(scheduler.disagg_decode_transfer_queue.queue))
    assert req.kv.kv_allocated_len == req.kv.kv_committed_len == 3
    assert req.extend_end == req.prefix_len == 3
    assert request_pool.req_to_token[req.kv.req_pool_idx, :3].tolist() == list(
        reply.call_args.args[0].page_indices
    )
    scheduler.pd_state_restorer.assert_not_called()
    scheduler.finish(KVReceiveResult(message.transfer_id, True))
    scheduler.process_input_requests([])
    scheduler.pd_state_restorer.assert_called_once_with(req, req.omni_data, None)
    assert scheduler.waiting_queue[0] is req
    assert not scheduler.is_fully_idle(ignore_waiting=True)
    assert [req.rid for req in scheduler.waiting_queue] == ["request-1"]
    assert scheduler.outbox.get_nowait().type == "admitted"
    assert scheduler.is_fully_idle() is False

    with ThreadPoolExecutor(1) as threads:
        threads.submit(scheduler.abort, "request-1").result(timeout=5)
        threads.submit(scheduler.abort, "request-1").result(timeout=5)
    assert released == []
    assert allocator.available_size() == free_slots - 3
    assert scheduler.is_fully_idle() is False

    scheduler.process_input_requests([])
    assert scheduler.get_next_batch_to_run() is None
    assert released == [("request-1", threading.get_ident())]
    assert allocator.available_size() == free_slots
    assert request_pool.available_size() == 2
    assert scheduler.is_fully_idle() is True

    message = make_message(
        make_continuation(
            request_id="request-2", transfer_id="transfer-2", max_new_tokens=1
        )
    )
    submit(scheduler, message)
    scheduler.finish(KVReceiveResult(message.transfer_id, True))
    scheduler.process_input_requests([])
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


@pytest.mark.usefixtures("kv_release_server_args")
def test_decode_load_tracks_preallocation_until_a_row_is_available() -> None:
    """Upstream load reporting failed whenever a prepared request had to wait."""
    scheduler = decode_scheduler()
    scheduler.max_total_num_tokens = 8
    scheduler.kv_shard_widening = 1
    scheduler.server_args = SimpleNamespace()
    scheduler.tp_worker = None
    scheduler.metrics_reporter = SimpleNamespace(stats=SchedulerStats())
    scheduler.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: PoolStats(0, 0.0, 8, 0)
    )
    scheduler.init_load_inquirer()

    rows = scheduler.req_to_token_pool.alloc_rows(2)
    message = make_message()
    reply = submit(scheduler, message)
    reply.assert_not_called()
    with get_parallel().override(dp_rank=None):
        waiting = scheduler.load_inquirer.get_loads()
        assert waiting.queues.prealloc_ready == 1
        scheduler.req_to_token_pool.free_rows(rows)
        scheduler.approve_transfers()
        reply.assert_called_once()
        copying = scheduler.load_inquirer.get_loads()
        assert copying.queues.prealloc_ready == 0
        assert copying.disaggregation.decode_transfer_queue_reqs == 1
        scheduler.finish(KVReceiveResult(message.transfer_id, False))
        scheduler.process_input_requests([])
        assert scheduler.load_inquirer.get_loads().num_waiting_reqs == 0


@pytest.mark.usefixtures("kv_release_server_args")
def test_growth_follows_the_owner_and_cannot_be_promised_twice() -> None:
    scheduler = decode_scheduler()
    allocator = scheduler.token_to_kv_pool_allocator
    submit(scheduler, make_message())
    first = next(iter(scheduler.disagg_decode_transfer_queue.queue))
    # Five pages are physically free. Two belong to the first request's future growth.
    second = make_continuation(request_id="B", transfer_id="B")
    reply = submit(scheduler, make_message(second))
    assert allocator.available_size() == 5
    reply.assert_not_called()
    scheduler.finish(KVReceiveResult("transfer-1", True))
    scheduler.process_input_requests([])
    scheduler.approve_transfers()
    reply.assert_not_called()
    move([first], scheduler.running_reqs)
    scheduler.approve_transfers()
    reply.assert_not_called()
    scheduler.request_retirer.release(first, checkpoint=False)
    scheduler.approve_transfers()
    assert isinstance(reply.call_args.args[0], KVPageDestination)
    assert allocator.available_size() == 5
    scheduler.finish(KVReceiveResult("B", False))
    scheduler.finish(KVReceiveResult("B", False))
    scheduler.process_input_requests([])
    assert sorted(allocator.free_pages.tolist()) == list(range(1, 9))


@pytest.mark.usefixtures("kv_release_server_args")
@pytest.mark.parametrize(
    "limit,output,pages,reason",
    [
        pytest.param(8, 7, (1, 2, 3), "cannot fit", id="pool"),
        pytest.param(4, 3, (1, 2, 3), "cannot fit", id="context"),
        pytest.param(8, 3, (1,), "per prompt token", id="missing-pages"),
    ],
)
def test_invalid_prepare_leaves_rows_and_pages_free(
    limit: int, output: int, pages: tuple[int, ...], reason: str
) -> None:
    scheduler = decode_scheduler()
    scheduler.max_req_len = limit
    message = make_message(
        make_continuation(max_new_tokens=output), source_page_indices=pages
    )
    reply = submit(scheduler, message)
    reply.assert_called_once()
    error = reply.call_args.args[0]
    assert isinstance(error, ValueError) and reason in str(error)
    assert scheduler.is_fully_idle()
    assert scheduler.req_to_token_pool.available_size() == 2
    assert scheduler.token_to_kv_pool_allocator.available_size() == 8


@pytest.mark.usefixtures("kv_release_server_args")
@pytest.mark.parametrize("by_id", [False, True])
def test_pause_abort_drains_queued_prepare_and_counts_once(by_id: bool) -> None:
    scheduler = decode_scheduler()
    reply = Mock()
    scheduler.reserve(KVReservation(make_message(), time.monotonic() + 10, reply))
    if by_id:
        with ThreadPoolExecutor(1) as threads:
            threads.submit(scheduler.abort, "request-1").result(timeout=5)
    assert scheduler.abort_all_requests() == ([] if by_id else ["request-1"])
    reply.assert_called_once()
    if by_id:
        assert scheduler.outbox.empty()
    else:
        assert scheduler.outbox.get_nowait().type == "admitted"
        assert scheduler.outbox.get_nowait().type == "error"
    scheduler.finish(KVReceiveResult("transfer-1", False))
    scheduler.process_input_requests([])
    assert scheduler.is_fully_idle()


@pytest.mark.usefixtures("kv_release_server_args")
def test_partial_mapping_failure_keeps_live_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = decode_scheduler()
    allocator = scheduler.token_to_kv_pool_allocator
    table = scheduler.req_to_token_pool
    live = allocator.alloc(3)
    table.req_to_token[:, :3] = live
    write = table.write

    def partial_write(key, slots):
        write((key[0], slice(0, 1)), slots[:1])
        raise RuntimeError("partial mapping")

    monkeypatch.setattr(table, "write", partial_write)
    reply = submit(scheduler, make_message())
    assert "partial mapping" in str(reply.call_args.args[0])
    assert table.available_size() == 2
    assert sorted(allocator.alloc(5).tolist()) == sorted(
        set(range(1, 9)) - set(live.tolist())
    )
    assert scheduler.is_fully_idle()


@pytest.mark.usefixtures("kv_release_server_args")
@pytest.mark.parametrize("restore", [False, True])
def test_stop_string_requires_and_uses_model_tokenizer(restore: bool) -> None:
    scheduler = decode_scheduler()
    req = prefill_req(max_new_tokens=3)
    req.sampling_params.stop_strs = ["END"]
    req.sampling_params.stop_str_max_len = 3
    continuation = pd_utils.continuation_from_req(req, "transfer-1", state_builder)
    if restore:
        tokenizer = SimpleNamespace(
            eos_token_id=2, additional_stop_token_ids=[], decode=lambda ids: "END"
        )
        scheduler.pd_state_restorer = lambda req, *_: setattr(
            req, "tokenizer", tokenizer
        )
    submit(scheduler, make_message(continuation))
    scheduler.finish(KVReceiveResult(continuation.transfer_id, True))
    scheduler.process_input_requests([])
    assert scheduler.outbox.get_nowait().type == "admitted"
    if restore:
        restored = scheduler.waiting_queue[0]
        restored.update_finish_state()
        assert restored.finished_reason.to_json()["type"] == "stop"
    else:
        assert "tokenizer" in str(scheduler.outbox.get_nowait().data)
        assert scheduler.req_to_token_pool.available_size() == 2
        assert scheduler.token_to_kv_pool_allocator.available_size() == 8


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


@pytest.mark.parametrize("running,active", [(False, True), (True, False)])
def test_discarded_stage_transfer_releases_source_lease(
    running: bool, active: bool
) -> None:
    stage = make_stage()
    stage.running = running
    transfer = make_transfer()
    if active:
        stage.active_requests.add(transfer.request_id)
    stage.launch_kv_transfer(transfer)
    transfer.lease.release.assert_called_once_with()
    assert not stage.receive_tasks


@pytest.mark.asyncio
@pytest.mark.usefixtures("kv_release_server_args")
async def test_prefill_stream_precedes_its_own_handoff_only() -> None:
    stage = make_stage()
    stage.running = True
    stage.loop = asyncio.get_running_loop()
    scheduler = prefill_scheduler_for_handoff()
    scheduler.bind_transfer("decode", stage.submit_kv_transfer, 5)
    req, batch = prefill_handoff_batch(scheduler)
    stage.active_requests.update({req.rid, "other"})
    entered, resume, other_sent = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sent = []

    async def stream(request_id, data, metadata):
        entered.set()
        await resume.wait()
        assert request_id in stage.active_requests
        sent.append(data)

    async def publish(*, request_id, before_publish, lease, **kwargs):
        before_publish(request_id)
        sent.append(request_id)
        lease.release()
        if request_id == "other":
            other_sent.set()

    stage.send_stream_to_coordinator = stream
    stage.comm.send_kv_pages = publish
    ordinary = []
    scheduler.stage_stream_messages(
        req.rid, [OutgoingMessage(req.rid, "stream", 42)], ordinary
    )
    assert not ordinary
    scheduler.handoff_prefilled_requests(batch, {id(req)})
    await asyncio.wait_for(entered.wait(), 2)
    try:
        stage.submit_kv_transfer(make_transfer("other"))
        await asyncio.wait_for(other_sent.wait(), 2)
        assert sent == ["other"]
    finally:
        resume.set()
        await asyncio.gather(*tuple(stage.receive_tasks))
    assert sent == ["other", 42, req.rid]
    scheduler.drain_due_releases()
    assert scheduler.token_to_kv_pool_allocator.available_size() == 8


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
        stage.loop = asyncio.get_running_loop()
        transfers = [make_transfer("slow"), make_transfer("fast")]
        for transfer in transfers:
            stage.active_requests.add(transfer.request_id)
            await asyncio.to_thread(stage.submit_kv_transfer, transfer)
        try:
            await asyncio.wait_for(fast_sent.wait(), 5)
            transfers[0].lease.release.assert_not_called()
            slow_ack.set()
            await asyncio.gather(*tuple(stage.receive_tasks))
            for transfer in transfers:
                transfer.lease.release.assert_called_once()
            cancelled = make_transfer("cancelled")
            stage.active_requests.add(cancelled.request_id)
            stage.launch_kv_transfer(cancelled)
            task = next(iter(stage.receive_tasks))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            cancelled.lease.release.assert_called_once()
        finally:
            stage.running = False

    asyncio.run(run())


@pytest.mark.asyncio
async def test_prefill_stream_timeout_does_not_fail_late_ack() -> None:
    """A timed-out stream sender used to crash the stage on successful publication."""
    stage = make_stage(
        name="prefill", pd_role="prefill", endpoints={"post": "inproc://post"}
    )
    stage.running = True
    stage.active_requests.update({"a", "b"})
    published = asyncio.get_running_loop().create_future()
    resume = asyncio.Event()

    async def publish(target, endpoint, message):
        published.set_result(message.data_ref["object_id"])
        await resume.wait()

    stage.control_plane.send_to_stage = publish
    data = torch.zeros(BATCHED_STREAM_CHUNK_BYTES_LIMIT + 1, dtype=torch.uint8)
    stream = OutgoingMessage("a", "stream", data, target="post")
    transfer = make_transfer("a", metadata={"prepare_deadline": time.monotonic() + 60})
    deadline = asyncio.timeout(None)
    try:
        with patch.object(asyncio, "timeout", return_value=deadline):
            send = asyncio.create_task(stage.send_kv_transfer(transfer, [stream]))
            object_id = await asyncio.wait_for(published, 3)
        pending = stage.comm.pending[object_id]
        deadline.reschedule(asyncio.get_running_loop().time())
        await asyncio.wait_for(send, 3)
        assert deadline.expired()
        transfer.lease.release.assert_called_once_with()
        (failure,) = stage.control_plane.completions
        assert failure.request_id == "a" and not failure.success

        resume.set()
        await asyncio.wait_for(stage.comm.send_queues["post"].join(), 3)
        stage.comm.ack_transfer(
            DataAckMessage(
                request_id="a",
                from_stage="post",
                to_stage="prefill",
                object_id=object_id,
                success=True,
            )
        )
        await asyncio.wait_for(pending.task, 3)
        assert not stage.comm.pending
        assert stage.running and not stage.control_plane.closed
        assert stage.active_requests == {"b"}
    finally:
        await stage.comm.close()


def test_memory_pressure_fails_one_request_without_upstream_rebootstrap():
    scheduler = decode_scheduler()
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=0.5)
    scheduler.enable_skip_finishing_decode = False
    scheduler.tree_cache = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(),
        token_to_kv_pool_allocator=SimpleNamespace(state_slots=None),
    )
    bind_request_retirer(scheduler)
    scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
    scheduler.server_args = SimpleNamespace()
    scheduler.abort = Mock()
    scheduler.emit_request_error = Mock()
    batch = SimpleNamespace(
        batch_size=lambda: 1,
        filter_batch=lambda *, reqs_to_exclude: None,
        is_empty=lambda: False,
        check_decode_mem=lambda: False,
        retract_decode=lambda request_retirer: (
            [SimpleNamespace(rid="full")],
            0.5,
            [],
        ),
        prepare_for_decode=Mock(),
    )
    scheduler.update_running_batch(batch)
    scheduler.abort.assert_called_once_with("full")
    assert "cannot resume" in str(scheduler.emit_request_error.call_args.args[1])
    batch.prepare_for_decode.assert_called_once()


@pytest.mark.usefixtures("kv_release_server_args")
def test_pd_kv_layout_compares_dtype_but_not_pool_capacity() -> None:
    def layout(size: int, dtype: torch.dtype, start: int = 0):
        cache = MHATokenToKVPool(
            size,
            1,
            dtype,
            2,
            4,
            2,
            "cpu",
            False,
            enable_alt_stream=False,
            start_layer=start,
        )
        return pd_utils.build_kv_pool(cache, pool_id="kv").layout

    source = layout(8, torch.bfloat16)
    assert source.compatible_with(layout(16, torch.bfloat16))
    assert not source.compatible_with(layout(8, torch.float16))
    assert not source.compatible_with(layout(8, torch.bfloat16, start=2))


def test_non_pd_scheduler_does_not_need_kv_registration():
    scheduler = SimpleScheduler(lambda payload: payload)
    stage = make_stage(scheduler=scheduler)
    assert stage.scheduler is scheduler
    assert stage.comm.kv_pools == {}


@pytest.mark.usefixtures("kv_release_server_args")
def test_binding_survives_comm_handoff_admission_and_next_stage(monkeypatch):
    import sglang_omni.platforms as platforms
    from sglang_omni.comm.data_ref import TransportKind
    from tests.unit_test.pipeline.test_kv_transfer import make_pool, start_pair

    monkeypatch.setattr(
        platforms.current_platform,
        "get_intra_node_transport",
        lambda: TransportKind.CUDA_IPC,
    )

    async def run():
        _, source, destination = await start_pair()
        scheduler = decode_scheduler()
        allocator = scheduler.token_to_kv_pool_allocator
        held = allocator.alloc(6)
        source.register_kv_pool(make_pool("prefill:kv"))
        destination.register_kv_pool(make_pool("decode:kv"))
        destination.register_kv_receiver("decode:kv", scheduler)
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
            prefill.active_requests.add(transfer.request_id)
            send = asyncio.create_task(prefill.send_kv_transfer(transfer))
            await asyncio.to_thread(scheduler.inbox.get, True, 2)
            scheduler.process_input_requests([])
            scheduler.approve_transfers()
            pending = list(scheduler.disagg_decode_prealloc_queue.queue)
            assert len(pending) == 1 and pending[0].kv.req_pool_idx is None
            assert allocator.available_size() == 2
            assert not send.done()
            allocator.free(held)
            scheduler.approve_transfers()
            await asyncio.wait_for(send, 2)
            assert allocator.available_size() == 5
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


@pytest.mark.parametrize("session_enabled", [False, True])
def test_pd_allows_session_flag_without_adapter(session_enabled: bool) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_adapter = None
    bind_real_kv_pools(scheduler)
    scheduler.server_args = SimpleNamespace(
        enable_streaming_session=session_enabled, disable_radix_cache=True
    )
    scheduler.tp_size = 1
    scheduler.page_size = 1
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    validate_pd_runtime(scheduler)


def test_pd_rejects_retained_session_adapter() -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_adapter = Mock()
    with pytest.raises(NotImplementedError, match="retained-state ownership"):
        validate_pd_runtime(scheduler)


@pytest.mark.parametrize("pool_kind", ["linear", "pure_swa", "hybrid_swa"])
def test_pd_rejects_state_not_carried_by_page_transfer(pool_kind: str) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_adapter = None
    bind_real_kv_pools(scheduler)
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
