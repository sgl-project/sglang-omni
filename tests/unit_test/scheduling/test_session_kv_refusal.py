# SPDX-License-Identifier: Apache-2.0

from collections import deque
from queue import Queue
from threading import RLock, get_ident
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler as upstream_scheduler
from sglang.srt.managers.schedule_batch import (
    FINISH_LENGTH,
    Req,
    ReqKvInfo,
    ScheduleBatch,
)
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import SessionController
from sglang.srt.session.streaming_session import SessionSlot
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionBridge,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig

PAGE_SIZE = 16
POOL_PAGES = 4
CONTEXT_LENGTH = 256
VOCAB_SIZE = 64
# Session "long" retains one full page and session "short" twelve tokens of one page, which leaves two pages free.
LONG_HISTORY_IDS = list(range(1, PAGE_SIZE + 1))
SHORT_HISTORY_IDS = list(range(1, PAGE_SIZE - 3))


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> OmniScheduler:
    parallel = SimpleNamespace(pp_max_micro_batch_size=64)
    monkeypatch.setattr(omni_scheduler, "get_parallel", lambda: parallel)
    monkeypatch.setattr(upstream_scheduler, "get_parallel", lambda: parallel)
    monkeypatch.setattr(omni_scheduler, "_emit_event", lambda **kwargs: None)
    with get_context().override_server_args(page_size=PAGE_SIZE):
        pool_size = POOL_PAGES * PAGE_SIZE
        kv_pool = MHATokenToKVPool(
            size=pool_size,
            page_size=PAGE_SIZE,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = PagedTokenToKVPoolAllocator(
            size=pool_size,
            page_size=PAGE_SIZE,
            dtype=torch.float32,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        request_pool = ReqToTokenPool(
            size=4,
            max_context_len=CONTEXT_LENGTH,
            device="cpu",
            enable_memory_saver=False,
        )
        tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=request_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=PAGE_SIZE,
                enable_kv_cache_events=False,
                eviction_policy="lru",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        session_scheduler = object.__new__(OmniScheduler)
        session_scheduler.page_size = PAGE_SIZE
        session_scheduler.req_to_token_pool = request_pool
        session_scheduler.token_to_kv_pool_allocator = allocator
        session_scheduler.tree_cache = tree_cache
        session_scheduler.session_controller = SessionController(tree_cache)
        session_scheduler.policy = SchedulePolicy(
            "fcfs", tree_cache, False, False, False
        )
        session_scheduler.max_running_requests = 4
        session_scheduler.max_req_len = CONTEXT_LENGTH - 1
        session_scheduler.max_prefill_tokens = CONTEXT_LENGTH
        session_scheduler.chunked_prefill_size = None
        session_scheduler.model_config = DenseModelConfig(
            vocab_size=VOCAB_SIZE, context_len=CONTEXT_LENGTH
        )
        session_scheduler.model_config.is_encoder_decoder = False
        session_scheduler.model_config.hf_text_config = SimpleNamespace()
        session_scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        session_scheduler.enable_overlap = False
        session_scheduler.enable_plain_fallback = False
        session_scheduler.continuation_aware_admission = True
        session_scheduler.scheduler_thread_id = get_ident()
        session_scheduler.tp_size = 1
        session_scheduler.is_entry_rank = True
        session_scheduler.inbox = Queue()
        session_scheduler.outbox = Queue()
        session_scheduler.idle_wait_message = None
        session_scheduler.request_admission_lock = RLock()
        session_scheduler.aborted_request_ids = set()
        session_scheduler.aborted_request_id_order = deque()
        session_scheduler.pending_request_builds = {}
        session_scheduler.pending_request_admissions = {}
        session_scheduler.pending_session_admissions = {}
        session_scheduler.session_admission_timeout_seconds = 30.0
        session_scheduler.is_retrying_session_prefill = False
        session_scheduler.backlogged_request_build_payloads = deque()
        session_scheduler.deferred_request_payloads = {}
        session_scheduler.dirty_deferred_request_ids = set()
        session_scheduler.pending_stream_ingress = {}
        session_scheduler.first_emit_done = set()
        session_scheduler.prefill_start_done = set()
        session_scheduler.prefill_end_done = set()
        session_scheduler.early_request_builds = False
        session_scheduler.abort_callback = None
        session_scheduler.enable_priority_scheduling = False
        session_scheduler.abort_on_priority_when_disabled = False
        session_scheduler.max_queued_requests = None
        session_scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        session_scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        session_scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        session_scheduler.prefill_launched_reqs = KeyedReqList(
            ListKind.PREFILL_LAUNCHED
        )
        session_scheduler.last_batch = None
        session_scheduler.cur_batch = None
        session_scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        session_scheduler.async_pending = None
        session_scheduler.scheduler_stage_metrics = None
        session_scheduler._pending_chunked_abort_req = (
            None  # noqa: leading-underscore  # upstream spelling
        )
        session_scheduler.enable_hierarchical_cache = False
        session_scheduler.enable_hicache_storage = False
        session_scheduler.enable_lmcache = False
        session_scheduler.enable_unified_cache_external_linker = False
        session_scheduler.enable_hisparse = False
        session_scheduler.hisparse_coordinator = None
        session_scheduler.dllm_config = None
        session_scheduler.enable_lora = False
        session_scheduler.enable_priority_preemption = False
        session_scheduler.is_hybrid_swa = False
        session_scheduler.is_mixed_chunk = False
        session_scheduler.min_free_slots_delayer = None
        session_scheduler.prefill_delayer = None
        session_scheduler.dynamic_chunk_sizer = None
        session_scheduler.prefill_decode_interval = 0
        session_scheduler._prefill_decode_interval_remaining = (
            0  # noqa: leading-underscore  # upstream spelling
        )
        session_scheduler.processed_tokens_counter = 0
        session_scheduler.priority_scheduling_preemption_threshold = 0
        session_scheduler.max_prefill_bs = 0
        session_scheduler.truncation_align_size = None
        session_scheduler.require_mlp_sync = False
        session_scheduler.new_token_ratio_tracker = NewTokenRatioTracker.from_config()
        session_scheduler.ngram_embedding_manager = NgramEmbeddingManager(
            enabled=False, table=None, n=0
        )
        session_scheduler.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=None,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=tree_cache,
            offload_tags=set(),
            model_config=session_scheduler.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            get_require_mlp_sync=lambda: False,
        )
        session_scheduler.prefill_coalesce_requests = 0
        session_scheduler.grammar_manager = omni_scheduler.NoOpGrammarManager()
        session_scheduler.beam_coordinator = omni_scheduler.OmniBeamCoordinator(
            model_config=session_scheduler.model_config,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            dllm_enabled=False,
            max_req_len=session_scheduler.max_req_len,
            req_to_token_pool=request_pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=tree_cache,
            future_map=None,
        )
        session_scheduler.device = "cpu"
        session_scheduler.future_map = None
        session_scheduler.lora_drainer = None
        session_scheduler.uocr_runtime = None
        session_scheduler.disaggregation_mode = DisaggregationMode.NULL
        session_scheduler.disagg_prefill_bootstrap_queue = None
        session_scheduler.disagg_prefill_transfer_queue = IndexedReqList(
            ListKind.PD_SENDING
        )
        session_scheduler.prefill_decode_interval_min_bs = 0
        session_scheduler.schedule_low_priority_values_first = False
        session_scheduler.invariant_checker = SimpleNamespace(
            run=lambda phase: None, check_admitted=lambda admitted: None
        )
        session_scheduler.request_retirer = RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=session_scheduler.beam_coordinator,
            hisparse_coordinator=None,
            uocr_runtime=None,
            send_abort_output=lambda abort_request, request: None,
            stream_output=lambda *arguments, **options: None,
        )
        session_scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=None, prefill_aware_swa=False)
        )
        session_scheduler.load_inquirer = SimpleNamespace(
            _get_num_pending_tokens=lambda chunk_deduct: 0
        )
        session_scheduler.previous_pending_decode = None
        session_scheduler.result_queue = deque()
        session_scheduler.session_bridge = ARSessionBridge(
            session_scheduler, ARSessionAdapter()
        )
        yield session_scheduler


def open_session_with_history(
    scheduler: OmniScheduler, session_id: str, history_ids: list[int]
) -> SessionSlot:
    """Open a session whose finished first unit left history_ids in one KV page the session owns."""
    bridge = scheduler.session_bridge
    identity = SessionIdentity(session_id)
    bridge.apply_operation(
        StagePayload(f"open-{session_id}", OmniRequest(None), {}),
        SessionOperation("open", identity, ("thinker",)),
    )
    first_unit = append_unit(scheduler, session_id, f"{session_id}-0", history_ids, 1)
    bridge.create_session_request(first_unit.stage_payload, first_unit)
    first_unit.req.finished_reason = FINISH_LENGTH(length=0)
    scheduler.session_controller.get(session_id).finish_req(first_unit.req)
    bridge.complete(first_unit.req.rid)
    (row,) = scheduler.req_to_token_pool.alloc_rows(1)
    scheduler.req_to_token_pool.write(
        (row, slice(0, PAGE_SIZE)),
        scheduler.token_to_kv_pool_allocator.alloc(PAGE_SIZE),
    )
    slot = SessionSlot(
        kv=ReqKvInfo(
            req_pool_idx=row,
            kv_committed_len=len(history_ids),
            kv_allocated_len=len(history_ids),
        )
    )
    scheduler.tree_cache.session.slots[session_id] = slot
    return slot


def append_unit(
    scheduler: OmniScheduler,
    session_id: str,
    request_id: str,
    token_ids: list[int],
    max_new_tokens: int,
) -> SGLangARRequestData:
    """Accept a session append and build the request the stage's adapter would."""
    payload = StagePayload(request_id, OmniRequest(None), {})
    scheduler.session_bridge.accept(
        payload,
        SessionOperation(
            "append",
            SessionIdentity(session_id),
            ("thinker",),
            TimedChunk("text", 0, 0, 0, {}),
        ),
    )
    request = Req(
        request_id,
        "",
        token_ids,
        SamplingParams(max_new_tokens=max_new_tokens),
        vocab_size=VOCAB_SIZE,
    )
    request.tokenizer = None
    return SGLangARRequestData(req=request, stage_payload=payload)


def enqueue_unit(
    scheduler: OmniScheduler,
    session_id: str,
    request_id: str,
    token_ids: list[int],
    max_new_tokens: int,
) -> SGLangARRequestData:
    """Queue a session unit through the scheduler's enqueue path, the bridge's capacity check included."""
    request_data = append_unit(
        scheduler, session_id, request_id, token_ids, max_new_tokens
    )
    scheduler.enqueue_built_request(request_data.stage_payload, False, request_data)
    return request_data


def test_prefill_refused_unit_ends_keeps_its_session_kv_and_unblocks_the_next_session(
    scheduler: OmniScheduler,
) -> None:
    scheduler.continuation_aware_admission = False
    bridge = scheduler.session_bridge
    allocator = scheduler.token_to_kv_pool_allocator
    long_slot = open_session_with_history(scheduler, "long", LONG_HISTORY_IDS)
    open_session_with_history(scheduler, "short", SHORT_HISTORY_IDS)
    free_tokens = allocator.available_size()
    assert free_tokens == 2 * PAGE_SIZE
    long_row = long_slot.kv.req_pool_idx
    long_kv_indices = scheduler.req_to_token_pool.req_to_token[
        long_row, : len(LONG_HISTORY_IDS)
    ].clone()

    # The long unit needs both free pages, the short unit fits in the page it holds, so the bridge passes both.
    refused = enqueue_unit(scheduler, "long", "long-1", [1, 2, 3, 4], free_tokens - 4)
    admitted = enqueue_unit(scheduler, "short", "short-1", [5], 2)
    assert scheduler.outbox.empty()
    assert list(scheduler.waiting_queue) == [refused.req, admitted.req]

    assert scheduler.get_next_batch_to_run() is None

    error = scheduler.outbox.get_nowait()
    assert (error.request_id, error.type) == ("long-1", "error")
    assert str(error.data).startswith("session_capacity_exhausted:")
    assert list(scheduler.waiting_queue) == [admitted.req]
    assert "long-1" not in bridge.units_by_request_id
    assert bridge.sessions["long"].unit is None
    assert not refused.req.kv.holds_kv, "the ended unit drops its borrow"
    assert (
        scheduler.tree_cache.session.slots["long"] is long_slot
    ), "the session keeps its KV until it closes"
    assert long_slot.kv.req_pool_idx == long_row
    assert long_slot.kv.kv_committed_len == len(LONG_HISTORY_IDS)
    assert torch.equal(
        scheduler.req_to_token_pool.req_to_token[long_row, : len(LONG_HISTORY_IDS)],
        long_kv_indices,
    )
    assert allocator.available_size() == free_tokens

    batch = scheduler.get_next_batch_to_run()

    assert batch is not None and batch.reqs == [admitted.req]
    assert not scheduler.waiting_queue
    assert scheduler.outbox.empty()

    bridge.close_session(bridge.sessions["long"])

    assert "long" not in scheduler.tree_cache.session.slots
    assert allocator.available_size() == free_tokens + PAGE_SIZE


def test_retry_clears_kv_refusal_when_a_later_session_is_admitted(
    scheduler: OmniScheduler,
) -> None:
    """A bypassed unit must not retain a refusal mark after another unit runs."""
    bridge = scheduler.session_bridge
    long_slot = open_session_with_history(scheduler, "long", LONG_HISTORY_IDS)
    open_session_with_history(scheduler, "short", SHORT_HISTORY_IDS)
    free_tokens = scheduler.token_to_kv_pool_allocator.available_size()
    blocked = enqueue_unit(scheduler, "long", "long-1", [1, 2, 3, 4], free_tokens - 4)
    admitted = enqueue_unit(scheduler, "short", "short-1", [5], 2)

    batch = scheduler.get_next_batch_to_run()

    assert batch is not None and batch.reqs == [admitted.req]
    assert scheduler.waiting_queue == [blocked.req]
    assert not blocked.kv_admission_refused
    assert bridge.units_by_request_id["long-1"].session_request is blocked.req
    assert scheduler.tree_cache.session.slots["long"] is long_slot
    assert scheduler.outbox.empty()


def test_a_kv_refusal_does_not_carry_over_to_the_sessions_next_unit(
    scheduler: OmniScheduler,
) -> None:
    bridge = scheduler.session_bridge
    allocator = scheduler.token_to_kv_pool_allocator
    long_slot = open_session_with_history(scheduler, "long", LONG_HISTORY_IDS)
    open_session_with_history(scheduler, "short", SHORT_HISTORY_IDS)
    free_tokens = allocator.available_size()
    refused = enqueue_unit(scheduler, "long", "long-1", [1, 2, 3, 4], free_tokens - 4)

    assert scheduler.get_next_batch_to_run() is None

    assert scheduler.outbox.get_nowait().request_id == "long-1"
    assert refused.kv_admission_refused
    assert not scheduler.waiting_queue, "the pass that marks a unit ends it"

    bridge.close_session(bridge.sessions["short"])
    assert allocator.available_size() == free_tokens + PAGE_SIZE
    # The retry fits only in the three pages free once the short session closed.
    retry = enqueue_unit(scheduler, "long", "long-2", [1, 2, 3, 4], 20)

    batch = scheduler.get_next_batch_to_run()

    assert batch is not None and batch.reqs == [retry.req]
    assert scheduler.outbox.empty(), "the earlier refusal does not end the retry"
    assert not retry.kv_admission_refused
    assert retry.req.kv is long_slot.kv, "the retry runs on the session's KV"
