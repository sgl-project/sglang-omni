# SPDX-License-Identifier: Apache-2.0
"""Shared unit-test fakes for Prefill-Decode disaggregation."""

from __future__ import annotations

import asyncio
import queue
import threading
from array import array
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.comm.engine import CommEngine
from sglang_omni.comm.kv_transfer import (
    KVBufferRegion,
    KVPageDestination,
    KVPageTransfer,
    KVPool,
)
from sglang_omni.comm.router import CommRouter
from sglang_omni.proto import (
    KVBufferSpec,
    KVPoolLayout,
    KVTransferPrepareMessage,
    OmniRequest,
    StagePayload,
)
from sglang_omni.scheduling.pd_scheduler import (
    DEFAULT_MAX_IN_FLIGHT_HANDOFFS,
    OmniDecodeScheduler,
    OmniPrefillScheduler,
)
from sglang_omni.scheduling.pd_utils import (
    DecodeContinuation,
    DecodeKVReceiver,
    continuation_from_req,
    req_from_continuation,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from tests.unit_test.fixtures.pipeline_fakes import FakeOp, FakeRelay


class PagedRelay(FakeRelay):
    def __init__(self, *, tp_rank: int = 0) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.put_ops: list[FakeOp] = []
        self.get_calls: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
        self.received_source_tp_ranks: list[int] = []

    def register_kv_pool(self, pool: KVPool) -> None:
        if pool.pool_id:
            return

    def prepare_kv_destination(self, pool_id: str) -> dict[str, object]:
        return {"fake_kv": {"pool_id": pool_id}}

    async def put_kv_pages(
        self,
        *,
        source_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_ref: dict[str, object],
        transfer_id: str | None = None,
    ) -> FakeOp:
        assert source_pool_id
        assert destination_ref is not None
        assert transfer_id is None or isinstance(transfer_id, str)
        op = FakeOp(
            {
                "transfer_info": {"size": len(source_page_indices)},
                "fake_kv": True,
                "key": "kv-put",
                "source_tp_rank": self.tp_rank,
            },
            self.log,
        )
        self.put_ops.append(op)
        return op

    async def get_kv_pages(
        self,
        metadata: dict[str, object],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str,
        transfer_id: str | None = None,
    ) -> FakeOp:
        assert metadata["fake_kv"] is True
        assert transfer_id is None or isinstance(transfer_id, str)
        self.received_source_tp_ranks.append(int(metadata["source_tp_rank"]))
        self.get_calls.append(
            (destination_pool_id, source_page_indices, destination_page_indices)
        )
        return FakeOp(
            {"transfer_info": {"size": 0}, "key": f"{request_id}:get"},
            self.log,
        )

    async def put_async(self, *args: object, **kwargs: object) -> FakeOp:
        raise AssertionError(
            f"paged KV transfer must not use staging put_async ({args}, {kwargs})"
        )


class AsyncKVReceiver:
    def __init__(self, page_indices: tuple[int, ...]) -> None:
        self.page_indices = page_indices
        self.committed: list[str] = []
        self.aborted: list[str] = []
        self.aborted_destinations: list[KVPageDestination | None] = []
        self.reserve_timeouts: list[float] = []

    async def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_s: float,
    ) -> KVPageDestination:
        self.reserve_timeouts.append(timeout_s)
        return KVPageDestination(request.target_pool_id, self.page_indices)

    def commit(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination,
    ) -> None:
        assert destination.pool_id
        self.committed.append(request.request_id)

    def abort(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination | None,
        error: BaseException,
    ) -> None:
        assert error is not None
        self.aborted.append(request.request_id)
        self.aborted_destinations.append(destination)


class FailingAsyncKVReceiver(AsyncKVReceiver):
    async def reserve(
        self,
        request: KVTransferPrepareMessage,
        *,
        timeout_s: float,
    ) -> KVPageDestination:
        self.reserve_timeouts.append(timeout_s)
        raise RuntimeError(f"rank-local reserve failed for {request.request_id}")


class BlockingOp(FakeOp):
    def __init__(self, request_id: str, started: asyncio.Queue[str]) -> None:
        super().__init__({"transfer_info": {"size": 0}, "key": "blocking-get"})
        self.request_id = request_id
        self.started = started

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        assert timeout > 0
        self.started.put_nowait(self.request_id)
        await asyncio.Future()


class BlockingPagedRelay(PagedRelay):
    def __init__(self) -> None:
        super().__init__()
        self.copy_started: asyncio.Queue[str] = asyncio.Queue()

    async def get_kv_pages(
        self,
        metadata: dict[str, object],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str,
        transfer_id: str | None = None,
    ) -> FakeOp:
        assert metadata is not None
        assert transfer_id is None or isinstance(transfer_id, str)
        self.get_calls.append(
            (destination_pool_id, source_page_indices, destination_page_indices)
        )
        return BlockingOp(request_id, self.copy_started)


def make_pool(pool_id: str, *, buffer_name: str = "layer.0.kv") -> KVPool:
    tensor = torch.zeros((16, 4), dtype=torch.uint8)
    return KVPool(
        pool_id=pool_id,
        layout_id="NHD",
        page_size=1,
        buffers=(KVBufferRegion(buffer_name, tensor, bytes_per_page=4),),
    )


def kv_endpoints(tp_size: int) -> dict[str, tuple[str, ...]]:
    namespace = uuid4().hex
    return {
        stage_name: tuple(
            f"inproc://{namespace}-{stage_name}-rank{tp_rank}"
            for tp_rank in range(tp_size)
        )
        for stage_name in ("source", "destination")
    }


def make_comm_engine(
    stage_name: str,
    relay: PagedRelay,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    rank_endpoints: dict[str, tuple[str, ...]] | None = None,
    ack_timeout_s: float = 1.0,
    prealloc_timeout_s: float = 5.0,
) -> CommEngine:
    return CommEngine(
        CommRouter(
            stage_name=stage_name,
            gpu_id=0,
            same_process_targets=set(),
            gpu_stage_names={"source", "destination"},
            injected_relay=relay,
            comm_config={
                "ack_timeout_s": ack_timeout_s,
                "prealloc_timeout_s": prealloc_timeout_s,
            },
        ),
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=rank_endpoints,
    )


async def start_kv_pair(
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    relay: PagedRelay | None = None,
    endpoints: dict[str, tuple[str, ...]] | None = None,
    ack_timeout_s: float = 1.0,
    prealloc_timeout_s: float = 5.0,
) -> tuple[PagedRelay, CommEngine, CommEngine]:
    relay = relay or PagedRelay(tp_rank=tp_rank)
    endpoints = endpoints or kv_endpoints(tp_size)
    source = make_comm_engine(
        "source",
        relay,
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=endpoints,
        ack_timeout_s=ack_timeout_s,
        prealloc_timeout_s=prealloc_timeout_s,
    )
    destination = make_comm_engine(
        "destination",
        relay,
        tp_rank=tp_rank,
        tp_size=tp_size,
        rank_endpoints=endpoints,
        ack_timeout_s=ack_timeout_s,
        prealloc_timeout_s=prealloc_timeout_s,
    )
    await source.start()
    await destination.start()
    return relay, source, destination


class ReqPool:
    def __init__(self, capacity: int = 4, *, max_context_len: int = 32) -> None:
        self.capacity = capacity
        self.max_context_len = max_context_len
        self.req_to_token = torch.zeros(
            (max(capacity, 1), max_context_len), dtype=torch.int64
        )
        self.active: dict[int, Req] = {}

    @property
    def size(self) -> int:
        return self.capacity

    def available_size(self) -> int:
        return max(0, self.capacity - len(self.active))

    def alloc(self, reqs: list[Req]) -> list[int] | None:
        if len(self.active) + len(reqs) > self.capacity:
            return None
        indices: list[int] = []
        for req in reqs:
            index = next(i for i in range(self.capacity) if i not in self.active)
            req.kv.req_pool_idx = index
            self.active[index] = req
            indices.append(index)
        return indices

    def write(self, key: object, value: torch.Tensor) -> None:
        self.req_to_token[key] = value

    def free(self, req: Req) -> None:
        assert req.kv.req_pool_idx is not None
        self.active.pop(req.kv.req_pool_idx, None)
        req.kv.req_pool_idx = None


class KVAllocator:
    def __init__(self, capacity: int = 32, *, start_slot: int = 1) -> None:
        self.size = capacity
        self.free_slots: deque[int] = deque(range(start_slot, start_slot + capacity))
        self.freed: list[torch.Tensor] = []

    def available_size(self) -> int:
        return len(self.free_slots)

    def alloc(self, count: int) -> torch.Tensor | None:
        if count > len(self.free_slots):
            return None
        chosen = [self.free_slots.popleft() for _ in range(count)]
        return torch.tensor(chosen, dtype=torch.int64)

    def free(self, slots: torch.Tensor) -> None:
        self.freed.append(slots)
        for slot in slots.tolist():
            self.free_slots.append(int(slot))


class FakeTreeCache:
    def __init__(
        self,
        allocator: KVAllocator,
        *,
        evictable_tokens: int = 0,
    ) -> None:
        self.allocator = allocator
        self.evictable_tokens = evictable_tokens
        self.evict_calls: list[int] = []
        self.next_evicted_slot = 1000

    def evictable_size(self) -> int:
        return self.evictable_tokens

    def evict(self, params: object) -> None:
        requested = int(getattr(params, "num_tokens", 0))
        self.evict_calls.append(requested)
        reclaimed = min(requested, self.evictable_tokens)
        self.evictable_tokens -= reclaimed
        if reclaimed > 0:
            new_slots = torch.arange(
                self.next_evicted_slot,
                self.next_evicted_slot + reclaimed,
                dtype=torch.int64,
            )
            self.next_evicted_slot += reclaimed
            self.allocator.free(new_slots)


class FakeRunningBatch:
    def __init__(self, reqs: list[Req] | None = None) -> None:
        self.reqs: list[Req] = list(reqs or [])
        self.batch_is_full = False
        self.filter_calls = 0

    def is_empty(self) -> bool:
        return not self.reqs

    def filter_batch(self) -> None:
        self.filter_calls += 1
        self.reqs = [req for req in self.reqs if not req.finished()]


def prefill_req(
    *,
    rid: str = "request-1",
    prompt_ids: tuple[int, ...] = (10, 11, 12),
    max_new_tokens: int = 16,
    custom_params: dict[str, object] | None = None,
    return_hidden_states: bool | str = False,
    unpadded_ids: tuple[int, ...] | None = None,
) -> Req:
    sampling = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        stop_token_ids={2},
        sampling_seed=17,
        custom_params=custom_params,
    )
    sampling.normalize(None)
    origin_input_ids = array("q", prompt_ids)
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=origin_input_ids,
        origin_input_ids_unpadded=(
            array("q", unpadded_ids) if unpadded_ids is not None else None
        ),
        sampling_params=sampling,
        vocab_size=128,
        eos_token_ids={2},
        return_hidden_states=return_hidden_states,
    )
    req.output_ids.append(42)
    payload = StagePayload(
        request_id=req.rid,
        request=OmniRequest(inputs=None, params={"stream": True}),
        data={"prompt": list(prompt_ids)},
    )
    req.omni_data = SGLangARRequestData(
        input_ids=torch.tensor(list(prompt_ids)),
        output_ids=req.output_ids,
        req=req,
        stage_payload=payload,
    )
    return req


def state_builder(req: Req) -> tuple[dict[str, object], None, list[int]]:
    return req.omni_data.stage_payload.to_dict(), None, list(req.origin_input_ids)


def make_continuation(
    *,
    req: Req | None = None,
    transfer_id: str = "transfer-1",
) -> DecodeContinuation:
    return continuation_from_req(req or prefill_req(), transfer_id, state_builder)


def make_slots(values: tuple[int, ...] = (7, 8, 9)) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int64)


def make_message(
    *,
    request_id: str = "request-1",
    transfer_id: str = "transfer-1",
    prompt_ids: tuple[int, ...] = (10, 11, 12),
    max_new_tokens: int = 16,
    source_page_indices: tuple[int, ...] | None = None,
    **metadata: object,
) -> KVTransferPrepareMessage:
    req = prefill_req(
        rid=request_id,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
    )
    continuation = replace(
        make_continuation(req=req, transfer_id=transfer_id),
        transfer_id=transfer_id,
    )
    pages = (
        source_page_indices
        if source_page_indices is not None
        else tuple(range(1, len(prompt_ids) + 1))
    )
    return KVTransferPrepareMessage(
        request_id=continuation.request_id,
        transfer_id=continuation.transfer_id,
        from_stage="prefill",
        to_stage="decode",
        source_pool_id="prefill:kv",
        target_pool_id="decode:kv",
        source_page_indices=pages,
        source_layout=KVPoolLayout("test", 1, (KVBufferSpec("kv", 4),)),
        metadata={"decode_continuation": continuation.encode(), **metadata},
    )


def make_transfer(request_id: str = "request-1", **updates: object) -> KVPageTransfer:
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


def rebuilt_req(
    source: Req,
    *,
    req_to_token_pool: ReqPool | None = None,
) -> Req:
    continuation = DecodeContinuation.decode(
        continuation_from_req(source, "transfer-1", state_builder).encode()
    )
    seq_len = len(continuation.origin_input_ids)
    slots = torch.arange(7, 7 + seq_len, dtype=torch.int64)
    return req_from_continuation(
        continuation,
        slots,
        req_to_token_pool=req_to_token_pool or ReqPool(),
        state_restorer=lambda req, data, resume: setattr(req, "tokenizer", None),
    )


def make_prefill_scheduler(
    *,
    max_in_flight_handoffs: int = DEFAULT_MAX_IN_FLIGHT_HANDOFFS,
    request_finished_callback: object = None,
) -> OmniPrefillScheduler:
    scheduler = object.__new__(OmniPrefillScheduler)
    scheduler.pd_events = queue.SimpleQueue()
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.is_entry_rank = True
    scheduler.scheduler_thread_id = None
    scheduler.shutdown_lock = threading.Lock()
    scheduler.stop_requested = False
    scheduler.running = False
    scheduler._engine_paused = False  # noqa: leading-underscore
    scheduler.pd_stage_name = "prefill"
    scheduler.pd_partner_stage = "decode"
    scheduler.pd_state_builder = state_builder
    scheduler.max_in_flight_handoffs = max_in_flight_handoffs
    scheduler.pd_handoff_seq = 0
    scheduler.pd_in_flight = {}
    scheduler.pd_pool_id = "prefill:kv"
    scheduler.chunked_req = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.running_batch = FakeRunningBatch()
    scheduler.waiting_queue = []
    scheduler.enable_overlap = False
    scheduler.tp_size = 1
    scheduler.decode_batch_states = None
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.result_queue = deque()
    scheduler.pending_request_builds = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.early_request_builds = False
    scheduler.early_request_build_futures = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.req_to_token_pool = ReqPool()
    scheduler.request_finished_callback = request_finished_callback
    scheduler.abort_callback = Mock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.session_bridge = None
    scheduler.release_request_kv_cache = Mock()
    return scheduler


def make_decode_scheduler(
    *,
    kv_capacity: int = 32,
    req_capacity: int = 4,
    max_context_len: int = 32,
    num_reserved_decode_tokens: int = 4,
    evictable_tokens: int = 0,
    start_slot: int = 1,
) -> OmniDecodeScheduler:
    scheduler = object.__new__(OmniDecodeScheduler)
    scheduler.pd_events = queue.SimpleQueue()
    scheduler.inbox = queue.Queue()
    scheduler.outbox = queue.Queue()
    scheduler.is_entry_rank = True
    scheduler.scheduler_thread_id = None
    scheduler.shutdown_lock = threading.Lock()
    scheduler.stop_requested = False
    scheduler.running = False
    scheduler._engine_paused = False  # noqa: leading-underscore
    scheduler.pd_stage_name = "decode"
    scheduler.pd_state_restorer = lambda *args: None
    scheduler.emit_transferred_token = False
    scheduler.pd_prealloc_queue = {}
    scheduler.pd_inflight_transfers = {}
    scheduler.pd_finished_transfers = {}
    scheduler.pd_closed = False
    scheduler.aborted_request_ids = set()
    scheduler.req_to_token_pool = ReqPool(
        capacity=req_capacity, max_context_len=max_context_len
    )
    scheduler.token_to_kv_pool_allocator = KVAllocator(
        capacity=kv_capacity, start_slot=start_slot
    )
    scheduler.tree_cache = FakeTreeCache(
        scheduler.token_to_kv_pool_allocator,
        evictable_tokens=evictable_tokens,
    )
    scheduler.server_args = SimpleNamespace(
        num_reserved_decode_tokens=num_reserved_decode_tokens,
        disable_radix_cache=True,
    )
    scheduler.waiting_queue = []
    scheduler.chunked_req = None
    scheduler.cur_batch = None
    scheduler.last_batch = None
    scheduler.running_batch = FakeRunningBatch()
    scheduler.enable_overlap = False
    scheduler.tp_size = 1
    scheduler.decode_batch_states = None
    scheduler.previous_pending_decode = None
    scheduler.async_pending = None
    scheduler.result_queue = deque()
    scheduler.pending_request_builds = {}
    scheduler.backlogged_request_build_payloads = deque()
    scheduler.early_request_builds = False
    scheduler.early_request_build_futures = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.decode_offload_manager = None
    scheduler.request_finished_callback = None
    scheduler.abort_callback = Mock()
    scheduler.request_admission_lock = threading.RLock()
    scheduler.pending_request_admissions = {}
    scheduler.completed_request_ids = {}
    scheduler.pending_stream_ingress = {}
    scheduler.first_emit_done = set()
    scheduler.prefill_start_done = set()
    scheduler.prefill_end_done = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.session_bridge = None
    scheduler.pd_receiver = DecodeKVReceiver(
        pool_id="decode:kv",
        resume_schema="test-v1",
        event_sink=scheduler,
    )

    def release_fake_kv(req: Req) -> None:
        if req.kv.req_pool_idx is None:
            return
        seq_len = len(req.origin_input_ids)
        slots = scheduler.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :seq_len
        ].clone()
        scheduler.req_to_token_pool.free(req)
        scheduler.token_to_kv_pool_allocator.free(slots)

    scheduler.release_request_kv_cache = release_fake_kv
    return scheduler
