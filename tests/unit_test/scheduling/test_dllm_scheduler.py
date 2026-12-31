# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import queue
import threading
import weakref
from array import array
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.req_types import BaseFinishReason
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.tree_slots import tree_slots_of

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.scheduling import dllm_scheduler as dllm_scheduler_module
from sglang_omni.scheduling.dllm_scheduler import DllmScheduler
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.sglang_backend.request_data import DllmRequest


class ReqDouble:
    _uncond_input_ids: list[int] | None = (
        None  # noqa: leading-underscore  # DLLM protocol
    )

    def __init__(self, *, rid: str = "req", block_size: int = 4) -> None:
        self.rid = rid
        self.dllm_incomplete_ids = array("q")
        self.dllm_algo_state = None
        self.origin_input_ids = array("q", [1, 2])
        self.full_untruncated_fill_ids = self.origin_input_ids + array(
            "q", [-1] * block_size
        )
        self.extend_end = len(self.full_untruncated_fill_ids)
        self.output_ids: list[int] = []
        self.output_ids_through_stop: list[int] = self.output_ids
        self.finished_reason = None
        self.kv = ReqKvInfo(req_pool_idx=3)
        self.accepted_lengths: list[int] = []
        self.is_finished = False

    @property
    def seqlen(self) -> int:
        return len(self.origin_input_ids) + len(self.output_ids)

    def update_finish_state(self, *, new_accepted_len: int = 1) -> None:
        self.accepted_lengths.append(new_accepted_len)

    def finished(self) -> bool:
        return self.is_finished or self.finished_reason is not None

    def finish_outside_step(self, reason: BaseFinishReason) -> None:
        self.finished_reason = reason


def make_scheduler(
    *, fdfo: bool, block_size: int = 4, context_len: int = 4096
) -> DllmScheduler:
    scheduler = object.__new__(DllmScheduler)
    scheduler.dllm_config = SimpleNamespace(
        first_done_first_out_mode=fdfo,
        block_size=block_size,
    )
    scheduler.model_config = SimpleNamespace(context_len=context_len)
    scheduler.rid_to_req_data = {}
    scheduler.abort_lock = threading.Lock()
    scheduler.aborted_request_ids = set()
    scheduler.inbox = queue.Queue()
    scheduler.tp_rank = 0
    scheduler.tp_size = 1
    scheduler.running = True
    scheduler.waiting_queue = []
    scheduler.cond_to_unconds = {}
    scheduler.uncond_to_cond = {}
    scheduler.uncond_rids = set()
    scheduler.orphaned_uncond_rids = set()
    scheduler.result_adapter = lambda value: value
    scheduler.outbox = SimpleNamespace(put=lambda value: None)
    return scheduler


@pytest.mark.parametrize("tp_rank,expected_errors", [(0, 1), (1, 0)])
def test_tp_request_rejection_is_reported_by_leader_only(
    tp_rank: int, expected_errors: int
) -> None:
    errors: list[object] = []
    scheduler = make_scheduler(fdfo=False)
    scheduler.tp_size = 2
    scheduler.tp_rank = tp_rank
    scheduler.outbox = SimpleNamespace(put=errors.append)
    scheduler.cond_to_unconds = {"request": []}

    scheduler.reject_waiting_request_group("request", "request group is too large")

    assert len(errors) == expected_errors


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_dllm_scheduler_owns_tp_work_broadcast(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, tp_rank: int
) -> None:
    monkeypatch.setattr(
        dllm_scheduler_module, "get_parallel", lambda: SimpleNamespace(tp_size=tp_size)
    )
    scheduler = DllmScheduler(
        tp_worker=SimpleNamespace(tp_rank=tp_rank),
        tree_cache=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        server_args=None,
        model_config=None,
        dllm_config=SimpleNamespace(block_size=128),
        request_builder=lambda payload: payload,
        result_adapter=lambda result: result,
    )

    assert scheduler.tp_rank == tp_rank
    assert scheduler.tp_size == tp_size
    assert scheduler.requires_tp_work_fanout is False


def test_stop_before_start_prevents_scheduling() -> None:
    """A delayed scheduler thread started processing work after stage shutdown."""
    scheduler = make_scheduler(fdfo=False)
    scheduler.staging_queue = []
    scheduler.schedule_next_batch = lambda: pytest.fail("scheduled after stop")
    scheduler.stop()
    scheduler.start()


def test_model_worker_fdfo_forwards_carried_states_and_all_result_fields() -> None:
    carried_states = [{"round": 1}, None]
    next_states = [{"round": 2}, None]
    calls = []

    class Algorithm:
        fdfo = True

        def run(self, model_runner, forward_batch, algo_states):
            calls.append((model_runner, forward_batch, algo_states))
            return (
                "logits",
                [[10, 11, 12, 13], [20, 21, 22, 23]],
                [0, 4],
                next_states,
                True,
            )

    worker = object.__new__(ModelWorker)
    worker.dllm_algorithm = Algorithm()
    worker.model_runner = object()
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(dllm_algo_state=carried_states[0]),
            SimpleNamespace(dllm_algo_state=carried_states[1]),
        ]
    )

    result = ModelWorker.forward_batch_generation(
        worker,
        "forward-batch",
        batch=batch,
    )

    assert calls == [(worker.model_runner, "forward-batch", carried_states)]
    assert result.next_token_ids == [
        [10, 11, 12, 13],
        [20, 21, 22, 23],
    ]
    assert result.accept_length_per_req_cpu == [0, 4]
    assert result.dllm_algo_state == next_states
    assert result.can_run_cuda_graph is True


def test_model_worker_sync_dllm_accepts_five_field_result() -> None:
    class Algorithm:
        fdfo = False

        def run(self, model_runner, forward_batch, algo_states):
            assert algo_states is None
            return ("logits", [[10, 11]], None, None, False)

    worker = object.__new__(ModelWorker)
    worker.dllm_algorithm = Algorithm()
    worker.model_runner = object()

    result = ModelWorker.forward_batch_generation(worker, "forward-batch")

    assert result.logits_output == "logits"
    assert result.next_token_ids == [[10, 11]]
    assert result.accept_length_per_req_cpu is None
    assert result.dllm_algo_state is None
    assert result.can_run_cuda_graph is False


def test_dllm_scheduler_event_loop_passes_schedule_batch_to_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = object.__new__(DllmScheduler)
    batch = SimpleNamespace(output_ids=None, reqs=[])
    forward_batch = SimpleNamespace()
    forwarded = []

    scheduler.running = True
    scheduler.drain_and_purge = lambda: scheduler.running
    scheduler.schedule_next_batch = lambda: batch
    scheduler.apply_results = lambda *_: None
    scheduler.apply_cfg_padding_metadata = lambda *_: None

    def stop_after_step(_batch) -> None:
        scheduler.running = False

    scheduler.post_step = stop_after_step
    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(device="cpu"),
        forward_batch_generation=lambda forward_batch, *, batch: (
            forwarded.append((forward_batch, batch))
            or SimpleNamespace(next_token_ids=[])
        ),
    )
    monkeypatch.setattr(
        dllm_scheduler_module,
        "resolve_deferred_prefill_inputs",
        lambda *_: None,
    )
    monkeypatch.setattr(
        dllm_scheduler_module,
        "DllmForwardBatch",
        SimpleNamespace(init_new=lambda *args, **kwargs: forward_batch),
    )

    scheduler._event_loop()  # noqa: leading-underscore  # production name

    assert forwarded == [(forward_batch, batch)]
    assert forward_batch.reqs == []


def test_fdfo_unresolved_block_carries_tokens_state_and_resident_kv() -> None:
    scheduler = make_scheduler(fdfo=True)
    req = ReqDouble()
    scheduler.staging_queue = [req]
    cache_calls = []
    free_calls = []
    scheduler.tree_cache = SimpleNamespace(
        checkpoint=lambda *args, **kwargs: cache_calls.append((args, kwargs))
    )
    scheduler.req_to_token_pool = SimpleNamespace(
        free=lambda value: free_calls.append(value)
    )
    batch = SimpleNamespace(
        reqs=[req],
        filter_batch=lambda **kwargs: None,
    )
    state = {"round": 2}
    result = SimpleNamespace(
        next_token_ids=[[10, 11, 12, 13]],
        accept_length_per_req_cpu=[0],
        dllm_algo_state=[state],
    )

    scheduler.apply_results(batch, result)
    scheduler.post_step(batch)

    assert req.dllm_incomplete_ids == array("q", [10, 11, 12, 13])
    assert req.dllm_algo_state is state
    assert req.output_ids == []
    assert req.accepted_lengths == []
    assert scheduler.staging_queue == [req]
    assert cache_calls == []
    assert free_calls == []
    assert req.kv.req_pool_idx == 3


def test_fdfo_resolved_block_commits_fill_ids_and_output_tokens() -> None:
    scheduler = make_scheduler(fdfo=True)
    req = ReqDouble()
    req.dllm_incomplete_ids = array("q", [7, 8, 9, 10])
    req.dllm_algo_state = {"round": 1}
    batch = SimpleNamespace(reqs=[req])
    result = SimpleNamespace(
        next_token_ids=[[10, 11, 12, 13]],
        accept_length_per_req_cpu=[4],
        dllm_algo_state=[None],
    )

    scheduler.apply_results(batch, result)

    assert req.dllm_incomplete_ids == array("q")
    assert req.dllm_algo_state is None
    assert req.full_untruncated_fill_ids == array("q", [1, 2, 10, 11, 12, 13])
    assert req.output_ids == [10, 11, 12, 13]
    assert req.accepted_lengths == [4]


@pytest.mark.parametrize(
    ("context_len", "finish_reason"),
    [(9, "length"), (10, None)],
)
def test_block_that_cannot_be_followed_inside_the_context_finishes_by_length(
    context_len: int, finish_reason: str | None
) -> None:
    scheduler = make_scheduler(fdfo=False, context_len=context_len)
    req = ReqDouble()
    req_data = SimpleNamespace(output_ids=None, finish_reason=None)
    scheduler.rid_to_req_data = {req.rid: req_data}
    batch = SimpleNamespace(reqs=[req])
    result = SimpleNamespace(
        next_token_ids=[[10, 11, 12, 13]],
        accept_length_per_req_cpu=None,
        dllm_algo_state=None,
    )

    scheduler.apply_results(batch, result)

    assert req.finished() is (finish_reason is not None)
    assert req_data.finish_reason == finish_reason


def test_sync_dllm_result_commits_generated_suffix() -> None:
    scheduler = make_scheduler(fdfo=False)
    req = ReqDouble()
    batch = SimpleNamespace(reqs=[req])
    result = SimpleNamespace(
        next_token_ids=[[10, 11]],
        accept_length_per_req_cpu=None,
        dllm_algo_state=None,
    )

    scheduler.apply_results(batch, result)

    assert req.full_untruncated_fill_ids == array("q", [1, 2, -1, -1, 10, 11])
    assert req.output_ids == [10, 11]
    assert req.accepted_lengths == [2]


def test_request_that_fails_to_build_gets_an_error_and_the_next_is_queued() -> None:
    scheduler = make_scheduler(fdfo=False)
    scheduler.abort_lock = threading.Lock()
    scheduler.aborted_request_ids = set()
    scheduler.waiting_queue = []
    scheduler.staging_queue = []
    scheduler.inbox = queue.Queue()
    outbox = []
    scheduler.outbox = SimpleNamespace(put=outbox.append)
    build_error = ValueError("temperature must be a non-negative finite number")

    def request_builder(payload: str) -> SimpleNamespace:
        if payload == "bad":
            raise build_error
        else:
            return SimpleNamespace(req=ReqDouble(rid="good"))

    scheduler.request_builder = request_builder
    for request_id in ("bad", "good"):
        scheduler.inbox.put(
            IncomingMessage(request_id=request_id, type="new_request", data=request_id)
        )

    scheduler.drain_and_purge()

    assert [(m.request_id, m.type, m.data) for m in outbox] == [
        ("bad", "error", build_error)
    ]
    assert [req.rid for req in scheduler.waiting_queue] == ["good"]


@pytest.fixture
def chunked_scheduler() -> DllmScheduler:
    return make_chunked_scheduler(512)


def make_chunked_scheduler(pool_tokens: int) -> DllmScheduler:
    scheduler = make_scheduler(fdfo=False, block_size=32)
    scheduler.dllm_config = DllmConfig(
        algorithm="LowConfidence",
        algorithm_config={},
        block_size=32,
        mask_id=9,
        max_running_requests=2,
    )
    scheduler.req_to_token_pool = ReqToTokenPool(2, 256, "cpu", False)
    scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
        pool_tokens, torch.float32, "cpu", None, False
    )
    scheduler.tree_cache = UnifiedRadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
            page_size=1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    scheduler.chunked_prefill_size = 32
    scheduler.model_config = None
    scheduler.staging_queue = []
    for rid in ("cond", "uncond"):
        params = SamplingParams(max_new_tokens=32, temperature=0.0)
        params.normalize(None)
        scheduler.waiting_queue.append(
            DllmRequest(
                rid,
                "",
                array("q", [1] * 128),
                params,
                dllm_config=scheduler.dllm_config,
            )
        )
    return scheduler


def test_unschedulable_single_request_does_not_block_the_queue() -> None:
    """A single request too large for an empty pool used to block all later requests."""
    # note (shichangs): The adder needs more than the prompt, one mask block, generation reserve and one page.
    scheduler = make_chunked_scheduler(193)
    scheduler.model_config = SimpleNamespace(
        vocab_size=256, token_id_vocab_size=256, is_encoder_decoder=False
    )
    oversized, fitting = scheduler.waiting_queue
    fitting.sampling_params.max_new_tokens -= 1
    scheduler.outbox = queue.Queue()
    allocator = scheduler.token_to_kv_pool_allocator
    with get_context().override_server_args(page_size=1, max_prefill_tokens=64):
        assert scheduler.schedule_next_batch() is None
        error = scheduler.outbox.get_nowait()
        assert (error.request_id, error.type) == (oversized.rid, "error")
        assert "KV cache" in error.data
        occupied = allocator.alloc(1)
        assert scheduler.schedule_next_batch() is None
        assert scheduler.outbox.empty()
        allocator.free(occupied)
        batch = scheduler.schedule_next_batch()

    assert batch is not None and batch.reqs == [fitting]
    assert fitting.extend_len == scheduler.dllm_config.block_size


def test_cfg_chunked_admission_rolls_back_and_retries(
    chunked_scheduler: DllmScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = chunked_scheduler
    requests = scheduler.waiting_queue.copy()
    scheduler.cond_to_unconds = {"cond": ["uncond"]}
    scheduler.uncond_to_cond = {"uncond": "cond"}
    requests[1]._is_uncond = True  # noqa: leading-underscore  # DLLM protocol
    allocator = scheduler.token_to_kv_pool_allocator
    occupied = allocator.alloc(300)
    original_spans = [(req.prefix_len, req.extend_end) for req in requests]
    monkeypatch.setattr(
        dllm_scheduler_module,
        "ScheduleBatch",
        SimpleNamespace(
            init_new=lambda **kwargs: SimpleNamespace(
                reqs=kwargs["reqs"], prepare_for_extend=lambda: None
            )
        ),
    )
    with get_context().override_server_args(page_size=1, max_prefill_tokens=64):
        assert scheduler.schedule_next_batch() is None
        assert scheduler.waiting_queue == requests
        assert [(req.prefix_len, req.extend_end) for req in requests] == original_spans
        allocator.free(occupied)
        batch = scheduler.schedule_next_batch()

    assert batch.reqs == requests
    assert all(req.extend_len == 32 for req in batch.reqs)


def test_dllm_releases_finished_step_before_idle(
    chunked_scheduler: DllmScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed steps kept tensors alive during offload and requests alive while idle."""
    scheduler = chunked_scheduler
    scheduler.model_config = SimpleNamespace(
        vocab_size=256, token_id_vocab_size=256, is_encoder_decoder=False
    )
    scheduler.waiting_queue.pop()
    request = weakref.ref(scheduler.waiting_queue[0])
    tensors: list[weakref.ReferenceType[torch.Tensor]] = []
    worker_tensors: weakref.WeakSet[torch.Tensor] = weakref.WeakSet()
    post_step = scheduler.post_step

    def generate(
        forward_batch: SimpleNamespace, *, batch: ScheduleBatch
    ) -> GenerationBatchResult:
        assert forward_batch.reqs == batch.reqs
        if batch.reqs[0].is_dllm_prefill():
            return GenerationBatchResult(next_token_ids=[])
        else:
            pass
        tokens = torch.arange(scheduler.dllm_config.block_size)
        worker_tensors.update([forward_batch.positions, tokens])
        tensors.extend([weakref.ref(forward_batch.input_ids), weakref.ref(tokens)])
        return GenerationBatchResult(next_token_ids=tokens)

    def check_handoff(batch: ScheduleBatch) -> None:
        post_step(batch)
        assert not worker_tensors

    def idle(seconds: float) -> None:
        assert len(tensors) == 2
        assert request() is None
        assert all(tensor() is None for tensor in tensors)
        scheduler.stop()

    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(device="cpu"), forward_batch_generation=generate
    )
    monkeypatch.setattr(
        dllm_scheduler_module.DllmForwardBatch,
        "init_new",
        lambda batch, *args, **kwargs: SimpleNamespace(
            input_ids=batch.input_ids, positions=torch.arange(batch.input_ids.numel())
        ),
    )
    monkeypatch.setattr(scheduler, "post_step", check_handoff)
    monkeypatch.setattr(dllm_scheduler_module, "time", SimpleNamespace(sleep=idle))
    with get_context().override_server_args(page_size=1, max_prefill_tokens=64):
        scheduler.start()


def test_dllm_staging_admission_uses_dllm_config(
    chunked_scheduler: DllmScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = chunked_scheduler
    request = scheduler.waiting_queue[0]
    scheduler.waiting_queue = [request]
    monkeypatch.setattr(
        dllm_scheduler_module,
        "ScheduleBatch",
        SimpleNamespace(
            init_new=lambda **kwargs: SimpleNamespace(
                reqs=kwargs["reqs"], prepare_for_extend=lambda: None
            )
        ),
    )

    with get_context().override_server_args(page_size=1, max_prefill_tokens=64):
        assert scheduler.schedule_next_batch() is not None
        assert scheduler.staging_queue == [request]
        batch = scheduler.schedule_next_batch()

    assert batch.reqs == [request]
    assert request.extend_len == scheduler.dllm_config.block_size


def test_abort_between_blocks_releases_cached_tokens(
    chunked_scheduler: DllmScheduler,
) -> None:
    scheduler = chunked_scheduler
    req = scheduler.waiting_queue.pop(0)
    scheduler.waiting_queue.clear()
    scheduler.staging_queue = [req]
    pool = scheduler.req_to_token_pool
    allocator = scheduler.token_to_kv_pool_allocator
    pool.alloc([req])
    req.kv.kv_allocated_len = req.kv.kv_committed_len = 32
    pool.req_to_token[req.kv.req_pool_idx, :32] = allocator.alloc(32).int()
    req.extend_end = 32
    with get_context().override_server_args(page_size=1):
        scheduler.post_step(
            SimpleNamespace(reqs=[req], filter_batch=lambda **kwargs: None)
        )
        scheduler.aborted_request_ids = {req.rid}
        scheduler.drain_and_purge()

    assert scheduler.staging_queue == []
    assert allocator.available_size() == 512
    assert pool.available_size() == 2
    assert req.kv.is_kv_released


@pytest.mark.parametrize("max_new_tokens,accepted", [(128, True), (129, False)])
def test_cfg_group_must_fit_physical_kv_pool(
    chunked_scheduler: DllmScheduler, max_new_tokens: int, accepted: bool
) -> None:
    scheduler = chunked_scheduler
    request = scheduler.waiting_queue[0]
    scheduler.waiting_queue.clear()
    request.sampling_params.max_new_tokens = max_new_tokens
    request._uncond_input_ids = list(
        request.origin_input_ids
    )  # noqa: leading-underscore  # DLLM protocol
    scheduler.request_builder = lambda payload: SimpleNamespace(req=request)
    errors = []
    scheduler.outbox = SimpleNamespace(put=errors.append)
    scheduler.inbox.put(
        IncomingMessage(request_id=request.rid, type="new_request", data=None)
    )

    with get_context().override_server_args(page_size=32, max_prefill_tokens=64):
        scheduler.drain_and_purge()

    if accepted:
        assert not errors
        assert [req.rid for req in scheduler.waiting_queue] == ["cond", "cond-uncond"]
    else:
        assert len(errors) == 1
        assert errors[0].request_id == "cond" and errors[0].type == "error"
        assert "requires 576 KV tokens" in errors[0].data
        assert not scheduler.waiting_queue and not scheduler.rid_to_req_data
        assert not scheduler.cond_to_unconds and not scheduler.uncond_to_cond
    assert scheduler.token_to_kv_pool_allocator.available_size() == 512


def run_tp_abort_rank(rank: int, rendezvous: str, stop_follower_early: bool) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=15),
    )
    try:
        scheduler = make_scheduler(fdfo=False)
        scheduler.tp_rank, scheduler.tp_size = rank, 2
        scheduler.abort_lock = threading.Lock()
        scheduler.aborted_request_ids = set()
        scheduler.inbox = queue.Queue()
        group_ids = ["cond", "cond-uncond", "cond-uncond-img"]
        scheduler.staging_queue = [ReqDouble(rid=rid) for rid in group_ids]
        scheduler.cond_to_unconds = {"cond": group_ids[1:]}
        scheduler.uncond_to_cond = dict.fromkeys(group_ids[1:], "cond")
        scheduler.uncond_rids = set(group_ids[1:])
        scheduler.request_builder = lambda rid: SimpleNamespace(req=ReqDouble(rid=rid))
        released: list[str] = []
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(
                rank=rank, ranks=[0, 1], cpu_group=dist.group.WORLD
            )
        )
        scheduler.tree_cache = None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dllm_scheduler_module, "get_parallel", lambda: parallel)
            patch.setattr(
                dllm_scheduler_module,
                "release_kv_once",
                lambda req, cache: released.append(req.rid),
            )
            for step in range(3):
                if step == 0 and rank == 1:
                    scheduler.abort("cond")
                    if stop_follower_early:
                        scheduler.stop()
                elif step == 1 and rank == 0:
                    scheduler.abort("cond")
                    scheduler.inbox.put(
                        IncomingMessage("after", "new_request", "after")
                    )
                elif step == 2 and rank == 1:
                    scheduler.abort("after")
                assert scheduler.drain_and_purge()
                requests = scheduler.staging_queue or scheduler.waiting_queue
                assert [req.rid for req in requests] == (
                    group_ids if step == 0 else ["after"]
                )
                # Match a forward collective after each agreed scheduling boundary.
                value = torch.tensor([len(requests)])
                dist.all_reduce(value)
                assert value.item() == 2 * len(requests)

            if rank == 0:
                scheduler.stop()
            assert not scheduler.drain_and_purge()

        assert released == group_ids
        assert not scheduler.cond_to_unconds
        assert not scheduler.uncond_to_cond
        assert not scheduler.uncond_rids
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("stop_follower_early", [False, True])
def test_tp_abort_at_forward_boundary(
    tmp_path: Path, stop_follower_early: bool
) -> None:
    mp.spawn(
        run_tp_abort_rank,
        args=((tmp_path / "tp-rendezvous").as_uri(), stop_follower_early),
        nprocs=2,
        join=True,
    )
