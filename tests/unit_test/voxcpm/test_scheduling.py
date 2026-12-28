# SPDX-License-Identifier: Apache-2.0
"""VoxCPM admission and request isolation on CPU and CUDA."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, move
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache import allocation
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    get_schedule,
    get_server_args,
)
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.models.voxcpm_common.model_runner import VoxCPMModelRunner
from sglang_omni.models.voxcpm_common.scheduler import (
    PATCH_DURATION_SECONDS,
    PREFILL_SELECTION,
    VoxCPMScheduler,
    estimate_decode_patches,
    estimated_decode_kv_tokens,
)
from sglang_omni.models.voxcpm_common.stages import create_voxcpm_tts_engine_executor
from sglang_omni.models.voxcpm_common.state_pool import VoxCPMRequestStatePool
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig


@pytest.fixture
def runtime() -> Iterator[None]:
    # SGLang selects the Triton cache writer by platform, independently of pool devices.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (
        get_context().override_server_args(
            device=device,
            page_size=1,
            chunked_prefill_size=0,
            pp_max_micro_batch_size=8,
            disable_radix_cache=True,
            max_prefill_tokens=512,
            schedule_policy="fcfs",
        ),
        get_parallel().override(
            tp_rank=0,
            pp_rank=0,
            attn_tp_rank=0,
            attn_dp_rank=0,
            attn_cp_rank=0,
            tp_group=SimpleNamespace(first_rank=0, rank_in_group=0, cpu_group=None),
        ),
    ):
        yield


def make_scheduler(
    builder: VoxCPMEngineBuilder,
) -> OmniScheduler[VoxCPMSGLangRequestData]:
    server_args = resolved_view(get_server_args())
    device = server_args.device
    pool = MHATokenToKVPool(
        size=512,
        page_size=1,
        dtype=torch.float32,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device=device,
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=512, dtype=torch.float32, device=device, kvcache=pool, need_sort=False
    )
    requests = ReqToTokenPool(
        size=8, row_width=512, device=device, enable_memory_saver=False
    )
    cache = RadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=requests,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
        )
    )
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(0, device=device))
    model.model = SimpleNamespace(patch_size=4, feat_dim=2)
    worker = Mock(device=device, tp_rank=0, gpu_id=0, speculative_worker=None)
    worker.model_runner = SimpleNamespace(
        device=device,
        model=model,
        sampling_params_pool=SamplingParamsPool(
            num_rows=requests.req_to_token.shape[0], vocab_size=128, device=device
        ),
        max_total_num_tokens=512,
        effective_max_total_num_tokens=512,
        max_running_requests=8,
        is_hybrid_swa=False,
        attn_backend=None,
        prefill_aware_swa=False,
    )
    builder.vae = SimpleNamespace(decoder_chunk_size=1920, out_sample_rate=48000)
    builder.runner = Mock(device=device)
    builder.tokenizer = MagicMock(eos_token_id=2)
    builder.tokenizer.encode.side_effect = lambda text: [7] * len(text)
    builder.tokenizer.__len__.return_value = 128
    request_builder, result_adapter = builder.make_adapters(model)
    model_config = DenseModelConfig(context_len=512, vocab_size=128)
    model_config.is_encoder_decoder = False
    scheduler = builder.make_scheduler(
        model_worker=worker,
        tree_cache=cache,
        req_to_token_pool=requests,
        token_to_kv_pool_allocator=allocator,
        server_args=server_args,
        model_config=model_config,
        model_runner=builder.runner,
        request_builder=request_builder,
        result_adapter=result_adapter,
    )
    scheduler.running_batch.device = device
    return scheduler


@pytest.fixture
def scheduler(runtime: None) -> VoxCPMScheduler:
    scheduler = make_scheduler(
        VoxCPMEngineBuilder(variant="voxcpm2", length_aware_scheduling=True)
    )
    assert isinstance(scheduler, VoxCPMScheduler)
    return scheduler


def enqueue(
    scheduler: OmniScheduler[VoxCPMSGLangRequestData],
    request_id: str,
    text_tokens: int,
    *,
    reference: bool = False,
) -> Req:
    payload = StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs={}),
        data={
            "target_text": "a" * text_tokens,
            "generation_kwargs": {
                "min_len": 2,
                "max_new_tokens": 400,
                "streaming_prefix_len": 4,
            },
        },
    )
    if reference:
        payload.data.update(reference_audio="sample.wav", reference_mode="isolated")
    else:
        pass
    request_data = scheduler.request_builder(payload)
    scheduler.enqueue_built_request(payload, False, request_data)
    return request_data.req


def occupy_decode_capacity(scheduler: VoxCPMScheduler) -> None:
    active = enqueue(scheduler, "active", 5)
    move([active], scheduler.running_reqs)
    scheduler.running_batch.reqs = [active]
    scheduler.token_to_kv_pool_allocator.alloc(440)


@pytest.mark.parametrize("length_aware_scheduling", [False, True])
def test_scheduler_keeps_kv_on_execution_device(
    runtime: None, length_aware_scheduling: bool
) -> None:
    """A CUDA prefill cannot pass host pool pointers to the Triton cache writer."""
    scheduler = make_scheduler(
        VoxCPMEngineBuilder(
            variant="voxcpm2", length_aware_scheduling=length_aware_scheduling
        )
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert scheduler.device == scheduler.running_batch.device == device
    assert scheduler.tree_cache.device.type == device
    allocator = scheduler.token_to_kv_pool_allocator
    free_tokens = allocator.available_size()
    token_table = scheduler.req_to_token_pool.req_to_token
    keys, values = allocator.get_kvcache().get_kv_buffer(0)
    assert token_table.device.type == keys.device.type == values.device.type == device
    assert scheduler.tp_worker.model_runner.model.weight.device.type == device

    enqueue(scheduler, "first", 3)
    enqueue(scheduler, "second", 6)
    batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    assert batch.device == device
    sampling_rows = scheduler.sampling_params_pool.gather(
        batch.req_pool_indices, batch.req_pool_indices_cpu
    )
    for tensor in (
        batch.seq_lens,
        batch.orig_seq_lens,
        batch.req_pool_indices,
        batch.out_cache_loc,
        sampling_rows.temperatures,
    ):
        assert tensor.device == token_table.device
    prompt_slots = torch.cat(
        [
            token_table[request.kv.req_pool_idx, : request.extend_len]
            for request in batch.reqs
        ]
    )
    torch.testing.assert_close(prompt_slots, batch.out_cache_loc.to(token_table.dtype))

    move(batch.reqs, scheduler.running_reqs)
    for request in batch.reqs:
        request.output_ids.append(request.omni_data.continue_token_id)
    batch.input_ids = torch.tensor(
        [request.output_ids[-1] for request in batch.reqs], device=device
    )
    batch.prepare_for_decode()
    slots = token_table[batch.req_pool_indices, batch.seq_lens - 1]
    torch.testing.assert_close(slots, batch.out_cache_loc.to(slots.dtype))
    retracted, _, aborted = retract_decode(
        batch=batch, request_retirer=scheduler.request_retirer
    )
    assert len(retracted) == 1 and not aborted
    scheduler.running_batch = batch
    assert scheduler.retract_running_requests() == 1
    assert allocator.available_size() == free_tokens


def test_triton_cache_writer_receives_only_execution_device_pointers(
    scheduler: VoxCPMScheduler,
) -> None:
    """Inspect the Triton launch arguments even on hosts without a CUDA driver."""
    enqueue(scheduler, "first", 3)
    enqueue(scheduler, "second", 6)
    with (
        patch.object(allocation, "support_triton", return_value=True),
        patch.object(allocation, "write_req_to_token_pool_triton") as writer,
    ):
        batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    launch = writer.__getitem__.return_value
    launch.assert_called_once()
    *pointers, row_width = launch.call_args.args
    assert row_width == scheduler.req_to_token_pool.req_to_token.shape[1]
    assert len(pointers) == 7
    for tensor in pointers:
        assert tensor.device == batch.seq_lens.device
        assert tensor.device.type == scheduler.device


def test_aged_shortest_work_first_prioritizes_short_and_promotes_aged_long(
    scheduler: VoxCPMScheduler,
) -> None:
    aged_request = enqueue(scheduler, "aged", 20)
    scheduler.scheduling_step_count = 100
    long_request = enqueue(scheduler, "long", 12)
    short_request = enqueue(scheduler, "short", 2)
    tied_request = enqueue(scheduler, "tie", 2)
    scheduler.waiting_queue.reorder(
        [tied_request, long_request, short_request, aged_request]
    )
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run.reqs == [
        aged_request,
        short_request,
        tied_request,
        long_request,
    ]


@pytest.mark.parametrize(
    ("duration_seconds", "expected_patches"),
    [(2 * 640 / 16000, 56), (4 * 1764 / 44100, 28), (4 * 1920 / 48000, 28)],
)
def test_estimate_decode_patches_scales_across_v1_v15_v2_and_respects_bounds(
    duration_seconds: float, expected_patches: int
) -> None:
    assert estimate_decode_patches(10, 2, 70, duration_seconds) == expected_patches
    assert estimate_decode_patches(10, 62, 70, duration_seconds) == 63
    assert estimate_decode_patches(10, 62, 20, duration_seconds) == 20


@pytest.mark.parametrize(
    ("text_tokens", "duration_seconds"),
    [(-1, 0.16), (1, 0.0), (1, -0.08), (1, float("nan")), (1, float("inf"))],
)
def test_invalid_estimate_inputs_are_rejected(
    text_tokens: int, duration_seconds: float
) -> None:
    with pytest.raises(ValueError):
        estimate_decode_patches(text_tokens, 2, 100, duration_seconds)


def test_tail_runway_reserves_bounded_kv_past_initial_estimate(
    scheduler: VoxCPMScheduler,
) -> None:
    slow_request = enqueue(scheduler, "slow", 6)
    move([slow_request], scheduler.running_reqs)
    slow_request.output_ids.extend([1] * 11)
    assert estimated_decode_kv_tokens(slow_request, 0.16) == 9
    for _ in range(10):
        slow_request.output_ids.append(1)
        assert estimated_decode_kv_tokens(slow_request, 0.16) == 8
    scheduler.new_token_ratio_tracker.current = 0.1
    scheduler.token_to_kv_pool_allocator.alloc(489)
    running_batch = ScheduleBatch(
        reqs=[slow_request], batch_is_full=False, device=scheduler.device
    )
    queued = enqueue(scheduler, "waiting", 2)
    assert scheduler.get_new_batch_prefill(running_batch).batch_to_run is None
    assert running_batch.batch_is_full
    slow_request.output_ids.extend([1] * 22)
    assert estimated_decode_kv_tokens(slow_request, 0.16) == 3
    enqueue(scheduler, "later", 2)
    assert scheduler.get_new_batch_prefill(running_batch).batch_to_run.reqs == [queued]
    slow_request.output_ids.extend([1] * 3)
    assert estimated_decode_kv_tokens(slow_request, 0.16) == 0


@pytest.mark.parametrize(("micro_batch_size", "request_cap"), [(1, None), (8, 1)])
def test_long_request_never_starves_under_continuous_short_arrivals(
    scheduler: VoxCPMScheduler, micro_batch_size: int, request_cap: int | None
) -> None:
    long_request = enqueue(scheduler, "long", 4)
    with (
        get_parallel().override(pp_max_micro_batch_size=micro_batch_size),
        get_schedule().override(max_running_requests_cap=request_cap),
        patch.object(OmniScheduler, "run_batch", return_value=GenerationBatchResult()),
    ):
        assert scheduler.get_admission_cap() == 1
        for step in range(6):
            short_request = enqueue(scheduler, f"short-{step}", 3)
            batch = scheduler.get_new_batch_prefill(
                scheduler.running_batch
            ).batch_to_run
            assert batch.reqs == [short_request if step < 5 else long_request]
            scheduler.run_batch(batch)
    assert long_request.omni_data.backfill_bypass_count == 0


def test_memory_aware_backfill_admits_fitting_short_past_blocked_long(
    scheduler: VoxCPMScheduler,
) -> None:
    first = enqueue(scheduler, "first", 2)
    blocked = enqueue(scheduler, "blocked", 35)
    scheduler.scheduling_step_count = 200
    backfiller = enqueue(scheduler, "backfiller", 3)
    later = enqueue(scheduler, "later", 45)
    scheduler.token_to_kv_pool_allocator.alloc(465)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run.reqs == [first, backfiller]
    assert list(scheduler.waiting_queue) == [blocked, later]
    assert blocked.omni_data.backfill_bypass_count == 1
    assert (
        first.omni_data.backfill_bypass_count
        == later.omni_data.backfill_bypass_count
        == 0
    )
    assert not plan.running_batch.batch_is_full


def test_backfill_bypass_cap_triggers_drain_hold_for_blocked_long(
    scheduler: VoxCPMScheduler,
) -> None:
    scheduler.max_backfill_bypasses = 2
    blocked = enqueue(scheduler, "blocked", 35)
    scheduler.scheduling_step_count = 200
    arrivals = [enqueue(scheduler, f"short-{index}", 2) for index in range(3)]
    pressure = scheduler.token_to_kv_pool_allocator.alloc(440)
    batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    assert batch.reqs == arrivals[:2]
    assert blocked.omni_data.backfill_bypass_count == 2
    assert scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run is None
    assert scheduler.is_drain_hold_active
    scheduler.token_to_kv_pool_allocator.free(pressure)
    resumed = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    assert resumed.reqs == [blocked, arrivals[2]]
    assert not scheduler.is_drain_hold_active


def enqueue_reference(scheduler: VoxCPMScheduler, request_id: str) -> Req:
    reference_patches = torch.zeros(64, 4, 2, device=scheduler.device)
    with patch(
        "sglang_omni.models.voxcpm_common.engine_io.encode_reference",
        return_value=(reference_patches, reference_patches.flatten(0, 1)),
    ):
        return enqueue(scheduler, request_id, 2, reference=True)


def test_backfill_skips_a_fitting_but_longer_candidate_without_charging_it(
    scheduler: VoxCPMScheduler,
) -> None:
    blocked = enqueue_reference(scheduler, "reference")
    longer = enqueue(scheduler, "longer", 6)
    scheduler.scheduling_step_count = 100
    shorter = enqueue(scheduler, "shorter", 1)
    scheduler.token_to_kv_pool_allocator.alloc(448)
    assert estimated_decode_kv_tokens(blocked, 0.16) == 12
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run.reqs == [shorter]
    assert list(scheduler.waiting_queue) == [blocked, longer]
    assert blocked.omni_data.backfill_bypass_count == 1
    assert longer.omni_data.backfill_bypass_count == 0


def test_bypass_counts_not_inflated_for_unadmitted_candidates(
    scheduler: VoxCPMScheduler,
) -> None:
    heads = [enqueue(scheduler, f"head-{count}", count) for count in (35, 40)]
    scheduler.scheduling_step_count = 200
    arrivals = [enqueue(scheduler, f"short-{index}", 3) for index in range(2)]
    scheduler.token_to_kv_pool_allocator.alloc(440)
    with get_context().override_server_args(
        device=scheduler.device,
        page_size=1,
        pp_max_micro_batch_size=8,
        prefill_max_requests=1,
    ):
        batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    assert batch.reqs == arrivals[:1]
    assert [head.omni_data.backfill_bypass_count for head in heads] == [1, 1]
    assert arrivals[1] in scheduler.waiting_queue


def test_kv_estimation_increases_admitted_batch_size_without_changing_stopping_cap(
    scheduler: VoxCPMScheduler,
) -> None:
    baseline = make_scheduler(VoxCPMEngineBuilder(variant="voxcpm2"))
    for engine, expected_count in ((baseline, 1), (scheduler, 2)):
        engine.token_to_kv_pool_allocator.alloc(428)
        requests = [enqueue(engine, f"mixed-{index}", 10) for index in range(3)]
        plan = engine.get_new_batch_prefill(engine.running_batch)
        assert plan.batch_to_run.reqs == requests[:expected_count]
        for request in requests:
            assert request.omni_data.target_text_token_count == 10
            assert request.sampling_params.max_new_tokens == 70
            assert request.omni_data.state.generation_kwargs["max_new_tokens"] == 70


def test_retracted_request_keeps_priority_and_reserves_full_remaining_cap(
    scheduler: VoxCPMScheduler,
) -> None:
    short_request = enqueue(scheduler, "short", 2)
    retracted = enqueue(scheduler, "retracted", 12)
    move([retracted], scheduler.running_reqs)
    retracted.output_ids.extend([1] * 5)
    scheduler.running_batch.reqs = [retracted]
    scheduler.scheduling_step_count = 20
    assert scheduler.retract_running_requests() == 1
    assert retracted.omni_data.queue_entry_step == 0
    assert retracted.omni_data.queue_entry_sequence == 1
    assert estimated_decode_kv_tokens(retracted, 0.16) == 77
    scheduler.token_to_kv_pool_allocator.alloc(415)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run.reqs == [retracted]
    assert list(scheduler.waiting_queue) == [short_request]


@pytest.mark.parametrize("has_later_arrival", [False, True])
def test_blocked_retracted_request_prevents_backfill(
    scheduler: VoxCPMScheduler, has_later_arrival: bool
) -> None:
    """A short request must not consume the space needed to resume a retraction."""
    retracted = enqueue(scheduler, "retracted", 12)
    move([retracted], scheduler.running_reqs)
    scheduler.running_batch.reqs = [retracted]
    assert scheduler.retract_running_requests() == 1
    occupy_decode_capacity(scheduler)
    short_request = enqueue(scheduler, "short", 2)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None
    assert plan.running_batch.batch_is_full and scheduler.is_drain_hold_active
    assert list(scheduler.waiting_queue) == [retracted, short_request]
    assert retracted.omni_data.backfill_bypass_count == 0
    assert not scheduler.has_new_waiting_requests
    scheduler.abort(retracted.rid)
    expected = [short_request]
    if has_later_arrival:
        expected.append(enqueue(scheduler, "later", 2))
    else:
        pass
    resumed = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert resumed.batch_to_run.reqs == expected
    assert not resumed.running_batch.batch_is_full
    assert scheduler.drain_head is None


def test_empty_admission_skips_replanning_until_a_new_arrival(
    scheduler: VoxCPMScheduler,
) -> None:
    """Repeated decode steps should not rescan an unchanged KV-blocked queue."""
    occupy_decode_capacity(scheduler)
    blocked = enqueue(scheduler, "blocked", 35)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None
    assert plan.running_batch.batch_is_full and not scheduler.is_drain_hold_active
    with patch.object(
        scheduler.schedule_planner,
        "calc_priority",
        wraps=scheduler.schedule_planner.calc_priority,
    ) as calculate_priority:
        assert scheduler.get_new_batch_prefill(plan.running_batch).batch_to_run is None
        calculate_priority.assert_not_called()
    short_request = enqueue(scheduler, "short", 2)
    resumed = scheduler.get_new_batch_prefill(plan.running_batch)
    assert resumed.batch_to_run.reqs == [short_request]
    assert not resumed.running_batch.batch_is_full
    assert list(scheduler.waiting_queue) == [blocked]


def test_new_short_arrival_clears_stale_batch_is_full_flag(
    scheduler: VoxCPMScheduler,
) -> None:
    active = enqueue(scheduler, "active", 5)
    move([active], scheduler.running_reqs)
    running_batch = ScheduleBatch(
        reqs=[active], batch_is_full=True, device=scheduler.device
    )
    short_request = enqueue(scheduler, "short", 2)
    with get_parallel().override(pp_max_micro_batch_size=1):
        assert scheduler.get_new_batch_prefill(running_batch).batch_to_run is None
        assert running_batch.batch_is_full
    plan = scheduler.get_new_batch_prefill(running_batch)
    assert not plan.running_batch.batch_is_full
    assert plan.batch_to_run.reqs == [short_request]


@pytest.mark.parametrize(
    ("has_running_request", "batch_is_full"),
    [(True, True), (False, True), (True, False)],
)
def test_chunked_req_preserves_batch_is_full_and_skips_bypass_inflation(
    scheduler: VoxCPMScheduler,
    has_running_request: bool,
    batch_is_full: bool,
) -> None:
    active = [enqueue(scheduler, "active", 4)] if has_running_request else []
    continuing = enqueue(scheduler, "chunk", 10)
    move(active, scheduler.running_reqs)
    move([continuing], scheduler.chunked_reqs)
    scheduler.chunked_prefill_size = 16
    running_batch = ScheduleBatch(
        reqs=active, batch_is_full=batch_is_full, device=scheduler.device
    )
    blocked = enqueue(scheduler, "blocked", 40)
    short_request = enqueue(scheduler, "short", 2)
    scheduler.token_to_kv_pool_allocator.alloc(440)
    plan = scheduler.get_new_batch_prefill(running_batch)
    assert plan.batch_to_run.reqs == [continuing]
    assert running_batch.batch_is_full is batch_is_full
    assert scheduler.has_new_waiting_requests
    assert list(scheduler.waiting_queue) == [blocked, short_request]
    assert blocked.omni_data.backfill_bypass_count == 0


def test_reordered_mixed_requests_preserve_params_rng_and_state_pool_isolation(
    scheduler: VoxCPMScheduler,
) -> None:
    device = torch.device(scheduler.device)
    pool = VoxCPMRequestStatePool(2, 2, 1, 2, device=device, dtype=torch.float32)
    runner = VoxCPMModelRunner.__new__(VoxCPMModelRunner)
    runner.model = SimpleNamespace(
        model=SimpleNamespace(state_pool=pool), acquire_row=pool.acquire
    )
    runner.request_states = {}
    long_request = enqueue(scheduler, "long", 12)
    short_request = enqueue(scheduler, "short", 2)
    for request, seed in ((long_request, 11), (short_request, 22)):
        request.omni_data.state.generation_kwargs.update(
            seed=seed, temperature=seed / 10, cfg_value=seed
        )
        pool.acquire(request.rid)

    batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    scheduled = scheduler.build_sched_output(batch).requests
    assert [request.request_id for request in scheduled] == ["short", "long"]
    assert long_request.kv.req_pool_idx != short_request.kv.req_pool_idx
    runner.before_prefill(None, batch, scheduled)
    rows = torch.tensor([request.data.row_id for request in scheduled], device=device)
    assert rows.tolist() == [1, 0]
    assert pool.max_new_tokens[:2].tolist() == [82, 22]
    assert pool.temperature[:2].tolist() == pytest.approx([1.1, 2.2])

    noise = torch.empty(2, 2, device=device)
    runner.fill_noise(noise, scheduled)
    expected = torch.stack(
        [
            torch.randn(
                2,
                device=device,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
            for seed in (11, 22)
        ]
    )
    pool.update(
        rows,
        feedback=noise,
        latents=noise.unsqueeze(1),
        stop_flag=torch.zeros_like(rows),
    )
    torch.testing.assert_close(pool.feedback[:2], expected)
    torch.testing.assert_close(pool.latents[:2, 0], expected)


def test_factory_args_wiring_and_validation_defaults_disabled(runtime: None) -> None:
    configuration = VoxCPM2PipelineConfig(model_path="checkpoint")
    enabled = ConfigManager(configuration).merge_config(
        [
            ("tts_engine.factory.length_aware_scheduling", "true"),
            ("tts_engine.factory.length_aging_patches_per_step", "0.25"),
            ("tts_engine.factory.max_backfill_bypasses", "0"),
        ]
    )
    with patch.object(VoxCPMEngineBuilder, "build", autospec=True) as build:
        create_voxcpm_tts_engine_executor("checkpoint", variant="voxcpm")
        assert type(make_scheduler(build.call_args.args[0])) is OmniScheduler
        factory_arguments = resolve_stage_factory_args(
            enabled.stage_named("tts_engine"), enabled
        )
        create_voxcpm_tts_engine_executor(**factory_arguments)
        engine = make_scheduler(build.call_args.args[0])
    assert isinstance(engine, VoxCPMScheduler)
    assert engine.patch_duration_seconds == 0.16
    assert engine.length_aging_patches_per_step == 0.25
    assert engine.max_backfill_bypasses == 0

    for invalid_rate in (-1, float("inf"), float("nan"), True, "1"):
        with pytest.raises(ValueError, match="length_aging_patches_per_step"):
            VoxCPMEngineBuilder(
                variant="voxcpm", length_aging_patches_per_step=invalid_rate
            )
    for invalid_limit in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_backfill_bypasses"):
            VoxCPMEngineBuilder(variant="voxcpm2", max_backfill_bypasses=invalid_limit)


@pytest.mark.parametrize("aging_patches_per_step", [0.0, -0.1])
def test_length_aware_builder_requires_positive_aging(
    aging_patches_per_step: float,
) -> None:
    """Without positive aging, continuous short arrivals can starve long requests."""
    with pytest.raises(
        ValueError,
        match="length_aging_patches_per_step must be positive when length_aware_scheduling is enabled",
    ):
        VoxCPMEngineBuilder(
            variant="voxcpm2",
            length_aware_scheduling=True,
            length_aging_patches_per_step=aging_patches_per_step,
        )


def test_disabled_length_aware_scheduling_accepts_zero_aging(runtime: None) -> None:
    builder = VoxCPMEngineBuilder(
        variant="voxcpm2",
        length_aware_scheduling=False,
        length_aging_patches_per_step=0.0,
    )
    assert type(make_scheduler(builder)) is OmniScheduler


@pytest.mark.parametrize(
    "aging_patches_per_step", [0.0, -0.1, float("nan"), float("inf"), True, "1"]
)
def test_scheduler_rejects_invalid_aging_without_builder_validation(
    scheduler: VoxCPMScheduler, aging_patches_per_step: float | str
) -> None:
    with pytest.raises(
        ValueError, match="length_aging_patches_per_step must be finite and positive"
    ):
        VoxCPMScheduler(
            patch_duration_seconds=scheduler.patch_duration_seconds,
            length_aging_patches_per_step=aging_patches_per_step,
            max_backfill_bypasses=scheduler.max_backfill_bypasses,
            tp_worker=scheduler.tp_worker,
            tree_cache=scheduler.tree_cache,
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
            server_args=scheduler.server_args,
            model_config=scheduler.model_config,
        )


def test_prefill_boundary_backfills_then_runs_oversized_first_prompt(
    scheduler: VoxCPMScheduler,
) -> None:
    scheduler.max_prefill_tokens = 24
    first = enqueue(scheduler, "first", 2)
    blocked = enqueue(scheduler, "blocked", 20)
    scheduler.scheduling_step_count = 100
    backfiller = enqueue(scheduler, "short", 3)
    batch = scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run
    assert batch.reqs == [first, backfiller]
    assert blocked.omni_data.backfill_bypass_count == 1
    scheduler.max_prefill_tokens = 2
    assert scheduler.get_new_batch_prefill(
        scheduler.running_batch
    ).batch_to_run.reqs == [blocked]


def test_failed_admission_restores_context_and_preserves_bypass_budget(
    scheduler: VoxCPMScheduler,
) -> None:
    blocked = enqueue(scheduler, "blocked", 35)
    scheduler.scheduling_step_count = 200
    enqueue(scheduler, "short", 2)
    scheduler.token_to_kv_pool_allocator.alloc(440)
    with patch.object(
        ScheduleBatch, "prepare_for_extend", side_effect=RuntimeError("interrupted")
    ):
        with pytest.raises(RuntimeError, match="interrupted"):
            scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert blocked.omni_data.backfill_bypass_count == 0
    assert PREFILL_SELECTION.get(None) is None
    assert PATCH_DURATION_SECONDS.get(None) is None


def test_new_arrivals_do_not_clear_full_flag_while_draining(
    scheduler: VoxCPMScheduler,
) -> None:
    scheduler.max_backfill_bypasses = 0
    active = enqueue(scheduler, "active", 5)
    move([active], scheduler.running_reqs)
    running_batch = ScheduleBatch(
        reqs=[active], batch_is_full=False, device=scheduler.device
    )
    blocked = enqueue(scheduler, "blocked", 35)
    pressure = scheduler.token_to_kv_pool_allocator.alloc(440)
    assert scheduler.get_new_batch_prefill(running_batch).batch_to_run is None
    assert running_batch.batch_is_full
    scheduler.scheduling_step_count = 200
    for index in range(2):
        enqueue(scheduler, f"short-{index}", 2)
        assert scheduler.get_new_batch_prefill(running_batch).batch_to_run is None
        assert running_batch.batch_is_full and scheduler.is_drain_hold_active
    scheduler.token_to_kv_pool_allocator.free(pressure)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run.reqs[0] is blocked
    assert not scheduler.is_drain_hold_active


def exhaust_backfill_budget(
    scheduler: VoxCPMScheduler, max_backfill_bypasses: int
) -> Req:
    scheduler.max_backfill_bypasses = max_backfill_bypasses
    occupy_decode_capacity(scheduler)
    blocked = enqueue(scheduler, "blocked", 35)
    scheduler.scheduling_step_count = 200
    if max_backfill_bypasses:
        backfiller = enqueue(scheduler, "backfiller", 2)
        partial = scheduler.get_new_batch_prefill(scheduler.running_batch)
        assert partial.batch_to_run.reqs == [backfiller]
        assert not partial.running_batch.batch_is_full
        assert scheduler.is_drain_hold_active
    else:
        pass
    assert blocked.omni_data.backfill_bypass_count == max_backfill_bypasses
    return blocked


@pytest.mark.parametrize("max_backfill_bypasses", [0, 1])
def test_aborting_drain_held_head_allows_new_short_arrival(
    scheduler: VoxCPMScheduler, max_backfill_bypasses: int
) -> None:
    """A cancelled head must not block arrivals until a running request finishes."""
    blocked = exhaust_backfill_budget(scheduler, max_backfill_bypasses)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None
    assert plan.running_batch.batch_is_full and scheduler.is_drain_hold_active
    scheduler.abort(blocked.rid)
    assert not scheduler.waiting_queue
    assert not scheduler.is_drain_hold_active
    short_request = enqueue(scheduler, "short", 2)
    resumed = scheduler.get_new_batch_prefill(plan.running_batch)
    assert resumed.batch_to_run.reqs == [short_request]
    assert not resumed.running_batch.batch_is_full
    assert not scheduler.is_drain_hold_active


@pytest.mark.parametrize("max_backfill_bypasses", [0, 1])
def test_aborting_drain_head_admits_already_waiting_short_request(
    scheduler: VoxCPMScheduler, max_backfill_bypasses: int
) -> None:
    """Aborting the head must let an existing request run without another arrival."""
    blocked = exhaust_backfill_budget(scheduler, max_backfill_bypasses)
    short_request = enqueue(scheduler, "short", 2)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None
    assert plan.running_batch.batch_is_full and scheduler.is_drain_hold_active
    assert not scheduler.has_new_waiting_requests
    assert list(scheduler.waiting_queue) == [blocked, short_request]
    scheduler.abort(blocked.rid)
    resumed = scheduler.get_new_batch_prefill(plan.running_batch)
    assert resumed.batch_to_run.reqs == [short_request]
    assert not resumed.running_batch.batch_is_full
    assert scheduler.drain_head is None


def assert_one_blocked_replan(scheduler: VoxCPMScheduler) -> None:
    with patch.object(
        scheduler.schedule_planner,
        "calc_priority",
        wraps=scheduler.schedule_planner.calc_priority,
    ) as calculate_priority:
        for _ in range(3):
            plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
            assert plan.batch_to_run is None
            assert plan.running_batch.batch_is_full
            calculate_priority.assert_called_once()


@pytest.mark.parametrize("max_backfill_bypasses", [0, 1])
def test_aborting_drain_head_rechecks_blocked_queue_once(
    scheduler: VoxCPMScheduler, max_backfill_bypasses: int
) -> None:
    """A second KV-blocked request needs one new plan after the head leaves."""
    blocked = exhaust_backfill_budget(scheduler, max_backfill_bypasses)
    remaining = enqueue(scheduler, "remaining", 40)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None
    assert plan.running_batch.batch_is_full and scheduler.is_drain_hold_active
    assert not scheduler.has_new_waiting_requests
    scheduler.abort(blocked.rid)
    assert_one_blocked_replan(scheduler)
    assert list(scheduler.waiting_queue) == [remaining]
    expected_head = remaining if max_backfill_bypasses == 0 else None
    assert scheduler.drain_head is expected_head


def test_aborting_sole_drain_head_clears_empty_queue_hold(
    scheduler: VoxCPMScheduler,
) -> None:
    """An empty queue has no drain head even when priority calculation is skipped."""
    blocked = exhaust_backfill_budget(scheduler, 0)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.running_batch.batch_is_full
    assert scheduler.drain_head is blocked
    scheduler.abort(blocked.rid)
    assert not scheduler.waiting_queue
    assert scheduler.get_new_batch_prefill(plan.running_batch).batch_to_run is None
    assert scheduler.drain_head is None
    assert not plan.running_batch.batch_is_full


@pytest.mark.parametrize("is_retracted", [True, False], ids=["retracted", "exhausted"])
@pytest.mark.parametrize("successor_fits", [True, False], ids=["fits", "blocked"])
def test_aborting_drain_head_rechecks_another_drain_eligible_request(
    scheduler: VoxCPMScheduler, is_retracted: bool, successor_fits: bool
) -> None:
    """A second retraction or exhausted request must not inherit the aborted head's hold."""
    if is_retracted:
        first = enqueue(scheduler, "first", 25)
        scheduler.scheduling_step_count = 400
        second = enqueue(scheduler, "second", 2 if successor_fits else 12)
        move([first, second], scheduler.running_reqs)
        scheduler.running_batch.reqs = [first, second]
        scheduler.running_batch.batch_is_full = True
        assert scheduler.retract_running_requests() == 2
        assert not scheduler.running_batch.batch_is_full
        occupy_decode_capacity(scheduler)
    else:
        scheduler.max_backfill_bypasses = 1
        occupy_decode_capacity(scheduler)
        pressure = scheduler.token_to_kv_pool_allocator.alloc(24)
        first = enqueue(scheduler, "first", 60)
        scheduler.scheduling_step_count = 400
        second = enqueue(scheduler, "second", 10)
        scheduler.scheduling_step_count = 600
        backfiller = enqueue(scheduler, "backfiller", 2)
        partial = scheduler.get_new_batch_prefill(scheduler.running_batch)
        assert partial.batch_to_run.reqs == [backfiller]
        assert first.omni_data.backfill_bypass_count == 1
        assert second.omni_data.backfill_bypass_count == 1
        if successor_fits:
            scheduler.token_to_kv_pool_allocator.free(pressure)
        else:
            pass

    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None and plan.running_batch.batch_is_full
    assert scheduler.drain_head is first
    assert list(scheduler.waiting_queue) == [first, second]
    scheduler.abort(first.rid)
    assert not scheduler.has_new_waiting_requests
    assert scheduler.is_drain_hold_active
    if successor_fits:
        resumed = scheduler.get_new_batch_prefill(plan.running_batch)
        assert resumed.batch_to_run.reqs == [second]
        assert scheduler.drain_head is None
    else:
        assert_one_blocked_replan(scheduler)
        assert scheduler.drain_head is second


@pytest.mark.parametrize("reference_count", [1, 2])
def test_aborting_reference_heads_unblocks_fitting_longer_request(
    scheduler: VoxCPMScheduler, reference_count: int
) -> None:
    """A fitting longer request must run once its shorter reference prompts leave."""
    occupy_decode_capacity(scheduler)
    references = [
        enqueue_reference(scheduler, f"reference-{index}")
        for index in range(reference_count)
    ]
    longer = enqueue(scheduler, "longer", 6)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None and plan.running_batch.batch_is_full
    assert scheduler.drain_head is None
    assert scheduler.blocking_heads == tuple(references)
    assert not scheduler.has_new_waiting_requests
    for reference in references[:-1]:
        scheduler.abort(reference.rid)
        assert_one_blocked_replan(scheduler)
    scheduler.abort(references[-1].rid)
    resumed = scheduler.get_new_batch_prefill(plan.running_batch)
    assert resumed.batch_to_run.reqs == [longer]
    assert not scheduler.blocking_heads


def queue_reference_before_drain_head(
    scheduler: VoxCPMScheduler,
) -> tuple[Req, Req, Req]:
    occupy_decode_capacity(scheduler)
    scheduler.max_backfill_bypasses = 1
    later = enqueue(scheduler, "later", 35)
    scheduler.scheduling_step_count = 110
    backfiller = enqueue(scheduler, "backfiller", 10)
    partial = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert partial.batch_to_run.reqs == [backfiller]
    assert later.omni_data.backfill_bypass_count == 1

    reference = enqueue_reference(scheduler, "reference")
    longer = enqueue(scheduler, "longer", 6)
    plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
    assert plan.batch_to_run is None and plan.running_batch.batch_is_full
    assert list(scheduler.waiting_queue) == [reference, longer, later]
    return reference, longer, later


def test_aborting_reference_head_unblocks_work_before_later_drain_head(
    scheduler: VoxCPMScheduler,
) -> None:
    """A later drain hold must not prevent rechecking a skipped earlier request."""
    reference, longer, later = queue_reference_before_drain_head(scheduler)
    assert scheduler.drain_head is later
    scheduler.abort(reference.rid)
    with get_parallel().override(pp_max_micro_batch_size=1):
        plan = scheduler.get_new_batch_prefill(scheduler.running_batch)
        assert plan.batch_to_run is None
        assert plan.running_batch.batch_is_full
    resumed = scheduler.get_new_batch_prefill(plan.running_batch)
    assert resumed.batch_to_run.reqs == [longer]
    assert not scheduler.blocking_heads
    assert_one_blocked_replan(scheduler)
    assert scheduler.drain_head is later


def test_idle_decode_checks_recorded_heads_without_scanning_waiting_queue(
    scheduler: VoxCPMScheduler,
) -> None:
    """An unchanged hold must not walk the waiting queue on every decode step."""
    reference, _, later = queue_reference_before_drain_head(scheduler)
    running = scheduler.running_batch
    assert scheduler.prefill_admission_no_token
    assert (
        scheduler.get_num_allocatable_reqs(len(running.reqs), running_batch=running) > 0
    )
    with (
        patch.object(
            IndexedReqList,
            "__iter__",
            autospec=True,
            side_effect=IndexedReqList.__iter__,
        ) as iterate,
        patch.object(
            IndexedReqList,
            "__contains__",
            autospec=True,
            side_effect=IndexedReqList.__contains__,
        ) as contains,
    ):
        for _ in range(3):
            assert scheduler.is_drain_hold_active
            assert scheduler.get_new_batch_prefill(running).batch_to_run is None
            assert running.batch_is_full
            assert not scheduler.prefill_admission_no_token
    assert call(scheduler.waiting_queue) not in iterate.call_args_list
    contains.assert_any_call(scheduler.waiting_queue, later)
    contains.assert_any_call(scheduler.waiting_queue, reference)


def test_empty_waiting_queue_releases_both_recorded_heads(
    scheduler: VoxCPMScheduler,
) -> None:
    """Aborted drain and backfill heads must not survive an empty prefill pass."""
    reference, longer, later = queue_reference_before_drain_head(scheduler)
    assert scheduler.drain_head is later
    assert scheduler.blocking_heads == (reference,)
    drain_reference = weakref.ref(later)
    blocking_reference = weakref.ref(reference)
    scheduler.abort(reference.rid)
    scheduler.abort(longer.rid)
    scheduler.abort(later.rid)
    del reference, later
    assert not scheduler.waiting_queue
    assert scheduler.get_new_batch_prefill(scheduler.running_batch).batch_to_run is None
    assert scheduler.drain_head is None
    assert scheduler.blocking_heads == ()
    gc.collect()
    assert drain_reference() is None and blocking_reference() is None
