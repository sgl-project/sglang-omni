# SPDX-License-Identifier: Apache-2.0
"""CPU engine policy tests for Fun-ASR-Nano (no accelerator required)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.fun_asr import engine_builder, stages
from sglang_omni.models.fun_asr.engine_builder import FunASREngineBuilder
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint

CONTEXT_LENGTH = 286
PLACEMENTS = [
    (CPUOmniPlatform(), "cpu"),
    (CUDAOmniPlatform(), "cuda:0"),
    (XPUOmniPlatform(), "xpu:0"),
    (CUDAOmniPlatform(), "cpu"),
]
PLACEMENT_IDS = ["cpu", "cuda", "xpu", "cpu_on_cuda"]


def default_builder(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform, device: str
) -> FunASREngineBuilder:
    """The builder the default Fun-ASR stage factory constructs on this platform."""
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    captured: list[FunASREngineBuilder] = []

    def capture_build(
        self: FunASREngineBuilder,
        model_path: str,
        *,
        device: str | None,
        gpu_id: int | None,
        dtype: str,
        server_args_overrides: dict[str, object] | None,
    ) -> None:
        self.device = device
        captured.append(self)

    monkeypatch.setattr(FunASREngineBuilder, "build", capture_build)
    stages.create_sglang_fun_asr_executor(
        "FunAudioLLM/Fun-ASR-Nano-2512-hf", device=device
    )
    builder = captured[0]
    builder.context_length = CONTEXT_LENGTH
    return builder


@pytest.mark.parametrize(("platform", "device"), PLACEMENTS, ids=PLACEMENT_IDS)
def test_async_decode_is_off_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform, device: str
) -> None:
    """The first CPU decode step returned HTTP 500: async decode stages token ids in pinned host memory, which a CPU-only torch cannot allocate."""
    builder = default_builder(monkeypatch, platform, device)

    scheduler_kwargs = builder.extra_scheduler_kwargs()

    assert scheduler_kwargs["enable_async_decode"] is (device != "cpu")


@pytest.mark.parametrize(("platform", "device"), PLACEMENTS, ids=PLACEMENT_IDS)
def test_kv_pool_is_capped_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform, device: str
) -> None:
    """The CPU stage sized its KV pool from free host RAM, 4.3M tokens and 464 GB for a 286-token context."""
    builder = default_builder(monkeypatch, platform, device)
    overrides: dict[str, object] = {"max_running_requests": 16}

    builder.adjust_overrides(overrides)

    expected_max_total_tokens = 16 * (CONTEXT_LENGTH + 2) if device == "cpu" else None
    assert overrides.get("max_total_tokens") == expected_max_total_tokens


@pytest.mark.parametrize("max_running_requests", [1, 2])
@pytest.mark.parametrize(
    ("page_overrides", "page_size"),
    [({}, 1), ({"page_size": 16}, 16)],
    ids=["default_page", "page_16"],
)
def test_cpu_kv_pool_admits_every_full_context_request_in_one_prefill_pass(
    monkeypatch: pytest.MonkeyPatch,
    max_running_requests: int,
    page_overrides: dict[str, object],
    page_size: int,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    overrides: dict[str, object] = {
        "max_running_requests": max_running_requests,
        **page_overrides,
    }

    builder.adjust_overrides(overrides)

    max_total_tokens = overrides["max_total_tokens"]
    input_tokens = CONTEXT_LENGTH - builder.max_new_tokens
    with get_context().override_server_args(page_size=page_size):
        kv_pool = MHATokenToKVPool(
            size=max_total_tokens,
            page_size=page_size,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = (
            TokenToKVPoolAllocator(
                size=max_total_tokens,
                dtype=torch.float16,
                device="cpu",
                kvcache=kv_pool,
                need_sort=False,
            )
            if page_size == 1
            else PagedTokenToKVPoolAllocator(
                size=max_total_tokens,
                page_size=page_size,
                dtype=torch.float16,
                device="cpu",
                kvcache=kv_pool,
                need_sort=False,
            )
        )
        req_to_token_pool = ReqToTokenPool(
            size=max_running_requests,
            max_context_len=CONTEXT_LENGTH,
            device="cpu",
            enable_memory_saver=False,
        )
        cache = RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
            )
        )
        scheduler = object.__new__(OmniScheduler)
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.max_new_tokens_limit = None
        scheduler.max_req_len = CONTEXT_LENGTH - 1
        scheduler.max_req_input_len = CONTEXT_LENGTH - 2
        scheduler.max_total_num_tokens = max_total_tokens
        scheduler.kv_shard_widening = 1
        scheduler.page_size = page_size
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.tree_cache = cache
        scheduler.sliding_window_size = None
        scheduler.chunked_prefill_size = None
        scheduler.truncation_align_size = None
        adder = PrefillAdder(
            page_size=page_size,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=ScheduleBatch(reqs=[], batch_is_full=False),
            new_token_ratio=1.0,
            rem_input_tokens=max_running_requests * CONTEXT_LENGTH,
            rem_chunk_tokens=None,
        )
        for index in range(max_running_requests):
            first_token = index * CONTEXT_LENGTH
            req = Req(
                f"full-context-{index}",
                "",
                list(range(first_token, first_token + input_tokens)),
                SamplingParams(max_new_tokens=builder.max_new_tokens),
            )
            OmniScheduler.normalize_req_token_arrays(req)
            assert scheduler.prepare_request_limits(SimpleNamespace(req=req)) is None
            assert req.sampling_params.max_new_tokens == builder.max_new_tokens
            req.init_next_round_input(cache)
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

    assert len(adder.can_run_list) == max_running_requests


@pytest.mark.parametrize("requested_max_total_tokens", [4096, 1 << 20])
def test_cpu_kv_pool_cap_keeps_a_requested_token_cap(
    monkeypatch: pytest.MonkeyPatch, requested_max_total_tokens: int
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests,
        "max_total_tokens": requested_max_total_tokens,
    }

    builder.adjust_overrides(overrides)

    assert overrides["max_total_tokens"] == requested_max_total_tokens


def test_cpu_kv_pool_cap_defers_to_a_declared_kv_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    monkeypatch.setattr(
        engine_builder, "peek_stage_kv_cache_bytes", lambda: 2 * 1024**3
    )
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests
    }

    builder.adjust_overrides(overrides)

    assert "max_total_tokens" not in overrides


@pytest.mark.parametrize(
    ("platform", "host", "kv_cache_layout"),
    [
        (CUDAOmniPlatform(), {"is_cuda": True}, "nhd"),
        (ROCMOmniPlatform(), {"is_hip": True}, "vectorized_5d"),
    ],
    ids=["cuda_host", "rocm_vectorized_5d_host"],
)
def test_cpu_stage_on_an_accelerator_host_resolves_eager_server_args(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    platform: OmniPlatform,
    host: dict[str, bool],
    kv_cache_layout: str,
) -> None:
    monkeypatch.setenv("SGLANG_AITER_KV_CACHE_LAYOUT", kv_cache_layout)
    builder = default_builder(monkeypatch, platform, "cpu")
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    builder.adjust_overrides(overrides)

    with override_platform(**host):
        server_args = build_sglang_server_args(
            write_mini_llama_checkpoint(tmp_path),
            context_length=builder.context_length,
            device="cpu",
            **overrides,
        )

    resolved = resolved_view(server_args)
    assert resolved.cuda_graph_config.prefill.backend == CudaGraphBackend.DISABLED
    assert resolved.page_size == 1
    assert resolved.max_total_tokens == builder.max_running_requests * (
        CONTEXT_LENGTH + 2
    )


def test_cpu_stage_on_a_cuda_host_refuses_a_dflash_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = default_builder(monkeypatch, CUDAOmniPlatform(), "cpu")
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests,
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": "draft",
    }

    with pytest.raises(ValueError, match="DFLASH needs a CUDA GPU or Intel XPU"):
        builder.adjust_overrides(overrides)
    assert builder.draft_checkpoint is None
