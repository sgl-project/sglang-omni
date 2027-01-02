# SPDX-License-Identifier: Apache-2.0
"""CPU engine policy tests for Fun-ASR-Nano (no accelerator required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

from sglang_omni.models.fun_asr import engine_builder, request_builders, stages
from sglang_omni.models.fun_asr.engine_builder import FunASREngineBuilder
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling import (
    bootstrap,
    omni_scheduler,
    sglang_backend,
    stage_kv_budget,
)
from sglang_omni.scheduling.engine_factory import AsrEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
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
]
PLACEMENT_IDS = ["cpu", "cuda", "xpu"]


def default_builder(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform, device: str
) -> FunASREngineBuilder:
    """The builder the default Fun-ASR stage factory constructs on this platform."""
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(
        engine_builder, "srt_platforms", SimpleNamespace(current_platform=platform)
    )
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


def resolve_cpu_server_args(
    builder: FunASREngineBuilder,
    tmp_path: Path,
    server_args_overrides: dict[str, object],
) -> ServerArgs:
    overrides = build_generation_batch_overrides(
        server_args_overrides={"disable_cuda_graph": True, **server_args_overrides},
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    return build_sglang_server_args(
        write_mini_llama_checkpoint(tmp_path),
        context_length=CONTEXT_LENGTH,
        device="cpu",
        **overrides,
    )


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
    assert overrides.get("page_size") == (1 if device == "cpu" else None)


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

    assert overrides["page_size"] == page_size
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
            row_width=CONTEXT_LENGTH,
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
        scheduler.max_req_len = CONTEXT_LENGTH
        scheduler.max_req_input_len = CONTEXT_LENGTH - 3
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
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: 2 * 1024**3
    )
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests
    }

    builder.adjust_overrides(overrides)

    assert "max_total_tokens" not in overrides


@pytest.mark.parametrize(
    ("max_total_tokens", "kv_cache_bytes"),
    [(None, None), (4096, None), (None, 2 * 1024**3)],
    ids=["no_budget", "token_budget", "byte_budget"],
)
@pytest.mark.parametrize("page_size", [0, -16, "16", 16.0, True])
def test_cpu_kv_pool_cap_refuses_an_invalid_page_size(
    monkeypatch: pytest.MonkeyPatch,
    page_size: object,
    max_total_tokens: int | None,
    kv_cache_bytes: int | None,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    monkeypatch.setattr(
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests,
        "max_total_tokens": max_total_tokens,
        "page_size": page_size,
    }

    with pytest.raises(ValueError, match="page_size must be a positive integer"):
        builder.adjust_overrides(overrides)


@pytest.mark.parametrize(
    ("platform", "sglang_platform"),
    [
        (CUDAOmniPlatform(), CUDAOmniPlatform()),
        (XPUOmniPlatform(), XPUOmniPlatform()),
        (ROCMOmniPlatform(), ROCMOmniPlatform()),
        (CPUOmniPlatform(), CUDAOmniPlatform()),
        (CUDAOmniPlatform(), CPUOmniPlatform()),
    ],
    ids=["cuda", "xpu", "rocm", "only_omni_cpu", "only_sglang_cpu"],
)
@pytest.mark.parametrize(
    "server_args_overrides",
    [
        {},
        {"disable_cuda_graph": False},
        {"speculative_algorithm": "DFLASH", "speculative_draft_model_path": "draft"},
    ],
    ids=["default", "cuda_graph_on", "dflash"],
)
def test_cpu_stage_on_an_accelerator_host_is_refused_before_the_engine_starts(
    monkeypatch: pytest.MonkeyPatch,
    platform: OmniPlatform,
    sglang_platform: OmniPlatform,
    server_args_overrides: dict[str, object],
) -> None:
    builder = default_builder(monkeypatch, platform, "cpu")
    monkeypatch.setattr(
        engine_builder,
        "srt_platforms",
        SimpleNamespace(current_platform=sglang_platform),
    )
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )

    with pytest.raises(ValueError, match="SGLANG_USE_CPU_ENGINE=1"):
        builder.adjust_overrides(overrides)
    assert builder.draft_checkpoint is None


@pytest.mark.parametrize(
    ("attention_backend", "prefill_attention_backend", "decode_attention_backend"),
    [
        ("ascend", None, None),
        ("intel_amx", "triton", None),
        ("intel_amx", None, "ascend"),
    ],
    ids=["ascend", "triton_prefill", "ascend_decode"],
)
def test_cpu_stage_refuses_an_unsupported_attention_backend(
    monkeypatch: pytest.MonkeyPatch,
    attention_backend: str,
    prefill_attention_backend: str | None,
    decode_attention_backend: str | None,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    server_args = SimpleNamespace(
        attention_backend=attention_backend,
        prefill_attention_backend=prefill_attention_backend,
        decode_attention_backend=decode_attention_backend,
    )

    with pytest.raises(ValueError, match="supports intel_amx or torch_native"):
        builder.validate_before_infrastructure(server_args)


@pytest.mark.parametrize(
    ("platform", "device", "attention_backend", "has_amx"),
    [
        (CPUOmniPlatform(), "cpu", "intel_amx", True),
        (CPUOmniPlatform(), "cpu", "torch_native", False),
        (CUDAOmniPlatform(), "cuda:0", "triton", False),
    ],
    ids=["cpu_intel_amx", "cpu_torch_native_without_amx", "cuda_triton"],
)
def test_supported_attention_backend_reaches_the_shared_validation(
    monkeypatch: pytest.MonkeyPatch,
    platform: OmniPlatform,
    device: str,
    attention_backend: str,
    has_amx: bool,
) -> None:
    builder = default_builder(monkeypatch, platform, device)
    builder.adjust_overrides({"max_running_requests": builder.max_running_requests})
    validated: list[object] = []
    monkeypatch.setattr(
        AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: validated.append(server_args),
    )
    server_args = SimpleNamespace(
        attention_backend=attention_backend,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        page_size=1,
        dtype="bfloat16",
    )

    with override_platform(has_amx=has_amx):
        builder.validate_before_infrastructure(server_args)

    assert validated == [server_args]


@pytest.mark.parametrize(
    ("prefill_attention_backend", "decode_attention_backend"),
    [("intel_amx", None), (None, "intel_amx")],
    ids=["prefill", "decode"],
)
def test_cpu_stage_without_amx_refuses_an_intel_amx_phase(
    monkeypatch: pytest.MonkeyPatch,
    prefill_attention_backend: str | None,
    decode_attention_backend: str | None,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")
    server_args = SimpleNamespace(
        attention_backend="torch_native",
        prefill_attention_backend=prefill_attention_backend,
        decode_attention_backend=decode_attention_backend,
    )

    with (
        override_platform(has_amx=False),
        pytest.raises(ValueError, match="CPU without AMX needs torch_native"),
    ):
        builder.validate_before_infrastructure(server_args)


def test_default_cpu_stage_without_amx_accepts_its_resolved_backends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")

    with override_platform(has_amx=False):
        server_args = resolve_cpu_server_args(builder, tmp_path, {})
        builder.validate_before_infrastructure(server_args)

    assert attention_backends_of(resolved_view(server_args)) == (
        "torch_native",
        "torch_native",
    )


def test_cpu_stage_refuses_an_ascend_base_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")

    with override_platform(has_amx=True):
        server_args = resolve_cpu_server_args(
            builder,
            tmp_path,
            {
                "attention_backend": "ascend",
                "prefill_attention_backend": "torch_native",
                "decode_attention_backend": "intel_amx",
            },
        )
        with pytest.raises(ValueError, match="selects the Ascend KV cache"):
            builder.validate_before_infrastructure(server_args)


@pytest.mark.parametrize(
    "server_args_overrides",
    [{"dtype": "float32"}, {"dtype": "float", "attention_backend": "torch_native"}],
    ids=["float32_intel_amx", "float_torch_native"],
)
def test_cpu_stage_refuses_float32(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    server_args_overrides: dict[str, object],
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")

    with override_platform(has_amx=True):
        server_args = resolve_cpu_server_args(builder, tmp_path, server_args_overrides)
        with pytest.raises(ValueError, match="reject float32"):
            builder.validate_before_infrastructure(server_args)


def test_cpu_kv_pool_cap_refuses_a_page_size_sglang_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform(), "cpu")

    with override_platform(has_amx=True):
        server_args = resolve_cpu_server_args(
            builder,
            tmp_path,
            {
                "attention_backend": "trtllm_mha",
                "prefill_attention_backend": "torch_native",
                "decode_attention_backend": "intel_amx",
            },
        )
        assert (server_args.page_size, resolved_view(server_args).page_size) == (1, 64)
        with pytest.raises(ValueError, match="resolved page_size 64"):
            builder.validate_before_infrastructure(server_args)


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="needs SGLANG_USE_CPU_ENGINE=1"
)
def test_documented_cpu_launch_hands_the_kv_cap_and_synchronous_decode_downstream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def tokenizer(text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[0] * len(text))

    infrastructure_server_args: list[ServerArgs] = []
    model_worker = SimpleNamespace(
        gpu_id=0, model_runner=SimpleNamespace(model=object())
    )
    monkeypatch.setattr(
        engine_builder.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        engine_builder.FunAsrNanoFeatureExtractor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(nb_max_frames=500),
    )
    monkeypatch.setattr(engine_builder, "init_mm_embedding_cache", lambda size: None)
    monkeypatch.setattr(
        engine_builder, "build_cache_namespace", lambda *args, **kwargs: "test"
    )
    monkeypatch.setattr(
        engine_builder,
        "FunASRPreLMEncoderService",
        lambda *args, **kwargs: SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_scheduler_adapters",
        lambda **kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        sglang_backend, "SGLangOutputProcessor", lambda **kwargs: object()
    )
    monkeypatch.setattr(omni_scheduler, "OmniScheduler", SimpleNamespace)
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        lambda server_args, gpu_id, **kwargs: (
            infrastructure_server_args.append(server_args) or False,
            (model_worker, object(), object(), object(), object()),
        ),
    )

    scheduler = stages.create_sglang_fun_asr_executor(
        write_mini_llama_checkpoint(tmp_path)
    )

    context_length = (
        63 + 200 + request_builders.fun_asr_prompt_overhead_tokens(tokenizer)
    )
    (server_args,) = infrastructure_server_args
    view = resolved_view(server_args)
    assert (view.device, view.page_size, view.max_total_tokens) == (
        "cpu",
        1,
        64 * (context_length + 2),
    )
    assert scheduler.enable_async_decode is False
