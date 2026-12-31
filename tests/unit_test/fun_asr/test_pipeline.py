# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.mem_cache import allocation_sizing
from sglang.srt.utils import device as sglang_device

import sglang_omni.models.fun_asr.encoder_cuda_graph as encoder_cuda_graph
import sglang_omni.models.fun_asr.engine_builder as fun_asr_builder
import sglang_omni.models.fun_asr.sglang_model as fun_asr_model
import sglang_omni.models.fun_asr.stages as fun_asr_stages
import sglang_omni.platforms as platforms
import sglang_omni.scheduling.bootstrap as bootstrap
import sglang_omni.scheduling.engine_factory as engine_factory
import sglang_omni.scheduling.omni_scheduler as omni_scheduler
import sglang_omni.scheduling.sglang_backend as sglang_backend
from sglang_omni.models.fun_asr import request_builders
from sglang_omni.models.fun_asr.config import FunASRPipelineConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.speculative.dflash_draft import (
    DRAFT_ARCHITECTURE,
    ReducedVocabularyDFlashWorker,
)
from sglang_omni.utils import gpu_compat
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name


def test_fun_asr_config_uses_batched_stage_with_64_running_requests() -> None:
    config = FunASRPipelineConfig(model_path="FunAudioLLM/Fun-ASR-Nano-2512-hf")

    assert config.entry_stage == "asr"
    assert [stage.name for stage in config.stages] == ["asr"]
    assert config.terminal_stages == ["asr"]
    assert config.gpu_placement == {"asr": 0}
    assert config.stages[0].factory_path.endswith("create_sglang_fun_asr_executor")
    # Constructor defaults live on the factory signature (pinned below); the
    # config declares no overrides of its own.
    assert config.stages[0].factory.model_dump(exclude_none=True) == {}
    assert not config.stages[0].factory.model_extra
    assert type(config).stage_config_cls("asr").engine_stage
    assert config.stage_factory_kwargs("asr") == {"enable_encoder_cuda_graph": True}
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("FunAsrNanoForConditionalGeneration")
        is FunASRPipelineConfig
    )


@pytest.mark.parametrize(
    ("batch_size", "wait_ms", "match"),
    [
        (0, 4, "pre_lm_max_batch_size"),
        (8, -1, "pre_lm_max_batch_wait_ms"),
    ],
)
def test_fun_asr_stage_rejects_invalid_pre_lm_batch_knobs(
    batch_size: int, wait_ms: int, match: str
) -> None:
    # Validation runs before any model/tokenizer load.
    with pytest.raises(ValueError, match=match):
        fun_asr_stages.create_sglang_fun_asr_executor(
            "dummy",
            pre_lm_max_batch_size=batch_size,
            pre_lm_max_batch_wait_ms=wait_ms,
        )


def test_fun_asr_threads_generation_batch_and_request_build_policy(
    monkeypatch,
) -> None:
    from sglang_omni.scheduling.generation_batch_policy import (
        build_default_prefill_cuda_graph_bs,
    )

    build_kwargs: dict[str, object] = {}
    infra_kwargs: list[dict[str, object]] = []
    validations: list[dict[str, object]] = []
    stream_builder_calls: list[dict[str, object]] = []
    stream_output_builder = object()

    # Exercise the existing CUDA policy regardless of the host platform.
    monkeypatch.setattr(
        "sglang_omni.utils.device.resolve_device_spec", lambda *args: "cuda:0"
    )

    def tokenizer(text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[0] * len(text))

    adapter_kwargs: dict[str, object] = {}

    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )

    monkeypatch.setattr(
        fun_asr_builder.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(
        fun_asr_builder.FunAsrNanoFeatureExtractor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(nb_max_frames=500),
    )
    monkeypatch.setattr(
        fun_asr_builder,
        "get_visible_gpu_sm_version",
        lambda gpu_id: None,
    )
    monkeypatch.setattr(fun_asr_builder, "init_mm_embedding_cache", lambda size: None)
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_scheduler_adapters",
        lambda **kwargs: (adapter_kwargs.update(kwargs) or object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_stream_output_builder",
        lambda **kwargs: stream_builder_calls.append(kwargs) or stream_output_builder,
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        SimpleNamespace,
    )
    encoder_services = []

    class EncoderService:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    monkeypatch.setattr(
        fun_asr_builder,
        "build_cache_namespace",
        lambda *args, **kwargs: "test-namespace",
    )

    def make_encoder_service(*args, **kwargs):
        service = EncoderService()
        encoder_services.append(service)
        return service

    monkeypatch.setattr(
        fun_asr_builder,
        "FunASRPreLMEncoderService",
        make_encoder_service,
    )

    def fake_server_args_builder(model_path, context_length, **overrides):
        expected_audio_tokens = 63  # ceil(500 / 8)
        assert (
            context_length
            == expected_audio_tokens
            + 200
            + request_builders.fun_asr_prompt_overhead_tokens(tokenizer)
        )
        build_kwargs.clear()
        build_kwargs.update(overrides)
        prefill_bs = overrides.get("cuda_graph_bs_prefill")
        server_args = SimpleNamespace(**overrides)
        server_args.mm_attention_backend = None
        server_args.cuda_graph_config = SimpleNamespace(
            prefill=SimpleNamespace(
                backend=overrides.get("cuda_graph_backend_prefill", "disabled"),
                bs=prefill_bs,
                max_bs=overrides.get("cuda_graph_max_bs_prefill"),
            )
        )
        return server_args

    model_worker = SimpleNamespace(
        gpu_id=0,
        model_runner=SimpleNamespace(model=object()),
    )
    infrastructure = (
        model_worker,
        object(),
        object(),
        object(),
        object(),
    )

    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_server_args_builder,
    )
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        lambda *args, **kwargs: (
            infra_kwargs.append(dict(kwargs)) or False,
            infrastructure,
        ),
    )
    monkeypatch.setattr(
        engine_factory,
        "validate_generation_batch_policy",
        lambda **kwargs: validations.append(kwargs),
    )

    scheduler = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", total_gpu_memory_fraction=0.85
    )
    assert infra_kwargs[-1]["total_gpu_memory_fraction"] == 0.85

    assert build_kwargs["cuda_graph_max_bs"] == 64
    assert build_kwargs["cuda_graph_bs"] == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
    ]
    assert build_kwargs["cuda_graph_backend_prefill"] == "breakable"
    assert build_kwargs["cuda_graph_bs_prefill"] == build_default_prefill_cuda_graph_bs(
        256
    )
    assert infra_kwargs[-1]["enable_prefill_input_embeds"] is True
    # note (luojiaxuan): Fun-ASR does not declare the full prefill backend, so
    # the builder must hand the validator the breakable-only set.
    assert validations == [
        {
            "model_name": "Fun-ASR",
            "server_args": scheduler.server_args,
            "allowed_prefill_backends": ("breakable",),
        }
    ]
    assert adapter_kwargs["audio_encoder_service"] is encoder_services[0]
    assert scheduler.request_build_max_workers == 8
    assert scheduler.request_build_max_pending == 32
    assert stream_builder_calls == [
        {"tokenizer": tokenizer, "min_emit_interval_s": 0.05}
    ]
    assert scheduler.stream_output_builder is stream_output_builder
    assert scheduler.enable_async_decode is True
    assert scheduler.async_decode_min_batch_size == 1
    assert scheduler.prefill_coalesce_requests == 16
    assert scheduler.prefill_coalesce_wait_ms == 24.0
    assert scheduler.prefill_coalesce_when_idle is True
    assert scheduler.prefill_coalesce_requires_pending_builds is True
    assert scheduler.prefill_coalesce_after_builds_during_decode is True
    scheduler.shutdown_callback()
    assert encoder_services[0].close_calls == 1

    scheduler_without_service = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", enable_pre_lm_encoder=False
    )
    assert scheduler_without_service.shutdown_callback is None

    scheduler_graph_disabled = fun_asr_stages.create_sglang_fun_asr_executor(
        "dummy", server_args_overrides={"disable_cuda_graph": True}
    )
    assert build_kwargs["cuda_graph_backend_prefill"] == "disabled"
    assert "cuda_graph_bs_prefill" not in build_kwargs
    assert "enable_prefill_input_embeds" not in infra_kwargs[-1]
    scheduler_graph_disabled.shutdown_callback()

    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("factory failed")),
    )

    with pytest.raises(RuntimeError, match="factory failed"):
        fun_asr_stages.create_sglang_fun_asr_executor("dummy")

    assert encoder_services[2].close_calls == 1


def apple_builder(monkeypatch):
    monkeypatch.setattr(fun_asr_builder.current_platform, "is_mps", lambda: True)
    captured = []
    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder,
        "build",
        lambda self, *args, **kwargs: captured.append(self),
    )
    fun_asr_stages.create_sglang_fun_asr_executor("dummy")
    builder = captured[0]
    builder.device = "mps"
    builder.context_length = 300
    return builder


def test_apple_profile_skips_cuda_resources_and_uses_greedy_requests(monkeypatch):
    builder = apple_builder(monkeypatch)
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["max_running_requests"] == 1
    assert defaults["disable_cuda_graph"]
    assert defaults["disable_radix_cache"]
    assert defaults["chunked_prefill_size"] == -1
    overrides = {"enable_torch_compile": True}
    builder.adjust_overrides(overrides)
    assert overrides["enable_torch_compile"] is False
    builder.enable_encoder_cuda_graph = True
    builder.enable_encoder_torch_compile = True
    # Dummy models cannot compile or run an encoder; the Apple path should not try.
    builder.setup_model_resources(
        object(), object(), generation_cuda_graph_enabled=False
    )
    builder.setup_runtime_resources(object(), object())
    assert builder.audio_encoder_service is None
    options = builder.extra_scheduler_kwargs()
    assert options["enable_async_decode"] is False
    assert options["prefill_coalesce_requests"] == 0
    assert options["request_build_max_workers"] == 1
    monkeypatch.setattr(
        request_builders, "make_fun_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    assert builder.make_adapters(object())["greedy_only"]


@pytest.fixture
def set_gpu_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[int, int], None]]:
    """Answer the hardware probes below the SM predicates, so the predicates themselves run."""

    def set_capability(major: int, minor: int) -> None:
        monkeypatch.setattr(sglang_device, "is_cuda", lambda: True)
        monkeypatch.setattr(sglang_device, "get_device_sm", lambda: major * 10 + minor)
        monkeypatch.setattr(torch.version, "cuda", "13.0")
        monkeypatch.setattr(
            gpu_compat, "get_compute_capability", lambda *args: (major, minor)
        )
        sglang_device.is_sm120_supported.cache_clear()

    yield set_capability
    sglang_device.is_sm120_supported.cache_clear()


@pytest.mark.parametrize(
    "platform,capability,compile_default,requested,expected",
    [
        (CUDAOmniPlatform(), (12, 0), "1", None, True),
        (CUDAOmniPlatform(), (12, 1), "1", None, False),
        (CUDAOmniPlatform(), (9, 0), "1", None, False),
        (CUDAOmniPlatform(), (9, 0), "1", True, True),
        (CUDAOmniPlatform(), (12, 0), "0", None, False),
        (CUDAOmniPlatform(), (12, 0), "1", False, False),
        (XPUOmniPlatform(), (0, 0), "1", None, False),
        (XPUOmniPlatform(), (0, 0), "1", True, False),
        (ROCMOmniPlatform(), (12, 0), "1", None, False),
    ],
)
def test_startup_compiles_the_encoder_by_default_only_on_sm120(
    monkeypatch: pytest.MonkeyPatch,
    set_gpu_capability: Callable[[int, int], None],
    platform: OmniPlatform,
    capability: tuple[int, int],
    compile_default: str,
    requested: bool | None,
    expected: bool,
) -> None:
    set_gpu_capability(*capability)
    monkeypatch.setattr(fun_asr_builder, "init_mm_embedding_cache", lambda size: None)
    monkeypatch.setattr(
        encoder_cuda_graph,
        "FunASREncoderCudaGraphRunner",
        lambda *args, **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setenv("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", compile_default)
    builder = capture_builder(
        monkeypatch,
        enable_encoder_cuda_graph=True,
        enable_encoder_torch_compile=requested,
    )
    monkeypatch.setattr(builder, "uses_torch_mps", lambda: False)
    monkeypatch.setattr(builder, "uses_cpu", lambda: False)
    monkeypatch.setattr(platform, "get_device_graph_backend", lambda device: object())
    monkeypatch.setattr(fun_asr_builder, "current_platform", platform)
    builder.context_length = 100

    def free_memory(
        device: str, *args: object, free_gb: float, **kwargs: object
    ) -> float:
        assert platform.is_cuda(), "a CUDA memory probe fails on other platforms"
        return free_gb

    # The pool limit makes room for the compiled graphs, so only a small card with compile on gets it.
    for free_gb, is_limited in ((11.8, expected), (14.9, False)):
        monkeypatch.setattr(
            fun_asr_builder,
            "get_available_gpu_memory",
            partial(free_memory, free_gb=free_gb),
        )
        overrides: dict[str, object] = {"max_running_requests": 4}
        builder.adjust_overrides(overrides)
        assert overrides.get("max_total_tokens") == (4 * 102 if is_limited else None)
    model = SimpleNamespace(
        audio_tower=torch.nn.Linear(1, 1), multi_modal_projector=None
    )
    builder.setup_model_resources(model, object(), generation_cuda_graph_enabled=True)
    assert model.encoder_cuda_graph_runner.is_encoder_compiled is expected


def test_a_small_card_pool_refuses_a_page_size_sglang_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit counts whole pages, so another page size would make the pool too small."""
    builder = capture_builder(monkeypatch)
    monkeypatch.setattr(builder, "uses_torch_mps", lambda: False)
    monkeypatch.setattr(builder, "uses_cpu", lambda: False)
    monkeypatch.setattr(
        fun_asr_builder, "resolved_view", lambda server_args: server_args
    )
    builder.context_length = 100
    overrides: dict[str, object] = {"max_running_requests": 4}
    builder.cap_kv_pool(overrides, 16)
    assert overrides["max_total_tokens"] == 4 * (7 + 2) * 16
    with pytest.raises(ValueError, match="resolved page_size 64"):
        builder.validate_before_infrastructure(SimpleNamespace(page_size=64))


@pytest.mark.parametrize(
    "has_memory_at_start,captured_graphs,requested_wait,expected_wait",
    [
        (True, 32, None, 0),
        (True, 0, None, 10),
        (False, 0, None, 10),
        (False, 0, 3, 3),
        (True, 32, 3, 3),
    ],
)
def test_the_default_batch_wait_follows_the_captured_graphs(
    monkeypatch: pytest.MonkeyPatch,
    has_memory_at_start: bool,
    captured_graphs: int,
    requested_wait: int | None,
    expected_wait: int,
) -> None:
    """Without graphs a 0 ms wait is slower under load, also when every capture is rejected after the first memory check passed."""
    builder, model = runtime_builder(
        monkeypatch,
        is_compiled=True,
        has_memory_at_start=has_memory_at_start,
        captured_graphs=captured_graphs,
        requested_wait=requested_wait,
    )
    builder.setup_runtime_resources(model, SimpleNamespace(mm_attention_backend=None))
    runner = model.encoder_cuda_graph_runner
    assert runner.precaptured == ([560] if has_memory_at_start else [])
    assert builder.audio_encoder_service.max_batch_wait_ms == expected_wait


def test_uncompiled_graphs_keep_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU without the compile captures its graphs with the first requests and keeps the 10 ms wait."""
    builder, model = runtime_builder(
        monkeypatch,
        is_compiled=False,
        has_memory_at_start=True,
        captured_graphs=0,
        requested_wait=None,
    )
    builder.setup_runtime_resources(model, SimpleNamespace(mm_attention_backend=None))
    assert model.encoder_cuda_graph_runner.precaptured == []
    assert builder.audio_encoder_service.max_batch_wait_ms == 10


def test_a_failed_compile_keeps_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed compile the startup still captures graphs, but with uncompiled layers."""
    builder, model = runtime_builder(
        monkeypatch,
        is_compiled=True,
        has_memory_at_start=True,
        captured_graphs=32,
        requested_wait=None,
    )
    runner = model.encoder_cuda_graph_runner
    runner.compiled_layers = None
    builder.setup_runtime_resources(model, SimpleNamespace(mm_attention_backend=None))
    assert len(runner.graphs) == 32
    assert builder.audio_encoder_service.max_batch_wait_ms == 10


def runtime_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_compiled: bool,
    has_memory_at_start: bool,
    captured_graphs: int,
    requested_wait: int | None,
) -> tuple[fun_asr_builder.FunASREngineBuilder, SimpleNamespace]:
    """A builder whose graph runner captures the given number of graphs at startup."""
    monkeypatch.setattr(fun_asr_builder, "current_platform", CUDAOmniPlatform())
    monkeypatch.setattr(
        fun_asr_builder, "build_cache_namespace", lambda *args, **kwargs: "test"
    )
    monkeypatch.setattr(
        fun_asr_builder,
        "FunASRPreLMEncoderService",
        lambda *args, **kwargs: SimpleNamespace(**kwargs),
    )
    builder = capture_builder(
        monkeypatch,
        enable_encoder_cuda_graph=True,
        enable_encoder_torch_compile=is_compiled,
        pre_lm_max_batch_wait_ms=requested_wait,
    )
    builder.checkpoint_dir = "dummy"
    builder.feature_extractor = None
    monkeypatch.setattr(builder, "uses_torch_mps", lambda: False)
    runner = SimpleNamespace(
        enough_free_gb=lambda: (has_memory_at_start, 1.0),
        precaptured=[],
        graphs={},
        compiled_layers=[] if is_compiled else None,
    )

    def precapture(feat_dim: int) -> None:
        runner.precaptured.append(feat_dim)
        for bucket in range(captured_graphs):
            runner.graphs[bucket] = object()

    runner.precapture = precapture
    model = SimpleNamespace(
        encoder_cuda_graph_runner=runner,
        config=SimpleNamespace(audio_config=SimpleNamespace(input_size=560)),
    )
    return builder, model


@pytest.mark.parametrize(
    "override,match",
    [
        ({"max_running_requests": 2}, "max_running_requests=1"),
        ({"disable_radix_cache": False}, "disabled radix cache"),
        ({"chunked_prefill_size": 128}, "chunked prefill"),
        ({"quantization": "fp8"}, "unquantized"),
    ],
)
def test_apple_rejects_unsupported_runtime_options(monkeypatch, override, match):
    builder = apple_builder(monkeypatch)
    args = {
        **builder.generation_defaults(dtype="bfloat16"),
        "quantization": None,
        **override,
    }
    with pytest.raises(ValueError, match=match):
        builder.validate_before_infrastructure(SimpleNamespace(**args))


def capture_builder(monkeypatch, **stage_kwargs) -> fun_asr_builder.FunASREngineBuilder:
    captured = []
    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder,
        "build",
        lambda self, *args, **kwargs: captured.append(self),
    )
    monkeypatch.setattr(
        request_builders,
        "make_fun_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    fun_asr_stages.create_sglang_fun_asr_executor("dummy", **stage_kwargs)
    return captured[0]


@pytest.fixture
def cuda_platform(monkeypatch) -> None:
    monkeypatch.setattr(fun_asr_builder, "current_platform", CUDAOmniPlatform())


def write_speculators_config(directory: Path) -> None:
    (directory / "config.json").write_text(
        json.dumps(
            {
                "speculators_model_type": "dflash",
                "sample_from_anchor": False,
                "sliding_window_non_causal": False,
                "dtype": "bfloat16",
                "draft_vocab_size": 48000,
                "aux_hidden_state_layer_ids": [2, 14, 25],
                "mask_token_id": 151705,
                "block_size": 8,
                "transformer_layer_config": {"hidden_size": 1024},
            }
        )
    )


@pytest.mark.usefixtures("cuda_platform")
def test_a_full_length_request_fits_the_engine_context_under_a_draft(
    monkeypatch, tmp_path: Path
) -> None:
    """A 30 s clip at the full budget was refused under a draft, while requests keep the
    limit they have without one."""
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.context_length = 286
    overrides: dict[str, object] = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
        "speculative_draft_model_revision": "pinned",
    }

    builder.adjust_overrides(overrides)

    draft_dir = Path(str(overrides["speculative_draft_model_path"]))
    draft_config = json.loads((draft_dir / "config.json").read_text())
    assert draft_config["architectures"] == [DRAFT_ARCHITECTURE]
    assert overrides["speculative_draft_model_revision"] is None
    monkeypatch.setattr(omni_scheduler, "get_decode_reserve", lambda: 16)
    # The scheduler sets max_req_len to one token below the model context.
    scheduler = SimpleNamespace(
        draft_worker=object(),
        enable_plain_fallback=False,
        max_req_len=builder.context_length - 1,
    )
    full_length_request = SimpleNamespace(
        origin_input_ids=[0] * 86, sampling_params=SimpleNamespace(max_new_tokens=200)
    )
    assert (
        omni_scheduler.OmniScheduler.request_kv_capacity_error(
            scheduler, full_length_request
        )
        is None
    )
    assert builder.infra_kwargs() == {
        "supports_speculative_decoding": True,
        "speculative_worker_class": ReducedVocabularyDFlashWorker,
    }
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is False
    monkeypatch.setattr(
        request_builders, "make_fun_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    assert builder.make_adapters(object())["context_length"] == 286
    builder.draft_checkpoint.cleanup()


@pytest.mark.usefixtures("cuda_platform")
def test_the_context_reserve_must_match_the_scheduler(
    monkeypatch, tmp_path: Path
) -> None:
    """The reserve is sized before the server args resolve; a mismatch with what the
    scheduler later reserves would refuse full-length requests at runtime instead."""
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.adjust_overrides(
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
    )
    builder.draft_checkpoint.cleanup()

    monkeypatch.setattr(fun_asr_builder, "get_decode_reserve", lambda: 16)
    builder.validate_after_model_setup(object(), object())
    monkeypatch.setattr(fun_asr_builder, "get_decode_reserve", lambda: 24)
    with pytest.raises(RuntimeError, match="16-token speculative reserve"):
        builder.validate_after_model_setup(object(), object())


@pytest.mark.parametrize(
    ("width_overrides", "draft_width"),
    [
        ({}, 8),
        ({"speculative_num_draft_tokens": 4}, 4),
        ({"speculative_dflash_block_size": 4}, 4),
        ({"speculative_dflash_block_size": 4, "speculative_num_draft_tokens": 4}, 4),
    ],
)
@pytest.mark.usefixtures("cuda_platform")
def test_the_context_reserve_follows_the_served_draft_width(
    monkeypatch,
    tmp_path: Path,
    width_overrides: dict[str, int],
    draft_width: int,
) -> None:
    """A width below the block-8 draft's refused to start the server: the context was
    padded for 8 tokens while SGLang reserves for the width it serves."""
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch)
    builder.context_length = 286
    builder.adjust_overrides(
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            **width_overrides,
        }
    )
    builder.draft_checkpoint.cleanup()
    # note (wilsonzheng0327): the speculative settings SGLang resolves for this width, read by its real reserve function.
    spec = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=draft_width,
    )
    monkeypatch.setattr(allocation_sizing, "get_spec", lambda: spec)
    monkeypatch.setattr(
        allocation_sizing, "max_speculative_num_draft_tokens", lambda: draft_width
    )
    monkeypatch.setattr(
        allocation_sizing, "get_schedule", lambda: SimpleNamespace(page_size=1)
    )
    monkeypatch.setattr(
        allocation_sizing, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1)
    )

    builder.validate_after_model_setup(object(), object())

    assert builder.context_length == 286 + 2 * draft_width + 1


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.usefixtures("cuda_platform")
def test_torch_compile_is_turned_off_only_under_the_draft(
    monkeypatch, tmp_path: Path, with_draft: bool
) -> None:
    """Compile made the draft half as fast as no draft at concurrency 1, while without a draft it still speeds up concurrency 1."""
    write_speculators_config(tmp_path)
    overrides: dict[str, object] = {"enable_torch_compile": True}
    if with_draft:
        overrides["speculative_algorithm"] = "DFLASH"
        overrides["speculative_draft_model_path"] = str(tmp_path)
    else:
        pass
    builder = capture_builder(monkeypatch)

    builder.adjust_overrides(overrides)

    assert overrides["enable_torch_compile"] is not with_draft
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.usefixtures("cuda_platform")
def test_without_a_draft_the_context_and_async_decode_are_unchanged(
    monkeypatch,
) -> None:
    builder = capture_builder(monkeypatch)
    builder.context_length = 286

    builder.adjust_overrides({})
    builder.validate_after_model_setup(object(), object())

    assert builder.context_length == 286
    assert builder.infra_kwargs() == {}
    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is True


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, False),
        (None, True, True),
        (False, True, False),
        (True, False, True),
    ],
)
@pytest.mark.usefixtures("cuda_platform")
def test_early_request_builds_default_on_only_with_a_draft(
    monkeypatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a build starts on arrival only under the draft; an explicit setting reaches the scheduler unchanged."""
    write_speculators_config(tmp_path)
    builder = capture_builder(monkeypatch, early_request_builds=requested)
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    assert builder.extra_scheduler_kwargs()["early_request_builds"] is expected
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.parametrize(
    ("requested", "with_draft", "expected"),
    [
        (None, False, True),
        (None, True, False),
        (True, True, True),
        (False, False, False),
    ],
)
@pytest.mark.usefixtures("cuda_platform")
def test_prefill_hold_during_decode_defaults_off_with_a_draft(
    monkeypatch,
    tmp_path: Path,
    requested: bool | None,
    with_draft: bool,
    expected: bool,
) -> None:
    """By default a prefill is held during decode only without a draft; an explicit setting reaches the scheduler unchanged."""
    write_speculators_config(tmp_path)
    builder = capture_builder(
        monkeypatch, prefill_coalesce_after_builds_during_decode=requested
    )
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
        if with_draft
        else {}
    )

    builder.adjust_overrides(overrides)

    assert (
        builder.extra_scheduler_kwargs()["prefill_coalesce_after_builds_during_decode"]
        is expected
    )
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.parametrize("platform", ["cuda", "xpu"])
@pytest.mark.parametrize("fails", [False, True])
def test_the_stage_releases_the_draft_copy_after_the_build(
    monkeypatch, tmp_path: Path, fails: bool, platform: str
) -> None:
    """Every start, and every failed start, would otherwise leave a copy in the temp
    directory."""
    monkeypatch.setattr(
        fun_asr_builder,
        "current_platform",
        CUDAOmniPlatform() if platform == "cuda" else XPUOmniPlatform(),
    )
    write_speculators_config(tmp_path)
    draft_paths: list[Path] = []

    def build_after_materializing(
        builder, model_path, *, server_args_overrides, **build_options
    ):
        del model_path, build_options
        overrides = dict(server_args_overrides)
        builder.adjust_overrides(overrides)
        draft_paths.append(Path(str(overrides["speculative_draft_model_path"])))
        assert draft_paths[0].is_dir()
        if fails:
            raise RuntimeError("engine failed")
        else:
            return "scheduler"

    monkeypatch.setattr(
        fun_asr_builder.FunASREngineBuilder, "build", build_after_materializing
    )
    overrides = {
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(tmp_path),
    }

    if fails:
        with pytest.raises(RuntimeError, match="engine failed"):
            fun_asr_stages.create_sglang_fun_asr_executor(
                "dummy", server_args_overrides=overrides
            )
    else:
        assert (
            fun_asr_stages.create_sglang_fun_asr_executor(
                "dummy", server_args_overrides=overrides
            )
            == "scheduler"
        )

    assert not draft_paths[0].exists()


@pytest.mark.parametrize(
    ("overrides", "is_cuda", "message"),
    [
        ({"speculative_algorithm": "EAGLE3"}, True, "supports DFLASH"),
        ({"speculative_algorithm": "DFLASH"}, True, "needs speculative_draft"),
        (
            {"speculative_draft_model_path": "draft"},
            True,
            "needs a speculative_algorithm",
        ),
        (
            {
                "speculative_algorithm": "DFLASH",
                "speculative_draft_model_path": "draft",
            },
            False,
            "needs a CUDA GPU",
        ),
    ],
)
def test_unservable_speculative_settings_are_refused_before_the_engine_starts(
    monkeypatch,
    overrides: dict[str, object],
    is_cuda: bool,
    message: str,
) -> None:
    """Each of these otherwise fails deep in startup or silently serves no draft."""
    platform = CUDAOmniPlatform() if is_cuda else CPUOmniPlatform()
    monkeypatch.setattr(fun_asr_builder, "current_platform", platform)
    monkeypatch.setattr(
        fun_asr_builder, "srt_platforms", SimpleNamespace(current_platform=platform)
    )
    builder = capture_builder(monkeypatch)
    builder.device = "cuda:0" if is_cuda else "cpu"
    normalized_overrides = build_generation_batch_overrides(
        server_args_overrides=dict(overrides),
        **builder.generation_defaults(dtype="bfloat16"),
    )

    with pytest.raises(ValueError, match=message):
        builder.adjust_overrides(normalized_overrides)


def test_dflash_worker_reaches_the_decoder_through_the_outer_model() -> None:
    """The worker addresses the outer model; its decoder owns the embedding, the head
    and the capture."""
    captured_layer_ids: list[list[int]] = []
    decoder_embedding = object()
    decoder_head = object()
    model = object.__new__(fun_asr_model.FunAsrNanoForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = SimpleNamespace(
        get_input_embeddings=lambda: decoder_embedding,
        lm_head=decoder_head,
        set_dflash_layers_to_capture=captured_layer_ids.append,
    )

    model.set_dflash_layers_to_capture([1, 13, 24])

    assert model.get_input_embeddings() is decoder_embedding
    assert model.lm_head is decoder_head
    assert captured_layer_ids == [[1, 13, 24]]


@pytest.mark.parametrize("platform", ["cpu", "cuda", "xpu"])
def test_verify_applies_repetition_penalty_where_the_draft_runs(
    monkeypatch, platform: str
) -> None:
    """Realtime requests set repetition_penalty once a session carries a transcript prefix, so the draft must not refuse it on CUDA or XPU."""
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        fun_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    monkeypatch.setattr(
        platforms.current_platform, "get_device", lambda index: "cpu", raising=False
    )
    builder = capture_builder(monkeypatch)

    model_runner = builder.make_model_runner(
        SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=object())),
        SimpleNamespace(),
    )

    assert model_runner.speculative_repetition_penalty_owner == (
        "verify_logits" if platform in ("cuda", "xpu") else None
    )


def test_fun_asr_applies_platform_attention_defaults_on_consumer_rdna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fun-ASR delegates consumer RDNA attention defaults to the shared platform hook while preserving explicit overrides and CPU stages."""
    monkeypatch.setattr(platforms, "current_platform", ROCMOmniPlatform())
    monkeypatch.setattr(
        fun_asr_builder, "get_visible_gpu_sm_version", lambda gpu_id: None
    )
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1201")
    builder = capture_builder(monkeypatch)
    builder.gpu_id = 1

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={
            "attention_backend": "aiter",
            "mm_attention_backend": "aiter_attn",
            "enable_lean_attention": True,
        },
    )

    assert overrides["attention_backend"] == "triton"
    assert overrides["mm_attention_backend"] == "triton_attn"
    assert overrides["enable_lean_attention"] is False
    assert explicit_overrides["attention_backend"] == "aiter"
    assert explicit_overrides["mm_attention_backend"] == "aiter_attn"
    assert explicit_overrides["enable_lean_attention"] is True
    assert queried_gpu_ids == [1, 1]

    builder.device = "cpu"
    cpu_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    assert cpu_overrides.get("attention_backend") is None
    assert cpu_overrides.get("mm_attention_backend") is None
    assert cpu_overrides.get("enable_lean_attention") is None
    assert queried_gpu_ids == [1, 1]
