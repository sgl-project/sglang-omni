# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.arg_groups import memory_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.server_args import ServerArgs
from transformers import WhisperConfig

import sglang_omni.models.whisper_asr.config as whisper_asr_config
import sglang_omni.models.whisper_asr.stages as whisper_asr_stages
import sglang_omni.scheduling.bootstrap as bootstrap
import sglang_omni.scheduling.engine_factory as engine_factory
import sglang_omni.scheduling.omni_scheduler as omni_scheduler
import sglang_omni.scheduling.sglang_backend as sglang_backend
import sglang_omni.utils.cuda_graph_batch_validator as cuda_graph_batch_validator
from sglang_omni import platforms
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.model_runner.whisper_prefill_cuda_graph_runner import (
    WhisperPrefillCudaGraphRunner,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.models.whisper_asr import engine_builder as whisper_asr_builder
from sglang_omni.models.whisper_asr import request_builders as whisper_request_builders
from sglang_omni.models.whisper_asr.config import (
    WhisperASRFactoryArgs,
    WhisperASRPipelineConfig,
)
from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder
from sglang_omni.models.whisper_asr.sglang_model import WhisperForConditionalGeneration
from sglang_omni.models.whisper_asr.text_streaming import (
    ExactWhisperStreamOutputBuilder,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.musa import MUSAOmniPlatform
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    build_generation_batch_overrides,
)


def encoder_graph_builder(**kwargs):
    from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder

    params = {
        "encoder_attention_backend": "auto",
        "max_running_requests": 16,
        "max_new_tokens": 32,
        "mem_fraction_static": 0.2,
        "enable_encoder_cuda_graph": True,
    }
    params.update(kwargs)
    builder = WhisperASREngineBuilder(**params)
    builder.processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(nb_max_frames=3000)
    )
    builder.encoder_token_count = 1500
    return builder


def test_decode_host_lengths_do_not_require_encoder_or_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = encoder_graph_builder(
        enable_encoder_cuda_graph=False, enable_dense_prefill_cuda_graph=False
    )
    builder.sglang_runner = Mock()
    install = Mock()
    monkeypatch.setattr(whisper_asr_builder, "is_flashinfer_available", lambda: True)
    monkeypatch.setattr(
        whisper_asr_builder,
        "envs",
        SimpleNamespace(
            SGLANG_ENABLE_METADATA_GLUE_GRAPH=SimpleNamespace(get=lambda: False)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        whisper_asr_builder, "install_decode_host_lengths", install, raising=False
    )

    builder.setup_model_resources(
        None, SimpleNamespace(), generation_cuda_graph_enabled=False
    )
    install.assert_not_called()
    builder.setup_model_resources(
        None, SimpleNamespace(), generation_cuda_graph_enabled=True
    )
    install.assert_called_once_with(
        builder.sglang_runner, reuse_cross_attention_plan=False
    )


def test_whisper_encoder_cuda_graph_setup_is_ordered_after_generation_graphs(
    monkeypatch,
) -> None:
    calls: list[tuple[list[int], int]] = []
    builder = encoder_graph_builder(max_running_requests=4)
    assert builder.encoder_graph_batch_buckets == (1, 2, 4, 8, 12, 16)
    model = SimpleNamespace(
        init_encoder_graphs=lambda buckets, feature_len: calls.append(
            (list(buckets), feature_len)
        )
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_prefill_tokens=4096, max_running_requests=4),
    )

    builder.setup_model_resources(
        model,
        server_args=SimpleNamespace(),
        generation_cuda_graph_enabled=True,
    )
    assert calls == [([1, 2, 4], 3000)]

    builder.setup_model_resources(
        model,
        server_args=SimpleNamespace(),
        generation_cuda_graph_enabled=False,
    )
    assert calls == [([1, 2, 4], 3000)]


def test_whisper_default_encoder_graph_buckets_follow_prefill_without_pre_lm(
    monkeypatch,
) -> None:
    calls: list[list[int]] = []
    builder = encoder_graph_builder(
        enable_pre_lm_encoder=False,
        max_running_requests=32,
    )
    model = SimpleNamespace(
        init_encoder_graphs=lambda buckets, feature_len: calls.append(list(buckets))
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_prefill_tokens=6144, max_running_requests=32),
    )

    builder.setup_model_resources(
        model,
        server_args=SimpleNamespace(),
        generation_cuda_graph_enabled=True,
    )

    assert calls == [[1, 2, 4]]


@pytest.mark.parametrize(
    ("builder_kwargs", "max_prefill_tokens", "expected"),
    [
        ({"pre_lm_max_batch_size": 8}, 4096, [1, 4, 8]),
        ({"enable_pre_lm_encoder": False}, 8192, [1, 4]),
    ],
    ids=["pre_lm", "prefill_without_pre_lm"],
)
def test_whisper_encoder_cuda_graph_buckets_are_filtered(
    monkeypatch,
    builder_kwargs: dict[str, object],
    max_prefill_tokens: int,
    expected: list[int],
) -> None:
    calls: list[list[int]] = []
    builder = encoder_graph_builder(
        encoder_graph_batch_buckets=[8, 1, 4, 4, 16],
        **builder_kwargs,
    )
    model = SimpleNamespace(
        init_encoder_graphs=lambda buckets, feature_len: calls.append(list(buckets))
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(
            max_prefill_tokens=max_prefill_tokens,
            max_running_requests=16,
        ),
    )

    builder.setup_model_resources(
        model,
        server_args=SimpleNamespace(),
        generation_cuda_graph_enabled=True,
    )

    assert calls == [expected]


def test_whisper_disables_chunked_prefill_for_atomic_encoder_prefix() -> None:
    from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder

    builder = WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )
    defaults = builder.generation_defaults(dtype="float16")

    assert defaults["max_prefill_tokens"] == 6144
    assert defaults["chunked_prefill_size"] == 0

    overrides = {"chunked_prefill_size": 0}
    builder.adjust_overrides(overrides)
    assert overrides["chunked_prefill_size"] == 0
    assert overrides["enable_custom_logit_processor"] is True

    with pytest.raises(ValueError, match="encoder prefix must be admitted atomically"):
        builder.adjust_overrides({"chunked_prefill_size": 4096})


@pytest.mark.parametrize(
    ("platform_type", "expected_backend"),
    [
        (XPUOmniPlatform, "torch_native"),
        (ROCMOmniPlatform, "torch_native"),
        (CUDAOmniPlatform, None),
        (CPUOmniPlatform, None),
    ],
)
def test_whisper_encoder_decoder_attention_backend_defaults(
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
    expected_backend: str | None,
) -> None:
    """ROCm and XPU default Whisper to torch_native; CUDA and CPU leave it unset."""
    monkeypatch.setattr(whisper_asr_builder, "current_platform", platform_type())
    defaults = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    ).generation_defaults(dtype="float16")

    if expected_backend is None:
        assert "attention_backend" not in defaults
    else:
        assert defaults["attention_backend"] == expected_backend


def test_whisper_rocm_explicit_attention_backend_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit attention_backend overrides must take precedence over ROCm's torch_native default."""
    monkeypatch.setattr(whisper_asr_builder, "current_platform", ROCMOmniPlatform())
    builder = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )

    default_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16"),
        server_args_overrides={"attention_backend": "aiter"},
    )

    assert default_overrides["attention_backend"] == "torch_native"
    assert explicit_overrides["attention_backend"] == "aiter"


def test_whisper_cpu_stage_keeps_attention_default_unset_on_rocm_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Whisper stage placed on cpu on a ROCm host must not receive ROCm's attention default."""
    monkeypatch.setattr(whisper_asr_builder, "current_platform", ROCMOmniPlatform())
    builder = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )
    builder.device = "cpu"

    defaults = builder.generation_defaults(dtype="float16")
    overrides = build_generation_batch_overrides(**defaults)

    assert "attention_backend" not in defaults
    assert overrides.get("attention_backend") is None


@pytest.mark.parametrize(
    ("platform_type", "memory_fraction", "expected_memory_fraction"),
    [
        (NPUOmniPlatform, None, 0.50),
        (CUDAOmniPlatform, None, 0.85),
        (NPUOmniPlatform, 0.85, 0.85),
        (CUDAOmniPlatform, 0.50, 0.50),
    ],
)
def test_whisper_config_memory_default_and_overrides_reach_server_args(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform_type: type[OmniPlatform],
    memory_fraction: float | None,
    expected_memory_fraction: float,
) -> None:
    platform = platform_type()
    monkeypatch.setattr(whisper_asr_config, "current_platform", platform)
    monkeypatch.setattr(whisper_asr_builder, "current_platform", platform)
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(
        memory_hook, "get_device_memory_capacity", lambda device: 64 * 1024
    )
    monkeypatch.setattr(npu_utils, "get_npu_memory_capacity", lambda: 64 * 1024)
    WhisperConfig(architectures=["WhisperForConditionalGeneration"]).save_pretrained(
        tmp_path
    )
    config = WhisperASRPipelineConfig(model_path=str(tmp_path))
    if memory_fraction is not None:
        config.stage_named("asr").engine.mem_fraction_static = memory_fraction
    else:
        pass

    def build_server_args(
        builder: WhisperASREngineBuilder,
        checkpoint_dir: str,
        *,
        device: str | None,
        gpu_id: int | None,
        dtype: str,
        server_args_overrides: Mapping[str, object] | None,
    ) -> ServerArgs:
        builder.encoder_token_count = 1500
        overrides = build_generation_batch_overrides(
            **builder.generation_defaults(dtype=dtype),
            server_args_overrides=server_args_overrides,
        )
        builder.adjust_overrides(overrides)
        return sglang_backend.build_sglang_server_args(
            checkpoint_dir, context_length=1988, **overrides
        )

    monkeypatch.setattr(WhisperASREngineBuilder, "build", build_server_args)
    server_args = whisper_asr_stages.create_sglang_whisper_asr_executor(
        **resolve_stage_factory_args(config.stage_named("asr"), config)
    )
    assert resolved_view(server_args).mem_fraction_static == expected_memory_fraction


@pytest.mark.parametrize(
    "platform_type,explicit,expected",
    [
        (CUDAOmniPlatform, None, True),
        (CUDAOmniPlatform, False, False),
        (NPUOmniPlatform, None, False),
        (ROCMOmniPlatform, None, False),
        (MUSAOmniPlatform, None, False),
    ],
)
def test_whisper_dense_prefill_defaults_on_for_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
    explicit: bool | None,
    expected: bool,
) -> None:
    """CUDA serves the dense prefill graph by default, and an explicit setting still wins."""
    monkeypatch.setattr(whisper_asr_config, "current_platform", platform_type())
    config = WhisperASRPipelineConfig(model_path="openai/whisper-large-v3")
    if explicit is not None:
        config.stage_named("asr").factory.enable_dense_prefill_cuda_graph = explicit
    else:
        pass
    args = resolve_stage_factory_args(config.stage_named("asr"), config)
    factory_default = (
        inspect.signature(whisper_asr_stages.create_sglang_whisper_asr_executor)
        .parameters["enable_dense_prefill_cuda_graph"]
        .default
    )
    assert args.get("enable_dense_prefill_cuda_graph", factory_default) is expected


def test_whisper_breakable_prefill_graph_policy() -> None:
    builder = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )
    builder.encoder_token_count = 1500
    merged = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16"),
    )

    builder.adjust_overrides(merged)

    assert builder.supports_breakable_prefill_cuda_graph
    assert merged["cuda_graph_backend_prefill"] == CudaGraphBackend.BREAKABLE
    max_prefill_tokens = merged["max_prefill_tokens"]
    encoder_tokens, decoder_tokens_per_request = 1500, 224 + 8
    admitted_requests = max_prefill_tokens // (
        encoder_tokens + decoder_tokens_per_request
    )
    assert admitted_requests == 3
    expected_cap = admitted_requests * decoder_tokens_per_request
    assert expected_cap == 696
    assert merged["cuda_graph_max_bs_prefill"] == expected_cap
    assert merged["cuda_graph_bs_prefill"] == build_default_prefill_cuda_graph_bs(
        expected_cap
    )


@pytest.mark.parametrize("platform_type", [CUDAOmniPlatform, NPUOmniPlatform])
@pytest.mark.parametrize(
    "explicit_overrides",
    [
        {},
        {"disable_decode_cuda_graph": False},
        {"disable_decode_cuda_graph": True},
        {"cuda_graph_backend_decode": "full"},
        {"cuda_graph_config": {"decode": {"backend": "full"}}},
        {"enable_torch_compile": True},
    ],
)
def test_whisper_decode_graph_policy_reaches_server_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
    explicit_overrides: dict[str, object],
) -> None:
    """NPU defaults must avoid decode capture without disabling prefill or hiding overrides."""
    platform = platform_type()
    monkeypatch.setattr(whisper_asr_builder, "current_platform", platform)
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(
        memory_hook, "get_device_memory_capacity", lambda device: 64 * 1024
    )
    monkeypatch.setattr(npu_utils, "get_npu_memory_capacity", lambda: 64 * 1024)
    WhisperConfig(architectures=["WhisperForConditionalGeneration"]).save_pretrained(
        tmp_path
    )
    builder = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=4,
        max_new_tokens=32,
        mem_fraction_static=0.50,
    )
    builder.encoder_token_count = 1500
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16"),
        server_args_overrides=explicit_overrides,
    )
    builder.adjust_overrides(overrides)
    server_args = sglang_backend.build_sglang_server_args(
        str(tmp_path), context_length=1988, **overrides
    )
    resolved = resolved_view(server_args)
    assert resolved.device == platform.device_type
    has_decode_override = any(
        key in explicit_overrides
        for key in (
            "disable_decode_cuda_graph",
            "cuda_graph_backend_decode",
            "cuda_graph_config",
        )
    )
    if has_decode_override:
        expected_decode = (
            "disabled"
            if explicit_overrides.get("disable_decode_cuda_graph") is True
            else "full"
        )
    else:
        expected_decode = "disabled" if platform.is_npu() else "full"
    assert resolved.cuda_graph_config.decode.backend == expected_decode
    assert resolved.cuda_graph_config.prefill.backend == "breakable"
    assert resolved.enable_torch_compile is bool(
        explicit_overrides.get("enable_torch_compile", False)
    )
    assert resolved.mem_fraction_static == 0.50


def test_whisper_prefill_graph_cap_covers_shorter_request_batches() -> None:
    builder = whisper_asr_builder.WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=3,
        max_new_tokens=256,
        mem_fraction_static=0.2,
    )
    builder.encoder_token_count = 1500
    merged = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="float16"),
        server_args_overrides={"max_prefill_tokens": 5120},
    )

    builder.adjust_overrides(merged)

    assert merged["cuda_graph_max_bs_prefill"] == 620
    assert 3 * 192 <= merged["cuda_graph_max_bs_prefill"]
    assert 3 * 192 in merged["cuda_graph_bs_prefill"]
    assert merged["cuda_graph_bs_prefill"] == build_default_prefill_cuda_graph_bs(620)


def test_whisper_prefill_coalescing_defaults_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(whisper_asr_builder, "current_platform", CUDAOmniPlatform())
    builder = WhisperASREngineBuilder(
        encoder_attention_backend="auto",
        max_running_requests=16,
        max_new_tokens=32,
        mem_fraction_static=0.2,
    )

    scheduler_kwargs = builder.extra_scheduler_kwargs()
    stream_builder = scheduler_kwargs.pop("stream_output_builder")
    assert isinstance(stream_builder, ExactWhisperStreamOutputBuilder)
    assert stream_builder.tokenizer is builder.tokenizer
    assert stream_builder.interval_seconds == 0.05
    assert scheduler_kwargs == {
        "enable_async_decode": True,
        "async_decode_min_batch_size": 1,
        "request_build_max_workers": 8,
        "request_build_max_pending": 16,
        "prefill_coalesce_requests": 2,
        "prefill_coalesce_wait_ms": 6.0,
        "prefill_coalesce_when_idle": True,
        "prefill_coalesce_requires_pending_builds": True,
        "prefill_coalesce_after_builds_during_decode": False,
    }


def test_whisper_rejects_invalid_pre_lm_batch_knobs() -> None:
    from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder

    with pytest.raises(ValueError, match="pre_lm_max_batch_size must be >= 1"):
        WhisperASREngineBuilder(
            encoder_attention_backend="auto",
            max_running_requests=4,
            max_new_tokens=32,
            mem_fraction_static=0.2,
            pre_lm_max_batch_size=0,
        )
    with pytest.raises(ValueError, match="pre_lm_max_batch_wait_ms must be >= 0"):
        WhisperASREngineBuilder(
            encoder_attention_backend="auto",
            max_running_requests=4,
            max_new_tokens=32,
            mem_fraction_static=0.2,
            pre_lm_max_batch_wait_ms=-1,
        )


def test_whisper_asr_config_uses_single_batched_stage() -> None:
    config = WhisperASRPipelineConfig(model_path="openai/whisper-large-v3")

    assert config.entry_stage == "asr"
    assert [stage.name for stage in config.stages] == ["asr"]
    assert config.terminal_stages == ["asr"]
    assert config.gpu_placement == {"asr": 0}
    stage = config.stages[0]
    assert stage.factory_path.endswith("create_sglang_whisper_asr_executor")
    assert stage.engine.max_running_requests == 64
    factory = stage.factory
    assert factory.device is None
    assert stage.gpu == 0
    assert factory.enable_encoder_cuda_graph is True
    assert factory.request_build_max_workers == 8
    assert factory.enable_async_decode is True
    assert factory.async_decode_min_batch_size == 1
    assert factory.request_build_max_pending == 16
    assert factory.prefill_coalesce_requests == 2
    assert factory.prefill_coalesce_wait_ms == 6.0
    assert factory.prefill_coalesce_when_idle is True
    assert factory.prefill_coalesce_requires_pending_builds is True
    assert factory.prefill_coalesce_after_builds_during_decode is False
    assert factory.enable_pre_lm_encoder is True
    assert factory.pre_lm_cache_max_entries == 1024
    # None: the byte budget is derived from the entry count.
    assert factory.pre_lm_cache_size_bytes is None
    assert factory.pre_lm_max_batch_size == 8
    assert factory.pre_lm_max_batch_wait_ms == 0
    assert (factory.model_extra or {}).get("max_prefill_tokens") is None
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("WhisperForConditionalGeneration")
        is WhisperASRPipelineConfig
    )


@pytest.mark.parametrize("encoder_attention_backend", [None, "auto", "sdpa", "fa4"])
def test_whisper_asr_threads_explicit_cuda_graph_bs(
    monkeypatch: pytest.MonkeyPatch, encoder_attention_backend: str | None
) -> None:
    cuda_platform = CUDAOmniPlatform()
    monkeypatch.setattr(platforms, "current_platform", cuda_platform)
    monkeypatch.setattr(whisper_asr_builder, "current_platform", cuda_platform)
    build_kwargs: dict[str, object] = {}
    scheduler_kwargs: dict[str, object] = {}
    graph_init_calls: list[object] = []
    attest_calls: list[tuple[object, object]] = []
    fake_processor = SimpleNamespace(
        tokenizer=object(),
        feature_extractor=SimpleNamespace(nb_max_frames=3000),
    )
    fake_generation_config = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: SimpleNamespace(
            no_timestamps_token_id=50364, lang_to_id={"<|en|>": 50259}
        )
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                    max_target_positions=448
                )
            ),
            AutoProcessor=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: fake_processor
            ),
            GenerationConfig=fake_generation_config,
        ),
    )
    monkeypatch.setattr(whisper_asr_builder, "GenerationConfig", fake_generation_config)
    monkeypatch.setattr(
        whisper_request_builders,
        "make_whisper_scheduler_adapters",
        lambda **kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        engine_factory,
        "ModelRunner",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: object(),
    )

    def fake_scheduler(**kwargs):
        scheduler_kwargs.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(omni_scheduler, "OmniScheduler", fake_scheduler)

    def fake_server_args_builder(model_path, context_length, **overrides):
        build_kwargs["context_length"] = context_length
        build_kwargs.update(overrides)
        server_args = SimpleNamespace(**overrides)
        for name, default in (
            ("attn_cp_size", 1),
            ("dcp_size", 1),
            ("lora_paths", None),
            ("enable_lora", None),
            ("moe_a2a_backend", "none"),
        ):
            if not hasattr(server_args, name):
                setattr(server_args, name, default)
        server_args.cuda_graph_config = SimpleNamespace(
            decode=SimpleNamespace(
                max_bs=overrides["cuda_graph_max_bs"],
                bs=overrides["cuda_graph_bs"],
            ),
            prefill=SimpleNamespace(
                backend=overrides.get("cuda_graph_backend_prefill", "disabled"),
                bs=overrides.get("cuda_graph_bs_prefill"),
                max_bs=overrides.get("cuda_graph_max_bs_prefill"),
            ),
        )
        server_args._cuda_graph_config_locked = (
            {  # noqa: leading-underscore  # upstream name
                ("prefill", field)
                for field, key in (
                    ("backend", "cuda_graph_backend_prefill"),
                    ("bs", "cuda_graph_bs_prefill"),
                )
                if key in overrides
            }
        )
        return server_args

    def fake_create_infrastructure(server_args, gpu_id, **kwargs):
        model = SimpleNamespace(
            model=SimpleNamespace(
                decoder=SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=torch.empty(0))
                )
            )
        )
        model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=model, attn_backend=None, decode_cuda_graph_runner=None
            )
        )
        return True, (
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
        fake_create_infrastructure,
    )
    monkeypatch.setattr(
        bootstrap,
        "init_sglang_cuda_graphs",
        lambda model_worker: graph_init_calls.append(model_worker),
    )
    monkeypatch.setattr(
        cuda_graph_batch_validator,
        "attest_prefill_cuda_graphs",
        lambda model_runner, *, operator_selected: attest_calls.append(
            (model_runner, operator_selected)
        ),
    )

    factory = WhisperASRFactoryArgs(
        encoder_attention_backend=encoder_attention_backend or "auto",
        enable_pre_lm_encoder=False,
        enable_async_decode=False,
        async_decode_min_batch_size=4,
    )
    factory_kwargs = factory.model_dump(exclude_none=True)
    if encoder_attention_backend is None:
        factory_kwargs.pop("encoder_attention_backend")
    whisper_asr_stages.create_sglang_whisper_asr_executor(
        "dummy",
        device="cuda",
        gpu_id=0,
        **factory_kwargs,
        server_args_overrides={"json_model_override_args": '{"test_setting": 7}'},
    )

    assert json.loads(build_kwargs["json_model_override_args"]) == {
        "encoder_attention_backend": encoder_attention_backend or "auto",
        "test_setting": 7,
    }
    assert build_kwargs["cuda_graph_max_bs"] == 64
    assert build_kwargs["cuda_graph_bs"] == [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]
    # note (jiannan-17): context_length = encoder_token_count + max_prev_tokens + max_new_tokens + 8
    assert build_kwargs["context_length"] == 1500 + 224 + 256 + 8
    assert build_kwargs["chunked_prefill_size"] == 0
    assert build_kwargs["enable_custom_logit_processor"] is True
    assert build_kwargs["max_prefill_tokens"] == 6144
    assert build_kwargs["mem_fraction_static"] == 0.85
    assert scheduler_kwargs["enable_async_decode"] is False
    assert scheduler_kwargs["async_decode_min_batch_size"] == 4
    assert build_kwargs["cuda_graph_backend_prefill"] == CudaGraphBackend.BREAKABLE
    admitted_requests = build_kwargs["max_prefill_tokens"] // (1500 + (224 + 8))
    assert admitted_requests == 3
    expected_cap = admitted_requests * (224 + 8)
    assert expected_cap == 696
    assert build_kwargs["cuda_graph_max_bs_prefill"] == expected_cap
    assert build_kwargs["cuda_graph_bs_prefill"] == build_default_prefill_cuda_graph_bs(
        expected_cap
    )
    assert len(graph_init_calls) == 1
    assert len(attest_calls) == 1


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_dense_prefill_capture_is_cuda_only_and_bounded_by_capacity(
    monkeypatch: pytest.MonkeyPatch, device_type: str, enabled: bool
) -> None:
    """Other devices must not enter torch.cuda capture during resource setup."""
    captured_request_counts: list[int] = []

    class DenseCapture:
        def __init__(
            self,
            model: WhisperForConditionalGeneration,
            pool: MHATokenToKVPool,
            *,
            encoder_token_count: int,
            max_requests: int,
            prompt_lengths: tuple[int, ...],
        ) -> None:
            self.max_requests: int = max_requests

        def capture(self) -> None:
            captured_request_counts.append(self.max_requests)

    builder = encoder_graph_builder(
        enable_encoder_cuda_graph=False,
        enable_dense_prefill_cuda_graph=enabled,
        max_running_requests=2,
    )
    graph_runner = object.__new__(WhisperPrefillCudaGraphRunner)
    graph_runner.dense_prefill_runner = None
    builder.sglang_runner = SimpleNamespace(
        prefill_cuda_graph_runner=graph_runner,
        token_to_kv_pool=object(),
        attn_backend=None,
        decode_cuda_graph_runner=None,
    )
    model = SimpleNamespace(
        model=SimpleNamespace(
            decoder=SimpleNamespace(
                embed_tokens=SimpleNamespace(
                    weight=SimpleNamespace(device=SimpleNamespace(type=device_type))
                )
            )
        )
    )
    monkeypatch.setattr(whisper_asr_builder, "WhisperDensePrefillRunner", DenseCapture)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_prefill_tokens=6144, max_running_requests=2),
    )
    builder.setup_model_resources(
        model, SimpleNamespace(), generation_cuda_graph_enabled=True
    )
    assert builder.sglang_runner.prefill_cuda_graph_runner is graph_runner
    if device_type == "cuda" and enabled:
        assert captured_request_counts == [2]
        assert isinstance(graph_runner.dense_prefill_runner, DenseCapture)
    else:
        assert captured_request_counts == []
        assert graph_runner.dense_prefill_runner is None
