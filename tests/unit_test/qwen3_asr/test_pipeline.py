# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)

import sglang_omni.models.qwen3_asr.engine_builder as qwen3_asr_builder
import sglang_omni.models.qwen3_asr.stages as qwen3_asr_stages
import sglang_omni.platforms as platforms
import sglang_omni.scheduling.bootstrap as bootstrap
import sglang_omni.scheduling.engine_factory as engine_factory
import sglang_omni.scheduling.omni_scheduler as omni_scheduler
import sglang_omni.scheduling.sglang_backend as sglang_backend
import sglang_omni.utils.cuda_graph_batch_validator as cuda_graph_batch_validator
import sglang_omni.utils.device as device_utils
from sglang_omni.models.qwen3_asr import request_builders
from sglang_omni.models.qwen3_asr.config import Qwen3ASRPipelineConfig
from sglang_omni.models.qwen3_asr.engine_builder import Qwen3ASREngineBuilder
from sglang_omni.models.qwen3_asr.stages import create_sglang_qwen3_asr_executor
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.mps.replica_profiles import B200, REPLICA_PROFILES
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_cuda_graph_bs,
    build_generation_batch_overrides,
    validate_generation_batch_policy,
)
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name


@pytest.fixture(autouse=True)
def select_cpu_platform_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        platforms.current_platform, "get_attention_defaults", lambda gpu_id: {}
    )


def sglang_prefill_ladder(max_bs: int) -> list[int]:
    return generate_prefill_cuda_graph_batch_sizes(max_bs)


def fake_server_args_builder(
    build_kwargs: dict[str, object],
    *,
    resolved_chunked_prefill_size: int = 8192,
    automatic_attention_backend: str = "fa3",
):
    def build(model_path, context_length, **overrides):
        del model_path
        build_kwargs.update(overrides)
        flat = {
            key: value
            for key, value in overrides.items()
            if not key.startswith("cuda_graph_")
        }
        for name, default in (
            ("attn_cp_size", 1),
            ("dcp_size", 1),
            ("lora_paths", None),
            ("enable_lora", None),
            ("moe_a2a_backend", "none"),
            ("max_prefill_tokens", 16384),
            ("max_total_tokens", None),
            ("attention_backend", automatic_attention_backend),
            ("prefill_attention_backend", None),
            ("decode_attention_backend", None),
            ("kv_cache_dtype", "auto"),
            ("speculative_algorithm", None),
        ):
            flat.setdefault(name, default)
        if flat.get("chunked_prefill_size") is None:
            flat["chunked_prefill_size"] = resolved_chunked_prefill_size
        server_args = SimpleNamespace(context_length=context_length, **flat)
        prefill_bs = overrides.get("cuda_graph_bs_prefill")
        prefill_max_bs = overrides.get("cuda_graph_max_bs_prefill")
        locked = set()
        if "cuda_graph_backend_prefill" in overrides:
            locked.add(("prefill", "backend"))
        if prefill_bs is not None:
            locked.add(("prefill", "bs"))
        if prefill_max_bs is not None:
            locked.add(("prefill", "max_bs"))
        if prefill_max_bs is None:
            prefill_max_bs = server_args.chunked_prefill_size
            if server_args.max_total_tokens is not None:
                prefill_max_bs = min(prefill_max_bs, server_args.max_total_tokens)
        if prefill_bs is None:
            prefill_bs = sglang_prefill_ladder(prefill_max_bs)
        server_args.cuda_graph_config = SimpleNamespace(
            decode=SimpleNamespace(
                max_bs=overrides["cuda_graph_max_bs"],
                bs=overrides["cuda_graph_bs"],
            ),
            prefill=SimpleNamespace(
                backend=overrides.get("cuda_graph_backend_prefill", "disabled"),
                bs=prefill_bs,
                max_bs=prefill_max_bs,
            ),
        )
        server_args._cuda_graph_config_locked = (
            locked  # noqa: leading-underscore  # upstream name
        )
        return server_args

    return build


def make_engine_builder(
    *,
    mm_attention_backend: str | None = None,
    context_length: int = 1636,
    enable_async_decode: bool = True,
    async_decode_min_batch_size: int | None = 2,
    prefill_coalesce_after_builds_during_decode: bool | None = True,
) -> qwen3_asr_builder.Qwen3ASREngineBuilder:
    builder = qwen3_asr_builder.Qwen3ASREngineBuilder(
        max_running_requests=64,
        max_new_tokens=128,
        enable_async_decode=enable_async_decode,
        enable_plain_fallback=False,
        async_decode_min_batch_size=async_decode_min_batch_size,
        mem_fraction_static=None,
        mm_embedding_cache_size_bytes=0,
        enable_torch_compile=False,
        torch_compile_max_bs=1,
        mm_attention_backend=mm_attention_backend,
        request_build_max_workers=8,
        request_build_max_pending=32,
        prefill_coalesce_requests=16,
        prefill_coalesce_wait_ms=24.0,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
        prefill_coalesce_after_builds_during_decode=prefill_coalesce_after_builds_during_decode,
        stream_emit_interval_s=0.05,
    )
    builder.context_length = context_length
    return builder


@pytest.mark.parametrize(
    ("is_npu", "configured_env_defaults", "expected_env_defaults"),
    [
        (True, {}, {"PER_STREAM_QUEUE": "1"}),
        (False, {}, {}),
        (True, {"PER_STREAM_QUEUE": "0"}, {"PER_STREAM_QUEUE": "0"}),
    ],
)
def test_per_stream_queue_env_defaults(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    configured_env_defaults: dict[str, str],
    expected_env_defaults: dict[str, str],
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_npu", lambda: is_npu)
    config = Qwen3ASRPipelineConfig(
        model_path="test", env_defaults=configured_env_defaults
    )
    assert config.resolved_env_defaults() == expected_env_defaults
    assert config.env_defaults == configured_env_defaults
    stage_env = config.resolved_stage_env_defaults("asr")
    assert stage_env.get("PER_STREAM_QUEUE") == expected_env_defaults.get(
        "PER_STREAM_QUEUE"
    )
    assert stage_env["SGLANG_ENABLE_METADATA_GLUE_GRAPH"] == "1"
    assert stage_env["SGLANG_TORCH_COMPILE_MODE"] == "default"
    config.stage_named("asr").env["PER_STREAM_QUEUE"] = "0"
    assert config.resolved_stage_env_defaults("asr")["PER_STREAM_QUEUE"] == "0"


@pytest.mark.parametrize(
    (
        "is_npu",
        "enable_pre_lm_encoder",
        "enable_encoder_cuda_graph",
        "enable_decode_graph",
        "enable_prefill_graph",
        "disable_cuda_graph",
        "per_stream_queue",
        "task_queue_enable",
        "launch_blocking",
        "is_valid",
    ),
    [
        (True, True, True, True, False, False, "1", "1", "0", True),
        (True, True, True, False, False, True, "1", "2", "0", False),
        (True, True, False, True, False, False, "1", None, None, True),
        (True, True, False, True, False, False, "1", "2", "0", False),
        (True, True, False, True, False, False, None, None, None, False),
        (True, True, True, True, False, False, "0", "1", "0", False),
        (True, True, True, True, False, False, "1", "0", "0", False),
        (True, True, True, True, False, False, "1", "1", "1", False),
        (True, True, False, False, False, True, None, None, None, True),
        (False, True, True, True, False, False, None, None, None, True),
        (True, False, True, True, False, False, None, None, None, True),
        (True, True, False, False, False, False, None, "0", None, True),
        (True, True, False, False, True, False, "1", "0", None, False),
        (True, True, False, True, False, True, "1", "0", None, False),
    ],
)
def test_npu_graph_startup_requires_per_stream_queues(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    enable_pre_lm_encoder: bool,
    enable_encoder_cuda_graph: bool,
    enable_decode_graph: bool,
    enable_prefill_graph: bool,
    disable_cuda_graph: bool,
    per_stream_queue: str | None,
    task_queue_enable: str | None,
    launch_blocking: str | None,
    is_valid: bool,
) -> None:
    for name, value in (
        ("PER_STREAM_QUEUE", per_stream_queue),
        ("TASK_QUEUE_ENABLE", task_queue_enable),
        ("ASCEND_LAUNCH_BLOCKING", launch_blocking),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(
        qwen3_asr_builder.AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: None,
    )
    monkeypatch.setattr(
        qwen3_asr_builder.mrope_fast_path, "apply_asr_mrope_fast_path", lambda: None
    )
    builder = make_engine_builder()
    builder.enable_pre_lm_encoder = enable_pre_lm_encoder
    builder.enable_encoder_cuda_graph = enable_encoder_cuda_graph
    monkeypatch.setattr(builder, "uses_torch_mps", lambda: False)
    monkeypatch.setattr(builder, "log_memory_checkpoint", lambda checkpoint: None)
    server_args = SimpleNamespace(
        disable_cuda_graph=disable_cuda_graph,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(
                backend=(
                    CudaGraphBackend.FULL
                    if enable_decode_graph
                    else CudaGraphBackend.DISABLED
                ),
                bs=[1],
            ),
            prefill=SimpleNamespace(
                backend=(
                    CudaGraphBackend.BREAKABLE
                    if enable_prefill_graph
                    else CudaGraphBackend.DISABLED
                ),
            ),
        ),
    )
    expectation = (
        nullcontext()
        if is_valid
        else pytest.raises(ValueError, match="PER_STREAM_QUEUE")
    )
    with expectation:
        builder.validate_before_infrastructure(server_args)


def test_qwen3_asr_engine_builder_binds_encode_wait_policy() -> None:
    builder = make_engine_builder()
    assert builder.should_wait_for_encode() is False

    builder.post_scheduler_setup(
        SimpleNamespace(request_build_queue_fits_workers=lambda: True),
        object(),
    )

    assert builder.should_wait_for_encode() is True


@pytest.mark.parametrize(
    ("sm_version", "expected_backend"),
    [(89, None), (100, "triton_attn"), (120, "triton_attn")],
)
def test_qwen3_asr_default_mm_attention_backend_by_sm(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected_backend: str | None,
) -> None:
    queried_gpu_ids: list[int] = []
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(
        qwen3_asr_builder,
        "get_visible_gpu_sm_version",
        lambda gpu_id: queried_gpu_ids.append(gpu_id) or sm_version,
        raising=False,
    )
    builder = make_engine_builder()
    builder.gpu_id = 3

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert queried_gpu_ids == [3]
    if expected_backend is None:
        assert "mm_attention_backend" not in defaults
    else:
        assert defaults["mm_attention_backend"] == expected_backend


def test_qwen3_asr_xpu_defaults_mm_attention_backend_to_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The XPU attention backend fails encoder graph capture, leaving the tower eager, but a CPU stage takes no GPU default."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(
        qwen3_asr_builder, "get_visible_gpu_sm_version", lambda gpu_id: None
    )
    builder = make_engine_builder()

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["mm_attention_backend"] == "triton_attn"

    builder.device = "cpu"
    cpu_defaults = builder.generation_defaults(dtype="bfloat16")

    assert "mm_attention_backend" not in cpu_defaults


def test_qwen3_asr_explicit_mm_attention_backend_overrides_sm_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_asr_builder,
        "get_visible_gpu_sm_version",
        lambda gpu_id: pytest.fail(f"unexpected SM lookup for GPU {gpu_id}"),
        raising=False,
    )
    builder = make_engine_builder(mm_attention_backend="fa3")
    builder.gpu_id = 0

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["mm_attention_backend"] == "fa3"


@pytest.mark.parametrize(
    ("is_rocm", "gfx95_supported", "hip_version", "expected_backend"),
    [
        (True, True, (7, 2, 0), "triton"),
        (False, True, (7, 2, 0), None),
        (True, False, (7, 2, 0), None),
        (True, True, (7, 1, 0), None),
        (True, True, (7, 3, 0), None),
    ],
)
def test_qwen3_asr_defaults_prefill_to_triton_only_on_rocm_72_gfx95(
    monkeypatch: pytest.MonkeyPatch,
    is_rocm: bool,
    gfx95_supported: bool,
    hip_version: tuple[int, int, int],
    expected_backend: str | None,
) -> None:
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform,
        "is_rocm",
        lambda: is_rocm,
    )
    monkeypatch.setattr(
        qwen3_asr_builder,
        "is_gfx95_supported",
        lambda: gfx95_supported,
    )
    monkeypatch.setattr(
        qwen3_asr_builder,
        "get_hip_version",
        lambda: hip_version,
    )
    fake_gcn_arch_name(monkeypatch, "gfx950" if gfx95_supported else "gfx942")
    builder = make_engine_builder(mm_attention_backend="fa3")
    builder.gpu_id = 0

    defaults = builder.generation_defaults(dtype="bfloat16")

    if expected_backend is None:
        assert "prefill_attention_backend" not in defaults
    else:
        assert defaults["prefill_attention_backend"] == expected_backend


def test_qwen3_asr_explicit_prefill_backend_overrides_rocm_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(qwen3_asr_builder, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(qwen3_asr_builder, "get_hip_version", lambda: (7, 2, 0))
    fake_gcn_arch_name(monkeypatch, "gfx950")
    builder = make_engine_builder(mm_attention_backend="fa3")
    builder.gpu_id = 0

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={"prefill_attention_backend": "aiter"},
    )

    assert overrides["prefill_attention_backend"] == "aiter"


def test_qwen3_asr_applies_platform_attention_defaults_on_consumer_rdna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen3-ASR delegates consumer RDNA attention defaults to the shared platform hook while preserving explicit overrides and CPU stages."""
    monkeypatch.setattr(platforms, "current_platform", ROCMOmniPlatform())
    monkeypatch.setattr(qwen3_asr_builder, "is_gfx95_supported", lambda: False)
    monkeypatch.setattr(
        qwen3_asr_builder, "get_visible_gpu_sm_version", lambda gpu_id: None
    )
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1201")
    builder = make_engine_builder(mm_attention_backend=None)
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


@pytest.mark.parametrize(
    ("is_xpu", "expected_backend"), [(True, "intel_xpu"), (False, None)]
)
def test_qwen3_asr_defaults_attention_to_intel_xpu_only_on_xpu(
    monkeypatch: pytest.MonkeyPatch, is_xpu: bool, expected_backend: str | None
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: is_xpu)

    defaults = make_engine_builder(mm_attention_backend="sdpa").generation_defaults(
        dtype="bfloat16"
    )

    assert defaults.get("attention_backend") == expected_backend


def test_qwen3_asr_xpu_default_skips_cpu_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: True)
    builder = make_engine_builder(mm_attention_backend="sdpa")
    builder.device = "cpu"

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults.get("attention_backend") is None


def test_qwen3_asr_explicit_attention_backend_overrides_xpu_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: True)
    builder = make_engine_builder(mm_attention_backend="sdpa")

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={"attention_backend": "triton"},
    )

    assert overrides["attention_backend"] == "triton"


def test_qwen3_asr_torch_mps_uses_eager_native_profile() -> None:
    builder = make_engine_builder()
    builder.device = "mps"

    defaults = builder.generation_defaults(dtype="float16")

    assert defaults == {
        "max_running_requests": 1,
        "disable_cuda_graph": True,
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        "enable_torch_compile": False,
        "context_length": 2048,
        "max_total_tokens": 2048,
        "max_prefill_tokens": 2048,
        "chunked_prefill_size": -1,
        "mem_fraction_static": None,
        "attention_backend": "torch_native",
        "mm_attention_backend": "sdpa",
        "sampling_backend": "pytorch",
        "dtype": "float16",
    }


def test_qwen3_asr_torch_mps_profile_overrides_typed_torch_compile_default() -> None:
    builder = make_engine_builder()
    builder.device = "mps"
    overrides = {"enable_torch_compile": True}

    defaults = builder.generation_defaults(dtype="auto")
    builder.adjust_overrides(overrides)

    assert defaults["enable_torch_compile"] is False
    assert overrides["enable_torch_compile"] is False


@pytest.mark.parametrize(
    ("device", "has_draft", "greedy_only"),
    [
        ("mps", False, True),
        ("npu", True, True),
        ("npu", False, False),
        ("cuda", True, False),
        ("cuda", False, False),
    ],
)
def test_qwen3_asr_adapter_sampling_policy(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    has_draft: bool,
    greedy_only: bool,
) -> None:
    builder = make_engine_builder()
    builder.device = "mps" if device == "mps" else None
    builder.draft_checkpoint = Mock() if has_draft else None
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_npu", lambda: device == "npu"
    )
    monkeypatch.setattr(
        request_builders, "make_qwen3_asr_scheduler_adapters", lambda **kwargs: kwargs
    )

    assert builder.make_adapters(object())["greedy_only"] is greedy_only


def test_qwen3_asr_config_uses_batched_stage_with_64_running_requests() -> None:
    config = Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-1.7B")

    assert config.entry_stage == "asr"
    assert [stage.name for stage in config.stages] == ["asr"]
    assert config.terminal_stages == ["asr"]
    assert config.gpu_placement == {"asr": 0}
    stage = config.stages[0]
    assert stage.factory_path.endswith("create_sglang_qwen3_asr_executor")
    assert stage.factory.device is None
    assert stage.engine.max_running_requests == 64
    assert stage.engine.enable_torch_compile is True
    assert stage.engine.torch_compile_max_bs == 2
    assert stage.factory.request_build_max_workers == 8
    assert stage.factory.request_build_max_pending == 32
    assert stage.factory.prefill_coalesce_requests == 16
    assert stage.factory.prefill_coalesce_wait_ms == 40
    assert stage.factory.prefill_coalesce_when_idle is True
    assert stage.factory.prefill_coalesce_requires_pending_builds is True
    assert stage.factory.prefill_coalesce_after_builds_during_decode is None
    assert stage.factory.enable_pre_lm_encoder is True
    assert stage.factory.pre_lm_cache_max_entries == 4096
    assert stage.factory.pre_lm_cache_size_bytes == 2 * 1024**3
    assert stage.factory.pre_lm_max_batch_size == 8
    assert stage.factory.pre_lm_max_batch_wait_ms == 0
    assert type(config).stage_config_cls("asr").engine_stage
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("Qwen3ASRForConditionalGeneration")
        is Qwen3ASRPipelineConfig
    )


@pytest.mark.parametrize(
    ("batch_size", "wait_ms", "match"),
    [
        (0, 4, "pre_lm_max_batch_size"),
        (8, -1, "pre_lm_max_batch_wait_ms"),
    ],
)
def test_qwen3_asr_stage_rejects_invalid_pre_lm_batch_knobs(
    batch_size: int, wait_ms: int, match: str
) -> None:
    # Validation runs before any model/tokenizer load.
    with pytest.raises(ValueError, match=match):
        create_sglang_qwen3_asr_executor(
            "dummy",
            pre_lm_max_batch_size=batch_size,
            pre_lm_max_batch_wait_ms=wait_ms,
        )


def patch_engine_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    want_cuda_graph: bool = False,
    automatic_attention_backend: str = "fa3",
) -> SimpleNamespace:
    recorded = SimpleNamespace(
        build_kwargs={},
        adapter_kwargs={},
        memory_queries=[],
        infra_kwargs=[],
        attest_calls=[],
        graph_init_calls=[],
        encoder_service=SimpleNamespace(
            close=lambda: recorded.encoder_service_close_calls.append(True)
        ),
        encoder_service_close_calls=[],
        encoder_service_kwargs={},
        tokenizer=object(),
        stream_output_builder=object(),
        stream_builder_calls=[],
    )
    monkeypatch.setattr(
        device_utils,
        "resolve_device_spec",
        lambda device, gpu_id: f"cuda:{gpu_id or 0}",
    )
    # The scheduler SGLang would build reserves two verify widths of the block-8 test draft.
    monkeypatch.setattr(qwen3_asr_builder, "get_decode_reserve", lambda: 16)

    monkeypatch.setattr(
        qwen3_asr_builder.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: recorded.tokenizer,
    )
    monkeypatch.setattr(
        qwen3_asr_builder.AutoFeatureExtractor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(nb_max_frames=55072),
    )
    monkeypatch.setattr(
        qwen3_asr_builder,
        "get_visible_gpu_sm_version",
        lambda gpu_id: 89,
    )
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(
        qwen3_asr_builder,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: recorded.memory_queries.append(gpu_id) or 0,
    )
    monkeypatch.setattr(qwen3_asr_builder, "init_mm_embedding_cache", lambda size: None)

    def make_encoder_service(*args, **kwargs):
        recorded.encoder_service_kwargs.update(kwargs)
        return recorded.encoder_service

    monkeypatch.setattr(
        qwen3_asr_builder,
        "Qwen3ASRPreLMEncoderService",
        make_encoder_service,
    )
    monkeypatch.setattr(
        qwen3_asr_builder,
        "build_cache_namespace",
        lambda *args, **kwargs: "testns",
    )
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_scheduler_adapters",
        lambda **kwargs: (recorded.adapter_kwargs.update(kwargs) or object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_stream_output_builder",
        lambda **kwargs: recorded.stream_builder_calls.append(kwargs)
        or recorded.stream_output_builder,
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        qwen3_asr_builder,
        "Qwen3ASRModelRunner",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        lambda **kwargs: SimpleNamespace(
            request_build_queue_fits_workers=lambda: False,
            **kwargs,
        ),
    )
    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_server_args_builder(
            recorded.build_kwargs,
            automatic_attention_backend=automatic_attention_backend,
        ),
    )

    def fake_create_infrastructure(server_args, gpu_id, **kwargs):
        recorded.server_args = server_args
        recorded.infra_kwargs.append(dict(kwargs))
        model_worker = SimpleNamespace(
            gpu_id=gpu_id,
            model_runner=SimpleNamespace(
                model=SimpleNamespace(init_encoder_graphs=lambda **kwargs: None),
                prefill_attention_backend_str="fa3",
                decode_attention_backend_str="fa3",
            ),
        )
        return want_cuda_graph, (
            model_worker,
            object(),
            object(),
            object(),
            object(),
        )

    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        fake_create_infrastructure,
    )
    monkeypatch.setattr(
        bootstrap,
        "init_sglang_cuda_graphs",
        lambda model_worker: recorded.graph_init_calls.append(model_worker),
    )
    monkeypatch.setattr(
        cuda_graph_batch_validator,
        "attest_prefill_cuda_graphs",
        lambda model_runner, *, operator_selected: recorded.attest_calls.append(
            (model_runner, operator_selected)
        ),
    )
    return recorded


def test_qwen3_asr_threads_explicit_cuda_graph_bs(monkeypatch, caplog) -> None:
    recorded = patch_engine_dependencies(monkeypatch)
    build_kwargs = recorded.build_kwargs

    with caplog.at_level("INFO", logger=qwen3_asr_builder.__name__):
        scheduler = qwen3_asr_stages.create_sglang_qwen3_asr_executor(
            "dummy",
            enable_async_decode=False,
            async_decode_min_batch_size=4,
            stream_emit_interval_s=0.125,
            server_args_overrides={"context_length": 2048},
        )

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
    assert "cuda_graph_bs=[1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]" in caplog.text
    assert "mm_attention_backend" not in build_kwargs
    assert recorded.memory_queries == [0, 0, 0, 0]
    assert recorded.adapter_kwargs["context_length"] == 2048
    assert scheduler.enable_async_decode is False
    assert scheduler.async_decode_min_batch_size == 4
    assert scheduler.prefill_coalesce_requests == 16
    assert scheduler.prefill_coalesce_wait_ms == 40.0
    assert scheduler.prefill_coalesce_when_idle is True
    assert scheduler.prefill_coalesce_requires_pending_builds is True
    assert scheduler.prefill_coalesce_after_builds_during_decode is True
    scheduler.shutdown_callback()
    assert recorded.encoder_service_close_calls == [True]
    assert scheduler.stream_output_builder is recorded.stream_output_builder
    assert recorded.stream_builder_calls == [
        {"tokenizer": recorded.tokenizer, "min_emit_interval_s": 0.125}
    ]


def test_qwen3_asr_prefill_ladder_is_accepted_by_the_shared_policy(caplog) -> None:
    builder = make_engine_builder(mm_attention_backend="fa3")
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    builder.adjust_overrides(overrides)
    assert overrides["cuda_graph_bs_prefill"] == sorted(
        {1, *sglang_prefill_ladder(4096)}
    )
    server_args = fake_server_args_builder({})("dummy", 1636, **overrides)

    with caplog.at_level(logging.WARNING):
        validate_generation_batch_policy(
            model_name="Qwen3-ASR", server_args=server_args
        )

    assert not any("padding factor" in record.message for record in caplog.records)


def test_qwen3_asr_build_initializes_and_attests_prefill_graphs(monkeypatch) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor("dummy")

    assert recorded.infra_kwargs[-1]["enable_prefill_input_embeds"] is True
    assert len(recorded.graph_init_calls) == 1
    assert len(recorded.attest_calls) == 1


def test_qwen3_asr_stage_import_without_dflash() -> None:
    """Ordinary ASR stage loading must not require the Triton-dependent draft module."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['sglang_omni.speculative.dflash_draft'] = None; "
            "from sglang_omni.models.qwen3_asr.stages import "
            "create_sglang_qwen3_asr_executor",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("platform", "tp_size", "algorithm", "message"),
    [
        ("cpu", 1, "DFLASH", "one CUDA GPU, Ascend NPU or Intel XPU"),
        ("mps", 1, "DFLASH", "one CUDA GPU, Ascend NPU or Intel XPU"),
        ("cuda", 2, "DFLASH", "one CUDA GPU, Ascend NPU or Intel XPU"),
        ("npu", 2, "DFLASH", "one CUDA GPU, Ascend NPU or Intel XPU"),
        ("xpu", 2, "DFLASH", "one CUDA GPU, Ascend NPU or Intel XPU"),
        ("npu", 1, "EAGLE3", "supports DFLASH only"),
    ],
)
def test_qwen3_asr_dflash_rejects_unsupported_runtime_before_loading_draft(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    tp_size: int,
    algorithm: str,
    message: str,
) -> None:
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_npu", lambda: platform == "npu"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    builder = make_engine_builder()
    with pytest.raises(ValueError, match=message):
        builder.adjust_overrides(
            {"speculative_algorithm": algorithm, "tp_size": tp_size}
        )
    assert builder.draft_checkpoint is None


def write_dflash_checkpoint(directory: Path, *, non_causal: bool) -> None:
    source_config = {
        "speculators_model_type": "dflash",
        "sample_from_anchor": False,
        "sliding_window_non_causal": non_causal,
        "dtype": "bfloat16",
        "draft_vocab_size": 32000,
        "aux_hidden_state_layer_ids": [2, 14, 25],
        "mask_token_id": 151705,
        "block_size": 8,
        "transformer_layer_config": {
            "hidden_size": 2048,
            "vocab_size": 151936,
        },
    }
    (directory / "config.json").write_text(json.dumps(source_config))
    (directory / "model.safetensors").touch()


@pytest.mark.parametrize("platform", ["cuda", "npu", "xpu"])
@pytest.mark.parametrize("non_causal", [False, True])
def test_qwen3_asr_dflash_build_overlaps_by_default_and_cleans_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, non_causal: bool, platform: str
) -> None:
    """DFlash must run speculative overlap by default, turn the prefill hold during decode off by default, and release its temporary checkpoint after both successful and failed builds."""
    # note (WilsonZheng0327): Only DFlash tests require the Triton-dependent worker.
    from sglang_omni.speculative.dflash_draft import ReducedVocabularyDFlashWorker

    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_npu", lambda: platform == "npu"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cpu", lambda: False)
    monkeypatch.setenv("PER_STREAM_QUEUE", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    write_dflash_checkpoint(tmp_path, non_causal=non_causal)

    infra_kwargs = Qwen3ASREngineBuilder.infra_kwargs

    def inspect_draft_checkpoint(
        builder: Qwen3ASREngineBuilder,
    ) -> InfrastructureOptions:
        draft_path = Path(builder.draft_checkpoint.name)
        config = json.loads((draft_path / "config.json").read_text())
        assert config["dflash_config"] == {
            "target_layer_ids": [1, 13, 24],
            "mask_token_id": 151705,
            "block_size": 8,
            "sample_from_anchor": False,
        }
        assert config["architectures"] == ["ReducedVocabularyDFlashDraftModel"]
        assert config.get("is_causal", True) is not non_causal
        assert config["draft_vocab_size"] == 32000
        assert (
            draft_path / "model.safetensors"
        ).resolve() == tmp_path / "model.safetensors"
        return infra_kwargs(builder)

    monkeypatch.setattr(
        Qwen3ASREngineBuilder,
        "infra_kwargs",
        inspect_draft_checkpoint,
    )
    scheduler = qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy",
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        },
    )
    draft_path = Path(recorded.build_kwargs["speculative_draft_model_path"])
    assert not draft_path.exists()
    assert recorded.infra_kwargs[-1]["supports_speculative_decoding"] is True
    assert (
        recorded.infra_kwargs[-1]["speculative_worker_class"]
        is ReducedVocabularyDFlashWorker
    )
    assert recorded.infra_kwargs[-1]["enable_async_decode"] is True
    assert scheduler.enable_async_decode is True
    assert scheduler.async_prefill is False
    assert scheduler.prefill_coalesce_after_builds_during_decode is False
    assert scheduler.async_decode_min_batch_size == 2
    assert recorded.adapter_kwargs["greedy_only"] is (platform == "npu")
    assert recorded.build_kwargs["enable_mixed_chunk"] is False
    assert recorded.build_kwargs["disable_overlap_schedule"] is False
    assert not recorded.build_kwargs.get("disable_cuda_graph", False)
    assert len(recorded.graph_init_calls) == 1
    assert len(recorded.attest_calls) == 1
    scheduler.shutdown_callback()
    assert recorded.encoder_service_close_calls == [True]
    assert (tmp_path / "config.json").exists()

    startup_error = RuntimeError("draft load failed")
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        Mock(side_effect=startup_error),
    )
    with pytest.raises(RuntimeError) as failure:
        qwen3_asr_stages.create_sglang_qwen3_asr_executor(
            "dummy",
            server_args_overrides={
                "speculative_algorithm": "DFLASH",
                "speculative_draft_model_path": str(tmp_path),
            },
        )
    assert failure.value is startup_error
    assert not Path(recorded.build_kwargs["speculative_draft_model_path"]).exists()


@pytest.mark.parametrize("platform", ["cuda", "npu"])
@pytest.mark.parametrize("with_draft", [False, True])
def test_qwen3_asr_async_decode_false_turns_speculative_overlap_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_draft: bool, platform: str
) -> None:
    """Async decode false must schedule synchronously with or without a draft, and under a draft the worker must get the synchronous verify loop."""
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_npu", lambda: platform == "npu"
    )
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    write_dflash_checkpoint(tmp_path, non_causal=False)
    builder = make_engine_builder(enable_async_decode=False)
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            "disable_cuda_graph": True,
        }
        if with_draft
        else {"disable_cuda_graph": True}
    )

    builder.adjust_overrides(overrides)

    assert builder.extra_scheduler_kwargs()["enable_async_decode"] is False
    # note (wilsonzheng0327): SGLang builds the draft worker for one loop or the other, so the infrastructure must hear the same choice as the scheduler.
    if with_draft:
        assert builder.infra_kwargs()["enable_async_decode"] is False
        assert overrides["disable_overlap_schedule"] is True
        builder.draft_checkpoint.cleanup()
    else:
        assert builder.infra_kwargs() == {}


# note (Xuanfei): SGLang 1.0.0's automatic attention backend for an MHA model, per SM version; tests/unit_test/scheduling/test_engine_factory.py checks the SM100 entry against real argument parsing.
SGLANG_AUTOMATIC_ATTENTION_BACKEND: dict[int, str] = {
    100: "trtllm_mha",
    103: "trtllm_mha",
}
# note (Xuanfei): the engine block the B200 replica profile of Qwen3-ASR-1.7B gives each replica, which sizes the engine's memory.
QWEN3_ASR_B200_REPLICA_ENGINE_BLOCK: dict[str, int | float | str] = {
    path.removeprefix("stages.asr.engine."): value
    for profile in REPLICA_PROFILES
    if profile.config_cls == "Qwen3ASRPipelineConfig" and profile.gpu == B200
    for path, value in profile.settings.items()
    if path.startswith("stages.asr.engine.")
}


def patch_cuda_platform(
    monkeypatch: pytest.MonkeyPatch, sm_version: int | None
) -> None:
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_npu", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cpu", lambda: False)
    for module in (qwen3_asr_builder, engine_factory):
        monkeypatch.setattr(
            module, "get_visible_gpu_sm_version", lambda gpu_id: sm_version
        )


@pytest.mark.parametrize(
    (
        "sm_version",
        "server_args_overrides",
        "expected_prefill_attention_backend",
        "expected_prefill_graph",
    ),
    [
        (100, {}, "flashinfer", "full"),
        (100, {"cuda_graph_backend_prefill": "full"}, "flashinfer", "full"),
        (100, {"prefill_attention_backend": "trtllm_mha"}, "trtllm_mha", "breakable"),
        (100, {"disable_cuda_graph": True}, None, "disabled"),
        (100, QWEN3_ASR_B200_REPLICA_ENGINE_BLOCK, None, "breakable"),
        (103, {}, None, "breakable"),
    ],
    ids=[
        "sm100_default",
        "sm100_explicit_full",
        "sm100_opt_out",
        "no_graphs",
        "sm100_replica_profile",
        "sm103",
    ],
)
def test_qwen3_asr_build_defaults_sm100_prefill_attention_to_flashinfer_for_the_full_graph(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int | None,
    server_args_overrides: dict[str, object],
    expected_prefill_attention_backend: str | None,
    expected_prefill_graph: str,
) -> None:
    recorded = patch_engine_dependencies(
        monkeypatch,
        want_cuda_graph=True,
        automatic_attention_backend=SGLANG_AUTOMATIC_ATTENTION_BACKEND.get(
            sm_version, "fa3"
        ),
    )
    patch_cuda_platform(monkeypatch, sm_version)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy", server_args_overrides=server_args_overrides
    )

    assert (
        recorded.build_kwargs.get("prefill_attention_backend")
        == expected_prefill_attention_backend
    )
    assert recorded.build_kwargs.get("attention_backend") is None
    assert (
        recorded.server_args.cuda_graph_config.prefill.backend == expected_prefill_graph
    )


def test_qwen3_asr_build_keeps_automatic_prefill_attention_under_a_draft(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorded = patch_engine_dependencies(
        monkeypatch, want_cuda_graph=True, automatic_attention_backend="trtllm_mha"
    )
    patch_cuda_platform(monkeypatch, 100)
    write_dflash_checkpoint(tmp_path, non_causal=False)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy",
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        },
    )

    assert recorded.build_kwargs.get("attention_backend") is None
    assert recorded.build_kwargs.get("prefill_attention_backend") is None
    assert recorded.server_args.cuda_graph_config.prefill.backend == "breakable"


def test_qwen3_asr_build_leaves_prefill_attention_alone_off_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = patch_engine_dependencies(monkeypatch)
    for module in (qwen3_asr_builder, engine_factory):
        monkeypatch.setattr(
            module,
            "get_visible_gpu_sm_version",
            lambda gpu_id: pytest.fail(f"unexpected SM lookup for GPU {gpu_id}"),
        )

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy",
        mm_attention_backend="fa3",
        server_args_overrides={"cuda_graph_backend_prefill": "full"},
    )

    assert recorded.build_kwargs.get("prefill_attention_backend") is None


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.parametrize(
    "context_override",
    [{}, {"context_length": 1000}, {"max_total_tokens": 1000}],
    ids=["model-context", "context-override", "kv-pool-cap"],
)
def test_a_request_that_fits_the_context_without_a_draft_fits_with_its_reserve(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_draft: bool,
    context_override: dict[str, int],
) -> None:
    """Under a draft, a transcription whose prompt and max_new_tokens filled the context was refused for the draft's reserve, while the same request served without one."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        request_builders, "make_qwen3_asr_scheduler_adapters", lambda **kwargs: kwargs
    )
    write_dflash_checkpoint(tmp_path, non_causal=False)
    builder = make_engine_builder()
    # note: a KV pool cap below the context limits a request to one token below the cap.
    request_context_length = min(
        context_override.get("context_length", 1636),
        context_override.get("max_total_tokens", 1636),
    )
    overrides: dict[str, object] = {"disable_cuda_graph": True, **context_override}
    if with_draft:
        overrides["speculative_algorithm"] = "DFLASH"
        overrides["speculative_draft_model_path"] = str(tmp_path)
    else:
        pass

    builder.adjust_overrides(overrides)

    reserve_tokens = 16 if with_draft else 0
    monkeypatch.setattr(omni_scheduler, "get_decode_reserve", lambda: reserve_tokens)
    # The scheduler sets max_req_len to one token below the model context.
    scheduler = SimpleNamespace(
        draft_worker=object() if with_draft else None,
        enable_plain_fallback=False,
        max_req_len=min(
            builder.context_length,
            overrides.get("max_total_tokens", builder.context_length),
        )
        - 1,
    )
    # The request builder admits a prompt plus max_new_tokens up to one token below its context.
    full_context_request = SimpleNamespace(
        origin_input_ids=[0] * 600,
        sampling_params=SimpleNamespace(max_new_tokens=request_context_length - 601),
    )
    assert (
        omni_scheduler.OmniScheduler.request_kv_capacity_error(
            scheduler, full_context_request
        )
        is None
    )
    if "max_total_tokens" in context_override:
        assert overrides["max_total_tokens"] == request_context_length + reserve_tokens
    else:
        assert (
            builder.make_adapters(object())["context_length"] == request_context_length
        )
        assert builder.context_length == request_context_length + reserve_tokens
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


def test_the_qwen3_asr_context_reserve_must_match_the_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reserve is sized before the server args resolve; a mismatch with what the scheduler later reserves would refuse full-context requests at runtime instead."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    write_dflash_checkpoint(tmp_path, non_causal=False)
    builder = make_engine_builder()
    monkeypatch.setattr(builder, "log_memory_checkpoint", lambda checkpoint: None)
    builder.adjust_overrides(
        {
            "disable_cuda_graph": True,
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
        }
    )
    builder.draft_checkpoint.cleanup()

    monkeypatch.setattr(qwen3_asr_builder, "get_decode_reserve", lambda: 16)
    builder.validate_after_model_setup(object(), object())
    monkeypatch.setattr(qwen3_asr_builder, "get_decode_reserve", lambda: 24)
    with pytest.raises(RuntimeError, match="16-token speculative reserve"):
        builder.validate_after_model_setup(object(), object())


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.parametrize("coalesce_during_decode", [False, True])
def test_qwen3_asr_explicit_coalesce_during_decode_reaches_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_draft: bool,
    coalesce_during_decode: bool,
) -> None:
    """An explicit prefill_coalesce_after_builds_during_decode must reach the scheduler unchanged, with or without a draft."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    write_dflash_checkpoint(tmp_path, non_causal=False)
    builder = make_engine_builder(
        prefill_coalesce_after_builds_during_decode=coalesce_during_decode
    )
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            "disable_cuda_graph": True,
        }
        if with_draft
        else {"disable_cuda_graph": True}
    )

    builder.adjust_overrides(overrides)

    assert (
        builder.extra_scheduler_kwargs()["prefill_coalesce_after_builds_during_decode"]
        is coalesce_during_decode
    )
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


@pytest.mark.parametrize(
    ("with_draft", "async_decode_min_batch_size", "scheduled_min_batch_size"),
    [(False, None, 1), (True, None, 2), (True, 1, 1), (False, 3, 3)],
)
def test_qwen3_asr_lone_request_decodes_synchronously_only_under_a_draft(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_draft: bool,
    async_decode_min_batch_size: int | None,
    scheduled_min_batch_size: int,
) -> None:
    """Unset, a draft decodes a lone request synchronously and a server without one overlaps every batch; an explicit value reaches the scheduler unchanged."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_stream_output_builder",
        lambda **kwargs: object(),
    )
    write_dflash_checkpoint(tmp_path, non_causal=False)
    builder = make_engine_builder(
        async_decode_min_batch_size=async_decode_min_batch_size
    )
    overrides: dict[str, object] = (
        {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": str(tmp_path),
            "disable_cuda_graph": True,
        }
        if with_draft
        else {"disable_cuda_graph": True}
    )

    builder.adjust_overrides(overrides)

    assert (
        builder.extra_scheduler_kwargs()["async_decode_min_batch_size"]
        == scheduled_min_batch_size
    )
    if with_draft:
        builder.draft_checkpoint.cleanup()
    else:
        pass


def test_qwen3_asr_cuda_runner_opts_into_speculative_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qwen3_asr_builder.Qwen3ASRModelRunner, "__init__", lambda self, *args: None
    )

    runner = make_engine_builder().make_model_runner(object(), object())

    assert isinstance(runner, qwen3_asr_builder.Qwen3ASRModelRunner)
    assert runner.supports_speculative_async_decode is True


@pytest.mark.parametrize("platform", ["cpu", "cuda", "xpu"])
def test_verify_applies_repetition_penalty_where_the_draft_runs(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """The verify penalty is validated on CUDA and XPU, so the draft refuses repetition_penalty only on the other platforms."""
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_cuda", lambda: platform == "cuda"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.current_platform, "is_xpu", lambda: platform == "xpu"
    )
    monkeypatch.setattr(
        qwen3_asr_builder.Qwen3ASRModelRunner, "__init__", lambda self, *args: None
    )

    runner = make_engine_builder().make_model_runner(object(), object())

    assert runner.speculative_repetition_penalty_owner == (
        "verify_logits" if platform in ("cuda", "xpu") else None
    )


@pytest.mark.parametrize("resolved_chunked_prefill_size", [2048, 8192])
def test_qwen3_asr_auto_chunked_prefill_uses_the_sglang_ladder(
    monkeypatch,
    caplog,
    resolved_chunked_prefill_size: int,
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)
    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_server_args_builder(
            recorded.build_kwargs,
            resolved_chunked_prefill_size=resolved_chunked_prefill_size,
        ),
    )

    with caplog.at_level(logging.INFO):
        scheduler = qwen3_asr_stages.create_sglang_qwen3_asr_executor(
            "dummy",
            server_args_overrides={"chunked_prefill_size": None},
        )

    assert scheduler is not None
    assert recorded.build_kwargs["chunked_prefill_size"] is None
    assert "cuda_graph_bs_prefill" not in recorded.build_kwargs
    assert "cuda_graph_max_bs_prefill" not in recorded.build_kwargs
    assert recorded.attest_calls[-1][1] is False
    prefill = recorded.server_args.cuda_graph_config.prefill
    assert list(prefill.bs) == sglang_prefill_ladder(resolved_chunked_prefill_size)
    assert prefill.max_bs == resolved_chunked_prefill_size
    assert (
        "Qwen3-ASR: chunked_prefill_size was unset, SGLang resolved "
        f"{resolved_chunked_prefill_size}, prefill CUDA graph cap "
        f"{resolved_chunked_prefill_size}"
    ) in caplog.text
    assert "cannot be scheduled" not in caplog.text


def test_qwen3_asr_disabled_chunked_prefill_derives_no_buckets(
    monkeypatch, caplog
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)

    with caplog.at_level(logging.WARNING):
        qwen3_asr_stages.create_sglang_qwen3_asr_executor(
            "dummy", server_args_overrides={"chunked_prefill_size": 0}
        )

    assert list(recorded.server_args.cuda_graph_config.prefill.bs) == []
    assert len(recorded.graph_init_calls) == 1
    assert "require a positive prefill graph cap" in caplog.text


def test_qwen3_asr_operator_buckets_above_the_chunk_start_with_a_warning(
    monkeypatch, caplog
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)

    with caplog.at_level(logging.WARNING):
        qwen3_asr_stages.create_sglang_qwen3_asr_executor(
            "dummy", server_args_overrides={"cuda_graph_bs_prefill": [1024, 8192]}
        )

    assert recorded.attest_calls[-1][1] is False
    assert recorded.build_kwargs["cuda_graph_bs_prefill"] == [1024, 8192]
    assert recorded.build_kwargs["cuda_graph_max_bs_prefill"] == 8192
    assert list(recorded.server_args.cuda_graph_config.prefill.bs) == [1024, 8192]
    assert "max=8192 exceeds chunked_prefill_size=4096" in caplog.text


@pytest.mark.parametrize(
    ("cap_override", "expected_cap"),
    [
        ({"chunked_prefill_size": 512}, 512),
        ({"chunked_prefill_size": 4592}, 4592),
        ({"cuda_graph_max_bs_prefill": 512}, 512),
        ({"max_total_tokens": 640}, 640),
        ({"max_total_tokens": 1000}, 1000),
    ],
)
def test_qwen3_asr_ladder_respects_deployment_cap_overrides(
    monkeypatch: pytest.MonkeyPatch,
    cap_override: dict[str, int],
    expected_cap: int,
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy", server_args_overrides=dict(cap_override)
    )

    assert len(recorded.attest_calls) == 1
    assert all(
        recorded.build_kwargs[key] == value for key, value in cap_override.items()
    )
    assert recorded.build_kwargs["cuda_graph_bs_prefill"][-1] == expected_cap
    assert max(recorded.build_kwargs["cuda_graph_bs_prefill"]) == expected_cap
    assert recorded.build_kwargs["cuda_graph_max_bs_prefill"] == expected_cap


@pytest.mark.parametrize(
    ("disable_override", "want_cuda_graph", "expected_graph_inits"),
    [
        ({"disable_cuda_graph": True}, False, 0),
        ({"cuda_graph_backend_prefill": "disabled"}, True, 1),
    ],
)
def test_qwen3_asr_disable_override_yields_no_prefill_ladder(
    monkeypatch: pytest.MonkeyPatch,
    disable_override: dict[str, object],
    want_cuda_graph: bool,
    expected_graph_inits: int,
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=want_cuda_graph)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy", server_args_overrides=dict(disable_override)
    )

    assert "cuda_graph_bs_prefill" not in recorded.build_kwargs
    assert len(recorded.graph_init_calls) == expected_graph_inits
    assert recorded.attest_calls == []


def test_qwen3_asr_nested_prefill_override_supersedes_the_derived_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)

    qwen3_asr_stages.create_sglang_qwen3_asr_executor(
        "dummy",
        server_args_overrides={
            "cuda_graph_config": {"prefill": {"backend": "breakable", "bs": [128, 256]}}
        },
    )

    assert recorded.attest_calls[-1][1] is True
    assert list(recorded.build_kwargs["cuda_graph_bs_prefill"]) == [128, 256]
    assert recorded.build_kwargs["cuda_graph_max_bs_prefill"] == 256


@pytest.mark.parametrize(
    "operator_batches", [None, [1, 8, 64], build_default_cuda_graph_bs(64)]
)
def test_qwen3_asr_cuda_decode_graphs_preserve_operator_buckets(
    monkeypatch: pytest.MonkeyPatch, operator_batches: list[int] | None
) -> None:
    """Exact-size defaults must not replace an operator's sparse capture grid."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    builder = make_engine_builder(mm_attention_backend="fa3")
    options = {} if operator_batches is None else {"cuda_graph_bs": operator_batches}
    builder.server_args_overrides = options
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"), server_args_overrides=options
    )
    builder.adjust_overrides(overrides)
    expected_batches = (
        list(range(1, 65)) if operator_batches is None else operator_batches
    )
    assert overrides["cuda_graph_bs"] == expected_batches
    overrides["attention_backend"] = "fa3"
    overrides["prefill_attention_backend"] = None
    overrides["decode_attention_backend"] = None
    server_args = fake_server_args_builder({})("dummy", 1636, **overrides)
    validate_generation_batch_policy(
        model_name="Qwen3-ASR",
        server_args=server_args,
        allowed_prefill_backends=("full", "breakable"),
    )


def test_qwen3_asr_glue_graph_stage_override_is_preserved() -> None:
    """Operators must retain the eager metadata escape hatch at stage resolution."""
    config = Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-1.7B")
    config.stage_named("asr").env["SGLANG_ENABLE_METADATA_GLUE_GRAPH"] = "0"
    assert (
        config.resolved_stage_env_defaults("asr")["SGLANG_ENABLE_METADATA_GLUE_GRAPH"]
        == "0"
    )


def test_qwen3_asr_graph_fill_fast_path_default_is_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-1.7B")
    assert "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH" not in (
        config.resolved_stage_env_defaults("asr")
    )

    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    assert (
        config.resolved_stage_env_defaults("asr")[
            "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"
        ]
        == "1"
    )

    config.stage_named("asr").env["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] = "0"
    assert (
        config.resolved_stage_env_defaults("asr")[
            "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"
        ]
        == "0"
    )


@pytest.mark.parametrize(
    "is_xpu, device, expected_enabled",
    [(True, "xpu", False), (False, "cuda", True)],
    ids=["xpu_turns_it_off", "other_non_cuda_platform_keeps_it"],
)
def test_qwen3_asr_metadata_graph_is_off_only_on_xpu(
    monkeypatch: pytest.MonkeyPatch, is_xpu: bool, device: str, expected_enabled: bool
) -> None:
    """The stage default enables the glue graph everywhere and it records through
    torch.cuda. On XPU that raises at the first replay, so XPU has to end up with it
    off; ROCm reaches torch.cuda through HIP and keeps the path it already had."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setenv("SGLANG_ENABLE_METADATA_GLUE_GRAPH", "1")
    monkeypatch.setattr(
        qwen3_asr_builder.metadata_glue,
        "apply_thread_local_glue_capture",
        lambda: pytest.fail("the CUDA-only glue capture must not be installed"),
    )
    builder = make_engine_builder()

    builder.setup_model(
        model_worker=SimpleNamespace(model_runner=SimpleNamespace()),
        checkpoint_dir="dummy",
        device=device,
        gpu_id=0,
        server_args=None,
    )

    assert (
        qwen3_asr_builder.envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get()
        is expected_enabled
    )


@pytest.mark.parametrize(
    ("platform_type", "enable_async_decode", "expected_async_prefill"),
    [
        (CUDAOmniPlatform, True, True),
        (CUDAOmniPlatform, False, True),
        (XPUOmniPlatform, True, True),
        (XPUOmniPlatform, False, False),
        (CPUOmniPlatform, True, False),
    ],
    ids=[
        "cuda_async_decode_on",
        "cuda_async_decode_off",
        "xpu_async_decode_on",
        "xpu_async_decode_off",
        "other_platform",
    ],
)
def test_qwen3_asr_async_prefill_follows_platform_and_async_decode(
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
    enable_async_decode: bool,
    expected_async_prefill: bool,
) -> None:
    monkeypatch.setattr(qwen3_asr_builder, "current_platform", platform_type())
    monkeypatch.setattr(
        request_builders,
        "make_qwen3_asr_stream_output_builder",
        lambda tokenizer, min_emit_interval_s: None,
    )
    builder = make_engine_builder(enable_async_decode=enable_async_decode)

    assert builder.extra_scheduler_kwargs()["async_prefill"] is expected_async_prefill


@pytest.mark.parametrize("decode_backend", ["fa3", "flashinfer"])
def test_qwen3_asr_metadata_graph_rejects_host_planned_backends(
    monkeypatch: pytest.MonkeyPatch, decode_backend: str
) -> None:
    """FlashInfer host plans must not be frozen by successful metadata capture."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    monkeypatch.setenv("SGLANG_ENABLE_METADATA_GLUE_GRAPH", "1")
    capture_enabled = []
    monkeypatch.setattr(
        qwen3_asr_builder.metadata_glue,
        "apply_thread_local_glue_capture",
        lambda: capture_enabled.append(True),
    )
    builder = make_engine_builder()
    model_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            prefill_attention_backend_str="fa3",
            decode_attention_backend_str=decode_backend,
        )
    )
    builder.setup_model(
        model_worker=model_worker,
        checkpoint_dir="dummy",
        device="cuda",
        gpu_id=0,
        server_args=None,
    )
    assert capture_enabled == ([True] if decode_backend == "fa3" else [])
    assert qwen3_asr_builder.envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get() == (
        decode_backend == "fa3"
    )


def test_qwen3_asr_cuda_pipeline_builds_full_and_exact_size_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CUDA engine must pass full prefill and dense decode sizing to the runner."""
    recorded = patch_engine_dependencies(monkeypatch, want_cuda_graph=True)
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    qwen3_asr_stages.create_sglang_qwen3_asr_executor("dummy")
    assert recorded.build_kwargs["cuda_graph_bs"] == list(range(1, 65))
    assert recorded.server_args.cuda_graph_config.prefill.backend == "full"
    assert (
        recorded.build_kwargs["cuda_graph_config"]["prefill"]["full_prefill_max_req"]
        == 32
    )
    assert len(recorded.graph_init_calls) == 1
    assert len(recorded.attest_calls) == 1


@pytest.mark.parametrize("prefill_override", [{}, {"full_prefill_max_req": 12}])
def test_decode_only_override_retains_full_prefill_capacity(
    monkeypatch: pytest.MonkeyPatch, prefill_override: dict[str, int]
) -> None:
    """A decode override must not silently reduce full-prefill admission."""
    monkeypatch.setattr(qwen3_asr_builder.current_platform, "is_cuda", lambda: True)
    builder = make_engine_builder(mm_attention_backend="fa3")
    builder.server_args_overrides = {
        "cuda_graph_config": {"decode": {"max_bs": 16}, "prefill": prefill_override}
    }
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides=builder.server_args_overrides,
    )
    builder.adjust_overrides(overrides)
    graph_config = overrides["cuda_graph_config"]
    assert graph_config["decode"]["max_bs"] == 16
    assert graph_config["prefill"]["full_prefill_max_req"] == prefill_override.get(
        "full_prefill_max_req", 32
    )
