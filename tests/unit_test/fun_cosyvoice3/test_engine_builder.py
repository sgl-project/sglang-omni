# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs

import sglang_omni.models.fun_cosyvoice3.engine_builder as engine_builder_module
import sglang_omni.platforms as platforms
from sglang_omni.models.fun_cosyvoice3.engine_builder import FunCosyVoice3EngineBuilder
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.scheduling.generation_batch_policy import (
    FULL_PREFILL_ATTENTION_BACKENDS,
    CudaGraphBackend,
    build_generation_batch_overrides,
    prefill_graph_fallback,
)
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name
from tests.unit_test.fixtures.mini_checkpoint import write_mini_llama_checkpoint


def test_torch_mps_uses_single_request_native_attention() -> None:
    builder = FunCosyVoice3EngineBuilder()
    builder.device = "mps:0"

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["attention_backend"] == "torch_native"
    assert defaults["max_running_requests"] == 1

    with pytest.raises(ValueError, match="max_running_requests=1"):
        builder.validate_before_infrastructure(SimpleNamespace(max_running_requests=2))


def cuda_overrides(
    **server_args_overrides: object,
) -> tuple[FunCosyVoice3EngineBuilder, dict[str, object]]:
    builder = FunCosyVoice3EngineBuilder()
    builder.device = "cuda:0"
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    return builder, overrides


def test_cuda_engine_caps_the_kv_pool_at_the_running_requests() -> None:
    builder, overrides = cuda_overrides()

    assert overrides["max_total_tokens"] == 32 * builder.context_length


def test_kv_pool_cap_follows_an_operator_max_running_requests() -> None:
    builder, overrides = cuda_overrides(max_running_requests=64)

    assert overrides["max_running_requests"] == 64
    assert overrides["max_total_tokens"] == 64 * builder.context_length


def test_operator_max_total_tokens_is_kept() -> None:
    _, overrides = cuda_overrides(max_total_tokens=5000)

    assert overrides["max_total_tokens"] == 5000


def test_kv_byte_budget_is_not_capped_in_tokens() -> None:
    with stage_kv_cache_budget("tts_engine", 2 << 30):
        _, overrides = cuda_overrides()
        consume_stage_kv_cache_bytes()
    assert "max_total_tokens" not in overrides


def resolved_cuda_server_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
) -> ServerArgs:
    monkeypatch.setattr(
        engine_builder_module, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )
    checkpoint = write_mini_llama_checkpoint(tmp_path)
    builder = FunCosyVoice3EngineBuilder()
    builder.device = "cuda:0"
    builder.server_args_overrides = server_args_overrides
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    server_args = build_sglang_server_args(
        checkpoint, context_length=builder.context_length, device="cuda", **overrides
    )
    builder.customize_server_args(server_args)
    return server_args


@pytest.mark.parametrize(
    "declared_ladder",
    [
        {"cuda_graph_bs_prefill": [4, 8], "cuda_graph_max_bs_prefill": 8},
        {"cuda_graph_config": {"prefill": {"bs": [4, 8], "max_bs": 8}}},
    ],
    ids=["flat", "nested"],
)
def test_a_declared_prefill_ladder_is_served_without_an_added_bucket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declared_ladder: dict[str, object],
) -> None:
    server_args = resolved_cuda_server_args(
        tmp_path, monkeypatch, {"attention_backend": "fa3", **declared_ladder}
    )
    prefill = resolved_view(server_args).cuda_graph_config.prefill

    assert prefill.backend == CudaGraphBackend.FULL
    assert prefill.bs == [4, 8]


@pytest.mark.parametrize(
    ("server_args_overrides", "platform"),
    [
        ({"attention_backend": "triton"}, {}),
        (
            {"json_model_override_args": json.dumps({"head_dim": 64})},
            {"is_sm100": True, "is_hopper_with_cuda_12_3": False},
        ),
    ],
    ids=["operator_triton", "sm100_default"],
)
def test_prefill_stays_eager_where_the_attention_backend_cannot_capture_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
    platform: dict[str, bool],
) -> None:
    """An attention backend that cannot capture a full prefill graph, the operator's or
    SGLang's default on SM100, gets an eager prefill from the builder's fallback, since
    this model has no breakable graph."""
    builder = FunCosyVoice3EngineBuilder()
    with override_platform(**platform):
        server_args = resolved_cuda_server_args(
            tmp_path, monkeypatch, server_args_overrides
        )
    resolved = resolved_view(server_args)

    assert attention_backends_of(resolved)[0] not in FULL_PREFILL_ATTENTION_BACKENDS
    assert resolved.cuda_graph_config.prefill.backend == CudaGraphBackend.FULL
    assert (
        prefill_graph_fallback(
            server_args,
            builder.model_name,
            supports_breakable=builder.supports_breakable_prefill_cuda_graph,
        )
        == CudaGraphBackend.DISABLED
    )


def npu_server_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
) -> ServerArgs:
    server_args = resolved_cuda_server_args(
        tmp_path, monkeypatch, server_args_overrides
    )
    monkeypatch.setattr(
        engine_builder_module,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: False, is_npu=lambda: True),
    )
    return server_args


def test_a_multi_row_npu_decode_graph_needs_per_stream_queues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_args = npu_server_args(
        tmp_path, monkeypatch, {"cuda_graph_config": {"decode": {"max_bs": 16}}}
    )
    monkeypatch.delenv("PER_STREAM_QUEUE", raising=False)

    with pytest.raises(ValueError, match="PER_STREAM_QUEUE=1"):
        FunCosyVoice3EngineBuilder().validate_before_infrastructure(server_args)


def test_a_multi_row_npu_decode_graph_rejects_a_shared_task_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_args = npu_server_args(
        tmp_path, monkeypatch, {"cuda_graph_config": {"decode": {"max_bs": 16}}}
    )
    monkeypatch.setenv("PER_STREAM_QUEUE", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "2")

    with pytest.raises(ValueError, match="TASK_QUEUE_ENABLE"):
        FunCosyVoice3EngineBuilder().validate_before_infrastructure(server_args)


def test_an_eager_npu_decode_graph_needs_no_queue_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_args = npu_server_args(tmp_path, monkeypatch, {"disable_cuda_graph": True})
    monkeypatch.delenv("PER_STREAM_QUEUE", raising=False)

    FunCosyVoice3EngineBuilder().validate_before_infrastructure(server_args)


@pytest.mark.parametrize(
    ("changes", "decodes_ahead"),
    [
        ({}, True),
        ({"decode_attention_backend": "fa4"}, False),
        ({"max_running_requests": 64}, False),
        ({"backend": CudaGraphBackend.DISABLED}, False),
        ({"has_draft_model": False}, False),
        ({"is_cuda": False}, False),
        ({"enable_async_decode": False}, False),
    ],
)
def test_decode_launches_ahead_only_over_fa3_graphs_of_every_batch(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, object], decodes_ahead: bool
) -> None:
    values = {
        "decode_attention_backend": None,
        "max_running_requests": 32,
        "backend": CudaGraphBackend.FULL,
        "has_draft_model": True,
        "is_cuda": True,
        "enable_async_decode": True,
        **changes,
    }
    monkeypatch.setattr(
        engine_builder_module,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: values["is_cuda"], is_npu=lambda: False),
    )
    monkeypatch.setattr(
        engine_builder_module, "resolved_view", lambda server_args: server_args
    )
    builder = FunCosyVoice3EngineBuilder(
        enable_async_decode=values["enable_async_decode"]
    )
    builder.has_draft_model = values["has_draft_model"]

    builder.validate_before_infrastructure(
        SimpleNamespace(
            attention_backend="fa3",
            prefill_attention_backend=None,
            decode_attention_backend=values["decode_attention_backend"],
            max_running_requests=values["max_running_requests"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=values["backend"], max_bs=32)
            ),
        )
    )

    assert builder.enable_async_decode is decodes_ahead


def test_every_prefill_is_processed_before_the_next_batch_launches() -> None:
    # A decode launched earlier reads prompt pages the radix cache is about to replace, and a seed stops repeating.
    extras = FunCosyVoice3EngineBuilder().extra_scheduler_kwargs()

    assert extras["prefill_drain_below_batch_size"] == sys.maxsize


def test_fun_cosyvoice3_applies_platform_attention_defaults_on_consumer_rdna(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consumer RDNA stages inherit Triton attention with Lean decode disabled while preserving explicit overrides."""
    rocm_platform = ROCMOmniPlatform()
    monkeypatch.setattr(platforms, "current_platform", rocm_platform)
    monkeypatch.setattr(engine_builder_module, "current_platform", rocm_platform)
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1100")
    builder = FunCosyVoice3EngineBuilder()
    builder.device = "cuda:1"
    builder.gpu_id = 1

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={
            "attention_backend": "aiter",
            "enable_lean_attention": True,
        },
    )

    assert overrides["attention_backend"] == "triton"
    assert overrides["enable_lean_attention"] is False
    assert overrides["sampling_backend"] == "pytorch"
    assert overrides["cuda_graph_backend_prefill"] == CudaGraphBackend.DISABLED
    assert explicit_overrides["attention_backend"] == "aiter"
    assert explicit_overrides["enable_lean_attention"] is True
    assert queried_gpu_ids == [1, 1]
