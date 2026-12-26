# SPDX-License-Identifier: Apache-2.0
"""CPU placement contracts for MOSS-TTS."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang_omni import platforms
from sglang_omni.models.moss_tts import config, stages
from sglang_omni.models.moss_tts.engine_builder import MossTtsEngineBuilder
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.scheduling import stage_kv_budget


def test_moss_tts_cpu_default_does_not_request_prefill_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "current_platform", CPUOmniPlatform())
    pipeline = config.MossTTSPipelineConfig(model_path="unused")
    engine = next(
        stage.engine for stage in pipeline.stages if stage.name == "tts_engine"
    )

    assert "cuda_graph_backend_prefill" not in engine.model_dump(exclude_unset=True)
    assert "cuda_graph_bs_prefill" not in engine.model_dump(exclude_unset=True)


@pytest.mark.parametrize("memory_fraction", [None, 0.15])
def test_moss_tts_cpu_engine_ignores_gpu_memory_budgets(
    monkeypatch: pytest.MonkeyPatch,
    memory_fraction: float | None,
) -> None:
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    overrides = (
        {"mem_fraction_static": memory_fraction}
        if memory_fraction is not None
        else None
    )
    with patch.object(
        MossTtsEngineBuilder, "build", autospec=True, return_value=SimpleNamespace()
    ) as build:
        stages.create_sglang_tts_engine_executor(
            "unused",
            total_gpu_memory_fraction=0.72,
            process_total_gpu_memory_fraction=0.82,
            server_args_overrides=overrides,
        )

    build.assert_called_once()
    assert build.call_args.args[0].total_gpu_memory_fraction is None
    assert build.call_args.kwargs["device"] is None
    assert build.call_args.kwargs["server_args_overrides"] == overrides


@pytest.mark.parametrize(
    ("platform", "overrides", "kv_cache_bytes", "expected_tokens"),
    [
        (CPUOmniPlatform(), {"max_running_requests": 16}, None, 16 * 4096),
        (CPUOmniPlatform(), {"max_running_requests": 3}, None, 3 * 4096),
        (
            CPUOmniPlatform(),
            {"max_running_requests": 16, "max_total_tokens": 8192},
            None,
            8192,
        ),
        (CPUOmniPlatform(), {"max_running_requests": 16}, 1 << 30, None),
        (CUDAOmniPlatform(), {"max_running_requests": 16}, None, None),
    ],
    ids=["cpu", "cpu-request-limit", "cpu-token-cap", "cpu-kv-bytes", "cuda"],
)
def test_moss_tts_cpu_kv_pool_cap(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    overrides: dict[str, int],
    kv_cache_bytes: int | None,
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    builder = MossTtsEngineBuilder()
    builder.context_length = 4096

    builder.adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_tokens
