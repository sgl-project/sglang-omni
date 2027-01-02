# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for MOSS-TTS Local."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.moss_tts_local import engine_builder
from sglang_omni.models.moss_tts_local.engine_builder import MossTtsLocalEngineBuilder
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.scheduling import stage_kv_budget

CONTEXT_LENGTH = 32768


def make_builder(gpu_memory_fraction: float | None) -> MossTtsLocalEngineBuilder:
    builder = MossTtsLocalEngineBuilder(
        enable_async_decode=False,
        async_decode_min_batch_size=1,
        total_gpu_memory_fraction=gpu_memory_fraction,
        codec_mem_reserve=0.0,
        process_total_gpu_memory_fraction=gpu_memory_fraction,
    )
    builder.context_length = CONTEXT_LENGTH
    return builder


@pytest.mark.parametrize(
    ("platform", "overrides", "kv_cache_bytes", "expected_tokens"),
    [
        (CPUOmniPlatform(), {"max_running_requests": 16}, None, 16 * CONTEXT_LENGTH),
        (CPUOmniPlatform(), {"max_running_requests": 3}, None, 3 * CONTEXT_LENGTH),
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
def test_moss_tts_local_cpu_kv_pool_cap(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    overrides: dict[str, int],
    kv_cache_bytes: int | None,
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    builder = make_builder(None)

    builder.adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_tokens


def test_moss_tts_local_cpu_skips_colocated_gpu_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: None)
    builder = make_builder(0.67)
    overrides = {"max_running_requests": 16}

    builder.adjust_overrides(overrides)

    assert overrides == {
        "max_running_requests": 16,
        "max_total_tokens": 16 * CONTEXT_LENGTH,
    }
    assert builder.infra_kwargs() == {"total_gpu_memory_fraction": None}


@pytest.mark.parametrize(
    ("platform", "dtype", "rejected"),
    [
        (CPUOmniPlatform(), "float32", True),
        (CPUOmniPlatform(), "float", True),
        (CPUOmniPlatform(), "bfloat16", False),
        (CUDAOmniPlatform(), "float32", False),
    ],
    ids=["cpu-float32", "cpu-float", "cpu-bfloat16", "cuda-float32"],
)
def test_moss_tts_local_cpu_backbone_dtype(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    dtype: str,
    rejected: bool,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    server_args = SimpleNamespace(dtype=dtype)

    if rejected:
        with pytest.raises(ValueError, match="bfloat16 backbone"):
            make_builder(None).validate_before_infrastructure(server_args)
    else:
        make_builder(None).validate_before_infrastructure(server_args)
