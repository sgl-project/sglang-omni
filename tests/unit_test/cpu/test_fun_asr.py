# SPDX-License-Identifier: Apache-2.0
"""CPU engine policy tests for Fun-ASR-Nano (no accelerator required)."""

from __future__ import annotations

import pytest

from sglang_omni.models.fun_asr import engine_builder, stages
from sglang_omni.models.fun_asr.engine_builder import FunASREngineBuilder
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform

CONTEXT_LENGTH = 286
PLATFORMS = [CPUOmniPlatform(), CUDAOmniPlatform(), XPUOmniPlatform()]
PLATFORM_IDS = ["cpu", "cuda", "xpu"]


def default_builder(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform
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
        captured.append(self)

    monkeypatch.setattr(FunASREngineBuilder, "build", capture_build)
    stages.create_sglang_fun_asr_executor("FunAudioLLM/Fun-ASR-Nano-2512-hf")
    builder = captured[0]
    builder.context_length = CONTEXT_LENGTH
    return builder


@pytest.mark.parametrize("platform", PLATFORMS, ids=PLATFORM_IDS)
def test_async_decode_is_off_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform
) -> None:
    """The first CPU decode step returned HTTP 500: async decode stages token ids in pinned host memory, which a CPU-only torch cannot allocate."""
    builder = default_builder(monkeypatch, platform)

    scheduler_kwargs = builder.extra_scheduler_kwargs()

    assert scheduler_kwargs["enable_async_decode"] is not platform.is_cpu()


@pytest.mark.parametrize("platform", PLATFORMS, ids=PLATFORM_IDS)
def test_kv_pool_is_capped_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch, platform: OmniPlatform
) -> None:
    """The CPU stage sized its KV pool from free host RAM, 4.3M tokens and 464 GB for a 286-token context."""
    builder = default_builder(monkeypatch, platform)
    overrides: dict[str, object] = {"max_running_requests": 16}

    builder.adjust_overrides(overrides)

    expected_max_total_tokens = 16 * (CONTEXT_LENGTH + 2) if platform.is_cpu() else None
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
    builder = default_builder(monkeypatch, CPUOmniPlatform())
    overrides: dict[str, object] = {
        "max_running_requests": max_running_requests,
        **page_overrides,
    }

    builder.adjust_overrides(overrides)

    token_capacity = overrides["max_total_tokens"] // page_size * page_size
    input_tokens = CONTEXT_LENGTH - builder.max_new_tokens
    paged_input = -(-input_tokens // page_size) * page_size
    assert token_capacity - paged_input - page_size - 1 >= builder.max_new_tokens
    remaining_tokens = token_capacity
    for _ in range(max_running_requests):
        assert CONTEXT_LENGTH + page_size < remaining_tokens
        remaining_tokens -= paged_input + page_size + builder.max_new_tokens


@pytest.mark.parametrize("requested_max_total_tokens", [4096, 1 << 20])
def test_cpu_kv_pool_cap_keeps_a_requested_token_cap(
    monkeypatch: pytest.MonkeyPatch, requested_max_total_tokens: int
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform())
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests,
        "max_total_tokens": requested_max_total_tokens,
    }

    builder.adjust_overrides(overrides)

    assert overrides["max_total_tokens"] == requested_max_total_tokens


def test_cpu_kv_pool_cap_defers_to_a_declared_kv_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = default_builder(monkeypatch, CPUOmniPlatform())
    monkeypatch.setattr(
        engine_builder, "peek_stage_kv_cache_bytes", lambda: 2 * 1024**3
    )
    overrides: dict[str, object] = {
        "max_running_requests": builder.max_running_requests
    }

    builder.adjust_overrides(overrides)

    assert "max_total_tokens" not in overrides
