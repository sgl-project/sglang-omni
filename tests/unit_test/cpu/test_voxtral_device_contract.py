# SPDX-License-Identifier: Apache-2.0
"""Voxtral-TTS device and compile contracts on CPU."""

from __future__ import annotations

import pytest

from sglang_omni.models.voxtral_tts.pipeline import engine_builder
from sglang_omni.models.voxtral_tts.pipeline.engine_builder import (
    VoxtralTtsEngineBuilder,
)
from sglang_omni.scheduling import stage_kv_budget


@pytest.mark.parametrize(
    ("stage_device", "expect_compile"), [("cpu", False), ("cuda:0", True)]
)
def test_voxtral_torch_compile_defaults(
    monkeypatch: pytest.MonkeyPatch,
    stage_device: str,
    expect_compile: bool,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_xpu", lambda: False)
    builder = VoxtralTtsEngineBuilder(
        enable_async_decode=True, async_decode_min_batch_size=1
    )
    builder.device = stage_device
    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["enable_torch_compile"] is expect_compile


@pytest.mark.parametrize(
    ("device", "overrides", "kv_cache_bytes", "expected_tokens"),
    [
        ("cpu", {"max_running_requests": 16}, None, 16 * 8192),
        ("cpu", {"max_running_requests": 4}, None, 4 * 8192),
        ("cpu", {"max_running_requests": 16, "max_total_tokens": 16384}, None, 16384),
        ("cpu", {"max_running_requests": 16}, 1 << 30, None),
        ("cuda:0", {"max_running_requests": 16}, None, None),
        ("xpu:0", {"max_running_requests": 16}, None, None),
    ],
)
def test_voxtral_cpu_kv_pool_cap(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    overrides: dict[str, int],
    kv_cache_bytes: int | None,
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    builder = VoxtralTtsEngineBuilder(
        enable_async_decode=True, async_decode_min_batch_size=1
    )
    builder.device = device

    builder.adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_tokens
