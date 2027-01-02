# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for dots.tts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.dots_tts import engine_builder
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder


@pytest.mark.parametrize(
    ("is_cpu", "max_running_requests", "explicit_tokens", "kv_bytes", "expected"),
    [
        (True, 16, None, None, 16 * 2048),
        (True, 8, None, None, 8 * 2048),
        (True, 8, 4096, None, 4096),
        (True, 8, None, 2 * 1024**3, None),
        (False, 16, None, None, None),
    ],
)
def test_cpu_caps_kv_cache_tokens_unless_explicitly_sized(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    max_running_requests: int,
    explicit_tokens: int | None,
    kv_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_cpu=lambda: is_cpu, is_cuda=lambda: not is_cpu),
    )
    monkeypatch.setattr(
        engine_builder,
        "peek_stage_kv_cache_bytes",
        lambda: kv_bytes,
    )
    overrides: dict[str, object] = {
        "tp_size": 1,
        "max_running_requests": max_running_requests,
    }
    if explicit_tokens is not None:
        overrides["max_total_tokens"] = explicit_tokens
    else:
        pass

    DotsTTSEngineBuilder().adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected
