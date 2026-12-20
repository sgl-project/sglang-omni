# SPDX-License-Identifier: Apache-2.0
"""Voxtral-TTS device and compile contracts on CPU."""

from __future__ import annotations

import pytest

from sglang_omni import platforms


@pytest.mark.parametrize(
    ("cpu_platform", "stage_device", "expect_compile"),
    [(True, None, False), (False, "cpu", False), (False, "cuda:0", True)],
)
def test_voxtral_torch_compile_defaults(
    monkeypatch: pytest.MonkeyPatch,
    cpu_platform: bool,
    stage_device: str | None,
    expect_compile: bool,
) -> None:
    from sglang_omni.models.voxtral_tts.pipeline.engine_builder import (
        VoxtralTtsEngineBuilder,
    )

    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: cpu_platform)
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: False)
    builder = VoxtralTtsEngineBuilder(
        enable_async_decode=True, async_decode_min_batch_size=1
    )
    builder.device = stage_device
    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["enable_torch_compile"] is expect_compile
