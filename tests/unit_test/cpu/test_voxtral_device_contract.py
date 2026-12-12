# SPDX-License-Identifier: Apache-2.0
"""Voxtral-TTS device and compile contracts on CPU."""

from __future__ import annotations

import pytest

from sglang_omni import platforms


def test_voxtral_disables_torch_compile_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.voxtral_tts.pipeline.engine_builder import (
        VoxtralTtsEngineBuilder,
    )

    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: True)
    defaults = VoxtralTtsEngineBuilder(
        enable_async_decode=True, async_decode_min_batch_size=1
    ).generation_defaults(dtype="bfloat16")

    assert defaults["enable_torch_compile"] is False
