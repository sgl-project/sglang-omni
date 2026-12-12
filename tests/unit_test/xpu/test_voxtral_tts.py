# SPDX-License-Identifier: Apache-2.0
"""Intel XPU policy tests for Voxtral TTS."""

from __future__ import annotations

import pytest

from sglang_omni.models.voxtral_tts.pipeline import engine_builder


@pytest.mark.parametrize("is_xpu", [True, False])
def test_voxtral_tts_graph_and_compile_defaults_follow_platform(
    monkeypatch: pytest.MonkeyPatch, is_xpu: bool
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_xpu", lambda: is_xpu)
    builder = engine_builder.VoxtralTtsEngineBuilder(
        enable_async_decode=False, async_decode_min_batch_size=1
    )

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["disable_cuda_graph"] is is_xpu
    assert defaults["enable_torch_compile"] is not is_xpu
