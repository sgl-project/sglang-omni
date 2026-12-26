# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.models.cohere_asr_v2 import engine_builder as eb


def make_builder(*, mixed_prefill_decode: bool) -> eb.CohereAsrV2EngineBuilder:
    return eb.CohereAsrV2EngineBuilder(
        max_running_requests=64,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=True,
        pre_lm_max_batch_size=8,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=False,
        mixed_prefill_decode=mixed_prefill_decode,
    )


def test_npu_keeps_configured_batch_settings_and_disables_decode_graph(
    monkeypatch,
) -> None:
    monkeypatch.setattr(eb.current_platform, "is_npu", lambda: True)
    builder = make_builder(mixed_prefill_decode=True)
    overrides: dict[str, object] = {"max_running_requests": 64}
    builder.adjust_overrides(overrides)
    assert builder.mixed_prefill_decode is True
    assert overrides["max_running_requests"] == 64
    assert overrides["disable_decode_cuda_graph"] is True


def test_cuda_keeps_configured_batch_settings(monkeypatch) -> None:
    monkeypatch.setattr(eb.current_platform, "is_npu", lambda: False)
    builder = make_builder(mixed_prefill_decode=True)
    overrides: dict[str, object] = {"max_running_requests": 64}
    builder.adjust_overrides(overrides)
    assert builder.mixed_prefill_decode is True
    assert overrides["max_running_requests"] == 64
    assert "disable_decode_cuda_graph" not in overrides
