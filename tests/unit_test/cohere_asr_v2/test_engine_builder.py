# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from sglang_omni.models.cohere_asr_v2 import engine_builder as eb


def make_builder() -> eb.CohereAsrV2EngineBuilder:
    return eb.CohereAsrV2EngineBuilder(
        max_running_requests=64,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=True,
        pre_lm_max_batch_size=8,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=False,
        mixed_prefill_decode=True,
    )


@pytest.mark.parametrize(
    ("is_npu", "explicit_overrides", "expected_disable_decode_cuda_graph"),
    [
        pytest.param(True, {}, True, id="npu-default"),
        pytest.param(
            True,
            {"disable_decode_cuda_graph": False},
            False,
            id="npu-explicit-false",
        ),
        pytest.param(False, {}, None, id="cuda-default"),
    ],
)
def test_decode_graph_policy_reaches_overrides(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    explicit_overrides: dict[str, object],
    expected_disable_decode_cuda_graph: bool | None,
) -> None:
    monkeypatch.setattr(eb.current_platform, "is_npu", lambda: is_npu)
    builder = make_builder()
    overrides = dict(explicit_overrides)
    builder.adjust_overrides(overrides)
    if expected_disable_decode_cuda_graph is None:
        assert "disable_decode_cuda_graph" not in overrides
    else:
        assert (
            overrides["disable_decode_cuda_graph"] is expected_disable_decode_cuda_graph
        )
