# SPDX-License-Identifier: Apache-2.0
"""CPU policy for the Qwen3-ASR pipeline."""

from __future__ import annotations

import pytest

from sglang_omni import platforms
from sglang_omni.config.runtime import (
    apply_typed_stage_kwargs,
    resolve_stage_factory_kwargs,
    resolve_stage_typed_kwargs,
)
from sglang_omni.models.qwen3_asr.config import Qwen3ASRPipelineConfig
from sglang_omni.models.qwen3_asr.stages import create_sglang_qwen3_asr_executor


@pytest.mark.parametrize(
    ("is_cpu", "override", "expected"),
    [
        (True, None, False),
        (True, True, True),
        (False, None, None),
        (False, False, False),
    ],
)
def test_qwen3_asr_encoder_graph_policy(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    override: bool | None,
    expected: bool | None,
) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: is_cpu)
    config = Qwen3ASRPipelineConfig(model_path="unused")
    stage = config.stage_named("asr")
    if override is not None:
        stage.factory.enable_encoder_cuda_graph = override
    kwargs = apply_typed_stage_kwargs(
        create_sglang_qwen3_asr_executor,
        resolve_stage_factory_kwargs(stage, config),
        resolve_stage_typed_kwargs(stage),
        stage_name=stage.name,
    )
    if expected is None:
        assert "enable_encoder_cuda_graph" not in kwargs
    else:
        assert kwargs["enable_encoder_cuda_graph"] is expected
