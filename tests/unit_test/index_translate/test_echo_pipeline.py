# SPDX-License-Identifier: Apache-2.0
"""The SM120 baseline keeps Index-Echo S2TT as one AR stage.

Its audio tower and preprocessing are a small warm-path fraction of decode
time, so the split remains unproven and is deliberately not implemented.
"""

from __future__ import annotations

from sglang_omni.config import EngineStageConfig
from sglang_omni.models.index_translate.config import IndexEchoPipelineConfig


def test_echo_pipeline_stays_single_stage():
    config = IndexEchoPipelineConfig(model_path="dummy-model")
    assert [stage.name for stage in config.stages] == ["asr"]
    stage = config.stages[0]
    assert isinstance(stage, EngineStageConfig)
    assert stage.terminal
    assert stage.next is None
    assert stage.factory_path.endswith("create_index_echo_executor")
