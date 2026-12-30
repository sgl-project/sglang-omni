# SPDX-License-Identifier: Apache-2.0
"""Chatterbox pipeline wiring: registry lookup and the arguments each stage factory receives."""

from __future__ import annotations

import pytest

from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.chatterbox.config import (
    ChatterboxEngineFactoryArgs,
    ChatterboxPipelineConfig,
)
from sglang_omni.models.chatterbox.hf_config import ARCHITECTURE, SUPPORTED_LANGUAGES
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY


def test_the_checkpoint_architecture_selects_the_pipeline() -> None:
    assert PIPELINE_CONFIG_REGISTRY.get_config(ARCHITECTURE) is ChatterboxPipelineConfig


def test_additional_speech_languages_wire_the_shared_http_validator() -> None:
    assert ChatterboxPipelineConfig.additional_speech_languages == (
        frozenset(SUPPORTED_LANGUAGES) | frozenset(SUPPORTED_LANGUAGES.values())
    )


def test_the_stage_chain_is_preprocessing_engine_vocoder() -> None:
    config = ChatterboxPipelineConfig(model_path="/checkpoints/chatterbox-mtl")
    assert [stage.name for stage in config.stages] == [
        "preprocessing",
        "tts_engine",
        "vocoder",
    ]
    assert config.stage_named("preprocessing").next == "tts_engine"
    assert config.stage_named("tts_engine").next == "vocoder"
    assert config.stage_named("vocoder").terminal


def test_factory_kwargs_reach_the_stage_factories() -> None:
    config = ChatterboxPipelineConfig(model_path="/checkpoints/chatterbox-mtl")
    config.stage_named("preprocessing").factory.max_concurrency = 3
    kwargs = resolve_stage_typed_kwargs(config.stage_named("preprocessing"))
    assert kwargs["max_concurrency"] == 3
    assert kwargs["dtype"] == "float32"


def test_engine_row_limit_is_positive() -> None:
    with pytest.raises(Exception, match="max_running_requests"):
        ChatterboxEngineFactoryArgs(max_running_requests=0)
