# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS v5 wiring: architecture detection from the checkpoint header and the stage factory arguments."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from sglang_omni.config.runtime import (
    resolve_stage_factory_kwargs,
    resolve_stage_typed_kwargs,
)
from sglang_omni.models.irodori_tts.checkpoint import parse_config, read_header
from sglang_omni.models.irodori_tts.config import IrodoriPipelineConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.utils.hf import (
    IRODORI_TTS_V5_ARCHITECTURE,
    IRODORI_V5_CONFIG_KEYS,
    try_resolve_arch_from_irodori_layout,
)
from sglang_omni.utils.imports import import_string
from tests.unit_test.irodori_tts.tiny import (
    tiny_config_fields,
    write_header_only_checkpoint,
)


def test_the_architecture_selects_the_pipeline() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(IRODORI_TTS_V5_ARCHITECTURE)
        is IrodoriPipelineConfig
    )


def test_a_v5_header_resolves_and_an_older_one_does_not(tmp_path: Path) -> None:
    write_header_only_checkpoint(tmp_path / "v5", tiny_config_fields())
    older = {
        name: value
        for name, value in tiny_config_fields().items()
        if name not in IRODORI_V5_CONFIG_KEYS
    }
    write_header_only_checkpoint(tmp_path / "v4", older)
    assert (
        try_resolve_arch_from_irodori_layout(str(tmp_path / "v5"))
        == IRODORI_TTS_V5_ARCHITECTURE
    )
    assert try_resolve_arch_from_irodori_layout(str(tmp_path / "v4")) is None
    assert try_resolve_arch_from_irodori_layout(str(tmp_path / "missing")) is None
    with pytest.raises(ValueError, match="only v5 checkpoints are supported"):
        parse_config(older)


def test_the_header_gives_the_model_and_text_encoder_configs(tmp_path: Path) -> None:
    path = write_header_only_checkpoint(tmp_path, tiny_config_fields("meanflow"))
    config, text_encoder_config = read_header(path)
    assert config.is_meanflow
    assert config.max_clip_frames == 64
    assert text_encoder_config["model_type"] == "modernbert"


def test_the_allocator_default_yields_to_a_written_value() -> None:
    config = IrodoriPipelineConfig(model_path="/checkpoints/irodori")
    assert (
        config.resolved_stage_env_defaults("decoder")["PYTORCH_CUDA_ALLOC_CONF"]
        == "expandable_segments:True"
    )
    config.env_defaults["PYTORCH_CUDA_ALLOC_CONF"] = "backend:native"
    assert (
        config.resolved_stage_env_defaults("generation")["PYTORCH_CUDA_ALLOC_CONF"]
        == "backend:native"
    )


@pytest.mark.parametrize("stage_name", ["preprocessing", "generation", "decoder"])
def test_every_configured_argument_reaches_a_factory_parameter(stage_name: str) -> None:
    config = IrodoriPipelineConfig(model_path="/checkpoints/irodori")
    stage = config.stage_named(stage_name)
    factory = import_string(stage.factory_path)
    factory_arguments = {
        **resolve_stage_factory_kwargs(stage, config),
        **resolve_stage_typed_kwargs(stage),
    }
    # note (XXXXRT666): bind raises TypeError for an unknown argument and for a required parameter left unset
    inspect.signature(factory).bind(config.model_path, gpu_id=0, **factory_arguments)
