# SPDX-License-Identifier: Apache-2.0
"""Stage topology and config validation tests."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
import yaml

from sglang_omni.config import EngineStageConfig
from sglang_omni.models.index_translate.config import IndexOmniPipelineConfig
from sglang_omni.models.index_translate.constants import DEFAULT_OMNI_CONTEXT_LENGTH

EXPECTED_STAGES = [
    "preprocessing",
    "image_encoder",
    "audio_encoder",
    "mm_aggregate",
    "thinker",
]


def resolve_callable(path: str) -> object:
    module_name, _, attribute = path.rpartition(".")
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def test_split_topology_declares_five_stages_and_edges():
    config = IndexOmniPipelineConfig(model_path="dummy-model")
    stages = {stage.name: stage for stage in config.stages}
    assert list(stages) == EXPECTED_STAGES
    assert config.entry_stage == "preprocessing"
    assert config.stage_config_types == {"thinker": EngineStageConfig}
    assert all(stage.process is not None for stage in config.stages)

    preprocessing = stages["preprocessing"]
    assert preprocessing.process == "preprocessing"
    assert preprocessing.gpu is None
    assert preprocessing.next == ["image_encoder", "audio_encoder", "mm_aggregate"]
    assert preprocessing.route_fn == (
        "sglang_omni.models.index_translate.omni.request_builders."
        "resolve_preprocessing_next_stages"
    )
    assert set(preprocessing.project_payload) == {
        "image_encoder",
        "audio_encoder",
        "mm_aggregate",
    }
    assert preprocessing.factory.max_new_tokens == 256

    image_encoder = stages["image_encoder"]
    assert image_encoder.process == "pipeline"
    assert image_encoder.gpu == 0
    assert image_encoder.next == "mm_aggregate"
    assert image_encoder.factory.dtype == "float32"
    assert set(image_encoder.project_payload) == {"mm_aggregate"}

    audio_encoder = stages["audio_encoder"]
    assert audio_encoder.process == "pipeline"
    assert audio_encoder.gpu == 0
    assert audio_encoder.next == "mm_aggregate"

    aggregate = stages["mm_aggregate"]
    assert aggregate.process == "pipeline"
    assert aggregate.gpu == 0
    assert aggregate.wait_for == ["preprocessing", "image_encoder", "audio_encoder"]
    assert aggregate.wait_for_fn == (
        "sglang_omni.models.index_translate.omni.request_builders."
        "resolve_mm_aggregate_wait_sources"
    )
    assert (
        aggregate.merge_fn
        == "sglang_omni.models.index_translate.omni.merge.merge_for_thinker"
    )
    assert aggregate.next == "thinker"

    thinker = stages["thinker"]
    assert isinstance(thinker, EngineStageConfig)
    assert thinker.process == "pipeline"
    assert thinker.gpu == 0
    assert thinker.terminal
    assert thinker.next is None
    assert thinker.project_payload == {}
    assert thinker.engine.context_length == 4096
    assert thinker.engine.max_running_requests == 2
    assert thinker.factory.max_new_tokens == 256
    assert [stage.name for stage in config.stages if stage.terminal] == ["thinker"]
    assert preprocessing.factory.max_seq_len == thinker.engine.context_length


def test_omni_default_context_length_matches_shared_default():
    config = IndexOmniPipelineConfig(model_path="dummy-model")
    preprocessing = config.stage_named("preprocessing")
    thinker = config.stage_named("thinker")
    assert preprocessing.factory.max_seq_len == DEFAULT_OMNI_CONTEXT_LENGTH
    assert thinker.engine.context_length == DEFAULT_OMNI_CONTEXT_LENGTH


def test_omni_rejects_mismatched_preprocessing_and_thinker_context_lengths():
    config = IndexOmniPipelineConfig(model_path="dummy-model")
    stages = []
    for stage in config.stages:
        if stage.name == "thinker":
            stage = stage.model_copy(
                update={
                    "engine": stage.engine.model_copy(update={"context_length": 2048})
                }
            )
        else:
            pass
        stages.append(stage)
    with pytest.raises(ValueError, match="must equal thinker.engine.context_length"):
        IndexOmniPipelineConfig(model_path="dummy-model", stages=stages)


def test_stage_paths_resolve_to_callables():
    config = IndexOmniPipelineConfig(model_path="dummy-model")
    for stage in config.stages:
        factory = resolve_callable(stage.factory_path)
        assert callable(factory), stage.factory_path
        if stage.route_fn is not None:
            assert callable(resolve_callable(stage.route_fn))
        else:
            pass
        if stage.wait_for_fn is not None:
            assert callable(resolve_callable(stage.wait_for_fn))
        else:
            pass
        if stage.merge_fn is not None:
            assert callable(resolve_callable(stage.merge_fn))
        else:
            pass
        for target, projection_path in stage.project_payload.items():
            assert target in EXPECTED_STAGES
            assert callable(resolve_callable(projection_path))


def test_example_yamls_target_only_defined_stages():
    examples = Path(__file__).resolve().parents[3] / "examples" / "configs"
    yaml_paths = sorted(examples.glob("index_omni_*.yaml"))
    assert yaml_paths
    for yaml_path in yaml_paths:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        assert data["config_cls"] == "IndexOmniPipelineConfig"
        assert set(data["stages"]) <= set(EXPECTED_STAGES)
        thinker = data["stages"]["thinker"]
        assert isinstance(thinker["gpu_memory_fraction"], float)
        assert "decode" not in data["stages"]
        assert data["stages"]["image_encoder"]["factory"]["dtype"] == "float32"
        preprocessing = data["stages"]["preprocessing"]
        assert preprocessing["factory"]["max_seq_len"] >= 1024
        assert (
            preprocessing["factory"]["max_seq_len"]
            == thinker["engine"]["context_length"]
        )
        stage_fractions = [
            float(stage.get("gpu_memory_fraction", 0.0))
            for stage in data["stages"].values()
        ]
        assert sum(stage_fractions) <= 1.0
        thinker_fraction = float(thinker["gpu_memory_fraction"])
        reserve = float(thinker["factory"]["encoder_mem_reserve"])
        assert 0.0 < reserve < thinker_fraction
        image_fraction = float(data["stages"]["image_encoder"]["gpu_memory_fraction"])
        audio_fraction = float(data["stages"]["audio_encoder"]["gpu_memory_fraction"])
        assert math.isclose(reserve, image_fraction + audio_fraction, rel_tol=1e-6)
