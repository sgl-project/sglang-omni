# SPDX-License-Identifier: Apache-2.0
import inspect

import pytest
from pydantic import ValidationError

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.resolver import ConfigResolver
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.config.sources import patches_from_dotted_cli
from sglang_omni.models.magenta_rt3.config import (
    GATHER_WINDOW_MS,
    GENERATE_STAGE,
    INGEST_STAGE,
    MAX_STREAMS,
    PREPROCESSING_STAGE,
    SESSION_GENERATE_STAGE,
    MagentaRT3PipelineConfig,
    MagentaRT3SessionPipelineConfig,
)
from sglang_omni.utils.hf import MAGENTA_RT3_LAYOUT_MARKER
from sglang_omni.utils.imports import import_string


@pytest.fixture
def checkpoint_directory(tmp_path):
    marker = tmp_path / MAGENTA_RT3_LAYOUT_MARKER
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"")
    return tmp_path


def factory_arguments(config, stage_name: str) -> dict[str, object]:
    stage = config.stage_named(stage_name)
    arguments = resolve_stage_factory_args(stage, config)
    inspect.signature(import_string(stage.factory_path)).bind(**arguments)
    return arguments


def test_the_layout_selects_the_offline_pipeline_and_the_session_variant(
    checkpoint_directory,
):
    offline = ConfigManager.from_model_path(str(checkpoint_directory)).config
    session = ConfigManager.from_model_path(
        str(checkpoint_directory), variant="session"
    ).config
    assert type(offline) is MagentaRT3PipelineConfig
    assert [stage.name for stage in offline.stages] == [
        PREPROCESSING_STAGE,
        GENERATE_STAGE,
    ]
    assert type(session) is MagentaRT3SessionPipelineConfig
    assert [stage.name for stage in session.stages] == [
        INGEST_STAGE,
        SESSION_GENERATE_STAGE,
    ]


def test_offline_factories_take_the_batch_size():
    config = MagentaRT3PipelineConfig(model_path="model")
    assert factory_arguments(config, PREPROCESSING_STAGE) == {
        "model_path": "model",
        "gpu_id": 0,
    }
    assert factory_arguments(config, GENERATE_STAGE) == {
        "model_path": "model",
        "max_batch_size": MAX_STREAMS,
        "gpu_id": 0,
    }


def test_session_factories_take_max_sessions_and_the_gather_window():
    config = MagentaRT3SessionPipelineConfig(model_path="model", max_sessions=3)
    assert (
        config.stage_named(INGEST_STAGE).process
        == config.stage_named(SESSION_GENERATE_STAGE).process
        == SESSION_GENERATE_STAGE
    )
    assert factory_arguments(config, INGEST_STAGE) == {
        "model_path": "model",
        "max_open_sessions": 3,
        "gpu_id": 0,
    }
    assert factory_arguments(config, SESSION_GENERATE_STAGE) == {
        "model_path": "model",
        "max_open_sessions": 3,
        "gather_window_ms": GATHER_WINDOW_MS,
        "gpu_id": 0,
    }


def test_the_gather_window_flag_reaches_the_session_generate_factory():
    config = MagentaRT3SessionPipelineConfig(model_path="model")
    patches = patches_from_dotted_cli(
        [(f"{SESSION_GENERATE_STAGE}.factory.gather_window_ms", "2.5")], config
    )
    resolved = ConfigResolver(config).resolve(patches).config
    assert (
        factory_arguments(resolved, SESSION_GENERATE_STAGE)["gather_window_ms"] == 2.5
    )
    for bad_value in ("inf", "nan"):
        bad_patches = patches_from_dotted_cli(
            [(f"{SESSION_GENERATE_STAGE}.factory.gather_window_ms", bad_value)],
            config,
        )
        with pytest.raises(ValidationError):
            ConfigResolver(config).resolve(bad_patches)
