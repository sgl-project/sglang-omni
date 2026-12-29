# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS pipeline wiring: registry lookup and the arguments each stage factory receives."""

from __future__ import annotations

import inspect
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from sglang_omni.config.runtime import (
    resolve_stage_factory_kwargs,
    resolve_stage_typed_kwargs,
)
from sglang_omni.models.gpt_sovits.config import (
    GPTSoVITSEngineFactoryArgs,
    GPTSoVITSPipelineConfig,
    GPTSoVITSVocoderFactoryArgs,
    graph_pool,
)
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.platforms import current_platform
from sglang_omni.utils.imports import import_string


def test_the_checkpoint_architecture_selects_the_pipeline() -> None:
    assert PIPELINE_CONFIG_REGISTRY.get_config(ARCHITECTURE) is GPTSoVITSPipelineConfig


def test_invalid_row_and_batch_limits_fail_before_model_loading() -> None:
    with pytest.raises(ValidationError, match="max_batch_size"):
        GPTSoVITSVocoderFactoryArgs(max_batch_size=0)
    with pytest.raises(ValidationError, match="max_sentence_tokens"):
        GPTSoVITSEngineFactoryArgs(max_sentence_tokens=1501)
    with pytest.raises(ValidationError, match="context_length"):
        GPTSoVITSEngineFactoryArgs(context_length=0)
    with pytest.raises(ValidationError, match="unsplit_context_length"):
        GPTSoVITSEngineFactoryArgs(unsplit_context_length=0)


@pytest.mark.parametrize("platform", ["cuda", "npu"])
def test_sentence_streaming_requires_a_shared_stage_process_and_device(
    platform: str,
) -> None:
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    vocoder = config.stage_named("vocoder")
    frontend = config.stage_named("preprocessing")
    with (
        patch.object(current_platform, "is_cuda", return_value=False),
        patch.object(current_platform, "is_npu", return_value=False),
    ):
        assert config.stage_factory_kwargs("tts_engine") == {}
        assert config.stage_factory_kwargs("preprocessing") == {}
    with (
        patch.object(current_platform, "is_cuda", return_value=platform == "cuda"),
        patch.object(current_platform, "is_npu", return_value=platform == "npu"),
    ):
        assert config.stage_factory_kwargs("tts_engine") == {"prefix_rows": None}
        assert config.stage_factory_kwargs("preprocessing") == {
            "stream_first_sentence": True
        }
        frontend.process = "separate"
        assert config.stage_factory_kwargs("preprocessing") == {}
        frontend.process = "pipeline"
        frontend.gpu = 1
        assert config.stage_factory_kwargs("preprocessing") == {}
        frontend.gpu = 0
        vocoder.factory.max_batch_size = 4
        assert config.stage_factory_kwargs("tts_engine") == {"prefix_rows": 4}
        vocoder.gpu = 1
        assert config.stage_factory_kwargs("tts_engine") == {}
        assert config.stage_factory_kwargs("preprocessing") == {}
        vocoder.gpu = 0
        vocoder.process = "separate"
        assert config.stage_factory_kwargs("tts_engine") == {}


def test_npu_graph_rejects_blocking_host_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_STREAM_QUEUE", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "1")
    with pytest.raises(ValueError, match="ASCEND_LAUNCH_BLOCKING"):
        graph_pool(Mock(type="npu"))


def test_npu_prefix_graph_uses_stage_local_kv_writer_and_respects_overrides() -> None:
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    key = "SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE"
    with patch.object(current_platform, "is_npu", return_value=True):
        assert config.resolved_env_defaults()["PER_STREAM_QUEUE"] == "1"
        assert config.resolved_stage_env_defaults("tts_engine")[key] == "1"
        assert key not in config.resolved_stage_env_defaults("vocoder")
        config.stage_named("tts_engine").env[key] = "0"
        assert config.resolved_stage_env_defaults("tts_engine")[key] == "0"


def test_metadata_replay_is_local_to_cuda_decode_and_respects_written_env() -> None:
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    key = "SGLANG_ENABLE_METADATA_GLUE_GRAPH"
    with patch.object(current_platform, "is_cuda", return_value=False):
        assert key not in config.resolved_stage_env_defaults("tts_engine")
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "is_npu", return_value=False),
    ):
        assert key not in config.resolved_stage_env_defaults("preprocessing")
        assert key not in config.resolved_stage_env_defaults("vocoder")
        assert config.resolved_stage_env_defaults("tts_engine")[key] == "1"
        config.stage_named("tts_engine").env[key] = "0"
        assert config.resolved_stage_env_defaults("tts_engine")[key] == "0"


@pytest.mark.parametrize(
    "overrides",
    [
        {"engine": {"attention_backend": "flashinfer"}},
        {"engine": {"decode_attention_backend": "fa3"}},
        {"engine": {"disable_cuda_graph": True}},
        {"engine": {"dtype": "bfloat16"}},
        {"factory": {"dtype": "float32"}},
        {"factory": {"cuda_graph": False}},
    ],
)
def test_metadata_replay_needs_triton_and_decode_graphs(overrides: dict) -> None:
    data = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits").model_dump()
    next(stage for stage in data["stages"] if stage["name"] == "tts_engine").update(
        overrides
    )
    config = GPTSoVITSPipelineConfig.model_validate(data)
    with patch.object(current_platform, "is_cuda", return_value=True):
        assert (
            "SGLANG_ENABLE_METADATA_GLUE_GRAPH"
            not in config.resolved_stage_env_defaults("tts_engine")
        )


@pytest.mark.parametrize("stage_name", ["preprocessing", "tts_engine", "vocoder"])
def test_every_configured_argument_reaches_a_factory_parameter(stage_name: str) -> None:
    """A factory knob renamed on one side fails at stage construction; this catches it without a GPU."""
    config = GPTSoVITSPipelineConfig(model_path="/checkpoints/gpt-sovits")
    stage = config.stage_named(stage_name)
    factory = import_string(stage.factory_path)
    factory_arguments = {
        **resolve_stage_factory_kwargs(stage, config),
        **resolve_stage_typed_kwargs(stage),
    }
    # note (XXXXRT666): bind raises TypeError for an unknown argument and for a required parameter left unset
    inspect.signature(factory).bind(config.model_path, gpu_id=0, **factory_arguments)
