# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
from transformers import AutoConfig

from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm.config import VoxCPMPipelineConfig
from sglang_omni.models.voxcpm_common import engine_builder
from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.hf_config import VoxCPMConfig
from sglang_omni.models.voxcpm_common.request_builders import (
    build_generation_kwargs,
    build_voxcpm_state,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_service import build_tts_params
from sglang_omni.utils.hf import try_resolve_arch_from_raw_config


@pytest.mark.parametrize(
    "overrides",
    [
        {"tp_size": 2},
        {"quantization": "awq"},
        {"kv_cache_dtype": "fp8_e4m3"},
        {"speculative_algorithm": "EAGLE"},
    ],
)
@pytest.mark.parametrize(
    "policy_flag",
    [
        "SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION",
        "SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS",
    ],
)
def test_numerical_attention_rejects_unsupported_execution(
    monkeypatch, overrides, policy_flag
):
    """The numerical candidate must reject unvalidated execution before loading."""
    monkeypatch.delenv("SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION", raising=False)
    monkeypatch.delenv("SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS", raising=False)
    monkeypatch.setenv(policy_flag, "1")
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    with pytest.raises(ValueError, match="single-GPU unquantized synchronous"):
        builder.adjust_overrides(overrides)


def test_numerical_attention_rejects_async_execution(monkeypatch):
    """Async scheduling must not enter the synchronous numerical candidate."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION", "1")
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_ASYNC_DECODE", "1")
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    with pytest.raises(ValueError, match="single-GPU unquantized synchronous"):
        builder.adjust_overrides({})


def test_kv_replay_rejects_async_configuration_before_scheduler_start(monkeypatch):
    """Unsupported replay/async combinations must fail before a request retracts."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_ASYNC_DECODE", "1")
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    with pytest.raises(ValueError, match="does not support async"):
        builder.extra_scheduler_kwargs()


@pytest.mark.parametrize("algorithm", [None, "NONE", "EAGLE"])
def test_kv_replay_rejects_speculative_configuration_before_loading(
    monkeypatch, algorithm
):
    """A speculative replay configuration must not reach live request retraction."""
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_KV_REPLAY", "1")
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    overrides = {"speculative_algorithm": algorithm}
    if algorithm == "EAGLE":
        with pytest.raises(ValueError, match="does not support speculative"):
            builder.adjust_overrides(overrides)
    else:
        builder.adjust_overrides(overrides)
        assert overrides["disable_overlap_schedule"] is True


def speech_payload(
    *,
    text: str = "你好",
    ref_audio: str | None = None,
    ref_text: str | None = None,
    params: dict | None = None,
) -> StagePayload:
    tts_params = {}
    if ref_audio is not None:
        tts_params["ref_audio"] = ref_audio
    if ref_text is not None:
        tts_params["ref_text"] = ref_text
    return StagePayload(
        request_id="r0",
        request=OmniRequest(
            inputs={"text": text},
            params=params or {},
            metadata={"tts_params": tts_params},
        ),
        data={},
    )


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("voxcpm", VoxCPMPipelineConfig),
        ("VoxCPM1", VoxCPMPipelineConfig),
        ("VoxCPM1ForConditionalGeneration", VoxCPMPipelineConfig),
        ("VoxCPMForConditionalGeneration", VoxCPMPipelineConfig),
        ("voxcpm2", VoxCPM2PipelineConfig),
        ("VoxCPM2TalkerForConditionalGeneration", VoxCPM2PipelineConfig),
    ],
)
def test_registry_resolves_voxcpm_architectures(architecture, expected):
    assert PIPELINE_CONFIG_REGISTRY.get_config(architecture) is expected


@pytest.mark.parametrize(
    ("config_cls", "variant"),
    [(VoxCPMPipelineConfig, "voxcpm"), (VoxCPM2PipelineConfig, "voxcpm2")],
)
def test_pipeline_wiring(config_cls, variant):
    config = config_cls(model_path="checkpoint")
    assert [stage.name for stage in config.stages] == [
        "preprocessing",
        "tts_engine",
    ]
    assert config.stages[0].next == "tts_engine"
    assert config.stages[1].terminal
    assert config.stages[0].factory.variant == variant
    assert config.stages[1].factory.variant == variant
    assert config_cls.mem_fraction_role_to_stage() == {"talker": "tts_engine"}
    assert config_cls.generation_sglang_role_to_stage() == {"generation": "tts_engine"}


def test_diffusion_graphs_use_effective_decode_buckets(monkeypatch):
    """CFM capture must read resolved graph buckets, not retired ServerArgs fields."""
    monkeypatch.delenv("SGLANG_VOXCPM_DISABLE_DIFFUSION_GRAPH", raising=False)
    monkeypatch.setattr(
        engine_builder,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 2]))
            )
        ),
    )
    captured = []
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    builder.post_cuda_graph_setup(
        SimpleNamespace(init_diffusion_graphs=captured.append), SimpleNamespace()
    )
    assert captured == [[1, 2]]


def test_raw_model_type_resolution(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type":"voxcpm2"}')
    assert try_resolve_arch_from_raw_config(str(checkpoint)) == "voxcpm2"


def test_engine_builder_injects_missing_voxcpm_model_type(tmp_path):
    config = {
        "architecture": "voxcpm",
        "lm_config": {
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 2,
            "max_position_embeddings": 128,
            "vocab_size": 32,
        },
    }
    (tmp_path / "config.json").write_text(__import__("json").dumps(config))
    builder = VoxCPMEngineBuilder(variant="voxcpm")
    resolved_checkpoint = builder.resolve_checkpoint(str(tmp_path))
    builder.pre_infra_setup(resolved_checkpoint)
    assert __import__("json").loads((tmp_path / "config.json").read_text()) == config
    assert AutoConfig.from_pretrained(resolved_checkpoint).model_type == "voxcpm"
    assert builder.config.model_type == "voxcpm"
    assert builder.config.architectures == ["VoxCPMSGLangModel"]
    assert builder.context_length == 128


def test_voxcpm1_official_config_uses_shared_v1_adapter():
    config = VoxCPMConfig.from_dict(
        {
            "architecture": "voxcpm",
            "lm_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 2,
                "max_position_embeddings": 128,
                "vocab_size": 32,
            },
            "patch_size": 2,
            "feat_dim": 64,
            "residual_lm_num_layers": 6,
        }
    )
    assert config.model_type == "voxcpm"
    assert config.architecture == "voxcpm"
    assert config.architectures == ["VoxCPMSGLangModel"]
    assert config.patch_size == 2
    assert config.num_hidden_layers == 8
    assert config.lm_config["num_hidden_layers"] == 2
    assert getattr(config, "audio_vae_config", None) is None


def test_voxcpm1_reference_allows_optional_transcript():
    without_text = build_voxcpm_state(
        speech_payload(ref_audio="data:audio/wav;base64,AAAA"), variant="voxcpm"
    )
    with_text = build_voxcpm_state(
        speech_payload(
            ref_audio="data:audio/wav;base64,AAAA",
            ref_text="reference",
        ),
        variant="voxcpm",
    )
    assert without_text.reference_mode == "continuation"
    assert without_text.reference_text is None
    assert with_text.reference_text == "reference"


def test_voxcpm2_reference_modes():
    isolated = build_voxcpm_state(
        speech_payload(ref_audio="data:audio/wav;base64,AAAA"), variant="voxcpm2"
    )
    assert isolated.reference_mode == "isolated"
    continuation = build_voxcpm_state(
        speech_payload(
            ref_audio="data:audio/wav;base64,AAAA",
            ref_text="reference",
        ),
        variant="voxcpm2",
    )
    assert continuation.reference_mode == "continuation"


def test_generation_parameters_and_validation():
    values = build_generation_kwargs(
        {"max_new_tokens": 100},
        tts_params={
            "cfg_value": 2.5,
            "inference_timesteps": 12,
            "min_len": 3,
            "streaming_prefix_len": 4,
            "seed": 7,
        },
        variant="voxcpm2",
    )
    assert values == {
        "max_new_tokens": 100,
        "min_len": 3,
        "inference_timesteps": 12,
        "cfg_value": 2.5,
        "temperature": 1.0,
        "streaming_prefix_len": 4,
        "seed": 7,
    }
    with pytest.raises(ValueError, match="min_len"):
        build_generation_kwargs(
            {"max_new_tokens": 2},
            tts_params={"min_len": 2},
            variant="voxcpm",
        )


def test_speech_protocol_accepts_voxcpm_parameters():
    request = CreateSpeechRequest(
        input="hello",
        cfg_value=2.5,
        inference_timesteps=12,
        min_len=2,
        streaming_prefix_len=3,
    )
    assert request.cfg_value == 2.5
    assert request.inference_timesteps == 12
    parameters = build_tts_params(request)
    generation = build_generation_kwargs({}, tts_params=parameters, variant="voxcpm2")
    assert generation["cfg_value"] == 2.5
    assert generation["inference_timesteps"] == 12
    assert generation["min_len"] == 2
    assert generation["streaming_prefix_len"] == 3
