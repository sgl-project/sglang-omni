# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from sglang.srt.arg_groups.model_override_base import resolved_view
from transformers import AutoConfig

from sglang_omni.client.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.config.schema import EngineStageConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm.config import (
    VoxCPMPipelineConfig,
    build_server_warmup_request,
)
from sglang_omni.models.voxcpm_common import engine_builder
from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import (
    audio_source,
    cap_generation_length,
)
from sglang_omni.models.voxcpm_common.hf_config import VoxCPMConfig
from sglang_omni.models.voxcpm_common.request_builders import (
    build_generation_kwargs,
    build_voxcpm_state,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_service import SpeechRequestValidator, build_tts_params
from sglang_omni.utils.hf import try_resolve_arch_from_raw_config


@pytest.fixture(autouse=True)
def isolate_voxcpm_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inherited serving flags must not override a test's selected numerical policy."""
    for name in tuple(os.environ):
        if name.startswith("SGLANG_VOXCPM_"):
            monkeypatch.delenv(name)
        else:
            pass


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
    config = ConfigManager(config_cls(model_path="checkpoint")).merge_config(
        [
            ("tts_engine.engine.max_running_requests", "4"),
            ("tts_engine.engine.max_total_tokens", "8192"),
        ]
    )
    overrides = resolve_stage_factory_args(config.stage_named("tts_engine"), config)[
        "server_args_overrides"
    ]
    assert overrides["max_running_requests"] == 4
    assert overrides["max_total_tokens"] == 8192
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
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["decrypted_config_file"] == os.path.join(
        resolved_checkpoint, "config.json"
    )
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


@pytest.mark.parametrize("inputs", [42, {"text": None}, {"input": ["hello"]}])
def test_non_string_target_is_not_synthesized(
    inputs: int | dict[str, list[str] | None],
) -> None:
    """Non-string targets were spoken as their Python string representation."""
    payload = StagePayload(
        request_id="invalid", request=OmniRequest(inputs=inputs), data={}
    )
    with pytest.raises(ValueError, match="input text"):
        build_voxcpm_state(payload, variant="voxcpm2")


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_transcript_requires_reference_audio(variant: str) -> None:
    """A transcript without audio silently fell back to text-only synthesis."""
    with pytest.raises(ValueError, match="ref_text requires"):
        build_voxcpm_state(speech_payload(ref_text="prior words"), variant=variant)


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
@pytest.mark.parametrize("nested", [False, True])
def test_invalid_transcript_cannot_change_reference_mode(
    variant: str, nested: bool
) -> None:
    """Malformed transcripts were discarded, silently changing V2 to isolated mode."""
    if nested:
        request = OmniRequest(
            inputs={"text": "Hello", "references": [{"audio": "ref.wav", "text": []}]}
        )
    else:
        request = OmniRequest(
            inputs="Hello",
            metadata={"tts_params": {"ref_audio": "ref.wav", "ref_text": 0}},
        )
    payload = StagePayload(request_id="invalid-transcript", request=request, data={})
    with pytest.raises(ValueError, match="ref_text must be a string"):
        build_voxcpm_state(payload, variant=variant)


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


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_continuation_keeps_reference_text_separator(variant):
    state = build_voxcpm_state(
        speech_payload(ref_audio="data:audio/wav;base64,AAAA", ref_text="prior words "),
        variant=variant,
    )
    assert state.reference_mode == "continuation"
    assert state.reference_text == "prior words "


@pytest.mark.parametrize("variant", ["voxcpm", "voxcpm2"])
def test_target_whitespace_before_tokenization(variant: str) -> None:
    state = build_voxcpm_state(
        speech_payload(text="  first\n\tsecond　third  "), variant=variant
    )
    assert state.target_text == " first second third "


@pytest.mark.parametrize("nested", [False, True])
def test_binary_reference_reaches_decoder_unchanged(nested: bool) -> None:
    """Encoded audio bytes were converted to a filename before decoding."""
    recording = b"RIFF\x00\xffWAVE"
    request = OmniRequest(inputs={"text": "Hello"})
    if nested:
        request.inputs = {"text": "Hello", "references": [{"audio": recording}]}
    else:
        request.metadata = {"tts_params": {"ref_audio": recording}}
    state = build_voxcpm_state(
        StagePayload(request_id="binary", request=request, data={}), variant="voxcpm2"
    )
    assert state.reference_mode == "isolated"
    assert audio_source(state.reference_audio) == recording


@pytest.mark.parametrize(
    ("field", "value"),
    [("base64", b"UklGRg=="), ("data", b"UklGRg=="), ("bytes", list(b"RIFF"))],
)
def test_encoded_bytes_survive_reference_lowering(
    field: str, value: bytes | list[int]
) -> None:
    """Base64 bytes acquired a Python bytes literal prefix during request lowering."""
    request = OmniRequest(inputs={"text": "Hello", "references": [{field: value}]})
    state = build_voxcpm_state(
        StagePayload(request_id="encoded", request=request, data={}), variant="voxcpm2"
    )
    assert audio_source(state.reference_audio) == b"RIFF"


@pytest.mark.parametrize(
    "references", [{}, False, [{"audio": 7}], [{"audio_path": ["bad.wav"]}]]
)
def test_invalid_reference_cannot_be_dropped_or_stringified(references: object) -> None:
    """Invalid references silently selected text-only synthesis or became filenames."""
    request = OmniRequest(inputs={"text": "Hello", "references": references})
    with pytest.raises(ValueError, match="reference"):
        build_voxcpm_state(
            StagePayload(request_id="invalid", request=request, data={}),
            variant="voxcpm2",
        )


@pytest.mark.parametrize("content", [4, True, [0, False], [256], [-1]])
def test_invalid_reference_bytes_are_rejected(content: int | list[int]) -> None:
    """An integer was treated as a zero-filled audio buffer length."""
    request = OmniRequest(inputs={"text": "Hello", "references": [{"bytes": content}]})
    with pytest.raises(ValueError, match="reference bytes"):
        build_voxcpm_state(
            StagePayload(request_id="invalid", request=request, data={}),
            variant="voxcpm2",
        )


@pytest.mark.parametrize("transcript", [None, "", " ", "prior "])
def test_voxcpm2_speech_reference_lowering(transcript: str | None) -> None:
    """Nested and top-level speech references must preserve the same transcript and mode."""
    service = SpeechRequestValidator(default_model="voxcpm2")
    audio = "data:audio/wav;base64,UklGRg=="
    for fields in (
        {"ref_audio": audio, "ref_text": transcript},
        {"references": [{"audio": audio, "text": transcript}]},
    ):
        request = service.parse_request({"input": "Hello", **fields})
        generation = service.build_generate_request(request)
        payload = StagePayload(
            request_id="reference",
            request=Client.build_omni_request(generation),
            data={},
        )
        state = build_voxcpm_state(payload, variant="voxcpm2")
        assert state.reference_mode == (
            "isolated" if transcript is None else "continuation"
        )
        assert state.reference_text == transcript
        assert audio_source(state.reference_audio) == b"RIFF"


def test_dual_reference_requires_voxcpm2_audio_and_transcript() -> None:
    service = SpeechRequestValidator(default_model="voxcpm2")
    fields = {
        "input": "Hello",
        "reference_mode": "ref_continuation",
        "ref_text": "prior ",
        "ref_audio": "data:audio/wav;base64,UklGRg==",
    }
    request = service.build_generate_request(service.parse_request(fields))
    payload = StagePayload(
        request_id="dual", request=Client.build_omni_request(request), data={}
    )
    assert (
        build_voxcpm_state(payload, variant="voxcpm2").reference_mode
        == "ref_continuation"
    )
    with pytest.raises(ValueError, match="ref_continuation requires"):
        build_voxcpm_state(payload, variant="voxcpm")
    for missing in ("ref_text", "ref_audio"):
        invalid = speech_payload(
            ref_audio=fields.get("ref_audio") if missing != "ref_audio" else None,
            ref_text=fields.get("ref_text") if missing != "ref_text" else None,
        )
        invalid.request.metadata["tts_params"]["reference_mode"] = fields[
            "reference_mode"
        ]
        with pytest.raises(ValueError, match="ref_continuation requires"):
            build_voxcpm_state(invalid, variant="voxcpm2")


@pytest.mark.parametrize(
    ("target_tokens", "requested_patches", "expected_patches"),
    [(681, None, 4096), (682, None, 4096), (682, 5000, 4102), (682, 512, 512)],
)
def test_voxcpm2_long_text_patch_budget(
    target_tokens: int, requested_patches: int | None, expected_patches: int
) -> None:
    """V2 used its cache capacity instead of the public generation limit for long text."""
    request = CreateSpeechRequest(input="Hello", max_new_tokens=requested_patches)
    service = SpeechRequestValidator(default_model="voxcpm2")
    generation = service.build_generate_request(request)
    payload = StagePayload(
        request_id="budget", request=Client.build_omni_request(generation), data={}
    )
    state = build_voxcpm_state(payload, variant="voxcpm2")
    maximum = int(state.generation_kwargs["max_new_tokens"])
    assert cap_generation_length(target_tokens, maximum) == expected_patches


def test_warmup_request_decodes_every_streaming_window_width() -> None:
    request = build_server_warmup_request(VoxCPMPipelineConfig(model_path="checkpoint"))
    service = SpeechRequestValidator(default_model="voxcpm")
    generation = service.build_generate_request(request)
    payload = StagePayload(
        request_id="warmup", request=Client.build_omni_request(generation), data={}
    )
    values = build_voxcpm_state(payload, variant="voxcpm").generation_kwargs
    assert values["min_len"] + 1 >= values["streaming_prefix_len"]


@pytest.mark.parametrize("maximum_patches", [1, 2])
def test_short_patch_budget_without_explicit_minimum(maximum_patches: int) -> None:
    """The implicit minimum rejected valid one- and two-patch previews."""
    values = build_generation_kwargs(
        {"max_new_tokens": maximum_patches}, tts_params={}, variant="voxcpm2"
    )
    assert values["max_new_tokens"] == maximum_patches
    assert values["min_len"] == maximum_patches - 1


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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", -0.5),
        ("inference_timesteps", True),
        ("min_len", -0.5),
        ("max_tokens", 8.5),
        ("streaming_prefix_len", 1.5),
        ("cfg_value", False),
        ("temperature", True),
    ],
)
def test_generation_controls_reject_lossy_conversions(
    field: str, value: float | bool
) -> None:
    """Direct requests silently truncated fractional counts and treated booleans as numbers."""
    with pytest.raises(
        ValueError, match="max_new_tokens" if field == "max_tokens" else field
    ):
        build_generation_kwargs({field: value}, tts_params={}, variant="voxcpm2")


@pytest.mark.parametrize("steps", [2**63 - 1, 2**63])
def test_solver_grid_must_fit_signed_length(steps: int) -> None:
    """The solver requires one more time point than the requested step count."""
    with pytest.raises(ValueError, match="inference_timesteps"):
        build_generation_kwargs(
            {}, tts_params={"inference_timesteps": steps}, variant="voxcpm2"
        )


@pytest.mark.parametrize("seed", [-(2**63) - 1, 2**64])
def test_seed_outside_generator_range_is_rejected(seed: int) -> None:
    """Out-of-range seeds reached generation instead of failing at admission."""
    with pytest.raises(ValueError, match="seed"):
        build_generation_kwargs({}, tts_params={"seed": seed}, variant="voxcpm2")


@pytest.mark.parametrize("field", ["temperature", "cfg_value"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "-inf", 1e39])
def test_nonfinite_diffusion_parameters_are_rejected(
    field: str, value: float | str
) -> None:
    """Nonfinite temperature and guidance could reach the diffusion solver."""
    with pytest.raises(ValueError, match=field):
        build_generation_kwargs({}, tts_params={field: value}, variant="voxcpm2")


def test_zero_temperature_is_valid() -> None:
    values = build_generation_kwargs(
        {"temperature": 0.0}, tts_params={}, variant="voxcpm"
    )
    assert values["temperature"] == 0.0


@pytest.mark.parametrize("guidance", [0.0, 2.5])
def test_speech_protocol_accepts_voxcpm_parameters(guidance: float) -> None:
    """Zero guidance was rejected after speech request validation accepted it."""
    request = CreateSpeechRequest(
        input="hello",
        cfg_value=guidance,
        inference_timesteps=12,
        min_len=2,
        streaming_prefix_len=3,
    )
    assert request.cfg_value == guidance
    assert request.inference_timesteps == 12
    parameters = build_tts_params(request)
    generation = build_generation_kwargs({}, tts_params=parameters, variant="voxcpm2")
    assert generation["cfg_value"] == guidance
    assert generation["inference_timesteps"] == 12
    assert generation["min_len"] == 2
    assert generation["streaming_prefix_len"] == 3


@pytest.mark.parametrize(
    ("is_npu", "configured", "expected"),
    [(True, {}, "1"), (False, {}, None), (True, {"PER_STREAM_QUEUE": "0"}, "0")],
)
def test_voxcpm2_worker_queue_defaults(
    monkeypatch: pytest.MonkeyPatch,
    is_npu: bool,
    configured: dict[str, str],
    expected: str | None,
) -> None:
    monkeypatch.setattr(current_platform, "is_npu", lambda: is_npu)
    config = VoxCPM2PipelineConfig(model_path="test", env_defaults=configured)
    for stage in config.stages:
        environment = config.resolved_stage_env_defaults(stage.name)
        assert environment.get("PER_STREAM_QUEUE") == expected
    assert config.env_defaults == configured


def test_voxcpm2_npu_graph_requires_per_stream_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The asynchronous VAE must reject a shared host queue before capture."""
    builder = VoxCPMEngineBuilder(variant="voxcpm2")
    builder.device = "npu:1"
    decode = SimpleNamespace(backend=CudaGraphBackend.FULL)
    server_args = SimpleNamespace(
        max_total_tokens=16384,
        cuda_graph_config=SimpleNamespace(decode=decode),
        model_override_args={},
    )
    monkeypatch.setenv("PER_STREAM_QUEUE", "0")
    with pytest.raises(ValueError, match="PER_STREAM_QUEUE"):
        builder.validate_before_infrastructure(server_args)
    decode.backend = CudaGraphBackend.DISABLED
    builder.validate_before_infrastructure(server_args)


def test_voxcpm_stage_uses_engine_stage_config_and_bounds_kv_capacity() -> None:
    config = VoxCPM2PipelineConfig(model_path="openbmb/VoxCPM2")
    tts_stage = next(stage for stage in config.stages if stage.name == "tts_engine")
    builder = VoxCPMEngineBuilder(variant="voxcpm2")
    builder.context_length = 4096
    unbounded = SimpleNamespace(
        max_total_tokens=None,
        max_running_requests=8,
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8, bs=[1, 8])),
        model_override_args={},
    )
    explicit = SimpleNamespace(
        max_total_tokens=16384,
        max_running_requests=8,
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8, bs=[1, 8])),
        model_override_args={},
    )

    builder.validate_before_infrastructure(unbounded)
    builder.validate_before_infrastructure(explicit)

    assert isinstance(tts_stage, EngineStageConfig)
    assert VoxCPM2PipelineConfig.stage_config_types["tts_engine"] is EngineStageConfig
    assert resolved_view(unbounded).max_total_tokens == 8 * 4096 + 8
    assert resolved_view(explicit).max_total_tokens == 16384
