# SPDX-License-Identifier: Apache-2.0

import inspect
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.config.schema import EngineArgs, FactoryArgs, ProcessConfig
from sglang_omni.config.topology import (
    compile_logical_processes,
    resolve_coordinator_max_in_flight,
)
from sglang_omni.models.qwen3_tts import config as qwen3_tts_config
from sglang_omni.models.qwen3_tts.config import Qwen3TTSPipelineConfig
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.npu import NPUOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.utils.imports import import_string


@pytest.mark.parametrize("use_npu", [True, False])
def test_vocoder_platform_default_keeps_npu_opt_in(
    monkeypatch: pytest.MonkeyPatch, use_npu: bool
) -> None:
    platform = NPUOmniPlatform() if use_npu else CUDAOmniPlatform()
    monkeypatch.setattr(qwen3_tts_config, "current_platform", platform)
    config = Qwen3TTSPipelineConfig(model_path="model")

    expected = {"async_decode": False} if use_npu else {}
    expected["max_in_flight"] = 128
    expected["codec_state_slots"] = 128
    expected["shares_engine_speech_tokenizer"] = True
    expected["prewarm_flashinfer_sampling"] = not use_npu
    assert config.stage_factory_kwargs("vocoder") == expected


@pytest.mark.parametrize(
    ("platform", "sampling_backend", "vocoder_process", "expected"),
    [
        (CUDAOmniPlatform(), None, "pipeline", True),
        (CUDAOmniPlatform(), "flashinfer", "pipeline", True),
        (CUDAOmniPlatform(), "pytorch", "pipeline", False),
        (CUDAOmniPlatform(), None, "vocoder", False),
        (NPUOmniPlatform(), None, "pipeline", False),
        (ROCMOmniPlatform(), None, "pipeline", False),
    ],
    ids=[
        "cuda_default_colocated",
        "cuda_flashinfer_colocated",
        "cuda_pytorch_colocated",
        "cuda_split_vocoder_process",
        "npu_colocated",
        "rocm_colocated",
    ],
)
def test_vocoder_prewarms_flashinfer_only_for_colocated_cuda_flashinfer_engine(
    monkeypatch: pytest.MonkeyPatch,
    platform: object,
    sampling_backend: str | None,
    vocoder_process: str,
    expected: bool,
) -> None:
    monkeypatch.setattr(qwen3_tts_config, "current_platform", platform)
    config = Qwen3TTSPipelineConfig(model_path="model")
    config.stage_named("vocoder").process = vocoder_process
    if sampling_backend is not None:
        config.stage_named("tts_engine").engine = EngineArgs(
            sampling_backend=sampling_backend
        )
    else:
        pass

    kwargs = config.stage_factory_kwargs("vocoder")

    assert (
        kwargs["prewarm_flashinfer_sampling"] is expected
    ), f"expected prewarm_flashinfer_sampling={expected} for {sampling_backend!r}"


@pytest.mark.parametrize(
    ("platform", "is_gfx942", "expected"),
    [
        (ROCMOmniPlatform(), True, "1"),
        (ROCMOmniPlatform(), False, None),
        (CUDAOmniPlatform(), True, None),
        (NPUOmniPlatform(), True, None),
    ],
)
def test_gfx942_stages_start_with_a_small_hipblaslt_workspace(
    monkeypatch: pytest.MonkeyPatch, platform, is_gfx942, expected
) -> None:
    """On gfx942 every stage process starts with a 1 KiB hipBLASLt workspace, other devices get nothing, and a written value wins."""
    monkeypatch.setattr(qwen3_tts_config, "current_platform", platform)
    monkeypatch.setattr(qwen3_tts_config, "is_gfx942_supported", lambda: is_gfx942)
    config = Qwen3TTSPipelineConfig(model_path="model")
    for stage in config.stages:
        env = config.resolved_stage_env_defaults(stage.name)
        assert env.get("HIPBLASLT_WORKSPACE_SIZE") == expected

    written = Qwen3TTSPipelineConfig(
        model_path="model", env_defaults={"HIPBLASLT_WORKSPACE_SIZE": "4096"}
    )
    for stage in written.stages:
        env = written.resolved_stage_env_defaults(stage.name)
        assert env["HIPBLASLT_WORKSPACE_SIZE"] == "4096"

    split = Qwen3TTSPipelineConfig(model_path="model")
    split.stage_named("vocoder").process = "vocoder"
    split.stage_named("tts_engine").env["HIPBLASLT_WORKSPACE_SIZE"] = "4096"
    engine = split.resolved_stage_env_defaults("tts_engine")
    preprocessing = split.resolved_stage_env_defaults("preprocessing")
    vocoder = split.resolved_stage_env_defaults("vocoder")
    assert engine["HIPBLASLT_WORKSPACE_SIZE"] == "4096"
    assert "HIPBLASLT_WORKSPACE_SIZE" not in preprocessing
    assert vocoder.get("HIPBLASLT_WORKSPACE_SIZE") == expected


@pytest.mark.parametrize(
    ("engine_args", "factory_overrides", "vocoder_process", "processes"),
    [
        (EngineArgs(), {}, "pipeline", {}),
        (EngineArgs(max_running_requests=96), {}, "pipeline", {}),
        (EngineArgs(max_queued_requests=32), {}, "pipeline", {}),
        (EngineArgs(max_queued_requests=None), {}, "pipeline", {}),
        (EngineArgs(), {"max_running_requests": 96}, "pipeline", {}),
        (
            EngineArgs(),
            {},
            "pipeline",
            {"pipeline": ProcessConfig(num_replicas=2, replica_devices=[0, 1])},
        ),
        (
            EngineArgs(),
            {},
            "vocoder",
            {"pipeline": ProcessConfig(num_replicas=2, replica_devices=[0, 1])},
        ),
        (
            EngineArgs(),
            {},
            "vocoder",
            {"vocoder": ProcessConfig(num_replicas=3, replica_devices=[0, 1, 2])},
        ),
    ],
    ids=[
        "default",
        "running_override",
        "queued_override",
        "unbounded_queue",
        "factory_override",
        "two_pipeline_replicas",
        "two_engine_replicas",
        "three_vocoder_replicas",
    ],
)
def test_codec_arena_holds_every_request_the_coordinator_admits(
    engine_args: EngineArgs,
    factory_overrides: dict[str, int],
    vocoder_process: str,
    processes: dict[str, ProcessConfig],
) -> None:
    """The Codec arena held 64 streams while the coordinator admits 128, so past the engine's running bound the streams still decoding their tails took the costlier left-context decoder and the vocoder fell behind."""
    config = Qwen3TTSPipelineConfig(model_path="org/model")
    config.stage_named("tts_engine").engine = engine_args
    if factory_overrides:
        config.stage_named("tts_engine").factory = FactoryArgs(
            dtype="bfloat16", server_args_overrides=factory_overrides
        )
    else:
        pass
    config.stage_named("vocoder").process = vocoder_process
    config.processes = processes
    logical_process_plan, _ = compile_logical_processes(config)
    max_in_flight = resolve_coordinator_max_in_flight(
        config, logical_process_plan=logical_process_plan
    )

    vocoder_stage = config.stage_named("vocoder")
    factory_args = resolve_stage_factory_args(vocoder_stage, config, gpu_id=0)
    factory_parameters = inspect.signature(
        import_string(vocoder_stage.factory_path)
    ).parameters

    assert (
        factory_args.get(
            "codec_state_slots", factory_parameters["codec_state_slots"].default
        )
        == max_in_flight
    )
    assert factory_args["max_in_flight"] == max_in_flight


def test_operator_codec_slots_replace_the_cap_but_not_the_check() -> None:
    config = Qwen3TTSPipelineConfig(model_path="org/model")
    config.stage_named("vocoder").factory = FactoryArgs(
        dtype="bfloat16", codec_state_slots=96
    )

    logical_process_plan, _ = compile_logical_processes(config)

    factory_args = resolve_stage_factory_args(
        config.stage_named("vocoder"), config, gpu_id=0
    )

    assert factory_args["codec_state_slots"] == 96
    assert factory_args["max_in_flight"] == resolve_coordinator_max_in_flight(
        config, logical_process_plan=logical_process_plan
    )


def test_admission_defaults_load_without_the_engine() -> None:
    script = (
        "import sys\n"
        "from sglang_omni.models.qwen3_tts.config import Qwen3TTSPipelineConfig\n"
        "Qwen3TTSPipelineConfig.generation_admission_defaults()\n"
        "assert 'sglang_omni.models.qwen3_tts.engine_builder' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize("size", ["0.6B"])
def test_custom_voice_config_uses_engine_checkpoint_metadata(
    tmp_path, monkeypatch, size
) -> None:
    root = tmp_path / f"Qwen3-TTS-12Hz-{size}-Base"
    engine = tmp_path / "renamed-checkpoint"
    root.mkdir()
    engine.mkdir()
    (root / "config.json").write_text('{"tts_model_type": "base"}')
    metadata = {
        "tts_model_type": "CustomVoice",
        "talker_config": {"spk_id": {"First": 21, "Second": 34}},
    }
    (engine / "config.json").write_text(json.dumps(metadata))
    download = Mock(side_effect=AssertionError("Local checkpoint must not use HF"))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    config = Qwen3TTSPipelineConfig(model_path=str(root))
    engine_stage = config.stage_named("tts_engine")
    engine_stage.factory = engine_stage.factory.model_copy(
        update={"model_path": str(engine)}
    )
    monkeypatch.setattr(
        Qwen3TTSPipelineConfig,
        "stage_factory_kwargs",
        lambda self, name: {"model_path": str(root)},
    )

    custom_voice_config = config.resolve_custom_voice_config()

    assert custom_voice_config.speakers == ("First", "Second")
    assert custom_voice_config.task_type == "CustomVoice"
    download.assert_not_called()


def test_custom_voice_config_reads_hub_checkpoint_metadata(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "tts_model_type": "custom_voice",
                "talker_config": {"spk_id": {"speaker": 7}},
            }
        )
    )
    download = Mock(return_value=str(config_path))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    config = Qwen3TTSPipelineConfig(model_path="org/model")

    assert config.resolve_custom_voice_config().speakers == ("speaker",)
    download.assert_called_once_with(repo_id="org/model", filename="config.json")


@pytest.mark.parametrize("spk_id", [None, {}, {"": 1}])
def test_custom_voice_config_rejects_missing_or_invalid_speakers(
    tmp_path, spk_id
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "tts_model_type": "custom_voice",
                "talker_config": {"spk_id": spk_id},
            }
        )
    )
    config = Qwen3TTSPipelineConfig(model_path=str(tmp_path))

    with pytest.raises(ValueError, match="spk_id"):
        config.resolve_custom_voice_config()


@pytest.mark.parametrize(
    ("checkpoint_config", "speaker_embedding_size"),
    [
        ({"tts_model_type": "base", "speaker_encoder_config": {"enc_dim": 2048}}, 2048),
        (
            {"tts_model_type": "custom_voice", "talker_config": {"spk_id": {"a": 1}}},
            None,
        ),
        ({"tts_model_type": "voice_design"}, None),
    ],
)
def test_speaker_embedding_size_is_the_base_speaker_encoder_width(
    tmp_path, checkpoint_config, speaker_embedding_size
) -> None:
    (tmp_path / "config.json").write_text(json.dumps(checkpoint_config))
    config = Qwen3TTSPipelineConfig(model_path=str(tmp_path))

    assert config.resolve_speaker_embedding_size() == speaker_embedding_size


@pytest.mark.parametrize(
    ("model_type", "directory", "uploaded_voices"),
    [
        ("base", "Qwen3-TTS-12Hz-0.6B-Base", True),
        ("voice_design", "Qwen3-TTS-12Hz-1.7B-VoiceDesign", False),
        ("base", "renamed-checkpoint", False),
    ],
)
def test_non_custom_voice_config_preserves_existing_hooks(
    tmp_path, model_type, directory, uploaded_voices
) -> None:
    checkpoint = tmp_path / directory
    checkpoint.mkdir()
    config_path = checkpoint / "config.json"
    config_path.write_text(json.dumps({"tts_model_type": model_type}))
    config = Qwen3TTSPipelineConfig(model_path=str(checkpoint))

    assert config.resolve_custom_voice_config() is None
    assert config.requires_uploaded_voice_for_named_voice() is uploaded_voices
    assert config.supports_uploaded_voice_references() is uploaded_voices


@pytest.mark.parametrize(
    ("directory", "checkpoint_config", "voice", "task_type", "reference_texts"),
    [
        (
            "Qwen3-TTS-12Hz-1.7B-CustomVoice",
            {
                "tts_model_type": "custom_voice",
                "talker_config": {"spk_id": {"First": 21, "Second": 34}},
            },
            "First",
            None,
            [],
        ),
        (
            "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            {"tts_model_type": "voice_design"},
            "default",
            "VoiceDesign",
            [],
        ),
        (
            "Qwen3-TTS-12Hz-1.7B-Base",
            {"tts_model_type": "base"},
            "default",
            None,
            ["A short tone."],
        ),
    ],
    ids=["custom_voice", "voice_design", "base"],
)
def test_speech_route_accepts_the_warmup_stream_of_each_checkpoint(
    tmp_path, directory, checkpoint_config, voice, task_type, reference_texts
) -> None:
    checkpoint = tmp_path / directory
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(checkpoint_config))
    config = Qwen3TTSPipelineConfig(model_path=str(checkpoint))
    validator = SpeechRequestValidator(
        default_model=config.model_path,
        requires_uploaded_voice_for_named_voice=(
            config.requires_uploaded_voice_for_named_voice()
        ),
        supports_uploaded_voice_references=config.supports_uploaded_voice_references(),
        custom_voice_config=config.resolve_custom_voice_config(),
        required_speech_reference_count=config.required_speech_reference_count,
        speech_reference_text_required=config.speech_reference_text_required,
    )
    warmup_request = import_string(
        Qwen3TTSPipelineConfig.server_warmup_request_factory
    )(config)

    prepared = validator.parse_generation_request(
        warmup_request.model_dump(exclude_none=True)
    )

    assert (prepared.request.stream, prepared.request.response_format) == (
        True,
        "pcm",
    )
    assert (
        prepared.request.voice,
        prepared.request.task_type,
        [reference["text"] for reference in prepared.reference_descriptors],
    ) == (voice, task_type, reference_texts)


@pytest.mark.parametrize(
    (
        "preprocessing_process",
        "vocoder_process",
        "vocoder_attn_implementation",
        "shares_engine_speech_tokenizer",
    ),
    [
        ("pipeline", "pipeline", None, True),
        ("pipeline", "vocoder", None, False),
        ("pipeline", "pipeline", "eager", False),
        ("tts_frontend", "pipeline", None, True),
        ("tts_frontend", "tts_frontend", None, False),
    ],
)
def test_vocoder_shares_the_engine_speech_tokenizer_only_on_its_cache_entry(
    preprocessing_process: str,
    vocoder_process: str,
    vocoder_attn_implementation: str | None,
    shares_engine_speech_tokenizer: bool,
) -> None:
    config = Qwen3TTSPipelineConfig(model_path="org/model")
    config.stage_named("preprocessing").process = preprocessing_process
    vocoder_stage = config.stage_named("vocoder")
    vocoder_stage.process = vocoder_process
    if vocoder_attn_implementation is None:
        pass
    else:
        vocoder_stage.factory = FactoryArgs(
            dtype="bfloat16", attn_implementation=vocoder_attn_implementation
        )

    factory_kwargs = config.stage_factory_kwargs("vocoder")

    assert (
        factory_kwargs["shares_engine_speech_tokenizer"]
        is shares_engine_speech_tokenizer
    )
    assert config.stage_factory_kwargs("tts_engine")["shares_vocoder_process"] is (
        vocoder_process == "pipeline"
    )
