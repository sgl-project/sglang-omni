# SPDX-License-Identifier: Apache-2.0
"""Native config loading must not import checkpoint Python through HF blob links."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import Result
from pydantic import JsonValue, ValidationError
from sglang.srt.arg_groups.model_override_base import resolved_view
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from typer.testing import CliRunner

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.cli import app
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import (
    apply_typed_stage_kwargs,
    resolve_factory_signature_args,
    resolve_stage_factory_args,
    resolve_stage_typed_kwargs,
)
from sglang_omni.config.schema import EndpointsConfig
from sglang_omni.models.minicpm_o import engine_builder, native_stages, stages
from sglang_omni.models.minicpm_o.components import audio_encoder, image_encoder
from sglang_omni.models.minicpm_o.components.tts_runtime import CHUNK_GRAPH_MAX_STREAMS
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.models.minicpm_o.engine_builder import MiniCPMOThinkerEngineBuilder
from sglang_omni.models.minicpm_o.hf_config import (
    MiniCPMOConfig,
    register_minicpm_o_hf_config,
)
from sglang_omni.models.minicpm_o.native_config import (
    DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS,
    SILENCE_HYPOTHESIS_ALGORITHM,
    TALKER_CONTEXT_LENGTH,
    THINKER_CONTEXT_LENGTH,
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexVision,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.models.minicpm_o.session_adapters import build_realtime_deployment
from sglang_omni.pipeline.mp_runner import build_stage_groups
from sglang_omni.pipeline.runtime_config import prepare_pipeline_runtime
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.session import BatchedSessionHooks
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.stage_kv_budget import consume_stage_kv_cache_bytes
from sglang_omni.utils.gpu_memory import GpuDeviceInfo
from tests.unit_test.fixtures.pipeline_fakes import FakeMpContext


class ConfigLoaded(Exception):
    """Stop at the configuration boundary before allocating any model or GPU."""


def test_duplex_thinker_rejects_chunked_prefill_before_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With drafts on, a split prefill is refused at the configuration boundary, before any weights load; with drafts off, it is not."""
    monkeypatch.setattr(
        engine_builder,
        "resolved_view",
        Mock(return_value=Mock(chunked_prefill_size=4096)),
    )
    monkeypatch.setattr(engine_builder, "validate_generation_batch_policy", Mock())

    builder = MiniCPMOThinkerEngineBuilder()
    builder.adjust_overrides({"speculative_algorithm": SILENCE_HYPOTHESIS_ALGORITHM})

    with pytest.raises(ValueError, match="chunked_prefill_size=-1"):
        builder.validate_before_infrastructure(Mock())

    builder.adjust_overrides({})
    builder.validate_before_infrastructure(Mock())


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    config = {
        "model_type": "minicpmo",
        "architectures": ["MiniCPMO"],
        "auto_map": {"AutoConfig": "configuration_minicpmo.MiniCPMOConfig"},
        "attention_bias": False,
        "hidden_size": 64,
        "vocab_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 8,
        "num_hidden_layers": 1,
        "vision_config": {"hidden_size": 32},
        "audio_config": {"d_model": 32},
        "tts_config": {"hidden_size": 16},
    }
    files = {
        "config.json": json.dumps(config),
        "configuration_minicpmo.py": "from .modeling_navit_siglip import Config\n",
        "modeling_navit_siglip.py": "class Config: pass\n",
    }
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "revision"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    for name, contents in files.items():
        blob = blobs / hashlib.sha256(contents.encode()).hexdigest()
        blob.write_text(contents)
        (snapshot / name).symlink_to(blob)
    return snapshot


@pytest.mark.parametrize("encoder", ["image", "audio"])
def test_encoder_loads_native_config_from_snapshot_links(
    encoder: str, snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop_before_weights(*args):
        raise ConfigLoaded

    if encoder == "image":
        monkeypatch.setattr(image_encoder, "init_sglang_tp", stop_before_weights)
        constructor = image_encoder.MiniCPMOImageEncoder
    else:
        monkeypatch.setattr(audio_encoder, "audio_config_object", stop_before_weights)
        constructor = audio_encoder.MiniCPMOAudioEncoder

    with pytest.raises(ConfigLoaded):
        constructor(str(snapshot), device="cpu")


def test_native_config_preserves_component_dictionaries(snapshot: Path) -> None:
    config = MiniCPMOConfig.from_pretrained(snapshot)
    raw = json.loads((snapshot / "config.json").read_text())
    for name in ("vision_config", "audio_config", "tts_config"):
        assert getattr(config, name) == raw[name]
    assert image_encoder.vision_config_object(config).hidden_size == 32
    assert audio_encoder.audio_config_object(config).d_model == 32
    assert config.get_text_config().hidden_size == 64


@pytest.mark.parametrize("stage", ["thinker", "talker"])
@pytest.mark.parametrize("trust_override", [None, True])
def test_engine_factory_resolves_native_config_before_server_args(
    stage: str,
    trust_override: bool | None,
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = dict(
        CONFIG_MAPPING._extra_content
    )  # noqa: leading-underscore  # upstream name
    mapping.pop("minicpmo", None)
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", mapping)
    monkeypatch.setattr(stages, "resolved_view", lambda args: args)

    def build_overrides(*, server_args_overrides=None, **defaults):
        return {**defaults, **(server_args_overrides or {})}

    def build_server_args(model_path, **kwargs):
        trust = kwargs.get("trust_remote_code", True)
        if trust_override is True:
            assert trust is True, "An explicit remote-code override must be preserved"
        else:
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust)
            assert isinstance(config, MiniCPMOConfig)
        raise ConfigLoaded

    monkeypatch.setattr(stages, "build_generation_batch_overrides", build_overrides)
    monkeypatch.setattr(
        stages, "validate_generation_batch_policy", lambda **kwargs: None
    )
    monkeypatch.setattr(stages, "build_sglang_server_args", build_server_args)
    factory = getattr(stages, f"create_sglang_{stage}_executor_from_config")
    overrides = {} if trust_override is None else {"trust_remote_code": trust_override}
    with pytest.raises(ConfigLoaded):
        factory(str(snapshot), server_args_overrides=overrides)


@pytest.fixture
def stub_stage_models(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "AutoTokenizer",
        "AutoProcessor",
        "LogMelFilterBank",
        "MiniCPMOAudioEncoder",
        "MiniCPMOImageEncoder",
        "MiniCPMOCode2Wav",
        "MiniCPMOVocoderRuntime",
    ):
        monkeypatch.setattr(native_stages, name, Mock())
    monkeypatch.setattr(
        native_stages,
        "PerceptionHooks",
        Mock(
            return_value=Mock(spec=native_stages.PerceptionHooks, gather_window_ms=0.0)
        ),
    )
    monkeypatch.setattr(
        native_stages, "SpeechHooks", Mock(return_value=BatchedSessionHooks())
    )


@pytest.mark.parametrize(
    ("settings", "sessions", "state_bytes", "thinker", "talker", "talker_compile"),
    [
        ("", 2, 2 << 30, 3, 3, False),
        (
            "max_sessions: 64\nspeech_state_bytes_per_session: 1024\nstages:\n"
            "  talker:\n    engine:\n      max_running_requests: 3\n"
            "      enable_torch_compile: true\n",
            64,
            1024,
            65,
            3,
            True,
        ),
    ],
)
def test_duplex_yaml_builds_session_stages(
    settings: str,
    sessions: int,
    state_bytes: int,
    thinker: int,
    talker: int,
    talker_compile: bool,
    tmp_path: Path,
    stub_stage_models: None,
) -> None:
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    config_path = tmp_path / "duplex.yaml"
    config_path.write_text(
        "config_cls: MiniCPMODuplexPipelineConfig\n"
        f"model_path: unused\nreference_audio: {reference_path}\n" + settings
    )
    config = ConfigManager.from_file(str(config_path)).config
    native_stages.MiniCPMOCode2Wav.return_value.default_prompt_wav = str(reference_path)
    perception = native_stages.create_perception_scheduler(
        config.model_path,
        device="cpu",
        dtype="float32",
        **config.stage_factory_kwargs("perception"),
    )
    speech = native_stages.create_speech_scheduler(
        config.model_path, device="cpu", **config.stage_factory_kwargs("speech")
    )
    for scheduler in (perception, speech):
        assert scheduler.max_open_sessions == sessions
        assert scheduler.max_concurrency == 1
    assert speech.max_state_bytes_per_session == state_bytes
    assert build_realtime_deployment(Mock(), config).max_connections == sessions
    for stage_name, factory, expected, compile_enabled in (
        ("thinker", native_stages.create_thinker_scheduler, thinker, False),
        (
            "talker",
            stages.create_sglang_session_talker_executor_from_config,
            talker,
            talker_compile,
        ),
    ):
        kwargs = apply_typed_stage_kwargs(
            factory,
            config.stage_factory_kwargs(stage_name),
            resolve_stage_typed_kwargs(config.stage_named(stage_name)),
            stage_name=stage_name,
        )
        assert kwargs["server_args_overrides"]["max_running_requests"] == expected
        assert (
            kwargs["server_args_overrides"]["enable_torch_compile"] is compile_enabled
        )
    native_stages.MiniCPMOAudioEncoder.assert_called_once_with(
        "unused", device="cpu", dtype="float32"
    )
    native_stages.MiniCPMOImageEncoder.assert_called_once_with(
        "unused", device="cpu", dtype="float32", downsample_mode="16x"
    )
    assert (
        native_stages.PerceptionHooks.call_args.kwargs["image_encoder"]
        is native_stages.MiniCPMOImageEncoder.return_value
    )
    native_stages.PerceptionHooks.return_value.warm_up.assert_called_once_with(sessions)
    native_stages.AutoProcessor.from_pretrained.assert_called_once()


@pytest.mark.parametrize(
    ("settings", "sessions", "thinker_tokens_per_session", "derived_talker"),
    [
        ("max_sessions: 64\n", 64, THINKER_CONTEXT_LENGTH, True),
        (
            "stages:\n  thinker:\n    gpu_memory_fraction: 0.4\n"
            "  talker:\n    engine:\n      max_total_tokens: 1000\n",
            2,
            None,
            False,
        ),
        (
            "stages:\n  thinker:\n    engine:\n      context_length: 16384\n"
            "  talker:\n    engine:\n      mem_fraction_static: 0.1\n",
            2,
            16384,
            False,
        ),
    ],
)
def test_duplex_engine_memory_follows_max_sessions(
    settings: str,
    sessions: int,
    thinker_tokens_per_session: int | None,
    derived_talker: bool,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "duplex.yaml"
    config_path.write_text(
        "config_cls: MiniCPMODuplexPipelineConfig\nmodel_path: unused\n" + settings
    )
    config = ConfigManager.from_file(str(config_path)).config
    request_slots = sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
    thinker = config.stage_factory_kwargs("thinker")
    talker = config.stage_factory_kwargs("talker")["server_args_overrides"]
    assert thinker["server_args_overrides"]["max_running_requests"] == request_slots
    assert talker["max_running_requests"] == request_slots
    if thinker_tokens_per_session is None:
        assert "kv_cache_tokens" not in thinker
    else:
        assert thinker["kv_cache_tokens"] == request_slots * thinker_tokens_per_session
    if derived_talker:
        assert talker["max_total_tokens"] == request_slots * TALKER_CONTEXT_LENGTH
    else:
        assert "max_total_tokens" not in talker


@pytest.mark.parametrize(
    ("overrides", "element_bytes"),
    [
        ({}, 2),
        ({"dtype": "float32"}, 4),
        ({"dtype": "float"}, 4),
        ({"dtype": "half"}, 2),
        ({"dtype": "auto"}, 2),
        ({"kv_cache_dtype": "fp8_e4m3"}, 1),
    ],
)
def test_thinker_kv_pool_holds_the_derived_tokens_within_its_card_share(
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, JsonValue],
    element_bytes: int,
) -> None:
    monkeypatch.setattr(
        MiniCPMOThinkerEngineBuilder,
        "build",
        lambda self, *args, **kwargs: consume_stage_kv_cache_bytes(),
    )
    kv_cache_bytes = 1000 * 2 * 1 * 8 * 8 * element_bytes
    assert (
        native_stages.create_thinker_scheduler(
            str(snapshot),
            device="cpu",
            kv_cache_tokens=1000,
            total_gpu_memory_fraction=0.4,
            server_args_overrides=overrides,
        )
        == kv_cache_bytes
    )
    monkeypatch.setattr(
        native_stages,
        "get_gpu_device_info",
        lambda gpu_id: GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=None,
            name=None,
            total_memory_bytes=2 * kv_cache_bytes,
        ),
    )
    with pytest.raises(ValueError, match="max_sessions needs"):
        native_stages.create_thinker_scheduler(
            str(snapshot),
            device="cpu",
            kv_cache_tokens=1000,
            total_gpu_memory_fraction=0.4,
            server_args_overrides=overrides,
        )


@pytest.mark.parametrize(
    ("cli_flags", "disable_cuda_graph"),
    [
        ([], False),
        (
            [
                "--thinker.engine.disable_cuda_graph",
                "true",
                "--talker.engine.disable_cuda_graph",
                "true",
            ],
            True,
        ),
    ],
)
def test_duplex_settings_select_decode_graphs_without_compile(
    cli_flags: list[str], disable_cuda_graph: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    mapping = dict(
        CONFIG_MAPPING._extra_content
    )  # noqa: leading-underscore  # upstream name
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", mapping)
    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    config = manager.merge_config(manager.parse_extra_args(cli_flags))
    talker_server_args: dict[str, JsonValue] = {}

    def capture_server_args(model_path: str, **server_args: JsonValue) -> None:
        talker_server_args.update(server_args)
        raise ConfigLoaded

    monkeypatch.setattr(stages, "build_sglang_server_args", capture_server_args)
    overrides = {
        stage_name: apply_typed_stage_kwargs(
            factory,
            config.stage_factory_kwargs(stage_name),
            resolve_stage_typed_kwargs(config.stage_named(stage_name)),
            stage_name=stage_name,
        )["server_args_overrides"]
        for stage_name, factory in (
            ("thinker", native_stages.create_thinker_scheduler),
            ("talker", stages.create_sglang_session_talker_executor_from_config),
        )
    }
    for stage_overrides in overrides.values():
        assert stage_overrides["enable_torch_compile"] is False
        assert ("disable_cuda_graph" in stage_overrides) is disable_cuda_graph
    with pytest.raises(ConfigLoaded):
        stages.create_sglang_session_talker_executor_from_config(
            "unused", device="cpu", server_args_overrides=overrides["talker"]
        )
    assert talker_server_args["disable_cuda_graph"] is disable_cuda_graph
    assert (
        "disable_cuda_graph"
        not in MiniCPMOThinkerEngineBuilder().generation_defaults(dtype="bfloat16")
    )
    assert (
        "disable_radix_cache"
        not in MiniCPMOThinkerEngineBuilder().generation_defaults(dtype="bfloat16")
    )


@pytest.mark.parametrize(
    ("server_args_overrides", "is_cuda", "backend"),
    [
        ({}, True, "breakable"),
        ({"cuda_graph_backend_prefill": "disabled"}, True, "disabled"),
        ({"disable_cuda_graph": True}, True, "disabled"),
        ({}, False, "disabled"),
    ],
)
def test_thinker_defaults_breakable_prefill_graphs_on_nvidia(
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, JsonValue],
    is_cuda: bool,
    backend: str,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **MiniCPMOThinkerEngineBuilder().generation_defaults(dtype="bfloat16"),
    )
    assert MiniCPMOThinkerEngineBuilder.supports_breakable_prefill_cuda_graph
    assert overrides["cuda_graph_backend_prefill"] == backend
    if backend == "breakable":
        assert (
            overrides["cuda_graph_max_bs_prefill"]
            == DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
        )
    else:
        pass


@pytest.mark.parametrize(
    ("server_args_overrides", "error"),
    [
        ({}, None),
        (
            {"disable_cuda_graph": True, "cuda_graph_backend_prefill": "breakable"},
            "require CUDA graphs enabled",
        ),
        ({"cuda_graph_bs_prefill": [0, 512]}, "values must be >= 1"),
    ],
)
def test_thinker_checks_its_batch_policy_before_infrastructure(
    monkeypatch: pytest.MonkeyPatch,
    snapshot: Path,
    server_args_overrides: dict[str, JsonValue],
    error: str | None,
) -> None:
    """The thinker used to skip the shared batch policy check, so it accepted a prefill graph policy that the runtime can not serve."""
    monkeypatch.setenv("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "1")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    mapping = dict(
        CONFIG_MAPPING._extra_content
    )  # noqa: leading-underscore  # upstream name
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", mapping)
    register_minicpm_o_hf_config()
    builder = MiniCPMOThinkerEngineBuilder()
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    server_args = build_sglang_server_args(
        str(snapshot),
        context_length=THINKER_CONTEXT_LENGTH,
        device="cuda",
        attention_backend="fa3",
        **overrides,
    )
    if error is None:
        builder.validate_before_infrastructure(server_args)
        prefill_config = resolved_view(server_args).cuda_graph_config.prefill
        assert prefill_config.backend == "breakable"
        assert prefill_config.max_bs == DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
    else:
        with pytest.raises(ValueError, match=error):
            builder.validate_before_infrastructure(server_args)


def test_minicpmo_configs_load_without_sglang(tmp_path: Path) -> None:
    config_path = tmp_path / "duplex.yaml"
    script = """
import sys
from pathlib import Path
sys.modules["sglang"] = None
from sglang_omni.config.manager import ConfigManager
for name in ("MiniCPMODuplexPipelineConfig", "MiniCPMOPipelineConfig", "MiniCPMOSpeechPipelineConfig"):
    Path(sys.argv[1]).write_text(f"config_cls: {name}\\nmodel_path: unused\\n")
    config = ConfigManager.from_file(sys.argv[1]).config
    assert type(config).__name__ == name
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(config_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "limits",
    [
        {"max_slice_nums": 4, "max_slice_nums_limit": 2},
        {"max_tiles_per_unit": 9, "max_slice_nums_limit": 9},
    ],
)
def test_vision_limits_must_fit_one_frame(limits: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        MiniCPMODuplexVision(**limits)


def test_duplex_deployment_grants_images_by_slice_count() -> None:
    capabilities = build_realtime_deployment(
        Mock(), MiniCPMODuplexPipelineConfig(model_path="unused")
    ).capabilities
    assert capabilities.input_modalities == ("audio", "image")
    assert capabilities.image_frames_per_unit == (4, 3, 2, 2, 1, 1, 1, 1, 1)
    assert capabilities.default_max_slice_nums == 1


@pytest.mark.parametrize(
    ("vision", "max_stack_frames", "max_stack_slice_nums"),
    [({}, 5, 4), ({"max_frames_per_unit": 1}, 1, 1)],
)
def test_duplex_deployment_stacks_only_with_room_for_two_frames(
    vision: dict[str, int], max_stack_frames: int, max_stack_slice_nums: int
) -> None:
    """Up to the checkpoint's 5 frames per second, at the slice counts that leave room for two frames per unit: up to 4 by default, none when one frame per unit is the limit."""
    capabilities = build_realtime_deployment(
        Mock(),
        MiniCPMODuplexPipelineConfig(
            model_path="unused", vision=MiniCPMODuplexVision(**vision)
        ),
    ).capabilities
    assert (capabilities.max_stack_frames, capabilities.max_stack_slice_nums) == (
        max_stack_frames,
        max_stack_slice_nums,
    )


def invoke_variant_session(
    monkeypatch: pytest.MonkeyPatch, serve_arguments: list[str]
) -> tuple[Result, Mock]:
    monkeypatch.setattr(
        "sglang_omni.config.manager.resolve_config_cls_for_model_path",
        lambda model_path: MiniCPMOSpeechPipelineConfig,
    )
    launch_server = Mock()
    monkeypatch.setattr("sglang_omni.cli.serve.launch_server", launch_server)
    result = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb"}).invoke(
        app,
        ["serve", "--model-path", "unused", "--variant", "session", *serve_arguments],
    )
    return result, launch_server


def test_variant_session_serves_duplex(monkeypatch: pytest.MonkeyPatch) -> None:
    result, launch_server = invoke_variant_session(monkeypatch, ["--enable-realtime"])

    assert result.exit_code == 0, result.output
    assert type(launch_server.call_args.args[0]) is MiniCPMODuplexPipelineConfig


def test_variant_session_requires_enable_realtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, launch_server = invoke_variant_session(monkeypatch, [])

    assert result.exit_code == 2
    assert "--enable-realtime" in result.output
    launch_server.assert_not_called()


@pytest.mark.parametrize("use_cli", [False, True])
@pytest.mark.parametrize("enable_fused_qkv", [False, True])
def test_duplex_speech_settings_reach_the_vocoder(
    tmp_path: Path, stub_stage_models: None, use_cli: bool, enable_fused_qkv: bool
) -> None:
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    config_path = tmp_path / "duplex.yaml"
    config_path.write_text(
        "config_cls: MiniCPMODuplexPipelineConfig\nmodel_path: unused\n"
        "speech:\n  dtype: float16\n  enable_dit_torch_compile: true\n"
        "  enable_hift_torch_compile: true\n  n_timesteps: 6\n"
        f"  enable_fused_qkv: {str(enable_fused_qkv).lower()}\n"
    )
    manager = ConfigManager.from_file(str(config_path))
    if use_cli:
        manager.config = MiniCPMODuplexPipelineConfig(model_path="unused")
        config = manager.merge_config(
            {
                "speech.dtype": "float16",
                "speech.enable_dit_torch_compile": "true",
                "speech.enable_hift_torch_compile": "true",
                "speech.n_timesteps": "6",
                "speech.enable_fused_qkv": str(enable_fused_qkv).lower(),
            }
        )
    else:
        config = manager.config
    codec = native_stages.MiniCPMOCode2Wav.return_value
    codec.default_prompt_wav = str(reference_path)
    blocks = [Mock(), Mock()]
    codec.token2wav.flow.decoder.estimator.blocks = blocks
    calls = Mock()
    for index, block in enumerate(blocks):
        calls.attach_mock(block.attn.enable_fused_qkv, f"fuse_block_{index}")
    calls.attach_mock(
        native_stages.MiniCPMOVocoderRuntime.return_value.warm_up, "warm_up"
    )
    native_stages.create_speech_scheduler(
        config.model_path, device="cpu", **config.stage_factory_kwargs("speech")
    )
    codec_kwargs = native_stages.MiniCPMOCode2Wav.call_args.kwargs
    assert codec_kwargs["dtype"] == "float16"
    assert codec_kwargs["enable_dit_torch_compile"] is True
    assert codec_kwargs["enable_hift_torch_compile"] is True
    assert codec_kwargs["n_timesteps"] == 6
    native_stages.MiniCPMOVocoderRuntime.return_value.warm_up.assert_called_once_with(
        b"reference", chunk_graph_max_streams=CHUNK_GRAPH_MAX_STREAMS
    )
    for block in blocks:
        if enable_fused_qkv:
            block.attn.enable_fused_qkv.assert_called_once_with()
        else:
            block.attn.enable_fused_qkv.assert_not_called()
    assert [mock_call[0] for mock_call in calls.mock_calls] == (
        ["fuse_block_0", "fuse_block_1", "warm_up"] if enable_fused_qkv else ["warm_up"]
    )
    runtime_kwargs = native_stages.MiniCPMOVocoderRuntime.call_args.kwargs
    assert runtime_kwargs["max_open_sessions"] == config.max_sessions


def test_duplex_speech_decodes_five_flow_steps_by_default(
    tmp_path: Path, stub_stage_models: None
) -> None:
    """A deployment without speech settings streams with the reference demo's five flow steps."""
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    config = MiniCPMODuplexPipelineConfig(model_path="unused")
    native_stages.MiniCPMOCode2Wav.return_value.default_prompt_wav = str(reference_path)
    native_stages.create_speech_scheduler(
        config.model_path, device="cpu", **config.stage_factory_kwargs("speech")
    )
    assert native_stages.MiniCPMOCode2Wav.call_args.kwargs["n_timesteps"] == 5


@pytest.mark.parametrize(
    ("flags", "batch_size", "gather_window_seconds", "captures_chunk_graphs"),
    [
        ([], 2, 0.0225, True),
        (["--batch_sessions", "false"], 1, 0.0, True),
        (["--speech.gather_window_ms", "0"], 2, 0.0, True),
        (["--speech.enable_chunk_cuda_graph", "false"], 2, 0.0225, False),
    ],
    ids=["defaults", "no-session-batches", "no-gather-window", "eager-flow-chunks"],
)
def test_each_duplex_session_optimization_turns_off_alone(
    flags: list[str],
    batch_size: int,
    gather_window_seconds: float,
    captures_chunk_graphs: bool,
    tmp_path: Path,
    stub_stage_models: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native_stages, "SpeechHooks", SpeechHooks)
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    manager = ConfigManager(
        MiniCPMODuplexPipelineConfig(
            model_path="unused", reference_audio=str(reference_path)
        )
    )
    config = manager.merge_config(manager.parse_extra_args(flags))
    native_stages.MiniCPMOCode2Wav.return_value.default_prompt_wav = str(reference_path)

    perception = native_stages.create_perception_scheduler(
        config.model_path,
        device="cpu",
        dtype="float32",
        **config.stage_factory_kwargs("perception"),
    )
    speech = native_stages.create_speech_scheduler(
        config.model_path, device="cpu", **config.stage_factory_kwargs("speech")
    )

    for scheduler in (perception, speech):
        assert scheduler.max_open_sessions == config.max_sessions
        assert scheduler.max_batch_size == batch_size
        assert scheduler.max_concurrency == 1
    assert perception.gather_window_seconds == 0
    assert speech.gather_window_seconds == pytest.approx(gather_window_seconds)
    native_stages.MiniCPMOVocoderRuntime.return_value.warm_up.assert_called_once_with(
        b"reference",
        chunk_graph_max_streams=CHUNK_GRAPH_MAX_STREAMS if captures_chunk_graphs else 0,
    )


def test_speech_fused_qkv_is_opt_in() -> None:
    default = MiniCPMODuplexPipelineConfig(model_path="local")
    enabled = MiniCPMODuplexPipelineConfig(
        model_path="local", speech={"enable_fused_qkv": True}
    )
    assert default.stage_factory_kwargs("speech")["enable_fused_qkv"] is False
    assert enabled.stage_factory_kwargs("speech")["enable_fused_qkv"] is True


def test_speech_talker_graph_fill_fast_path_default_is_cuda_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    assert (
        config.resolved_stage_env_defaults("talker")[
            "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"
        ]
        == "1"
    )
    assert "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH" not in (
        config.resolved_stage_env_defaults("thinker")
    )

    config.stage_named("talker").env["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] = "0"
    assert (
        config.resolved_stage_env_defaults("talker")[
            "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"
        ]
        == "0"
    )

    del config.stage_named("talker").env["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"]
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    assert "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH" not in (
        config.resolved_stage_env_defaults("talker")
    )


@pytest.mark.parametrize(
    (
        "enabled",
        "device_type",
        "dtype",
        "steps",
        "queue",
        "per_stream",
        "blocking",
        "raises",
        "max_graph_streams",
    ),
    [
        (False, "npu", "float32", 5, "2", "1", "0", False, 4),
        (True, "npu", "float32", 5, "1", "1", "0", False, 4),
        (True, "npu", "float32", 5, None, "1", "0", False, None),
        (True, "npu", "float32", 5, "2", "1", "0", True, None),
        (True, "npu", "float32", 5, "0", "1", "0", True, None),
        (True, "npu", "float32", 5, "1", "0", "0", True, None),
        (True, "npu", "float32", 5, "1", None, "0", True, None),
        (True, "npu", "float32", 5, "1", "1", "1", True, None),
        (True, "npu", "float16", 5, "1", "1", "0", True, None),
        (True, "npu", "float32", 3, "1", "1", "0", False, None),
        (True, "npu", "float32", 6, "1", "1", "0", False, None),
        (True, "cpu", "float32", 5, "1", "1", "0", True, None),
    ],
)
def test_npu_speech_graph_is_opt_in_and_validates_before_loading(
    enabled: bool,
    device_type: str,
    dtype: str,
    steps: int,
    queue: str | None,
    per_stream: str | None,
    blocking: str,
    raises: bool,
    max_graph_streams: int | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stub_stage_models: None,
) -> None:
    for variable, value in (
        ("TASK_QUEUE_ENABLE", queue),
        ("PER_STREAM_QUEUE", per_stream),
        ("ASCEND_LAUNCH_BLOCKING", blocking),
    ):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)
    fake_device = Mock(type=device_type)
    monkeypatch.setattr(
        native_stages, "resolve_concrete_device", lambda *_: fake_device
    )
    npu_config = SimpleNamespace(allow_internal_format=True)
    monkeypatch.setattr(
        native_stages.torch, "npu", SimpleNamespace(config=npu_config), raising=False
    )
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    graph_stream_args = (
        ["--speech.chunk_npu_graph_max_streams", str(max_graph_streams)]
        if max_graph_streams is not None
        else []
    )
    config = manager.merge_config(
        manager.parse_extra_args(
            [
                "--speech.enable_chunk_npu_graph",
                str(enabled).lower(),
                "--speech.dtype",
                dtype,
                "--speech.n_timesteps",
                str(steps),
                *graph_stream_args,
            ]
        )
    )
    native_stages.MiniCPMOCode2Wav.return_value.default_prompt_wav = str(reference_path)
    if raises:
        with pytest.raises(ValueError, match="NPU graphs require"):
            native_stages.create_speech_scheduler(
                config.model_path, **config.stage_factory_kwargs("speech")
            )
        native_stages.MiniCPMOCode2Wav.assert_not_called()
        assert npu_config.allow_internal_format
    else:
        native_stages.create_speech_scheduler(
            config.model_path, **config.stage_factory_kwargs("speech")
        )
        native_stages.MiniCPMOCode2Wav.assert_called_once()
        assert native_stages.MiniCPMOCode2Wav.call_args.kwargs["n_timesteps"] == steps
        expected_graph_streams = 1 if max_graph_streams is None else max_graph_streams
        native_stages.MiniCPMOVocoderRuntime.return_value.warm_up.assert_called_once_with(
            b"reference",
            chunk_graph_max_streams=expected_graph_streams if enabled else 0,
        )
        assert npu_config.allow_internal_format is not enabled


@pytest.mark.parametrize(
    ("setting", "is_drafting", "served_algorithm"),
    [
        ([], False, None),
        (["--thinker.engine.disable_speculative_decoding", "false"], True, None),
        (
            [
                "--thinker.engine.disable_speculative_decoding",
                "false",
                "--thinker.engine.speculative_algorithm",
                "DSPARK",
            ],
            False,
            "DSPARK",
        ),
    ],
    ids=["default", "speculative-on", "another-algorithm"],
)
def test_the_thinker_draft_is_off_by_default_and_follows_the_speculative_setting(
    setting: list[str], is_drafting: bool, served_algorithm: str | None
) -> None:
    """SGLang never receives the thinker's own algorithm, and an algorithm a launch names replaces it."""
    manager = ConfigManager(MiniCPMODuplexPipelineConfig(model_path="unused"))
    config = manager.merge_config(manager.parse_extra_args(setting))
    overrides = resolve_stage_factory_args(config.stage_named("thinker"), config)[
        "server_args_overrides"
    ]
    builder = MiniCPMOThinkerEngineBuilder()

    builder.adjust_overrides(overrides)

    assert builder.is_draft_enabled == is_drafting
    assert overrides.get("speculative_algorithm") == served_algorithm


@pytest.mark.parametrize(
    "config_name",
    [
        "minicpm_o5_5_session.yaml",
        "minicpm_o5_5_duplex_fc.yaml",
        "minicpm_o5_5_duplex_fc_tp2.yaml",
    ],
)
def test_duplex_example_configs_enable_float16_speech(config_name: str) -> None:
    """The shipped duplex configs use FP16 speech, matching the o4.5 latency and memory result."""
    config = ConfigManager.from_file(
        str(Path(__file__).parents[3] / "examples/configs" / config_name)
    ).config
    assert config.stage_factory_kwargs("speech")["dtype"] == "float16"


def test_duplex_speech_rejects_an_unknown_dtype() -> None:
    """An unsupported vocoder dtype fails at config load before any stage starts."""
    with pytest.raises(ValidationError, match="dtype"):
        MiniCPMODuplexPipelineConfig(model_path="unused", speech={"dtype": "float8"})


def test_duplex_perception_downsample_mode_reaches_all_perception_layers(
    tmp_path: Path, stub_stage_models: None
) -> None:
    reference_path = tmp_path / "reference.wav"
    reference_path.write_bytes(b"reference")
    config = MiniCPMODuplexPipelineConfig(
        model_path="unused",
        reference_audio=str(reference_path),
        downsample_mode="4x",
    )
    assert config.stage_factory_kwargs("perception")["downsample_mode"] == "4x"
    native_stages.create_perception_scheduler(
        config.model_path,
        device="cpu",
        dtype="float32",
        **config.stage_factory_kwargs("perception"),
    )
    assert (
        native_stages.MiniCPMOImageEncoder.call_args.kwargs["downsample_mode"] == "4x"
    )
    assert native_stages.PerceptionHooks.call_args.kwargs["downsample_mode"] == "4x"


def test_duplex_rejects_an_unknown_downsample_mode() -> None:
    with pytest.raises(ValidationError, match="downsample_mode"):
        MiniCPMODuplexPipelineConfig(model_path="unused", downsample_mode="8x")


@pytest.mark.parametrize("max_graph_streams", [0, 5])
def test_npu_chunk_graph_width_rejects_unsupported_limits(
    max_graph_streams: int,
) -> None:
    with pytest.raises(ValidationError, match="chunk_npu_graph_max_streams"):
        MiniCPMODuplexPipelineConfig(
            model_path="unused",
            speech={"chunk_npu_graph_max_streams": max_graph_streams},
        )


def test_duplex_thinker_builder_wires_tensor_and_expert_parallelism() -> None:
    builder = MiniCPMOThinkerEngineBuilder(tp_rank=1, tp_size=2, nccl_port=25000)
    overrides: dict[str, object] = {"ep_size": 2, "disable_radix_cache": True}

    builder.adjust_overrides(overrides)

    assert overrides["tp_size"] == 2
    assert overrides["ep_size"] == 2
    assert builder.infra_kwargs() == {"tp_rank": 1, "nccl_port": 25000}


@pytest.mark.parametrize(
    ("builder_kwargs", "overrides", "error"),
    [
        ({"tp_size": 0}, {}, "tp_size must be >= 1"),
        ({"tp_rank": 2, "tp_size": 2}, {}, "tp_rank must be in"),
        ({}, {"ep_size": 2}, "requires tp_size > 1"),
        ({"tp_size": 2}, {"ep_size": 4}, "must divide tp_size"),
        ({"tp_size": 2}, {"tp_size": 1}, "conflicts with stage tp_size"),
        ({"tp_size": 2}, {"ep_size": True}, "positive integer"),
    ],
)
def test_duplex_thinker_builder_rejects_invalid_tp_or_ep(
    builder_kwargs: dict[str, int],
    overrides: dict[str, object],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        builder = MiniCPMOThinkerEngineBuilder(**builder_kwargs)
        builder.adjust_overrides(dict(overrides))


def test_duplex_thinker_factory_forwards_tp_to_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class RecordingBuilder:
        def __init__(self, **kwargs: object) -> None:
            captured["init"] = kwargs

        def build(self, model_path: str, **kwargs: object) -> str:
            captured["build"] = (model_path, kwargs)
            return "scheduler"

    monkeypatch.setattr(native_stages, "MiniCPMOThinkerEngineBuilder", RecordingBuilder)
    result = native_stages.create_thinker_scheduler(
        "model",
        gpu_id=1,
        tp_rank=1,
        tp_size=2,
        nccl_port=41234,
        server_args_overrides={"ep_size": 2},
    )

    assert result == "scheduler"
    init = captured["init"]
    assert isinstance(init, dict)
    assert init["tp_rank"] == 1
    assert init["tp_size"] == 2
    assert init["nccl_port"] == 41234
    build = captured["build"]
    assert isinstance(build, tuple)
    assert build[0] == "model"
    assert build[1]["gpu_id"] == 1
    assert build[1]["server_args_overrides"] == {"ep_size": 2}


@pytest.mark.parametrize(("tp_size", "kv_heads_per_rank"), [(1, 8), (2, 4), (16, 1)])
def test_thinker_kv_pool_budget_shards_kv_heads_across_tp_ranks(
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    kv_heads_per_rank: int,
) -> None:
    monkeypatch.setattr(
        MiniCPMOThinkerEngineBuilder,
        "build",
        lambda self, *args, **kwargs: consume_stage_kv_cache_bytes(),
    )

    assert native_stages.create_thinker_scheduler(
        str(snapshot),
        device="cpu",
        tp_size=tp_size,
        kv_cache_tokens=1000,
        total_gpu_memory_fraction=0.4,
    ) == (1000 * 2 * 1 * kv_heads_per_rank * 8 * 2)


def test_duplex_fc_tp2_example_config_compiles_two_rank_thinker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ConfigManager.from_file(
        str(
            Path(__file__).parents[3]
            / "examples"
            / "configs"
            / "minicpm_o5_5_duplex_fc_tp2.yaml"
        )
    ).config
    assert isinstance(config, MiniCPMODuplexPipelineConfig)
    thinker = config.stage_named("thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert thinker.engine is not None and thinker.engine.ep_size == 2
    assert config.stage_named("perception").gpu == 0
    assert config.stage_named("speech").gpu == 0
    assert config.stage_named("talker").gpu == 1
    monkeypatch.setattr(
        "sglang_omni.pipeline.runtime_config.visible_device_count", lambda: 2
    )
    config = config.model_copy(
        update={"endpoints": EndpointsConfig(base_path=str(tmp_path))}
    )
    prep = prepare_pipeline_runtime(config)
    try:
        assert prep.process_plan.tp_stage_to_processes == {
            "thinker": ("thinker_tp0", "thinker_tp1")
        }
        assert prep.placement_plan.gpus[1].total_gpu_memory_fraction <= 1.0
        groups = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )
    finally:
        prep.runtime_dir.close()

    thinker_group = next(group for group in groups if group.group_name == "thinker")
    leader, follower = thinker_group.specs
    assert (leader.role, leader.tp_rank) == ("leader", 0)
    assert (follower.role, follower.tp_rank) == ("follower", 1)
    assert (leader.placement_gpu_id, follower.placement_gpu_id) == (0, 1)
    assert leader.factory_kwargs["tp_size"] == 2
    assert follower.factory_kwargs["tp_size"] == 2
    assert leader.factory_kwargs["nccl_port"] == follower.factory_kwargs["nccl_port"]
    factory = native_stages.create_thinker_scheduler
    for spec in (leader, follower):
        kwargs = apply_typed_stage_kwargs(
            factory,
            spec.factory_kwargs,
            spec.typed_kwargs,
            stage_name="thinker",
        )
        kwargs = resolve_factory_signature_args(
            factory,
            kwargs,
            defaults=spec.factory_arg_defaults,
            require_gpu_id=spec.require_factory_gpu_id,
            stage_name="thinker",
        )
        inspect.signature(factory).bind_partial(**kwargs)
        assert kwargs["tp_rank"] == spec.tp_rank
        assert kwargs["tp_size"] == 2
        assert kwargs["nccl_port"] == leader.nccl_port
        assert kwargs["server_args_overrides"]["ep_size"] == 2
