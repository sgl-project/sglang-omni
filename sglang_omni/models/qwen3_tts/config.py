# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Qwen3-TTS."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import ClassVar, TypedDict

from sglang.srt.utils.device import is_gfx942_supported

from sglang_omni.config import (
    CustomVoiceConfig,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.config.runtime import (
    resolve_stage_factory_kwargs,
    resolve_stage_typed_kwargs,
)
from sglang_omni.config.schema import stage_process_name
from sglang_omni.config.topology import (
    compile_logical_processes,
    resolve_coordinator_max_in_flight,
)
from sglang_omni.platforms import current_platform
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.server_warmup import warmup_tone_wav_bytes
from sglang_omni.utils.json import JsonValue

_PKG = "sglang_omni.models.qwen3_tts"
# The vocoder settings that shape its streaming decode schedule.
_VOCODER_STREAM_CHUNK_SETTINGS = (
    "stream_stride",
    "stream_followup_stride",
    "stream_initial_followup_stride",
    "initial_chunk_frames",
    "stream_chunk_ramp",
    "suppress_bootstrap_silence",
)
# CPU has no accelerator placement id.
_DEFAULT_STAGE_GPU: int | None = None if current_platform.is_cpu() else 0
_QWEN3_TTS_CUSTOM_VARIANT_MARKERS = (
    "custom_voice",
    "customvoice",
    "voice_design",
    "voicedesign",
)
QWEN3_TTS_MAX_RUNNING_REQUESTS = 64
QWEN3_TTS_MAX_QUEUED_REQUESTS = 64
# note (ericligit05): KiB, the unit torch reads HIPBLASLT_WORKSPACE_SIZE in.
ROCM_HIPBLASLT_WORKSPACE_KIB = "1"


class Qwen3TTSStageFactoryKwargs(TypedDict, total=False):
    load_frontend: bool
    max_concurrency: int
    server_args_overrides: dict[str, bool]
    enable_deterministic_inference: bool
    initial_cuda_graph: bool
    followup_cuda_graph: bool
    async_decode: bool
    max_in_flight: int | None
    codec_state_slots: int | None
    shares_engine_speech_tokenizer: bool
    vocoder_stream_chunks: dict[str, JsonValue]


class Qwen3TTSPipelineConfig(PipelineConfig):
    """3-stage Qwen3-TTS pipeline: preprocessing -> engine -> vocoder."""

    architecture: ClassVar[str] = "Qwen3TTSForConditionalGeneration"
    requires_model_capabilities: ClassVar[bool] = True
    server_warmup_request_factory: ClassVar[str] = (
        f"{_PKG}.config.build_server_warmup_request"
    )

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig,
    }

    @classmethod
    def generation_admission_defaults(cls) -> dict[str, int]:
        # note (ratish): constants here, so the launcher reads them without importing the engine.
        return {
            "max_running_requests": QWEN3_TTS_MAX_RUNNING_REQUESTS,
            "max_queued_requests": QWEN3_TTS_MAX_QUEUED_REQUESTS,
        }

    model_path: str
    # note (0xtoward): Keep deterministic inference opt-in because it serializes
    # preprocessing and vocoder decoding and disables the vocoder CUDA graphs,
    # reducing throughput.

    enable_deterministic_inference: bool = False
    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_preprocessing_executor",
            # Note (Jiaxin Deng): no gpu declaration here. Sharing the engine's
            # process the stage holds no GPU budget of its own, and declaring one
            # makes every layout that shares the card demand a fraction for it. A
            # split frontend passes --preprocessing.gpu with its own fraction.
            next="tts_engine",
        ),
        # note(ratish): stages are built in list order. The vocoder comes before
        # the engine so its weights and graphs are resident when the KV pool is sized.
        StageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_vocoder_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=_DEFAULT_STAGE_GPU,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_sglang_tts_engine_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=_DEFAULT_STAGE_GPU,
            next="vocoder",
            stream_to=["vocoder"],
        ),
    ]

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        env_defaults = super().resolved_stage_env_defaults(stage_name)
        process = stage_process_name(self.stage_named(stage_name))
        written = "HIPBLASLT_WORKSPACE_SIZE" in self.env_defaults or any(
            "HIPBLASLT_WORKSPACE_SIZE" in stage.env
            for stage in self.stages
            if stage_process_name(stage) == process
        )
        if current_platform.is_rocm() and not written and is_gfx942_supported():
            # note (ericligit05): hipBLASLt's split-K GEMMs hang captured graphs on gfx942 when they share a handle, and a 1 KiB workspace leaves them no room.
            env_defaults["HIPBLASLT_WORKSPACE_SIZE"] = ROCM_HIPBLASLT_WORKSPACE_KIB
        else:
            pass
        return env_defaults

    def preprocessing_in_own_process(self) -> bool:
        stages = {stage.name: stage for stage in self.stages}
        return stages["preprocessing"].process != stages["tts_engine"].process

    def stage_factory_kwargs(self, stage_name: str) -> Qwen3TTSStageFactoryKwargs:
        kwargs: Qwen3TTSStageFactoryKwargs = {}
        # Note (Jiaxin Deng): outside the engine process the preprocessing stage
        # loads its own prompt frontend and ships prepared tensors in the payload.
        if stage_name == "preprocessing" and self.preprocessing_in_own_process():
            kwargs["load_frontend"] = True
        else:
            pass
        if stage_name == "vocoder":
            engine_stage = self.stage_named("tts_engine")
            logical_process_plan, _ = compile_logical_processes(self)
            # note (ratish): a stream keeps its Codec slot from its first decode to its last, after its engine slot frees, and no replica has a cap of its own, so one vocoder replica may hold every request the coordinator admits.
            max_in_flight = resolve_coordinator_max_in_flight(
                self, logical_process_plan=logical_process_plan
            )
            engine_process = stage_process_name(engine_stage)
            vocoder_stage = self.stage_named(stage_name)
            vocoder_process = stage_process_name(vocoder_stage)
            vocoder_settings = resolve_stage_typed_kwargs(vocoder_stage)
            engine_settings = resolve_stage_typed_kwargs(engine_stage)
            # note (ratish): a process's stages share one GPU, and the tokenizer loader keeps one copy per checkpoint, device, dtype and attention implementation there; a separate frontend loads its own copy before a vocoder in its process, so only the engine's copy is one the vocoder loads first.
            kwargs["shares_engine_speech_tokenizer"] = (
                vocoder_process == engine_process
                and all(
                    vocoder_settings.get(name) == engine_settings.get(name)
                    for name in ("model_path", "device", "dtype", "attn_implementation")
                )
            )
            kwargs["max_in_flight"] = max_in_flight
            kwargs["codec_state_slots"] = max_in_flight
        else:
            pass
        if (
            stage_name == "tts_engine"
            and not self.enable_deterministic_inference
            and stage_process_name(self.stage_named("vocoder"))
            != stage_process_name(self.stage_named("tts_engine"))
        ):
            # note (Eric Li): each code row a stream sends crosses processes when the vocoder runs in its own, so the
            # engine sends rows in the vocoder's steady stride once its first chunk and ramp have gone out. Deterministic
            # decode takes every frame that has arrived, so batches there would move its chunk boundaries.
            vocoder_settings = resolve_stage_typed_kwargs(self.stage_named("vocoder"))
            kwargs["vocoder_stream_chunks"] = {
                name: vocoder_settings[name]
                for name in _VOCODER_STREAM_CHUNK_SETTINGS
                if name in vocoder_settings
            }
        else:
            pass
        # The vocoder captures its decode graphs during the asynchronous decode
        # warmup, so a platform that has not measured those captures starts
        # without that path.
        if stage_name == "vocoder" and (
            not current_platform.enable_tts_vocoder_fast_path()
        ):
            kwargs["async_decode"] = False
        else:
            pass
        if not self.enable_deterministic_inference:
            return kwargs
        else:
            pass
        # note (0xtoward): deterministic inference serializes preprocessing
        # and vocoder decoding and disables the vocoder CUDA graphs.
        # Applied at launch so an explicit factory.* value still wins.
        if stage_name == "preprocessing":
            return {**kwargs, "max_concurrency": 1}
        else:
            pass
        if stage_name == "tts_engine":
            return {
                **kwargs,
                "server_args_overrides": {"enable_deterministic_inference": True},
            }
        else:
            pass
        if stage_name == "vocoder":
            return {
                **kwargs,
                "enable_deterministic_inference": True,
                "initial_cuda_graph": False,
                "followup_cuda_graph": False,
            }
        else:
            pass
        return kwargs

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return is_qwen3_tts_base_model(self.model_path)

    def supports_uploaded_voice_references(self) -> bool:
        return is_qwen3_tts_base_model(self.model_path)

    def load_engine_checkpoint_config(self) -> dict[str, JsonValue]:
        engine_stage = self.stage_named("tts_engine")
        # Note(yzxiao): Inspect the checkpoint the engine factory will actually
        # receive, including pipeline-authored and user-set factory overrides.
        engine_factory_kwargs = {
            "model_path": self.model_path,
            **resolve_stage_factory_kwargs(engine_stage, self),
            **resolve_stage_typed_kwargs(engine_stage),
        }
        return load_qwen3_tts_checkpoint_config(engine_factory_kwargs["model_path"])

    def resolve_speaker_embedding_size(self) -> int | None:
        checkpoint_config = self.load_engine_checkpoint_config()
        model_type = normalize_qwen3_tts_model_type(
            checkpoint_config.get("tts_model_type")
        )
        if model_type != "base":
            return None
        else:
            return int(checkpoint_config["speaker_encoder_config"]["enc_dim"])

    def resolve_custom_voice_config(self) -> CustomVoiceConfig | None:
        checkpoint_config = self.load_engine_checkpoint_config()
        model_type = normalize_qwen3_tts_model_type(
            checkpoint_config.get("tts_model_type")
        )
        if model_type in {"base", "voice_design"}:
            return None
        else:
            pass
        if model_type == "custom_voice":
            spk_id = checkpoint_config.get("talker_config", {}).get("spk_id")
            if (
                not isinstance(spk_id, dict)
                or not spk_id
                or any(not isinstance(name, str) or not name.strip() for name in spk_id)
            ):
                raise ValueError(
                    "CustomVoice requires a non-empty talker_config.spk_id speaker mapping"
                )
            else:
                pass
            return CustomVoiceConfig(
                speakers=tuple(spk_id),
                task_type="CustomVoice",
            )
        else:
            pass
        return None


def build_server_warmup_request(
    pipeline_config: Qwen3TTSPipelineConfig,
) -> CreateSpeechRequest:
    """One streaming request in the checkpoint's mode: speaker, design or reference."""
    custom_voice_config = pipeline_config.resolve_custom_voice_config()
    model_type = normalize_qwen3_tts_model_type(
        pipeline_config.load_engine_checkpoint_config().get("tts_model_type")
    )
    if custom_voice_config is not None:
        mode_fields = {"voice": custom_voice_config.speakers[0]}
    elif model_type == "voice_design":
        mode_fields = {
            "task_type": "VoiceDesign",
            "instructions": "A calm adult voice at a steady pace.",
        }
    else:
        tone_base64 = base64.b64encode(warmup_tone_wav_bytes()).decode("ascii")
        mode_fields = {
            "ref_audio": f"data:audio/wav;base64,{tone_base64}",
            "ref_text": "A short tone.",
        }
    return CreateSpeechRequest(
        input="The server reads this sentence to itself once before it reports ready.",
        response_format="pcm",
        stream=True,
        **mode_fields,
    )


def load_qwen3_tts_checkpoint_config(model_path: str) -> dict[str, JsonValue]:
    checkpoint_dir = Path(model_path).expanduser()
    if checkpoint_dir.is_dir():
        config_path = checkpoint_dir / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        config_path = Path(hf_hub_download(repo_id=model_path, filename="config.json"))
    with config_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def normalize_qwen3_tts_model_type(raw: object) -> str:
    normalized = str(raw or "base").replace("-", "_").strip().lower()
    if normalized == "customvoice":
        return "custom_voice"
    else:
        pass
    if normalized == "voicedesign":
        return "voice_design"
    else:
        pass
    return normalized


def is_qwen3_tts_base_model(model_path: str) -> bool:
    qwen3_tts_parts = [
        part.replace("-", "_").casefold()
        for part in re.split(r"[/\\]+", model_path.strip())
        if "qwen3_tts" in part.replace("-", "_").casefold()
    ]
    if any(
        marker in part
        for part in qwen3_tts_parts
        for marker in _QWEN3_TTS_CUSTOM_VARIANT_MARKERS
    ):
        return False
    else:
        pass
    return any(part.endswith("base") or "_base_" in part for part in qwen3_tts_parts)


EntryClass = Qwen3TTSPipelineConfig
