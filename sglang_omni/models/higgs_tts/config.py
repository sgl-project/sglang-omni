"""Pipeline configuration for Higgs TTS (V1)."""

from __future__ import annotations

from typing import ClassVar

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.config.schema import stage_process_name
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import bounded_intraop_threads
from sglang_omni.utils.device import resolve_device_spec

_PKG = "sglang_omni.models.higgs_tts"
_PREPROCESS_MAX_WORKERS = 2
# note (siju-samuel): a fraction of host RAM is no KV budget; 8 GiB holds 14 sequences at 4096 tokens.
CPU_KV_CACHE_BYTES = 8 * 1024**3


class HiggsTtsPipelineConfig(PipelineConfig):
    """4-stage TTS pipeline: preprocessing → audio_encoder → tts_engine → vocoder.

    Preprocessing normalizes text/reference inputs; audio_encoder codec-encodes
    raw reference audio and builds the prompt; tts_engine composes the delayed
    reference-code embeddings at ``-100`` placeholder positions and drives the
    SGLang AR loop; vocoder reverses the delay pattern and decodes the waveform.
    """

    architecture: ClassVar[str] = "HiggsMultimodalQwen3ForConditionalGeneration"
    requires_model_capabilities: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }
    model_path: str
    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="tts_frontend",
            factory_path=f"{_PKG}.stages.create_preprocessing_executor",
            factory=FactoryArgs(max_concurrency=_PREPROCESS_MAX_WORKERS),
            next="audio_encoder",
        ),
        StageConfig(
            name="audio_encoder",
            process="tts_frontend",
            factory_path=f"{_PKG}.stages.create_audio_encoder_executor",
            gpu=0,
            gpu_memory_fraction=0.03,
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_sglang_tts_engine_executor",
            factory=FactoryArgs(max_new_tokens=2048, enable_async_decode=True),
            gpu=0,
            gpu_memory_fraction=0.85,
            next="vocoder",
            stream_to=["vocoder"],
        ),
        StageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{_PKG}.stages.create_vocoder_executor",
            gpu=0,
            gpu_memory_fraction=0.1,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]
    STREAM_CADENCE_KEYS: ClassVar[tuple[str, ...]] = (
        "stream_stride",
        "stream_followup_stride",
        "initial_chunk_frames",
    )

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        if stage_name == "tts_engine":
            vocoder_extra = self.stage_named("vocoder").factory.model_extra or {}
            return {
                key: vocoder_extra[key]
                for key in self.STREAM_CADENCE_KEYS
                if key in vocoder_extra
            }
        else:
            pass
        if stage_name == "vocoder":
            return {
                "compile_decode": False,
                "decode_cuda_graph_frame_counts": (
                    tuple(range(1, 151))
                    if current_platform.enable_codec_decode_graph()
                    else ()
                ),
            }
        else:
            pass
        return {}

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        env_defaults = super().resolved_stage_env_defaults(stage_name)
        if stage_name == "preprocessing" and "OMP_NUM_THREADS" not in env_defaults:
            process_name = stage_process_name(self.stage_named(stage_name))
            # note (Richard Wang): a value written on any stage of the process wins.
            if not any(
                "OMP_NUM_THREADS" in stage.env
                for stage in self.stages
                if stage_process_name(stage) == process_name
            ):
                env_defaults["OMP_NUM_THREADS"] = str(
                    bounded_intraop_threads(
                        worker_count=_PREPROCESS_MAX_WORKERS, max_threads=8
                    )
                )
            else:
                pass
        else:
            pass
        return env_defaults

    def validate_processes(self) -> None:
        super().validate_processes()
        audio_encoder = self.stage_named("audio_encoder")
        if resolve_device_spec(audio_encoder.factory.device) != "cuda":
            return
        else:
            pass

        encoder_process = stage_process_name(audio_encoder)
        for stage in self.stages:
            if stage.name == audio_encoder.name or (
                stage.gpu is None and stage.name not in ("tts_engine", "vocoder")
            ):
                continue
            elif (
                stage_process_name(stage) == encoder_process
                and resolve_device_spec(stage.factory.device) == "cuda"
            ):
                # note (Ratish): cuDNN and SDPA policy is process-wide, even across GPUs.
                raise ValueError(
                    "CUDA audio_encoder must use a separate process from "
                    f"CUDA stage {stage.name!r}; reference encoding changes "
                    "process-wide cuDNN and SDPA settings"
                )
            else:
                pass

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        # note (siju-samuel): a configuration rebuilt from written stages keeps what it wrote.
        if current_platform.is_cpu() and "stages" not in self.model_fields_set:
            tts_engine = self.stage_named("tts_engine")
            # note (siju-samuel): async decode overlaps a device-to-host copy a CPU engine does not have.
            tts_engine.factory.enable_async_decode = False
            tts_engine.engine.kv_cache_bytes = CPU_KV_CACHE_BYTES
        else:
            pass
        stages = {stage.name: stage for stage in self.stages}
        vocoder_extra = stages["vocoder"].factory.model_extra or {}
        tts_engine_extra = stages["tts_engine"].factory.model_extra or {}
        for key in self.STREAM_CADENCE_KEYS:
            if key not in vocoder_extra:
                if key in tts_engine_extra:
                    raise ValueError(
                        f"Higgs TTS {key!r} must be configured on the vocoder stage"
                    )
                else:
                    pass
                continue
            else:
                pass
            if key in tts_engine_extra and tts_engine_extra[key] != vocoder_extra[key]:
                raise ValueError(
                    f"Higgs TTS {key!r} must match between the tts_engine and vocoder stages; omit the tts_engine value to derive it from the vocoder"
                )
            else:
                pass

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return True

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = HiggsTtsPipelineConfig
