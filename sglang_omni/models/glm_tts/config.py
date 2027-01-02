# SPDX-License-Identifier: Apache-2.0
"""Serve a GLM-TTS checkpoint through the speech API."""

from typing import ClassVar, Self

from pydantic import model_validator

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    PipelineConfig,
    StageConfig,
)

FACTORIES = "sglang_omni.models.glm_tts.stages"


class GlmTtsPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "GlmTtsForConditionalGeneration"
    requires_model_capabilities: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str] = (
        "sglang_omni.models.glm_tts.request.GlmTtsSpeechRequestValidator"
    )
    required_speech_reference_count: ClassVar[int] = 1
    speech_reference_text_required: ClassVar[bool] = True
    supported_speech_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "model",
            "input",
            "voice",
            "response_format",
            "sample_rate",
            "speed",
            "stream",
            "references",
            "ref_audio",
            "ref_text",
            "max_new_tokens",
        }
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }

    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="preprocessing",
            gpu_memory_fraction=0.20,
            factory_path=f"{FACTORIES}.create_preprocessing_executor",
            gpu=0,
            next="tts_engine",
        ),
        EngineStageConfig(
            name="tts_engine",
            process="tts_engine",
            gpu_memory_fraction=0.60,
            factory_path=f"{FACTORIES}.create_engine_executor",
            engine=EngineArgs(kv_cache_bytes=2 * 1024**3),
            gpu=0,
            next=["tts_engine", "vocoder"],
            route_fn=f"{FACTORIES}.next_segment",
        ),
        StageConfig(
            name="vocoder",
            process="vocoder",
            gpu_memory_fraction=0.20,
            factory_path=f"{FACTORIES}.create_vocoder_executor",
            gpu=0,
            terminal=True,
        ),
    ]

    @model_validator(mode="after")
    def validate_single_rank(self) -> Self:
        if any(stage.tp_size != 1 for stage in self.stages):
            raise ValueError("GLM-TTS supports tp_size=1 only")
        else:
            return self

    def supports_uploaded_voice_references(self) -> bool:
        return True

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return True


EntryClass = GlmTtsPipelineConfig
