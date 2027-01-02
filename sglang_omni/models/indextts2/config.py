# SPDX-License-Identifier: Apache-2.0
"""Single-device voice cloning from one reference recording."""

from typing import ClassVar, Self

from pydantic import model_validator

from sglang_omni.config import PipelineConfig, StageConfig


class IndexTTS2PipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexTTS2"
    requires_model_capabilities: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str] = (
        "sglang_omni.models.indextts2.request.IndexTTS2SpeechRequestValidator"
    )
    required_speech_reference_count: ClassVar[int] = 1
    supported_speech_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "model",
            "input",
            "voice",
            "response_format",
            "sample_rate",
            "speed",
            "stream",
            "seed",
            "references",
            "ref_audio",
        }
    )
    stages: list[StageConfig] = [
        StageConfig(
            name="reference",
            process="reference",
            gpu_memory_fraction=0.2,
            factory_path="sglang_omni.models.indextts2.reference.create_reference_encoder",
            next="tts_engine",
            gpu=0,
        ),
        StageConfig(
            name="tts_engine",
            process="tts_engine",
            allow_child_processes=True,
            gpu_memory_fraction=0.5,
            factory_path="sglang_omni.models.indextts2.stages.create_executor",
            next="vocoder",
            gpu=0,
        ),
        StageConfig(
            name="vocoder",
            process="vocoder",
            gpu_memory_fraction=0.3,
            factory_path="sglang_omni.models.indextts2.vocoder.create_vocoder",
            gpu=0,
            terminal=True,
        ),
    ]

    @model_validator(mode="after")
    def validate_single_device(self) -> Self:
        if any(stage.tp_size != 1 for stage in self.stages):
            raise ValueError("IndexTTS-2 requires tp_size=1")
        else:
            return self

    def supports_uploaded_voice_references(self) -> bool:
        return True

    def requires_uploaded_voice_for_named_voice(self) -> bool:
        return True


EntryClass = IndexTTS2PipelineConfig
