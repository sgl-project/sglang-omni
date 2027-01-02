# SPDX-License-Identifier: Apache-2.0
"""Single-device Step-Audio-2-mini audio chat and transcription pipeline."""

from typing import ClassVar, Self

from pydantic import Field, model_validator

from sglang_omni.config import FactoryArgs, PipelineConfig, StageConfig

PACKAGE = "sglang_omni.models.step_audio2"
TEXT_FACTORY = f"{PACKAGE}.stages.create_executor"
SPEECH_FACTORY = f"{PACKAGE}.speech.create_speech_executor"


class StepAudio2FactoryArgs(FactoryArgs):
    voice_reference: str | None = Field(default=None, min_length=1)


class StepAudio2StageConfig(StageConfig):
    factory: StepAudio2FactoryArgs = Field(default_factory=StepAudio2FactoryArgs)

    @model_validator(mode="after")
    def select_executor(self) -> Self:
        if self.tp_size != 1:
            raise ValueError("Step-Audio-2-mini supports one device")
        elif self.factory.voice_reference:
            self.factory_path = SPEECH_FACTORY
        else:
            self.factory_path = TEXT_FACTORY
        return self


class StepAudio2PipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "StepAudio2ForCausalLM"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = 60.0
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": StepAudio2StageConfig,
    }
    stages: list[StageConfig] = [
        StepAudio2StageConfig(
            name="thinker",
            process="thinker",
            factory_path=TEXT_FACTORY,
            gpu=0,
            terminal=True,
        )
    ]


EntryClass = StepAudio2PipelineConfig
