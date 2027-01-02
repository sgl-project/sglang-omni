# SPDX-License-Identifier: Apache-2.0
"""Configuration for single-device, batched SenseVoiceSmall transcription."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import FactoryArgs, PipelineConfig, StageConfig


class SenseVoiceFactoryArgs(FactoryArgs):
    use_itn: bool = True
    dither: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    include_tags: bool = False


class SenseVoiceStageConfig(StageConfig):
    factory: SenseVoiceFactoryArgs = Field(default_factory=SenseVoiceFactoryArgs)


class SenseVoicePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "SenseVoiceSmall"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = 30.0
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": SenseVoiceStageConfig,
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        SenseVoiceStageConfig(
            name="asr",
            process="asr",
            factory_path="sglang_omni.models.sensevoice.stages.create_executor",
            gpu=0,
            terminal=True,
        )
    ]

    def model_post_init(self, __context: object = None) -> None:
        super().model_post_init(__context)
        if any(stage.tp_size != 1 for stage in self.stages):
            raise ValueError("SenseVoiceSmall supports tp_size=1 only")
        else:
            pass


EntryClass = SenseVoicePipelineConfig
