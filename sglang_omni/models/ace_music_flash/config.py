# SPDX-License-Identifier: Apache-2.0
"""SGLang-Omni pipeline configuration for ACE Music V1 Flash."""

from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.ace_music_flash.constants import MODEL_ARCHITECTURE

PACKAGE = "sglang_omni.models.ace_music_flash"


class AceMusicFlashAcousticFactoryArgs(FactoryArgs):
    dit_steps: int = Field(default=15, ge=1)
    dit_sampler: Literal["euler", "ab3"] = "ab3"
    use_cudagraph: bool = True


class AceMusicFlashAcousticStageConfig(StageConfig):
    factory: AceMusicFlashAcousticFactoryArgs = Field(
        default_factory=AceMusicFlashAcousticFactoryArgs
    )


class AceMusicFlashPipelineConfig(PipelineConfig):
    """Language-model generation followed by DiT and audio decoding."""

    architecture: ClassVar[str] = MODEL_ARCHITECTURE
    requires_model_capabilities: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "ace_music_ar": EngineStageConfig,
        "ace_music_acoustic": AceMusicFlashAcousticStageConfig,
    }

    stages: list[StageConfig] = Field(
        default_factory=lambda: [
            EngineStageConfig(
                name="ace_music_ar",
                process="pipeline",
                factory_path=f"{PACKAGE}.engine_builder.create_ar_executor",
                gpu=0,
                next="ace_music_acoustic",
            ),
            AceMusicFlashAcousticStageConfig(
                name="ace_music_acoustic",
                process="pipeline",
                factory_path=f"{PACKAGE}.stages.create_acoustic_executor",
                factory=AceMusicFlashAcousticFactoryArgs(),
                gpu=0,
                terminal=True,
            ),
        ]
    )


EntryClass = AceMusicFlashPipelineConfig
