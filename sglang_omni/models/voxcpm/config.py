# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for OpenBMB VoxCPM 1.x."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import PipelineConfig, StageConfig
from sglang_omni.config.schema import FactoryArgs

MODEL_PACKAGE = "sglang_omni.models.voxcpm_common"


def default_stages() -> list[StageConfig]:
    return [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_preprocessing_executor",
            factory=FactoryArgs(variant="voxcpm"),
            next="tts_engine",
        ),
        StageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_tts_engine_executor",
            factory=FactoryArgs(variant="voxcpm"),
            gpu=0,
            terminal=True,
        ),
    ]


class VoxCPMPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "voxcpm"
    architecture_aliases: ClassVar[tuple[str, ...]] = (
        "VoxCPM",
        "VoxCPM1",
        "VoxCPMForConditionalGeneration",
        "VoxCPM1ForConditionalGeneration",
    )
    requires_model_capabilities: ClassVar[bool] = True

    @classmethod
    def mem_fraction_role_to_stage(cls) -> dict[str, str]:
        return {"talker": "tts_engine"}

    @classmethod
    def talker_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"talker": "tts_engine"}

    @classmethod
    def generation_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"generation": "tts_engine"}

    model_path: str
    stages: list[StageConfig] = Field(default_factory=default_stages)

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = VoxCPMPipelineConfig
