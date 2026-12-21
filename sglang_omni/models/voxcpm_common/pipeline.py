# SPDX-License-Identifier: Apache-2.0
"""Stage layout and serving capabilities shared by VoxCPM 1.x and 2."""

from typing import ClassVar, Literal

from sglang_omni.config import PipelineConfig, StageConfig
from sglang_omni.config.schema import FactoryArgs

MODEL_PACKAGE = "sglang_omni.models.voxcpm_common"


def default_stages(variant: Literal["voxcpm", "voxcpm2"]) -> list[StageConfig]:
    return [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_preprocessing_executor",
            factory=FactoryArgs(variant=variant),
            next="tts_engine",
        ),
        StageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_tts_engine_executor",
            factory=FactoryArgs(variant=variant),
            gpu=0,
            terminal=True,
        ),
    ]


class VoxCPMPipelineBase(PipelineConfig):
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

    def supports_uploaded_voice_references(self) -> bool:
        return True
