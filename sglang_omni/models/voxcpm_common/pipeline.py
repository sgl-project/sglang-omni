# SPDX-License-Identifier: Apache-2.0
"""Stage layout and serving capabilities shared by VoxCPM 1.x and 2."""

from typing import ClassVar, Literal

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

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
        EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm_tts_engine_executor",
            factory=FactoryArgs(variant=variant),
            gpu=0,
            terminal=True,
        ),
    ]


class VoxCPMPipelineBase(PipelineConfig):
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }
    requires_model_capabilities: ClassVar[bool] = True

    def model_post_init(self, context: object = None) -> None:
        if any(stage.tp_size != 1 for stage in self.stages):
            raise ValueError(
                "VoxCPM supports tp_size=1 only. For multi-GPU deployment, set "
                "processes.pipeline.num_replicas and processes.pipeline.replica_devices."
            )
        else:
            super().model_post_init(context)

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
