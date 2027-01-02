# SPDX-License-Identifier: Apache-2.0
"""Stage layouts and serving capabilities of VoxCPM 1.x and 2."""

from typing import ClassVar, Literal

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.proto.request import StagePayload

MODEL_PACKAGE = "sglang_omni.models.voxcpm_common"


def route_preprocessing(request_id: str, output: StagePayload) -> str:
    """Send text-only requests straight to the engine; request_id follows the routing interface."""
    if output.data.get("reference_audio") is None:
        return "tts_engine"
    else:
        return "reference_encode"


def default_stages(variant: Literal["voxcpm", "voxcpm2"]) -> list[StageConfig]:
    stages = [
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
    if variant == "voxcpm2":
        preprocessing, tts_engine = stages
        preprocessing.next = ["reference_encode", "tts_engine"]
        preprocessing.route_fn = f"{MODEL_PACKAGE}.pipeline.route_preprocessing"
        reference_encode = StageConfig(
            name="reference_encode",
            process="pipeline",
            factory_path=f"{MODEL_PACKAGE}.stages.create_voxcpm2_reference_encode_executor",
            factory=FactoryArgs(max_concurrency=8),
            gpu=0,
            next="tts_engine",
        )
        return [preprocessing, reference_encode, tts_engine]
    else:
        return stages


class VoxCPMPipelineBase(PipelineConfig):
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "tts_engine": EngineStageConfig
    }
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
