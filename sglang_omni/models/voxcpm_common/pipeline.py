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
# One second of reference audio is 6.25 KiB of latents on every checkpoint, so this holds about 2.9 hours.
REFERENCE_CACHE_MAX_BYTES = 64 * 1024 * 1024
# The limit uploaded voices already have. Encoding takes GPU memory in proportion to the reference length.
MAX_REFERENCE_AUDIO_SECONDS = 30.0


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
            factory=FactoryArgs(
                variant=variant,
                reference_cache_max_bytes=REFERENCE_CACHE_MAX_BYTES,
                max_reference_audio_seconds=MAX_REFERENCE_AUDIO_SECONDS,
            ),
            gpu=0,
            terminal=True,
        ),
    ]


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
