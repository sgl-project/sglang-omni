# SPDX-License-Identifier: Apache-2.0
"""Single-device VibeVoice ASR pipeline."""

from typing import ClassVar

from sglang_omni.config import EngineStageConfig, PipelineConfig, StageConfig


class VibeVoiceAsrPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "VibeVoiceAsrForConditionalGeneration"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": EngineStageConfig,
    }
    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        EngineStageConfig(
            name="asr",
            process="asr",
            factory_path="sglang_omni.models.vibevoice_asr.stages.create_executor",
            gpu=0,
            terminal=True,
        )
    ]

    @classmethod
    def mem_fraction_role_to_stage(cls) -> dict[str, str]:
        return {"asr": "asr"}

    @classmethod
    def generation_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"generation": "asr"}


EntryClass = VibeVoiceAsrPipelineConfig
