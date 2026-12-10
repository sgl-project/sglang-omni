# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Cohere ASR v2."""

from __future__ import annotations

from typing import ClassVar

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

PACKAGE = "sglang_omni.models.cohere_asr_v2"


class CohereAsrV2PipelineConfig(PipelineConfig):
    """Single-stage ASR pipeline for Cohere ASR v2 checkpoints."""

    architecture: ClassVar[str] = "CohereAsrV2ForConditionalGeneration"

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": EngineStageConfig,
    }

    @classmethod
    def mem_fraction_role_to_stage(cls) -> dict[str, str]:
        return {"asr": "asr"}

    @classmethod
    def generation_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"generation": "asr"}

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        EngineStageConfig(
            name="asr",
            process="asr",
            factory_path=f"{PACKAGE}.stages.create_sglang_cohere_asr_v2_executor",
            factory=FactoryArgs(
                max_running_requests=64,
                stream_emit_interval_s=0.05,
                enable_pre_lm_encoder=True,
                pre_lm_max_batch_size=8,
                pre_lm_max_batch_wait_ms=0.0,
                enable_encoder_cuda_graph=True,
            ),
            gpu=0,
            terminal=True,
        )
    ]


EntryClass = CohereAsrV2PipelineConfig
