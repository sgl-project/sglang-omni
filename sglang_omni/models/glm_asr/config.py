# SPDX-License-Identifier: Apache-2.0
"""Single-stage GLM-ASR file transcription."""

from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

# Keep each scheduler request within one encoder window.
ENCODER_WINDOW_SECONDS = 30.0
DEFAULT_MAX_RUNNING_REQUESTS = 16


class GlmAsrFactoryArgs(FactoryArgs):
    stream_emit_interval_s: float = Field(default=0.05, ge=0, allow_inf_nan=False)


class GlmAsrStageConfig(EngineStageConfig):
    factory: GlmAsrFactoryArgs = Field(default_factory=GlmAsrFactoryArgs)


class GlmAsrPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "GlmAsrForConditionalGeneration"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = ENCODER_WINDOW_SECONDS
    # One audio token covers eight 10 ms mel frames.
    min_tail_s: ClassVar[float] = 0.08
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": GlmAsrStageConfig
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        GlmAsrStageConfig(
            name="asr",
            process="asr",
            factory_path="sglang_omni.models.glm_asr.stages.create_glm_asr_executor",
            factory=GlmAsrFactoryArgs(max_new_tokens=512, request_build_max_workers=1),
            engine=EngineArgs(max_running_requests=DEFAULT_MAX_RUNNING_REQUESTS),
            gpu=0,
            terminal=True,
        )
    ]


EntryClass = GlmAsrPipelineConfig
