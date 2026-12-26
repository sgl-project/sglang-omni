# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Parakeet TDT checkpoints."""

from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, PipelineConfig, StageConfig

MAX_AUDIO_DURATION_SECONDS = 30.0


class ParakeetTdtFactoryArgs(FactoryArgs):
    dtype: Literal["float32", "float16", "bfloat16"] | None = None
    quantization: Literal["none", "fp8", "nvfp4"] | None = None
    compile_feed_forward: bool = False
    max_audio_seconds: float = Field(default=MAX_AUDIO_DURATION_SECONDS, gt=0, le=120)
    leading_silence_seconds: float = Field(default=0.0, ge=0, le=5)


class ParakeetTdtStageConfig(StageConfig):
    factory: ParakeetTdtFactoryArgs = Field(default_factory=ParakeetTdtFactoryArgs)


class ParakeetTdtPipelineConfig(PipelineConfig):
    """Batched complete-file ASR with bounded encoder input lengths."""

    architecture: ClassVar[str] = "ParakeetForTDT"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = MAX_AUDIO_DURATION_SECONDS
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": ParakeetTdtStageConfig,
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        ParakeetTdtStageConfig(
            name="asr",
            process="asr",
            factory_path="sglang_omni.models.parakeet_tdt.stages.create_parakeet_tdt_executor",
            gpu=0,
            terminal=True,
        )
    ]


EntryClass = ParakeetTdtPipelineConfig
