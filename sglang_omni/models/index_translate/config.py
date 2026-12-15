# SPDX-License-Identifier: Apache-2.0
"""Index-Translate Omni and Index-Echo speech translation pipelines."""

from typing import ClassVar

from sglang_omni.config.schema import (
    AudioChunkingConfig,
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.index_translate import AUDIO_LIMIT_SECONDS


class IndexTranslatePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexTranslateOmni"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = float(AUDIO_LIMIT_SECONDS)
    audio_chunking: AudioChunkingConfig = AudioChunkingConfig(
        max_audio_clip_s=60,
        max_total_audio_s=AUDIO_LIMIT_SECONDS,
        max_concurrent_chunks=2,
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "translate": EngineStageConfig
    }
    stages: list[StageConfig] = [
        EngineStageConfig(
            name="translate",
            process="translate",
            factory_path="sglang_omni.models.index_translate.stages.create_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(
                max_running_requests=16,
                context_length=8192,
                max_total_tokens=32768,
            ),
            gpu=0,
            terminal=True,
        ),
    ]

    def supports_audio_translation(self) -> bool:
        return True


EntryClass = IndexTranslatePipelineConfig
