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
from sglang_omni.models.index_translate import ASR_WINDOW_SECONDS, AUDIO_LIMIT_SECONDS

PACKAGE = "sglang_omni.models.index_translate.stages"


class IndexTranslatePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "IndexTranslateOmni"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = float(AUDIO_LIMIT_SECONDS)
    min_tail_s: ClassVar[float] = 1.0
    split_search_window_s: ClassVar[float] = 12.0
    audio_chunking: AudioChunkingConfig = AudioChunkingConfig(
        max_audio_clip_s=ASR_WINDOW_SECONDS,
        max_total_audio_s=AUDIO_LIMIT_SECONDS,
        max_concurrent_chunks=2,
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "translate": EngineStageConfig
    }

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        return frozenset({("translate", "text")})

    stages: list[StageConfig] = [
        EngineStageConfig(
            name="translate",
            process="translate",
            factory_path=f"{PACKAGE}.create_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(
                max_running_requests=16,
                context_length=8192,
                # Admission reserves each request's output limit, so the pool
                # holds a full context for every running request.
                max_total_tokens=131072,
            ),
            gpu=0,
            next=["translate", "text"],
            route_fn=f"{PACKAGE}.next_stage",
            stream_to=["text"],
            stream_done_to_fn=f"{PACKAGE}.stream_done_targets",
        ),
        StageConfig(
            name="text",
            process="translate",
            factory_path=f"{PACKAGE}.create_text_output",
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def supports_audio_translation(self) -> bool:
        return True


EntryClass = IndexTranslatePipelineConfig
