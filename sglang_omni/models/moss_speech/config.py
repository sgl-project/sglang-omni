# SPDX-License-Identifier: Apache-2.0
"""Non-streaming MOSS-Speech pipeline with separate text and speech outputs."""

from typing import ClassVar

from pydantic import ConfigDict, Field

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

PACKAGE = "sglang_omni.models.moss_speech"


class MossSpeechCodecArgs(FactoryArgs):
    model_config = ConfigDict(extra="forbid")

    codec_path: str | None = None


class MossSpeechCodecStage(StageConfig):
    factory: MossSpeechCodecArgs = Field(default_factory=MossSpeechCodecArgs)


class MossSpeechPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "MossSpeechForCausalLM"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": MossSpeechCodecStage,
        "ar_engine": EngineStageConfig,
        "audio_vocoder": MossSpeechCodecStage,
    }
    entry_stage: str | None = "preprocessing"
    terminal_stages_fn: str | None = (
        f"{PACKAGE}.request_builders.resolve_terminal_stages"
    )
    stages: list[StageConfig] = [
        MossSpeechCodecStage(
            name="preprocessing",
            process="preprocessing",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            gpu=0,
            gpu_memory_fraction=0.08,
            next="ar_engine",
        ),
        EngineStageConfig(
            name="ar_engine",
            process="ar_engine",
            factory_path=f"{PACKAGE}.stages.create_ar_engine_executor",
            engine=EngineArgs(
                max_running_requests=4,
                max_queued_requests=20,
                disable_cuda_graph=False,
            ),
            gpu=0,
            gpu_memory_fraction=0.72,
            next=["text_decode", "audio_vocoder"],
            route_fn=f"{PACKAGE}.request_builders.resolve_reply_stages",
        ),
        StageConfig(
            name="text_decode",
            process="preprocessing",
            factory_path=f"{PACKAGE}.stages.create_text_decode_executor",
            terminal=True,
        ),
        MossSpeechCodecStage(
            name="audio_vocoder",
            process="audio_vocoder",
            factory_path=f"{PACKAGE}.stages.create_audio_vocoder_executor",
            gpu=0,
            gpu_memory_fraction=0.20,
            terminal=True,
        ),
    ]


EntryClass = MossSpeechPipelineConfig
