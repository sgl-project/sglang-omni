# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Chatterbox: preprocessing -> tts_engine -> vocoder."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.chatterbox.hf_config import ARCHITECTURE, SUPPORTED_LANGUAGES

PACKAGE = "sglang_omni.models.chatterbox"
MAX_REQUEST_CHARACTERS = 4_096
ModelDtype = Literal["float32", "float16", "bfloat16"]


class ChatterboxPreprocessingFactoryArgs(FactoryArgs):
    """Text normalization, tokenization and the reference encoders (VoiceEncoder, S3Tokenizer, S3Gen reference embedding)."""

    # note: the upstream Chatterbox checkpoints are float32; the reference encoders
    # keep float32 so speaker embeddings match upstream bit for bit.
    dtype: ModelDtype = "float32"
    max_concurrency: int = Field(default=1, ge=1)


class ChatterboxPreprocessingStageConfig(StageConfig):
    factory: ChatterboxPreprocessingFactoryArgs = Field(
        default_factory=ChatterboxPreprocessingFactoryArgs
    )
    # note: the multilingual tokenizer probes the Hub for the Cangjie table on
    # every construction; a serving checkpoint carries the file, so the stage
    # runs offline and stages.ensure_cangjie_mapping backfills from the checkpoint.
    env: dict[str, str] = Field(default_factory=lambda: {"HF_HUB_OFFLINE": "1"})


class ChatterboxEngineFactoryArgs(FactoryArgs):
    """The T3 speech-token engine shares one KV pool across CFG pairs."""

    # note: the backbone trains in bfloat16-scale precision and the head computes
    # float32 logits, so bfloat16 decode matches upstream quality while running
    # about twice as fast on consumer cards.
    dtype: ModelDtype = "bfloat16"
    max_running_requests: int = Field(default=4, ge=1)


class ChatterboxEngineStageConfig(EngineStageConfig):
    factory: ChatterboxEngineFactoryArgs = Field(
        default_factory=ChatterboxEngineFactoryArgs
    )


class ChatterboxVocoderFactoryArgs(FactoryArgs):
    """S3Gen flow-matching and HiFT-GAN precision."""

    # note: the upstream vocoder runs float32 and the flow solver is sensitive to
    # rounding across its ten Euler steps, so float32 stays the default.
    dtype: ModelDtype = "float32"
    max_concurrency: int = Field(default=1, ge=1)


class ChatterboxVocoderStageConfig(StageConfig):
    factory: ChatterboxVocoderFactoryArgs = Field(
        default_factory=ChatterboxVocoderFactoryArgs
    )


class ChatterboxPipelineConfig(PipelineConfig):
    """Zero-shot voice cloning in 23 languages; reference audio is optional and falls back to the packaged default voice."""

    architecture: ClassVar[str] = ARCHITECTURE
    required_speech_reference_count: ClassVar[int | None] = None
    speech_reference_text_required: ClassVar[bool] = False
    speech_request_validator_factory: ClassVar[str | None] = (
        f"{PACKAGE}.request_builders.ChatterboxSpeechRequestValidator"
    )
    # note: the shared HTTP validator only accepts SUPPORTED_TTS_LANGUAGES; this
    # override lets the upstream display names and the two-letter codes reach
    # the request parser, which maps them onto the per-language voice packs.
    additional_speech_languages: ClassVar[frozenset[str]] = frozenset(
        SUPPORTED_LANGUAGES
    ) | frozenset(SUPPORTED_LANGUAGES.values())
    max_speech_input_chars: ClassVar[int] = MAX_REQUEST_CHARACTERS
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": ChatterboxPreprocessingStageConfig,
        "tts_engine": ChatterboxEngineStageConfig,
        "vocoder": ChatterboxVocoderStageConfig,
    }

    model_path: str
    # note: the first PR is non-streaming, so the stages pass whole payloads.
    stages: list[StageConfig] = [
        ChatterboxPreprocessingStageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            gpu=0,
            next="tts_engine",
        ),
        ChatterboxEngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_tts_engine_executor",
            gpu=0,
            next="vocoder",
        ),
        ChatterboxVocoderStageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_vocoder_executor",
            gpu=0,
            terminal=True,
        ),
    ]

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = ChatterboxPipelineConfig
