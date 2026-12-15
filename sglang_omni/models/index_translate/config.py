# SPDX-License-Identifier: Apache-2.0
"""Pipeline configurations for the bilibili Index-Translate model family.

The family serves three released packages through one model package:
Index-Echo S2TT (speech to text), Index-Translate-Omni (text, audio and
image to text) and Index-Echo S2ST (speech to translated speech).
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field, model_validator

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.models.index_translate.constants import (
    DEFAULT_OMNI_CONTEXT_LENGTH,
    ECHO_ARCH,
    ECHO_ARCH_ALIASES,
    OMNI_PIPELINE_ARCH,
    OMNI_PIPELINE_ARCH_ALIASES,
    S2ST_ARCH,
    S2ST_ARCH_ALIASES,
)

PACKAGE = "sglang_omni.models.index_translate"
DEFAULT_OMNI_MAX_NEW_TOKENS = 256
DEFAULT_OMNI_RUNNING_REQUESTS = 2
PREPROCESSING_PROCESS = "preprocessing"
OMNI_GPU_PROCESS = "pipeline"
S2ST_STAGE = "s2st"


def echo_stages() -> list[StageConfig]:
    return [
        EngineStageConfig(
            name="asr",
            process="asr",
            factory_path=f"{PACKAGE}.echo.stages.create_index_echo_executor",
            factory=FactoryArgs(max_new_tokens=1024),
            engine=EngineArgs(
                max_running_requests=4,
                context_length=8192,
            ),
            gpu=0,
            terminal=True,
        )
    ]


def omni_preprocessing_stage() -> StageConfig:
    return StageConfig(
        name="preprocessing",
        process=PREPROCESSING_PROCESS,
        factory_path=f"{PACKAGE}.omni.stages.create_preprocessing_executor",
        factory=FactoryArgs(
            max_new_tokens=DEFAULT_OMNI_MAX_NEW_TOKENS,
            max_seq_len=DEFAULT_OMNI_CONTEXT_LENGTH,
        ),
        next=["image_encoder", "audio_encoder", "mm_aggregate"],
        route_fn=f"{PACKAGE}.omni.request_builders.resolve_preprocessing_next_stages",
        project_payload={
            "image_encoder": (
                f"{PACKAGE}.omni.request_builders."
                "project_preprocessing_to_image_encoder"
            ),
            "audio_encoder": (
                f"{PACKAGE}.omni.request_builders."
                "project_preprocessing_to_audio_encoder"
            ),
            "mm_aggregate": (
                f"{PACKAGE}.omni.request_builders."
                "project_preprocessing_to_mm_aggregate"
            ),
        },
    )


def omni_encoder_join_edges() -> dict[str, object]:
    return {
        "next": "mm_aggregate",
        "project_payload": {
            "mm_aggregate": (
                f"{PACKAGE}.omni.request_builders.project_encoder_to_mm_aggregate"
            ),
        },
    }


def omni_image_encoder_stage() -> StageConfig:
    return StageConfig(
        name="image_encoder",
        process=OMNI_GPU_PROCESS,
        factory_path=f"{PACKAGE}.omni.stages.create_image_encoder_executor",
        factory=FactoryArgs(dtype="float32"),
        gpu=0,
        **omni_encoder_join_edges(),
    )


def omni_audio_encoder_stage() -> StageConfig:
    return StageConfig(
        name="audio_encoder",
        process=OMNI_GPU_PROCESS,
        factory_path=f"{PACKAGE}.omni.stages.create_audio_encoder_executor",
        gpu=0,
        **omni_encoder_join_edges(),
    )


def omni_aggregate_stage() -> StageConfig:
    return StageConfig(
        name="mm_aggregate",
        process=OMNI_GPU_PROCESS,
        factory_path=f"{PACKAGE}.omni.stages.create_mm_aggregate_executor",
        gpu=0,
        wait_for=["preprocessing", "image_encoder", "audio_encoder"],
        wait_for_fn=(
            f"{PACKAGE}.omni.request_builders.resolve_mm_aggregate_wait_sources"
        ),
        merge_fn=f"{PACKAGE}.omni.merge.merge_for_thinker",
        next="thinker",
    )


def omni_thinker_stage() -> EngineStageConfig:
    return EngineStageConfig(
        name="thinker",
        process=OMNI_GPU_PROCESS,
        factory_path=f"{PACKAGE}.omni.stages.create_thinker_executor",
        factory=FactoryArgs(max_new_tokens=DEFAULT_OMNI_MAX_NEW_TOKENS),
        engine=EngineArgs(
            max_running_requests=DEFAULT_OMNI_RUNNING_REQUESTS,
            context_length=DEFAULT_OMNI_CONTEXT_LENGTH,
        ),
        gpu=0,
        terminal=True,
    )


def omni_stages() -> list[StageConfig]:
    return [
        omni_preprocessing_stage(),
        omni_image_encoder_stage(),
        omni_audio_encoder_stage(),
        omni_aggregate_stage(),
        omni_thinker_stage(),
    ]


def s2st_stages() -> list[StageConfig]:
    return [
        StageConfig(
            name=S2ST_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.s2st.stages.create_index_s2st_executor",
            factory=FactoryArgs(),
            gpu=0,
            terminal=True,
        )
    ]


class IndexEchoPipelineConfig(PipelineConfig):
    """Single AR stage: audio in, translated text out."""

    architecture: ClassVar[str] = ECHO_ARCH
    architecture_aliases: ClassVar[tuple[str, ...]] = ECHO_ARCH_ALIASES
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": EngineStageConfig,
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = Field(default_factory=echo_stages)

    def supports_audio_translation(self) -> bool:
        return True


class IndexOmniPipelineConfig(PipelineConfig):
    """Five-stage text-output Index-Translate-Omni pipeline."""

    architecture: ClassVar[str] = OMNI_PIPELINE_ARCH
    architecture_aliases: ClassVar[tuple[str, ...]] = OMNI_PIPELINE_ARCH_ALIASES
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig,
    }

    model_path: str
    entry_stage: str = "preprocessing"
    stages: list[StageConfig] = Field(default_factory=omni_stages)

    @model_validator(mode="after")
    def validate_context_length(self) -> "IndexOmniPipelineConfig":
        stages = {stage.name: stage for stage in self.stages}
        preprocessing = stages.get("preprocessing")
        thinker = stages.get("thinker")
        if preprocessing is None or thinker is None:
            return self
        else:
            pass
        max_seq_len = preprocessing.factory.max_seq_len
        context_length = (
            thinker.engine.context_length if thinker.engine is not None else None
        )
        if max_seq_len is None or context_length is None:
            raise ValueError(
                "Index-Omni needs both preprocessing.factory.max_seq_len and "
                "thinker.engine.context_length; set both to the same value."
            )
        else:
            pass
        if max_seq_len != context_length:
            raise ValueError(
                "Index-Omni preprocessing.factory.max_seq_len "
                f"({max_seq_len}) must equal thinker.engine.context_length "
                f"({context_length}); set both to the same value."
            )
        else:
            pass
        return self

    def supports_audio_translation(self) -> bool:
        return True


class IndexS2STPipelineConfig(PipelineConfig):
    """Single serialized stage: audio in, translated speech plus text out."""

    architecture: ClassVar[str] = S2ST_ARCH
    architecture_aliases: ClassVar[tuple[str, ...]] = S2ST_ARCH_ALIASES

    model_path: str
    entry_stage: str = S2ST_STAGE
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )
    stages: list[StageConfig] = Field(default_factory=s2st_stages)


EntryClass = IndexEchoPipelineConfig
EntryClasses = (
    IndexEchoPipelineConfig,
    IndexOmniPipelineConfig,
    IndexS2STPipelineConfig,
)
Variants = {
    "echo": IndexEchoPipelineConfig,
    "omni": IndexOmniPipelineConfig,
    "s2st": IndexS2STPipelineConfig,
}

__all__ = [
    "EntryClass",
    "EntryClasses",
    "IndexEchoPipelineConfig",
    "IndexOmniPipelineConfig",
    "IndexS2STPipelineConfig",
    "Variants",
]
