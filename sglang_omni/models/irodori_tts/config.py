# SPDX-License-Identifier: Apache-2.0
"""Two colocated stages for whole-utterance synthesis."""

import math
from decimal import Decimal
from typing import Annotated, ClassVar

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from sglang_omni.config.schema import FactoryArgs, PipelineConfig, StageConfig
from sglang_omni.models.irodori_tts.checkpoint import (
    ARCHITECTURE,
    HOP_LENGTH_SAMPLES,
    SAMPLE_RATE_HZ,
)
from sglang_omni.platforms import current_platform

PACKAGE: str = "sglang_omni.models.irodori_tts"
DEFAULT_CODEC_PATH: str = (
    "Aratako/Semantic-DACVAE-Japanese-32dim@47376ee24834d7a05a48ebabfe3cde29b3c5e214"
)
MAX_SEED_EXCLUSIVE: int = 2**64
FLOAT32_MAX: float = float(np.finfo(np.float32).max)
GuidanceScale = Annotated[float, Field(ge=-FLOAT32_MAX, le=FLOAT32_MAX)]
PositiveFloat32 = Annotated[PositiveFloat, Field(le=FLOAT32_MAX)]


def duration_frame_bounds(min_seconds: float, max_seconds: float) -> tuple[int, int]:
    # note (goldenfox2025): Binary rounding can move an exact frame boundary past the ceiling or floor.
    frames_per_second = Decimal(SAMPLE_RATE_HZ) / HOP_LENGTH_SAMPLES
    return (
        max(1, math.ceil(Decimal(str(min_seconds)) * frames_per_second)),
        math.floor(Decimal(str(max_seconds)) * frames_per_second),
    )


class SamplingOptions(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    seconds: PositiveFloat32 | None = None
    duration_scale: PositiveFloat32 = 1.0
    trim_tail: bool = True
    num_steps: PositiveInt | None = None
    cfg_scale_text: GuidanceScale = 3.0
    cfg_scale_speaker: GuidanceScale = 5.0
    cfg_scale_caption: GuidanceScale = 3.0

    def validate_step_budget(self, max_num_steps: int) -> None:
        if self.num_steps is not None and self.num_steps > max_num_steps:
            raise ValueError(
                f"Irodori-TTS request: num_steps must be at most {max_num_steps}"
            )
        else:
            pass


class StageOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation: SamplingOptions = Field(default_factory=SamplingOptions)


class GenerationFactoryArgs(FactoryArgs):
    codec_path: str = DEFAULT_CODEC_PATH
    max_num_steps: PositiveInt = 200
    min_seconds: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    max_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    max_reference_seconds: float = Field(default=120.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_duration_window(self) -> "GenerationFactoryArgs":
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds must be at least min_seconds")
        else:
            pass
        min_frame_count, max_frame_count = duration_frame_bounds(
            self.min_seconds, self.max_seconds
        )
        if max_frame_count < min_frame_count:
            raise ValueError(
                "duration window must contain at least one 40 ms codec frame"
            )
        else:
            return self


class GenerationStage(StageConfig):
    factory: GenerationFactoryArgs = Field(default_factory=GenerationFactoryArgs)


class IrodoriTTSPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = ARCHITECTURE
    requires_model_capabilities: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str] = (
        f"{PACKAGE}.validation.SpeechValidator"
    )
    supported_speech_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "input",
            "instructions",
            "model",
            "voice",
            "seed",
            "speed",
            "response_format",
            "sample_rate",
            "stage_params",
            "ref_audio",
            "references",
            "stream",
            "stream_format",
        }
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "generation": GenerationStage
    }
    stages: list[StageConfig] = [
        StageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.preprocessing",
            next="generation",
        ),
        GenerationStage(
            name="generation",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.generation",
            factory=GenerationFactoryArgs(device=current_platform.device_type),
            gpu=0,
            terminal=True,
        ),
    ]

    @property
    def max_speech_generation_steps(self) -> int:
        generation = self.stage_named("generation")
        assert isinstance(generation, GenerationStage)
        return generation.factory.max_num_steps


EntryClass = IrodoriTTSPipelineConfig
