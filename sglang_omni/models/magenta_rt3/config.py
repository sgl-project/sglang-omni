# SPDX-License-Identifier: Apache-2.0
"""The Magenta RealTime 3 pipelines on one GPU.

The default pipeline accompanies a whole recording; the session variant
accompanies live audio over /v1/realtime.
"""

from collections.abc import Mapping
from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import (
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.utils.hf import MAGENTA_RT3_ARCHITECTURE

MODEL_STAGES_PREFIX = "sglang_omni.models.magenta_rt3.stages"
PREPROCESSING_STAGE = "preprocessing"
GENERATE_STAGE = "generate"
INGEST_STAGE = "ingest"
SESSION_GENERATE_STAGE = "mrt3"
# Note (Junnan Li): One 40 ms frame per realtime unit: a longer unit only adds input latency against the model's 5-frame live budget unless the per-unit stage hops dominate, which the capacity run did not show.
FRAMES_PER_UNIT = 1
# Note (Junnan Li): The most streams one H100 keeps with unit round trip p99 under one 40 ms frame and no input backlog on this serving layout.
MAX_STREAMS = 4


class MagentaRT3GenerateFactoryArgs(FactoryArgs):
    """Requests stepped together, frame by frame, on one stream row each."""

    max_batch_size: int = Field(default=MAX_STREAMS, ge=1)


class MagentaRT3GenerateStageConfig(StageConfig):
    factory: MagentaRT3GenerateFactoryArgs = Field(
        default_factory=MagentaRT3GenerateFactoryArgs
    )


def magenta_rt3_stages_factory() -> list[StageConfig]:
    return [
        StageConfig(
            name=PREPROCESSING_STAGE,
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_preprocessing_executor",
            gpu=0,
            next=GENERATE_STAGE,
        ),
        MagentaRT3GenerateStageConfig(
            name=GENERATE_STAGE,
            process=GENERATE_STAGE,
            factory_path=f"{MODEL_STAGES_PREFIX}.create_generate_executor",
            gpu=0,
            terminal=True,
        ),
    ]


def magenta_rt3_session_stages_factory() -> list[StageConfig]:
    return [
        StageConfig(
            name=INGEST_STAGE,
            process="pipeline",
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_ingest_executor",
            gpu=0,
            next=SESSION_GENERATE_STAGE,
        ),
        StageConfig(
            name=SESSION_GENERATE_STAGE,
            process=SESSION_GENERATE_STAGE,
            factory_path=f"{MODEL_STAGES_PREFIX}.create_session_generate_executor",
            gpu=0,
            terminal=True,
        ),
    ]


class MagentaRT3PipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = MAGENTA_RT3_ARCHITECTURE
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        GENERATE_STAGE: MagentaRT3GenerateStageConfig
    }

    model_path: str
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )
    stages: list[StageConfig] = Field(default_factory=magenta_rt3_stages_factory)


class MagentaRT3SessionPipelineConfig(MagentaRT3PipelineConfig):
    realtime_deployment_factory: ClassVar[str | None] = (
        "sglang_omni.models.magenta_rt3.realtime.create_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {}

    max_sessions: int = Field(default=MAX_STREAMS, ge=1)
    stages: list[StageConfig] = Field(
        default_factory=magenta_rt3_session_stages_factory
    )

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        return {"max_open_sessions": self.max_sessions}


EntryClass = MagentaRT3PipelineConfig

Variants = {
    "offline": MagentaRT3PipelineConfig,
    "session": MagentaRT3SessionPipelineConfig,
}
