# SPDX-License-Identifier: Apache-2.0
"""LLaDA3.0-Live full-duplex pipeline settings."""

from collections.abc import Mapping
from datetime import date
from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

PACKAGE = "sglang_omni.models.llada3_live"
ARCHITECTURE = "LLaDA3LiveForConditionalGeneration"
THINKER_STAGE = "thinker"
# The reference session's cache capacity: about 47 tokens per second of a silent call.
CONTEXT_LENGTH = 32_768
INPUT_SAMPLE_RATE_HZ = 16_000
OUTPUT_SAMPLE_RATE_HZ = 24_000
NATIVE_UNIT_MILLISECONDS = 400
# The tool a delegation tag names in the release's protocol: the client runs the goal as a background task.
DELEGATION_FUNCTION = "start_task"
# {"state": str, "text": str, "attributes": [str], "turn_eos": bool, "delegation_started": bool, "delegations": [str]}; the Thinker's decision for one input chunk
DECISION_FORMAT = "llada3_live_decision"


def stages() -> list[StageConfig]:
    return [
        EngineStageConfig(
            name=THINKER_STAGE,
            process=THINKER_STAGE,
            gpu=0,
            factory_path=f"{PACKAGE}.engine.create_thinker_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            terminal=True,
        )
    ]


class LLaDA3LivePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = ARCHITECTURE
    realtime_deployment_factory: ClassVar[str] = (
        f"{PACKAGE}.realtime.create_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig
    }

    stages: list[StageConfig] = Field(default_factory=stages)
    # The reference deployment serves eight synchronized calls.
    max_sessions: int = Field(default=8, ge=1)
    system_prompt_date: date | None = None
    "The Beijing date each call's system prompt states; unset, the day the call opens."

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        assert stage_name == THINKER_STAGE
        return {
            "max_sessions": self.max_sessions,
            "system_prompt_date": self.system_prompt_date,
        }


EntryClass = LLaDA3LivePipelineConfig
Variants = {"session": LLaDA3LivePipelineConfig}
