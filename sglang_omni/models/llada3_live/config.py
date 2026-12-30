# SPDX-License-Identifier: Apache-2.0
"""LLaDA3.0-Live full-duplex pipeline settings."""

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint

PACKAGE = "sglang_omni.models.llada3_live"
ARCHITECTURE = "LLaDA3LiveForConditionalGeneration"
THINKER_STAGE = "thinker"
TALKER_STAGE = "talker"
# The reference session's cache capacity: about 47 tokens per second of a silent call.
CONTEXT_LENGTH = 32_768
INPUT_SAMPLE_RATE_HZ = 16_000
OUTPUT_SAMPLE_RATE_HZ = 24_000
NATIVE_UNIT_MILLISECONDS = 400
UNIT_SAMPLES = INPUT_SAMPLE_RATE_HZ * NATIVE_UNIT_MILLISECONDS // 1000
# The Talker captures its opening graphs for up to eight streams at once.
MAX_SESSIONS = 8
# The tool a delegation tag names in the release's protocol: the client runs the goal as a background task.
DELEGATION_FUNCTION = "start_task"
# {"state": str, "text": str, "attributes": [str], "turn_eos": bool, "delegation_started": bool, "delegations": [str]}; the Thinker's decision for one input chunk
DECISION_FORMAT = "llada3_live_decision"


def component_directory(model_path: str, component: str) -> Path:
    """The directory the release's root config names for its thinker, talker or router."""
    root = Path(resolve_checkpoint(model_path))
    component_paths = json.loads((root / "config.json").read_text()).get(
        "component_paths"
    )
    if component_paths is None:
        raise ValueError(
            f"{model_path} is not the LLaDA3.0-Live release root: its config.json names no component_paths"
        )
    else:
        return root / component_paths[component]


def stages() -> list[StageConfig]:
    return [
        EngineStageConfig(
            name=THINKER_STAGE,
            process=THINKER_STAGE,
            gpu=0,
            factory_path=f"{PACKAGE}.engine.create_thinker_executor",
            factory=FactoryArgs(dtype="bfloat16"),
            next=TALKER_STAGE,
        ),
        StageConfig(
            name=TALKER_STAGE,
            process=TALKER_STAGE,
            gpu=1,
            # Note (Junnan Li): The Talker's session and batching threads compute on whichever device is current, so its process must see this stage's GPU alone.
            allow_child_processes=True,
            factory_path=f"{PACKAGE}.speech.create_talker_executor",
            terminal=True,
        ),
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
    max_sessions: int = Field(default=MAX_SESSIONS, ge=1, le=MAX_SESSIONS)
    # The release's gateway keeps the reply audio a client has not confirmed playing within 400 ms.
    max_output_lead_ms: float = Field(default=400, gt=0)
    system_prompt_date: date | None = None
    "The Beijing date each call's system prompt states; unset, the day the call opens."

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        if stage_name == THINKER_STAGE:
            return {
                "max_sessions": self.max_sessions,
                "system_prompt_date": self.system_prompt_date,
            }
        else:
            return {
                "max_sessions": self.max_sessions,
                "max_output_lead_ms": self.max_output_lead_ms,
            }


EntryClass = LLaDA3LivePipelineConfig
Variants = {"session": LLaDA3LivePipelineConfig}
