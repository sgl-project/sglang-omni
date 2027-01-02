# SPDX-License-Identifier: Apache-2.0
"""Two-stage full-duplex LLaDA3.0-Live pipeline."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint

PACKAGE = "sglang_omni.models.llada3_live"
SAMPLE_RATE_HZ = 16000
OUTPUT_RATE_HZ = 24000
BLOCK_MS = 400
SAMPLES_PER_BLOCK = SAMPLE_RATE_HZ * BLOCK_MS // 1000
CONTEXT_LENGTH = 32768
# note (buffett0323): An audio block prefills 17 to 19 tokens, so each size fits one more session's block. The last size also fits the default system prompt, and a longer prefill runs eagerly.
PREFILL_CUDA_GRAPH_TOKEN_COUNTS = tuple(range(20, 181, 20))
DECISION_FORMAT = "llada3_live_decision"
TOOL_NAME = "start_task"


def component_path(model_path: str, name: Literal["thinker", "talker"]) -> Path:
    root = Path(resolve_checkpoint(model_path))
    if root.name == "thinker" and (root.parent / "talker").is_dir():
        root = root.parent
    else:
        pass
    config = root / "config.json"
    paths = (
        json.loads(config.read_text()).get("component_paths", {})
        if config.is_file()
        else {}
    )
    relative = Path(paths.get(name, name))
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not (root / relative).is_dir()
    ):
        raise ValueError(
            f"Missing or invalid LLaDA3.0-Live {name} directory under {root}"
        )
    else:
        return root / relative


def stages() -> list[StageConfig]:
    return [
        EngineStageConfig(
            name="thinker",
            process="thinker",
            gpu=0,
            next="talker",
            factory_path=f"{PACKAGE}.engine.create_thinker",
            factory=FactoryArgs(dtype="bfloat16"),
        ),
        StageConfig(
            name="talker",
            process="talker",
            gpu=1,
            terminal=True,
            factory_path=f"{PACKAGE}.talker.stage.create_talker",
            allow_child_processes=True,
        ),
    ]


class LLaDA3LivePipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "LLaDA3LiveForConditionalGeneration"
    is_realtime_only: ClassVar[bool] = True
    realtime_deployment_factory: ClassVar[str] = f"{PACKAGE}.realtime.create_deployment"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig
    }
    stages: list[StageConfig] = Field(default_factory=stages)
    max_sessions: int = Field(default=8, ge=1, le=8)
    max_output_lead_ms: float = Field(default=400, ge=80)
    talker_compact_graphs: bool = False
    speaker: str = Field(default="llada_female", min_length=1)

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> Mapping[str, int | float | str | bool]:
        if stage_name == "talker":
            return dict(
                max_sessions=self.max_sessions,
                speaker=self.speaker,
                max_output_lead_ms=self.max_output_lead_ms,
                talker_compact_graphs=self.talker_compact_graphs,
            )
        else:
            return dict(max_sessions=self.max_sessions)


EntryClass = LLaDA3LivePipelineConfig
Variants = {"session": LLaDA3LivePipelineConfig}
