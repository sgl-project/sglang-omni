# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration of LLaVA-OneVision-2.5 chat."""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar

from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.llava_onevision2_5.constants import (
    ARCHITECTURE,
    DECODE_STAGE,
    DEFAULT_CONTEXT_LENGTH,
    PREPROCESSING_STAGE,
    THINKER_STAGE,
    VISION_ENCODER_STAGE,
    ResolvedInputLimit,
)
from sglang_omni.models.llava_onevision2_5.device_turn import DeviceTurns

PACKAGE = "sglang_omni.models.llava_onevision2_5"


class LlavaOnevision25PipelineConfig(PipelineConfig):
    """Text answers about text, images and videos, on one GPU and in one process."""

    architecture: ClassVar[str] = ARCHITECTURE
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig,
    }

    stages: list[StageConfig] = [
        StageConfig(
            name=PREPROCESSING_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_scheduler",
            factory=FactoryArgs(max_concurrency=4),
            next=[VISION_ENCODER_STAGE, THINKER_STAGE],
            route_fn=f"{PACKAGE}.payloads.stage_after_preprocessing",
        ),
        # note (Yanchuan): stages start in this order, so the KV pool is sized from the memory the vision weights leave.
        StageConfig(
            name=VISION_ENCODER_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_vision_scheduler",
            factory=FactoryArgs(dtype="bfloat16", max_batch_size=16),
            gpu=0,
            next=THINKER_STAGE,
        ),
        EngineStageConfig(
            name=THINKER_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_thinker_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            next=DECODE_STAGE,
            stream_to=[DECODE_STAGE],
        ),
        StageConfig(
            name=DECODE_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_decode_scheduler",
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    @cached_property
    def resolved_input_limit(self) -> ResolvedInputLimit:
        """What the engine and the preprocessing of this pipeline share. The arguments of all stages of a process are sent to it together, so both receive the same object."""
        return ResolvedInputLimit()

    @cached_property
    def device_turns(self) -> DeviceTurns:
        """Where the vision encoder and the engine find each other if they run on the same device. It reaches both stages the same way."""
        return DeviceTurns()

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> dict[str, int | ResolvedInputLimit | DeviceTurns]:
        if stage_name == PREPROCESSING_STAGE:
            # note (Yanchuan): preprocessing refuses what the engine could not hold, so both follow the engine's settings. The engine lowers the limit once more if its pool comes out smaller for lack of memory.
            settings = (
                self.stage_named(THINKER_STAGE).engine or EngineArgs()
            ).overrides()
            context_length = settings.get("context_length") or DEFAULT_CONTEXT_LENGTH
            pool_token_count = settings.get("max_total_tokens") or context_length
            return {
                "context_length": min(context_length, pool_token_count),
                "resolved_input_limit": self.resolved_input_limit,
            }
        elif stage_name == VISION_ENCODER_STAGE:
            return {"device_turns": self.device_turns}
        elif stage_name == THINKER_STAGE:
            return {
                "resolved_input_limit": self.resolved_input_limit,
                "device_turns": self.device_turns,
            }
        else:
            return {}


EntryClass = LlavaOnevision25PipelineConfig
