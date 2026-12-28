# SPDX-License-Identifier: Apache-2.0
"""Pipeline configurations of LLaVA-OneVision-2.5: offline chat and streaming sessions."""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar, Literal

from pydantic import Field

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
AnswerHistory = Literal["shared", "recomputed"]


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


class LlavaOnevision25SessionPipelineConfig(PipelineConfig):
    """Streaming sessions: frames and questions go in while answers come out, on one GPU and in one process."""

    architecture: ClassVar[str] = ARCHITECTURE
    realtime_deployment_factory: ClassVar[str] = (
        f"{PACKAGE}.realtime.build_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig,
    }

    stages: list[StageConfig] = [
        StageConfig(
            name=PREPROCESSING_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.session_stages.create_session_preprocessing_scheduler",
            next=VISION_ENCODER_STAGE,
        ),
        # note (Yanchuan): stages start in this order, so the KV pool is sized from the memory the vision weights leave.
        StageConfig(
            name=VISION_ENCODER_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.session_stages.create_session_vision_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            next=THINKER_STAGE,
        ),
        # note (Yanchuan): an answer is written between two steps, and only the last stage of a session can send then, so this one turns its tokens into text itself.
        EngineStageConfig(
            name=THINKER_STAGE,
            process="pipeline",
            factory_path=f"{PACKAGE}.session_stages.create_session_thinker_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            gpu=0,
            terminal=True,
        ),
    ]
    max_sessions: int = Field(default=2, ge=1)
    "Sessions open at the same time; the engine must hold all of them at their largest."
    max_answers_per_session: int = Field(default=3, ge=1)
    "Answers one session writes at the same time; one more cancels the oldest."
    answer_max_tokens: int = Field(default=256, ge=1)
    "Longest answer; one that is cut off here reaches the client but not the history."
    answer_history: AnswerHistory = "shared"
    "Whether an answer reads the history of its session in place or computes it again."

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, int | str]:
        if stage_name == THINKER_STAGE:
            return {
                "max_sessions": self.max_sessions,
                "max_answers_per_session": self.max_answers_per_session,
                "answer_max_tokens": self.answer_max_tokens,
                "answer_history": self.answer_history,
            }
        else:
            return {}


EntryClass = LlavaOnevision25PipelineConfig
Variants = {
    "session": LlavaOnevision25SessionPipelineConfig,
    # note (Yanchuan): imported only when a launch file names it, so the cascade adds nothing to the imports of the other variants.
    "voice": "sglang_omni.models.llava_onevision2_5.voice_pipeline:LlavaOnevision25VoicePipelineConfig",
}
