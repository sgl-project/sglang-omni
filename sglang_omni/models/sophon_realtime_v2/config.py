# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime v2 pipeline: one DuplexJev weight (27B, Qwen3.5 hybrid backbone) and its talker on one GPU, with native full duplex on /v1/realtime.

The checkpoint is a Sophon-Realtime package whose config.json names the architecture SophonRealtimeV2ForConditionalGeneration and its thinker, talker and voices subdirectories. Its stages are those of the Sophon-Realtime speech pipeline; /v1/realtime runs the v2 session on top of them.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from sglang_omni.models.sophon_realtime.config import SophonRealtimeSpeechPipelineConfig
from sglang_omni.models.sophon_realtime_v2.reply import ReplyOptions
from sglang_omni.models.sophon_realtime_v2.turn import TurnConfig

PACKAGE = "sglang_omni.models.sophon_realtime_v2"
ARCHITECTURE = "SophonRealtimeV2ForConditionalGeneration"


class SophonV2Options(BaseModel):
    """How a v2 session takes turns and replies; --duplex.<field> on the command line. Seconds unless named otherwise."""

    model_config = ConfigDict(extra="forbid")

    language: str = "en"
    voice: str = "chelsie"
    # 3: the six-option turn question, which adds "only the conditions so far" and "talking to someone else"; needed by side_gate
    turn_question_version: int = Field(default=1, ge=1, le=3)
    # Seconds of silence at which the turn question is asked, and the P(finished) that takes the turn at each
    turn_checks: list[float] = Field(
        default_factory=lambda: [0.2, 0.35, 0.5, 0.8, 1.3, 2.0]
    )
    turn_thresholds: list[float] = Field(
        default_factory=lambda: [0.8, 0.7, 0.55, 0.4, 0.3, 0.2]
    )
    # Silence after which the turn is taken whatever the model says
    fallback: float = Field(default=1.4, gt=0)
    # The user's voice over a playing reply needed to stop it
    barge_ms: float = Field(default=450.0, ge=0)
    # The user going on within this long after the turn was taken merges the reply back into the utterance
    merge_t: float = Field(default=2.0, ge=0)
    # Backchannels and side talk neither stop a reply nor get answered (turn_question_version 3)
    side_gate: bool = False
    think_budget: int = Field(default=1600, gt=0)
    lead: float = Field(default=1.2, gt=0)
    hold_max: float = Field(default=3.0, ge=0)
    end_max: float = Field(default=8.0, ge=0)
    max_sessions: int = Field(default=8, ge=1)
    # The functions a client may declare as tools; the thinker calls them and the client answers
    tool_names: list[str] = Field(default_factory=lambda: ["delegate"])

    def turn_config(self) -> TurnConfig:
        return TurnConfig(
            checks=list(self.turn_checks),
            thresholds=list(self.turn_thresholds),
            fallback=self.fallback,
            barge_ms=self.barge_ms,
            merge_t=self.merge_t,
            side_gate=self.side_gate and self.turn_question_version == 3,
        )

    def reply_options(self) -> ReplyOptions:
        return ReplyOptions(
            think_budget=self.think_budget,
            lead=self.lead,
            hold_max=self.hold_max,
            end_max=self.end_max,
        )


class SophonRealtimeV2PipelineConfig(SophonRealtimeSpeechPipelineConfig):
    """Speech in, reply text and speech out on the v2 weight; with --enable-realtime, native full duplex on /v1/realtime."""

    architecture: ClassVar[str] = ARCHITECTURE
    realtime_deployment_factory: ClassVar[str | None] = (
        f"{PACKAGE}.deployment.build_realtime_deployment"
    )
    duplex: SophonV2Options = Field(default_factory=SophonV2Options)


EntryClass = SophonRealtimeV2PipelineConfig
