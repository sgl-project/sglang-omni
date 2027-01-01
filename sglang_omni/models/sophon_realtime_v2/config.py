# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime v2 pipeline: one DuplexJev weight (27B, Qwen3.5 hybrid backbone) and its talker on one GPU, with native full duplex on /v1/realtime.

The checkpoint is a Sophon-Realtime package whose config.json names the architecture SophonRealtimeV2 and its thinker and talker subdirectories, as the released package does. Its stages are those of the Sophon-Realtime speech pipeline; /v1/realtime runs the v2 session on top of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from sglang_omni.models.sophon_realtime.config import SophonRealtimeSpeechPipelineConfig
from sglang_omni.models.sophon_realtime.routing import THINKER
from sglang_omni.models.sophon_realtime_v2.reply import ReplyOptions
from sglang_omni.models.sophon_realtime_v2.turn import TurnConfig

PACKAGE = "sglang_omni.models.sophon_realtime_v2"
ARCHITECTURE = "SophonRealtimeV2"


# Per-session engine options (session.sglang.engine): seconds, clamped into these ranges
ENGINE_RANGES = {
    "long_hold": (0.0, 2.0),
    "twait": (0.3, 90.0),
    "fallback": (0.5, 4.0),
    "vad_k": (1.5, 8.0),
}
ENGINE_FLAGS = ("fill_hist", "fill_once")
# Tools whose result is the answer (direct), and tools after whose call nothing more is said (silent: the client speaks for them)
TOOL_LISTS = ("direct_tools", "silent_tools")
MAX_LISTED_TOOLS = 16
ENGINE_OPTION_NAMES = (*ENGINE_RANGES, *ENGINE_FLAGS, *TOOL_LISTS)


def engine_options(
    values: object, previous: Mapping[str, object] | None = None
) -> dict[str, object]:
    """A session's engine options updated from the client's: unknown names and bad values are ignored, numbers are clamped."""
    options = dict(previous or {})
    if not isinstance(values, Mapping):
        return options
    else:
        pass
    for name, (low, high) in ENGINE_RANGES.items():
        value = values.get(name)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            options[name] = min(high, max(low, float(value)))
        else:
            pass
    for name in ENGINE_FLAGS:
        if isinstance(values.get(name), bool):
            options[name] = values[name]
        else:
            pass
    for key in TOOL_LISTS:
        names = values.get(key)
        if isinstance(names, list):
            options[key] = frozenset(
                name.strip()
                for name in names[:MAX_LISTED_TOOLS]
                if isinstance(name, str) and name.strip()
            )
        else:
            pass
    return options


class SophonV2Options(BaseModel):
    """How a v2 session takes turns and replies; --duplex.<field> on the command line. Seconds unless named otherwise."""

    model_config = ConfigDict(extra="forbid")

    language: str = "en"
    voice: str = "chelsie"
    # 3: the six-option turn question, which adds "only the conditions so far" and "talking to someone else"; needed by side_gate
    turn_question_version: int = Field(default=1, ge=1, le=3)
    # The language the turn question is asked in: the 27B is more decisive with "zh" whatever the conversation's language, as the released package asks it; "auto" follows the conversation
    turn_question_language: Literal["auto", "en", "zh"] = "zh"
    # Seconds of silence at which the turn question is asked, and the P(finished) that takes the turn at each
    turn_checks: list[float] = Field(
        default_factory=lambda: [0.2, 0.35, 0.5, 0.8, 1.3, 2.0]
    )
    turn_thresholds: list[float] = Field(
        default_factory=lambda: [0.7, 0.6, 0.5, 0.35, 0.25, 0.15]
    )
    # Silence after which the turn is taken whatever the model says
    fallback: float = Field(default=2.0, gt=0)
    # After an utterance of 6 s or more the first sound waits this long: a user who goes on withdraws the reply unheard. The released package waits 0.5 s; off here, since it made the first sound that much later and no answer better. A session's engine option long_hold overrides it
    long_hold: float = Field(default=0.0, ge=0, le=2.0)
    # The user's voice over a playing reply needed to stop it
    barge_ms: float = Field(default=450.0, ge=0)
    # The user going on within this long after the turn was taken merges the reply back into the utterance
    merge_t: float = Field(default=2.0, ge=0)
    # Backchannels and side talk neither stop a reply nor get answered (turn_question_version 3)
    side_gate: bool = False
    think_budget: int = Field(default=1600, gt=0)
    # Seconds the thought's prefill lets the turn question and the reply's first clause go first, so the reply speaks before the thought is read; 0 admits them together
    thought_yield: float = Field(default=0.6, ge=0)
    # A tool round thinks before it calls; off, the thinker writes the call at once
    tool_thinking: bool = False
    # Words the first clause needs before it ends at a clause mark: 2 lets a short acknowledgment ("On it.") be said at once
    first_min_words: int = Field(default=6, ge=1)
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
            tool_thinking=self.tool_thinking,
            first_min_words=self.first_min_words,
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

    def stage_factory_kwargs(self, stage_name: str):
        kwargs = super().stage_factory_kwargs(stage_name)
        if stage_name == THINKER:
            kwargs["thought_yield_s"] = self.duplex.thought_yield
        else:
            pass
        return kwargs


EntryClass = SophonRealtimeV2PipelineConfig
