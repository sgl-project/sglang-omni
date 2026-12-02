# SPDX-License-Identifier: Apache-2.0
"""Options of full-duplex Sophon-Realtime sessions and the model's accumulated judgement of a finished turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

UNIT_MS = 200


class SophonDuplexOptions(BaseModel):
    """How a full-duplex session listens, decides to speak and remembers; --duplex.<field> on the command line."""

    model_config = ConfigDict(extra="forbid")

    language: str = "zh"
    voice: str = ""
    system_prompt: str = ""
    max_tokens: int = Field(default=120, gt=0)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
    # The turn question hears the last window_s of the user's audio at every unit.
    window_s: float = Field(default=2.0, gt=0)
    # Evidence = decay * evidence + P(finished) at every unit; the model speaks once it reaches bound.
    evidence_decay: float = Field(default=0.8, ge=0, lt=1)
    evidence_bound: float = Field(default=2.0, gt=0)
    # What stops a reply that is playing; "energy" is the onset of the user's voice.
    barge_in: Literal["energy"] = "energy"
    history_turns: int = Field(default=8, ge=0)
    # Audio the history keeps, the user's and the replies', so a reply's prompt fits the thinker's context
    history_seconds: float = Field(default=60.0, ge=0)
    assistant_audio: bool = True
    max_sessions: int = Field(default=8, ge=1)


@dataclass(kw_only=True)
class TurnEvidence:
    """The model's judgement that the user has finished, accumulated over units."""

    decay: float
    bound: float
    value: float = 0.0

    def update(self, p_finished: float) -> bool:
        self.value = self.decay * self.value + p_finished
        return self.value >= self.bound

    def reset(self) -> None:
        self.value = 0.0
