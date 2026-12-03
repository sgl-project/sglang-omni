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
    # The action question hears the last window_s of the user's side at every unit.
    window_s: float = Field(default=2.0, gt=0)
    # Evidence = decay * evidence + P(take the turn) at every unit while idle; the model speaks once it reaches bound.
    evidence_decay: float = Field(default=0.5, ge=0, lt=1)
    evidence_bound: float = Field(default=1.0, gt=0)
    # While idle the model judges only within listen_s of the user's voice: silence and noise alone never make it speak.
    listen_s: float = Field(default=3.0, gt=0)
    # After the user's voice, this long a silence makes the model answer even if it has not judged the turn finished; 0 turns it off.
    fallback_s: float = Field(default=2.0, ge=0)
    # What stops a reply that is playing: "model" asks the action question every unit while speaking; "energy" is the onset of the user's voice.
    barge_in: Literal["model", "energy"] = "model"
    stop_decay: float = Field(default=0.5, ge=0, lt=1)
    stop_bound: float = Field(default=1.2, gt=0)
    history_turns: int = Field(default=8, ge=0)
    # Audio the history keeps, the user's and the replies', so a reply's prompt fits the thinker's context
    history_seconds: float = Field(default=60.0, ge=0)
    assistant_audio: bool = True
    # Every session asks the thinker at each 200 ms unit while the user talks; three kept up in real time on a shared H100, eight did not.
    max_sessions: int = Field(default=3, ge=1)


@dataclass(kw_only=True)
class TurnEvidence:
    """The model's judgement, accumulated over units: that the user has finished, or that the user is talking over the reply."""

    decay: float
    bound: float
    value: float = 0.0

    def update(self, probability: float) -> bool:
        self.value = self.decay * self.value + probability
        return self.value >= self.bound

    def reset(self) -> None:
        self.value = 0.0
