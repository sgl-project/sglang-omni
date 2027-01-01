# SPDX-License-Identifier: Apache-2.0
"""The state one PersonaPlex request carries from stage to stage."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang_omni.scheduling.pipeline_state import DeclarativeStateBase, wire

# What the session's stages send each other when each is a Session node of its own.
UNIT_FORMAT = "personaplex_unit"
INPUT_END_FORMAT = "personaplex_input_end"


@dataclass
class PersonaPlexState(DeclarativeStateBase):
    waveform: torch.Tensor | None = wire(None, codec="typed_tensor")
    num_samples: int = wire(0, codec="int")
    moshi: bool = wire(False, codec="bool")
    silences_agent: bool = wire(False, codec="bool")
    text_prompt_ids: list[int] = wire(default_factory=list, codec="list")
    voice_waveform: torch.Tensor | None = wire(None, codec="typed_tensor")
    voice_embeddings: torch.Tensor | None = wire(None, codec="typed_tensor")
    voice_tail_codes: torch.Tensor | None = wire(None, codec="typed_tensor")
    voice_frames: int = wire(0, codec="int")
    user_codes: torch.Tensor | None = wire(None, codec="typed_tensor")
    voice_codes: torch.Tensor | None = wire(None, codec="typed_tensor")
    text_ids: list[int] = wire(default_factory=list, codec="list")
    text: str = wire("", codec="str")
    codes: torch.Tensor | None = wire(None, codec="typed_tensor")
