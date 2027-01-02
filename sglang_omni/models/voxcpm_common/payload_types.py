# SPDX-License-Identifier: Apache-2.0
"""Wire state shared by VoxCPM generations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import torch

from sglang_omni.scheduling.pipeline_state import DeclarativeStateBase, wire

DEFAULT_V1_PREFIX_PATCHES = 3
DEFAULT_V2_PREFIX_PATCHES = 4


class ReferenceAudio(TypedDict, total=False):
    audio_path: str
    data: str
    media_type: str
    bytes: bytes


@dataclass
class VoxCPMState(DeclarativeStateBase):
    variant: str = wire("voxcpm", codec="str_or")
    target_text: str = wire("", emit="truthy", codec="str")
    reference_text: str | None = None
    reference_audio: ReferenceAudio | None = None
    reference_mode: str = wire("none", codec="str_or")
    generation_kwargs: dict[str, int | float] = wire(default_factory=dict, codec="dict")
    audio_waveform: torch.Tensor | None = wire(None, codec="typed_tensor")
    reference_latents: torch.Tensor | None = wire(None, codec="tensor_cpu")
    isolated_latents: torch.Tensor | None = wire(None, codec="tensor_cpu")
    # Filled from the loaded AudioVAE config by the terminal adapter.
    sample_rate: int = wire(0, codec="int_or")


__all__ = ["ReferenceAudio", "VoxCPMState"]
