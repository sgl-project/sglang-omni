# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for OpenBMB VoxCPM 1.x."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import StageConfig
from sglang_omni.models.voxcpm_common.pipeline import VoxCPMPipelineBase, default_stages


class VoxCPMPipelineConfig(VoxCPMPipelineBase):
    architecture: ClassVar[str] = "voxcpm"
    architecture_aliases: ClassVar[tuple[str, ...]] = (
        "VoxCPM",
        "VoxCPM1",
        "VoxCPMForConditionalGeneration",
        "VoxCPM1ForConditionalGeneration",
    )
    stages: list[StageConfig] = Field(default_factory=lambda: default_stages("voxcpm"))


EntryClass = VoxCPMPipelineConfig
