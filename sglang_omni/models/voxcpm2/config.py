# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for OpenBMB VoxCPM2."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import StageConfig
from sglang_omni.models.voxcpm_common.pipeline import VoxCPMPipelineBase, default_stages
from sglang_omni.platforms import current_platform


class VoxCPM2PipelineConfig(VoxCPMPipelineBase):
    architecture: ClassVar[str] = "voxcpm2"
    architecture_aliases: ClassVar[tuple[str, ...]] = (
        "VoxCPM2",
        "VoxCPM2ForConditionalGeneration",
        "VoxCPM2TalkerForConditionalGeneration",
    )
    stages: list[StageConfig] = Field(default_factory=lambda: default_stages("voxcpm2"))

    def resolved_env_defaults(self) -> dict[str, str]:
        if current_platform.is_npu():
            return {"PER_STREAM_QUEUE": "1", **self.env_defaults}
        else:
            return super().resolved_env_defaults()


EntryClass = VoxCPM2PipelineConfig
