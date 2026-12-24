# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for OpenBMB VoxCPM 1.x."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import StageConfig
from sglang_omni.models.voxcpm_common.pipeline import VoxCPMPipelineBase, default_stages
from sglang_omni.platforms import current_platform
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.server_warmup import WARMUP_MAX_TOKENS


class VoxCPMPipelineConfig(VoxCPMPipelineBase):
    architecture: ClassVar[str] = "voxcpm"
    architecture_aliases: ClassVar[tuple[str, ...]] = (
        "VoxCPM",
        "VoxCPM1",
        "VoxCPMForConditionalGeneration",
        "VoxCPM1ForConditionalGeneration",
    )
    # XPU loads kernel images and builds AudioVAE kernels for each streaming window width on first use.
    server_warmup_request_factory: ClassVar[str | None] = (
        "sglang_omni.models.voxcpm.config.build_server_warmup_request"
        if current_platform.is_xpu()
        else None
    )
    stages: list[StageConfig] = Field(default_factory=lambda: default_stages("voxcpm"))


def build_server_warmup_request(
    pipeline_config: VoxCPMPipelineConfig,
) -> CreateSpeechRequest:
    """One streaming request long enough to decode every streaming window width."""
    return CreateSpeechRequest(
        input="The server reads this sentence to itself once before it reports ready.",
        response_format="pcm",
        stream=True,
        max_new_tokens=WARMUP_MAX_TOKENS,
        seed=0,
    )


EntryClass = VoxCPMPipelineConfig
