# SPDX-License-Identifier: Apache-2.0
"""Single-session pipeline for the Awaken-FunAudioChat checkpoint."""

from typing import ClassVar

from sglang_omni.config import PipelineConfig, StageConfig

SAMPLE_RATE_HZ = 24000


class AwakenChatPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "AwakenModel"
    is_realtime_only: ClassVar[bool] = True
    realtime_deployment_factory: ClassVar[str] = (
        "sglang_omni.models.awaken_chat.realtime.create_realtime_deployment"
    )
    stages: list[StageConfig] = [
        StageConfig(
            name="duplex",
            process="duplex",
            gpu=0,
            allow_child_processes=True,
            terminal=True,
            factory_path="sglang_omni.models.awaken_chat.stage.create_scheduler",
        )
    ]


EntryClass = AwakenChatPipelineConfig
