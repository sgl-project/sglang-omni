# SPDX-License-Identifier: Apache-2.0
"""A turn-based Fish audio dialog and speaker, paced by the realtime Session graph."""

from dataclasses import replace
from typing import ClassVar, Literal

from sglang_omni.config.schema import StageConfig
from sglang_omni.config.session_audio import StageGroup
from sglang_omni.models.fish_realtime.atd_node import (
    FISH_ATD_PORTS,
    FishAtdStageConfig,
    fish_atd_stage,
)
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.proto.streams import TRUNCATE, SessionPorts


class FishRealtimePipelineConfig(StreamingCascadePipelineConfig):
    architecture: ClassVar[str] = "FishRealtime1TurnBased"
    is_realtime_only: ClassVar[bool] = True
    max_sessions: Literal[1] = 1
    stage_groups: ClassVar[tuple[StageGroup, ...]] = (
        StageGroup(lambda: [fish_atd_stage()], None, FISH_ATD_PORTS),
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "fish_atd": FishAtdStageConfig,
    }

    def session_ports(self) -> SessionPorts:
        ports = super().session_ports()
        return replace(
            ports,
            controls=ports.controls - {TRUNCATE},
            hot_settings=ports.hot_settings & {"turn_detection"},
        )


EntryClass = FishRealtimePipelineConfig
