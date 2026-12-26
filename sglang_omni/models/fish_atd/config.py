# SPDX-License-Identifier: Apache-2.0
"""The Fish Audio ATD checkpoint served as its own realtime model."""

from dataclasses import replace
from typing import ClassVar, Literal

from pydantic import Field

from sglang_omni.config.schema import SessionNodeConfig, StageConfig
from sglang_omni.config.session_audio import AudioSessionPipelineConfig, StageGroup
from sglang_omni.models.fish_atd.node import (
    FISH_ATD_PORTS,
    FISH_ATD_STAGE,
    FishAtdStageConfig,
    fish_atd_stage,
)
from sglang_omni.proto.streams import SessionPorts


class FishAtdPipelineConfig(AudioSessionPipelineConfig):
    """One ATD stage: raw 16 kHz audio in, turn decisions on a plugin port out.

    Unlike FishRealtime1TurnBased, this pipeline is the model itself: it
    resolves from the architectures field of config.json in the ATD checkpoint
    and needs no Thinker, dialog or TTS service.
    """

    architecture: ClassVar[str] = "FishAtdForConditionalGeneration"
    is_realtime_only: ClassVar[bool] = True
    realtime_deployment_factory: ClassVar[str] = (
        "sglang_omni.models.fish_atd.realtime.build_realtime_deployment"
    )
    max_sessions: Literal[1] = 1
    unit_ms: int = Field(default=40, gt=0)
    stage_groups: ClassVar[tuple[StageGroup, ...]] = (
        StageGroup(lambda: [fish_atd_stage()], None, FISH_ATD_PORTS),
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        FISH_ATD_STAGE: FishAtdStageConfig,
    }
    session_nodes: dict[str, SessionNodeConfig] = Field(default_factory=dict)
    session_publish: dict[str, list[str]] = Field(default_factory=dict)
    stages: list[StageConfig] = Field(default_factory=lambda: [fish_atd_stage()])

    def session_ports(self) -> SessionPorts:
        """The one route publishes decisions only, never reply audio."""
        return replace(FISH_ATD_PORTS, unit_ms=self.unit_ms)


EntryClass = FishAtdPipelineConfig
