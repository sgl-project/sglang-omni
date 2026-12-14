# SPDX-License-Identifier: Apache-2.0
"""Deployment-only settings for the Fish single-session turn detector."""

from pydantic import Field, StrictBool

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.proto.streams import (
    COMMIT,
    CONFIGURE,
    PCM16,
    SEMANTIC_VAD,
    SERVER_VAD,
    AudioPort,
    SessionPorts,
)

FISH_ATD_STAGE = "fish_atd"
FISH_ATD_PORTS = SessionPorts(
    input=(AudioPort(PCM16, 16000),),
    output=AudioPort(PCM16, 16000),
    unit_ms=40,
    controls=frozenset({COMMIT, CONFIGURE}),
    hot_settings=frozenset({"turn_detection"}),
    turn_detection_types=(SEMANTIC_VAD, SERVER_VAD),
    supports_turn_detection_overrides=False,
)


class FishAtdFactoryArgs(FactoryArgs):
    checkpoint_dir: str | None = None
    trust_checkpoint_code: StrictBool = False


class FishAtdStageConfig(StageConfig):
    factory: FishAtdFactoryArgs = Field(default_factory=FishAtdFactoryArgs)


def fish_atd_stage() -> FishAtdStageConfig:
    return FishAtdStageConfig(
        name=FISH_ATD_STAGE,
        process=FISH_ATD_STAGE,
        gpu=0,
        env={"HF_HUB_OFFLINE": "1"},
        terminal=True,
        factory_path="sglang_omni.models.fish_realtime.atd.create_scheduler",
    )
