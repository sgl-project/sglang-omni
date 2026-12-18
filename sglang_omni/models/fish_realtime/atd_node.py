# SPDX-License-Identifier: Apache-2.0
"""Ports, events and deployment settings of the Fish single-session turn detector."""

from pydantic import Field, StrictBool

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.fish_atd.node import (
    FISH_ATD_BACKGROUND_USER_SILENT,
    FISH_ATD_BACKGROUND_USER_SPEAK,
    FISH_ATD_DECISION,
    FISH_ATD_STAGE,
    FISH_ATD_USER_BACKCHANNEL,
    FISH_ATD_USER_TURN_END,
    FISH_ATD_USER_TURN_END_EAGER,
    FISH_ATD_USER_TURN_RESUMED,
    FISH_ATD_USER_TURN_TAKEN,
    FISH_PLAYBACK,
)
from sglang_omni.proto.streams import (
    COMMIT,
    CONFIGURE,
    PCM16,
    SEMANTIC_VAD,
    SERVER_VAD,
    AudioPort,
    SessionPorts,
)

# The graph node publishes the PCM its dialog consumes; the standalone model
# (models/fish_atd/node.py) publishes turn decisions instead.
FISH_ATD_PORTS = SessionPorts(
    input=(AudioPort(PCM16, 16000),),
    output=AudioPort(PCM16, 16000),
    unit_ms=40,
    controls=frozenset({COMMIT, CONFIGURE}),
    hot_settings=frozenset({"turn_detection"}),
    turn_detection_types=(SEMANTIC_VAD, SERVER_VAD),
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
