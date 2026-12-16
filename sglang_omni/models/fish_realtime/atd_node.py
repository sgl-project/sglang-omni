# SPDX-License-Identifier: Apache-2.0
"""Ports, events and deployment settings of the Fish single-session turn detector."""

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
# {"token": str, "t_ms": float, "playing": bool}; one turn-detector decision for the dialog
FISH_ATD_DECISION = "fish.atd"
# {"playing": bool}; whether the reply of the chunk's turn is playing, for the turn detector
FISH_PLAYBACK = "fish.playback"
FISH_ATD_USER_TURN_TAKEN = "<|user_turn_taken|>"
FISH_ATD_USER_TURN_END_EAGER = "<|user_turn_end_eager|>"
FISH_ATD_USER_TURN_RESUMED = "<|user_turn_resumed|>"
FISH_ATD_USER_TURN_END = "<|user_turn_end|>"
FISH_ATD_USER_BACKCHANNEL = "<|user_backchannel|>"
FISH_ATD_BACKGROUND_USER_SILENT = "<|background_user_silent|>"
FISH_ATD_BACKGROUND_USER_SPEAK = "<|background_user_speak|>"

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
