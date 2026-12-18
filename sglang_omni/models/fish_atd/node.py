# SPDX-License-Identifier: Apache-2.0
"""Ports, events and deployment settings of the standalone Fish ATD model."""

from typing import Literal

from pydantic import Field, StrictBool

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.proto.streams import (
    COMMIT,
    CONFIGURE,
    CONTROL,
    PCM16,
    SEMANTIC_VAD,
    SERVER_VAD,
    AudioPort,
    PluginPort,
    SessionPorts,
)

FISH_ATD_STAGE = "fish_atd"
# {"token": str, "t_ms": float, "playing": bool}; one turn-detector decision for a dialog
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

# config.json::turn_detection.turn_token_names of the Fish ATD checkpoint.
FISH_ATD_TURN_TOKENS = (
    "<|background_user_silent|>",
    "<|background_user_speak|>",
    "<|background_third_party|>",
    "<|user_turn_taken|>",
    "<|user_backchannel|>",
    "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>",
    "<|user_turn_end|>",
)
# The standalone model publishes one decision per 320 ms chunk on a plugin port
# instead of the PCM pass-through and graph-internal controls a dialog consumes.
FISH_ATD_DECISION_FORMAT = "fish_atd_decision"
FISH_ATD_CHUNK_MS = 320
FISH_ATD_DECISION_PORT = PluginPort(
    CONTROL,
    FISH_ATD_DECISION_FORMAT,
    {
        "tokens": list(FISH_ATD_TURN_TOKENS),
        "chunk_ms": FISH_ATD_CHUNK_MS,
        "sample_rate_hz": 16000,
    },
)
FISH_ATD_PORTS = SessionPorts(
    input=(AudioPort(PCM16, 16000),),
    output=None,
    unit_ms=40,
    controls=frozenset({COMMIT, CONFIGURE}),
    hot_settings=frozenset({"turn_detection"}),
    turn_detection_types=(SEMANTIC_VAD, SERVER_VAD),
    plugin_output=(FISH_ATD_DECISION_PORT,),
)


class FishAtdFactoryArgs(FactoryArgs):
    """The checkpoint and inference options of the standalone ATD stage."""

    checkpoint_dir: str | None = None
    "An ATD checkpoint directory or repo id; None uses the pipeline's model_path."
    trust_checkpoint_code: StrictBool = False
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    preroll_chunks: int = Field(default=4, ge=0)


class FishAtdStageConfig(StageConfig):
    factory: FishAtdFactoryArgs = Field(default_factory=FishAtdFactoryArgs)


def fish_atd_stage() -> FishAtdStageConfig:
    """The one GPU stage of the standalone model, on the microphone clock."""
    return FishAtdStageConfig(
        name=FISH_ATD_STAGE,
        process=FISH_ATD_STAGE,
        gpu=0,
        env={"HF_HUB_OFFLINE": "1"},
        terminal=True,
        factory_path="sglang_omni.models.fish_atd.stages.create_scheduler",
    )
