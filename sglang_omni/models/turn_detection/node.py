# SPDX-License-Identifier: Apache-2.0
"""The turn detection stage and what its node of a Session graph accepts and publishes."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from sglang_omni.audio.segmentation import MinimumSpeechDurationMs
from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.proto.streams import (
    COMMIT,
    CONFIGURE,
    PCM16,
    SEMANTIC_VAD,
    SERVER_VAD,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

TURN_DETECTION_STAGE = "turn_detection"
# note (ratish): the stage declares its default model here so that config imports
# stop short of the audio stack, whose silero import sets torch to one thread.
SMART_TURN_MODEL_REPO = "pipecat-ai/smart-turn-v3"
SESSION_PORTS = SessionPorts(
    input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
    output=AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),
    unit_ms=SESSION_UNIT_MS,
    controls=frozenset({COMMIT, CONFIGURE}),
    hot_settings=frozenset({"turn_detection"}),
    turn_detection_types=(SERVER_VAD, SEMANTIC_VAD),
)


class TurnDetectionFactoryArgs(FactoryArgs):
    """The semantic EOU model and stage defaults; a session's `turn_detection` overrides eagerness."""

    eou_backend: Literal["smart_turn", "p99_mini"] = "smart_turn"
    model_path: str = SMART_TURN_MODEL_REPO
    "The selected model file, directory, or Hugging Face repository."
    eagerness: Literal["low", "medium", "high"] = "medium"
    threshold: float | None = Field(default=None, ge=0, le=1)
    prefix_padding_ms: int | None = Field(default=None, ge=0)
    silence_duration_ms: int | None = Field(default=800, ge=0)
    background_margin_db: float | None = Field(default=6.0, ge=0)
    min_speech_duration_ms: MinimumSpeechDurationMs | None = None
    max_open_sessions: int | None = Field(default=None, ge=1)
    max_concurrency: int | None = Field(default=None, ge=1)


class TurnDetectionStageConfig(StageConfig):
    factory: TurnDetectionFactoryArgs = Field(default_factory=TurnDetectionFactoryArgs)


def turn_detection_stage() -> TurnDetectionStageConfig:
    return TurnDetectionStageConfig(
        name=TURN_DETECTION_STAGE,
        process=TURN_DETECTION_STAGE,
        terminal=True,
        factory_path="sglang_omni.models.turn_detection.session.create_scheduler",
    )
