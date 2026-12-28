# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.streamtalk.formats import (
    RELEASE_BLOCK_FRAMES,
    SMPLX_MOTION_PORT,
)
from sglang_omni.proto.avatar import MAX_AVATAR_SEED
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

STREAMTALK_STAGE = "streamtalk"
# Note (Junnan Li): The release selected this checkpoint for Scott (speaker 2) and the combined score, at a guidance scale of 3.
DEFAULT_CHECKPOINT = "streamtalk_speaker2_combined_e0946_cfg3.pt"
DEFAULT_SPEAKER = "2_scott_0"
DEFAULT_CFG_SCALE = 3.0
BEAT2_REPO = "haiyangliu0/BEAT2"
# Note (Junnan Li): Capacity depends on the GPU, so a profile sets it.
DEFAULT_MAX_OPEN_SESSIONS = 1
SESSION_PORTS = SessionPorts(
    input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
    output=None,
    unit_ms=SESSION_UNIT_MS,
    plugin_output=(SMPLX_MOTION_PORT,),
)


class StreamTalkFactoryArgs(FactoryArgs):
    checkpoint: str = DEFAULT_CHECKPOINT
    speaker: str = DEFAULT_SPEAKER
    prompt_motion: str | None = None
    retrieval_data: str = BEAT2_REPO
    # Note (Junnan Li): The release's command line accepts guidance scales from 0 to 7.
    cfg_scale: float = Field(default=DEFAULT_CFG_SCALE, ge=0, le=7)
    seed: int = Field(default=0, ge=0, le=MAX_AVATAR_SEED)
    block_frames: int = Field(
        default=RELEASE_BLOCK_FRAMES, ge=1, le=RELEASE_BLOCK_FRAMES
    )
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    max_open_sessions: int = Field(default=DEFAULT_MAX_OPEN_SESSIONS, ge=1)


class StreamTalkStageConfig(StageConfig):
    factory: StreamTalkFactoryArgs = Field(default_factory=StreamTalkFactoryArgs)

    def check_launch_inputs(self) -> None:
        if self.factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it moves to"
            )
        else:
            pass


def streamtalk_stage() -> StreamTalkStageConfig:
    return StreamTalkStageConfig(
        name=STREAMTALK_STAGE,
        process=STREAMTALK_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.streamtalk.session.create_scheduler",
    )


__all__ = [
    "SESSION_PORTS",
    "STREAMTALK_STAGE",
    "StreamTalkFactoryArgs",
    "StreamTalkStageConfig",
    "streamtalk_stage",
]
