# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from PIL import Image
from pydantic import Field

from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.speech_video_common.formats import jpeg_frame_port
from sglang_omni.models.speech_video_common.node import ChunkRendererStageConfig
from sglang_omni.proto.avatar import AvatarSetting
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

FLASHHEAD_STAGE = "flashhead"
FPS = 25
VIDEO_SIZE = 512
# Note (Junnan Li): The Lite release generates 33 frames at a time, the first 9 of them the previous chunk's last frames.
GENERATED_FRAMES = 33
MOTION_FRAMES = 9
CHUNK_FRAMES = GENERATED_FRAMES - MOTION_FRAMES
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): FlashHead's streaming mode reads no speech past a chunk's last frame.
LOOKAHEAD_MS = 0.0
# note (ratish): FlashHead renders every Session from the stage's portrait and seed.
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ()


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class FlashHeadFactoryArgs(FactoryArgs):
    portrait: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)


class FlashHeadStageConfig(ChunkRendererStageConfig):
    factory: FlashHeadFactoryArgs = Field(default_factory=FlashHeadFactoryArgs)

    def check_launch_inputs(self) -> None:
        if self.factory.portrait is None:
            raise ValueError(
                f"stage {self.name} needs factory.portrait, the path of the picture to animate"
            )
        elif self.factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it renders"
            )
        else:
            # note (ratish): verify() reads none of a JPEG's pixel data, so the picture is decoded here and one cut short fails before any service starts.
            with Image.open(self.factory.portrait) as picture:
                picture.load()

    def session_ports(self) -> SessionPorts:
        return SessionPorts(
            input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                jpeg_frame_port(
                    fps=FPS,
                    width=VIDEO_SIZE,
                    height=VIDEO_SIZE,
                    chunk_ms=CHUNK_MS,
                    lookahead_ms=LOOKAHEAD_MS,
                    render_lead_ms=render_lead_or_chunk_ms(self.factory.render_lead_ms),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def flashhead_stage() -> FlashHeadStageConfig:
    return FlashHeadStageConfig(
        name=FLASHHEAD_STAGE,
        process=FLASHHEAD_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.flashhead.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "FLASHHEAD_STAGE",
    "FlashHeadFactoryArgs",
    "FlashHeadStageConfig",
    "flashhead_stage",
]
