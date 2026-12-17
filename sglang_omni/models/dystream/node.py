# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from PIL import Image, ImageOps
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

DYSTREAM_STAGE = "dystream"
FPS = 25
VIDEO_SIZE = 512
CHUNK_FRAMES = 10
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): The released audio encoder attends both ways, so a chunk's last frame gets two frames of speech after it.
LOOKAHEAD_FRAMES = 2
LOOKAHEAD_MS = LOOKAHEAD_FRAMES * 1000 / FPS
# Note (Junnan Li): The model takes no text.
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("image", "seed")


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class DyStreamFactoryArgs(FactoryArgs):
    portrait: str | None = None
    crop_portrait: bool | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)


class DyStreamStageConfig(ChunkRendererStageConfig):
    factory: DyStreamFactoryArgs = Field(default_factory=DyStreamFactoryArgs)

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
            # Note (Junnan Li): verify() reads none of a JPEG's pixel data, so the picture is decoded here and one cut short fails before any service starts.
            with Image.open(self.factory.portrait) as picture:
                picture.load()
                width, height = ImageOps.exif_transpose(picture).size
        if self.factory.crop_portrait is False and width != height:
            raise ValueError(
                f"stage {self.name} with factory.crop_portrait false needs a square factory.portrait, not {width}x{height}"
            )
        else:
            pass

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
                    # Note (Junnan Li): The chunk the avatar listens through as a reply arrives does not speak it, so the reply can start a chunk later.
                    render_lead_ms=render_lead_or_chunk_ms(self.factory.render_lead_ms)
                    + CHUNK_MS,
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def dystream_stage() -> DyStreamStageConfig:
    return DyStreamStageConfig(
        name=DYSTREAM_STAGE,
        process=DYSTREAM_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.dystream.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "DYSTREAM_STAGE",
    "DyStreamFactoryArgs",
    "DyStreamStageConfig",
    "dystream_stage",
]
