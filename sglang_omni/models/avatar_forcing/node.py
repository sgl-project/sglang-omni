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

AVATAR_FORCING_STAGE = "avatar_forcing"
FPS = 25
# Note (Junnan Li): The authors finish a block of four latent frames per window, 16 video frames, and a window holds four blocks.
LATENTS_PER_BLOCK = 4
WINDOW_BLOCKS = 4
CHUNK_FRAMES = LATENTS_PER_BLOCK * 4
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): wav2vec 2.0 reads speech on both sides of a frame, so a window's last frame gets 320 ms after it.
AUDIO_CONTEXT_FRAMES = 8
# Note (Junnan Li): A chunk's block shares its last window with the three blocks after it, which are denoised for their own speech.
LOOKAHEAD_FRAMES = (WINDOW_BLOCKS - 1) * CHUNK_FRAMES + AUDIO_CONTEXT_FRAMES
LOOKAHEAD_MS = LOOKAHEAD_FRAMES * 1000 / FPS
# Note (Junnan Li): A reply's first chunk also denoises its window's later blocks from noise, so it gets a second chunk's time.
RENDER_LEAD_MS = 2 * CHUNK_MS
# Note (Junnan Li): The authors' attention is laid out for the 1560 tokens of a 480x832 frame, so a picture has that size, upright or wide.
SHORT_SIDE = 480
LONG_SIDE = 832
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("image", "prompt", "seed")


def frame_size(image: str | None) -> tuple[int, int]:
    """The width and height of the stage's frames: wide for an image wider than tall, upright for any other."""
    if image is None:
        return SHORT_SIDE, LONG_SIDE
    else:
        with Image.open(image) as picture:
            width, height = ImageOps.exif_transpose(picture).size
    return (LONG_SIDE, SHORT_SIDE) if width > height else (SHORT_SIDE, LONG_SIDE)


class AvatarForcingFactoryArgs(FactoryArgs):
    image: str | None = None
    prompt: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tiny_decoder: bool | None = None
    max_open_sessions: int | None = Field(default=None, ge=1)


class AvatarForcingStageConfig(ChunkRendererStageConfig):
    factory: AvatarForcingFactoryArgs = Field(default_factory=AvatarForcingFactoryArgs)

    def check_launch_inputs(self) -> None:
        if self.factory.image is None:
            raise ValueError(
                f"stage {self.name} needs factory.image, the path of the portrait to animate"
            )
        elif self.factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it renders"
            )
        else:
            # Note (Junnan Li): verify() reads none of a JPEG's pixel data, so the picture is decoded here and one cut short fails before any service starts.
            with Image.open(self.factory.image) as picture:
                picture.load()

    def session_ports(self) -> SessionPorts:
        width, height = frame_size(self.factory.image)
        render_lead_ms = self.factory.render_lead_ms
        return SessionPorts(
            input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                jpeg_frame_port(
                    fps=FPS,
                    width=width,
                    height=height,
                    chunk_ms=CHUNK_MS,
                    lookahead_ms=LOOKAHEAD_MS,
                    render_lead_ms=(
                        RENDER_LEAD_MS if render_lead_ms is None else render_lead_ms
                    ),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def avatar_forcing_stage() -> AvatarForcingStageConfig:
    return AvatarForcingStageConfig(
        name=AVATAR_FORCING_STAGE,
        process=AVATAR_FORCING_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.avatar_forcing.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_FORCING_STAGE",
    "AvatarForcingFactoryArgs",
    "AvatarForcingStageConfig",
    "avatar_forcing_stage",
]
