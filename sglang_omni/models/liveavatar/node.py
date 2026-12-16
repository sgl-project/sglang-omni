# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

from PIL import ExifTags, Image
from pydantic import Field

from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.speech_video_common.formats import jpeg_frame_port
from sglang_omni.models.speech_video_common.node import ChunkRendererStageConfig
from sglang_omni.proto.avatar import MAX_AVATAR_SEED, AvatarSetting
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

LIVEAVATAR_STAGE = "liveavatar"
FPS = 25
# Note (Junnan Li): a block is three latent frames, which the VAE decodes to four video frames each.
FRAMES_PER_BLOCK = 12
CHUNK_MS = FRAMES_PER_BLOCK * 1000 / FPS
STEPS = 4
# Note (Junnan Li): Wan2.2-S2V-14B's attention heads, which the DiT GPUs split between them.
HEADS = 40
CONTEXT_MS = 1000.0
LOOKAHEAD_MS = 240.0
# Note (Junnan Li): the authors' real-time --size 720*400, which their get_gen_size reads as an area the reference picture's shape is fitted into.
AUTHORS_SIZE = (720, 400)
MAX_AREA = AUTHORS_SIZE[0] * AUTHORS_SIZE[1]
SIZE_MULTIPLE = 64
# Note (Junnan Li): a reply starts this far ahead so its first block passes the DiT and the decoder, after its audio and look-ahead arrive from the speech node, before its first frame is due.
RENDER_LEAD_MS = 1600.0
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("image", "prompt", "seed")


def fitted_size(height: int, width: int) -> tuple[int, int]:
    """Live Avatar's get_size_less_than_area: the size at the largest of 100 scales that, rounded up to multiples of 64, fits MAX_AREA."""
    if height * width <= MAX_AREA:
        smallest, largest = 0.1, 1.0
    else:
        d = SIZE_MULTIPLE - 1
        a, b, c = height * width, d * (height + width), d**2 - MAX_AREA
        # Note (Junnan Li): 2ac rather than 4ac, as the authors wrote it; the scale only bounds the search.
        smallest = (-b + math.sqrt(b**2 - 2 * a * c)) / (2 * a)
        largest = math.sqrt(MAX_AREA / a)
    return next(
        (fitted_height, fitted_width)
        for fitted_height, fitted_width in (
            (
                -(-int(height * scale) // SIZE_MULTIPLE) * SIZE_MULTIPLE,
                -(-int(width * scale) // SIZE_MULTIPLE) * SIZE_MULTIPLE,
            )
            for scale in (largest - (largest - smallest) * i / 100 for i in range(100))
        )
        if fitted_height * fitted_width <= MAX_AREA
    )


def frame_size(
    image: str | None, width: int | None, height: int | None
) -> tuple[int, int]:
    """(width, height) of the frames: the options when given, else the upright reference picture's shape fitted into MAX_AREA."""
    if width is not None and height is not None:
        return width, height
    elif image is None:
        # Note (Junnan Li): a profile is loaded before the command line names its picture, and the launch check refuses to start without one.
        picture_height, picture_width = AUTHORS_SIZE
    else:
        with Image.open(image) as picture:
            picture_width, picture_height = picture.size
            # Note (Junnan Li): EXIF orientations 5 to 8 turn the picture a quarter, so ImageOps.exif_transpose swaps its sides.
            if picture.getexif().get(ExifTags.Base.Orientation, 1) >= 5:
                picture_width, picture_height = picture_height, picture_width
            else:
                pass
    fitted_height, fitted_width = fitted_size(picture_height, picture_width)
    return fitted_width, fitted_height


class LiveAvatarFactoryArgs(FactoryArgs):
    image: str | None = None
    prompt: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=64, multiple_of=64)
    height: int | None = Field(default=None, ge=64, multiple_of=64)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    fp8: bool | None = None
    prime_session: bool | None = None
    seed: int | None = Field(default=None, ge=0, le=MAX_AVATAR_SEED)


class LiveAvatarStageConfig(ChunkRendererStageConfig):
    factory: LiveAvatarFactoryArgs = Field(default_factory=LiveAvatarFactoryArgs)

    def check_launch_inputs(self) -> None:
        factory = self.factory
        dit_gpus = len(self.runtime_gpu_ids or []) - 1
        if factory.image is None or factory.prompt is None:
            raise ValueError(
                f"stage {self.name} needs factory.image, the reference picture, and factory.prompt, what the video shows"
            )
        elif factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it renders"
            )
        elif (factory.width is None) != (factory.height is None):
            raise ValueError(
                f"stage {self.name} takes factory.width and factory.height together, or neither to fit the reference picture's shape into {AUTHORS_SIZE[0]}*{AUTHORS_SIZE[1]}"
            )
        elif dit_gpus < 1 or HEADS % dit_gpus:
            raise ValueError(
                f"stage {self.name} splits the DiT's {HEADS} attention heads over every runtime_gpu_ids GPU but the last, which decodes, so their number must divide {HEADS}, not {dit_gpus}"
            )
        else:
            # Note (Junnan Li): verify() reads none of a JPEG's pixel data, so the picture is decoded here and one cut short fails before any service starts.
            with Image.open(factory.image) as picture:
                picture.load()

    def session_ports(self) -> SessionPorts:
        factory = self.factory
        width, height = frame_size(factory.image, factory.width, factory.height)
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
                        RENDER_LEAD_MS
                        if factory.render_lead_ms is None
                        else factory.render_lead_ms
                    ),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def liveavatar_stage() -> LiveAvatarStageConfig:
    return LiveAvatarStageConfig(
        name=LIVEAVATAR_STAGE,
        process=LIVEAVATAR_STAGE,
        gpu=0,
        runtime_gpu_ids=[0, 1, 2, 3, 4],
        allow_child_processes=True,
        terminal=True,
        factory_path="sglang_omni.models.liveavatar.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "LIVEAVATAR_STAGE",
    "LiveAvatarFactoryArgs",
    "LiveAvatarStageConfig",
    "frame_size",
    "liveavatar_stage",
]
