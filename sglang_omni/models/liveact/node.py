# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Literal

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

LIVEACT_STAGE = "liveact"
FPS = 20
CHUNK_FRAMES = 32
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): A frame's speech features reach two frames to each side, so a chunk's window reads two frames past its end.
LOOKAHEAD_FRAMES = 2
LOOKAHEAD_MS = LOOKAHEAD_FRAMES * 1000 / FPS
DEFAULT_WIDTH = 416
DEFAULT_HEIGHT = 720
T5Device = Literal["cpu", "gpu"]
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("image", "prompt", "seed")


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class LiveActFactoryArgs(FactoryArgs):
    image: str | None = None
    prompt: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    # note (ratish): A latent is an eighth of a frame's side and a token two latents, so a side that is no multiple of 16 fails in the transformer after the load.
    width: int | None = Field(default=None, ge=16, multiple_of=16)
    height: int | None = Field(default=None, ge=16, multiple_of=16)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    fp8: bool | None = None
    prime: bool | None = None
    t5_device: T5Device | None = None
    clip_offload: bool | None = None


class LiveActStageConfig(ChunkRendererStageConfig):
    factory: LiveActFactoryArgs = Field(default_factory=LiveActFactoryArgs)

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
        factory = self.factory
        return SessionPorts(
            input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                jpeg_frame_port(
                    fps=FPS,
                    width=factory.width or DEFAULT_WIDTH,
                    height=factory.height or DEFAULT_HEIGHT,
                    chunk_ms=CHUNK_MS,
                    lookahead_ms=LOOKAHEAD_MS,
                    render_lead_ms=render_lead_or_chunk_ms(factory.render_lead_ms),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def liveact_stage() -> LiveActStageConfig:
    return LiveActStageConfig(
        name=LIVEACT_STAGE,
        process=LIVEACT_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.liveact.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "LIVEACT_STAGE",
    "LiveActFactoryArgs",
    "LiveActStageConfig",
    "T5Device",
    "liveact_stage",
]
