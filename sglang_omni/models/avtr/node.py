# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field
from safetensors import safe_open

from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.speech_video_common.formats import jpeg_frame_port
from sglang_omni.models.speech_video_common.node import ChunkRendererStageConfig
from sglang_omni.proto.avatar import AVATAR_NAME_LISTS, AvatarSetting
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

AVTR_STAGE = "avtr"
FPS = 25
CHUNK_FRAMES = 5
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
FRAME_SAMPLES = SESSION_INPUT_SAMPLE_RATE_HZ // FPS
# Note (Junnan Li): a chunk reads five frames of speech past its end and 80 samples more, the shift its audio features were trained with.
LOOKAHEAD_SAMPLES = CHUNK_FRAMES * FRAME_SAMPLES + 80
LOOKAHEAD_MS = LOOKAHEAD_SAMPLES * 1000 / SESSION_INPUT_SAMPLE_RATE_HZ
# Note (Junnan Li): the audio encoder reads three frames before a chunk, which its features of the chunk's first frames depend on.
CONTEXT_SAMPLES = 3 * FRAME_SAMPLES
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
Precision = Literal["fp16", "fp32"]
AVATAR_FILE = "avatar.safetensors"
AVTR_REPO = "avaturn-live/avtr-1"
AVTR_REVISION = "4c9bd5550f2617d0409ac602f75378502f675731"
DITTO_REPO = "digital-avatar/ditto-talkinghead"
DITTO_REVISION = "e4a2f60328ee7c32af585ac4b3cce299e4c8e254"
# Note (Junnan Li): the background name for black, meant to be composited again downstream.
TRANSPARENT_BACKGROUND = "transparent"


def avatar_settings_for(
    portraits: Collection[str], backgrounds: Collection[str]
) -> tuple[AvatarSetting, ...]:
    # Note (Junnan Li): a portrait is prepared offline and the motion model reads no prompt, so a Session picks among the stage's own and brings neither.
    settings: list[AvatarSetting] = ["seed", "guidance", "noise"]
    if portraits:
        settings.append("portrait")
    else:
        pass
    if backgrounds:
        settings.append("background")
    else:
        pass
    return tuple(settings)


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class AvtrFactoryArgs(FactoryArgs):
    avatar_dir: str | None = None
    background: str | None = None
    portraits: dict[str, str] | None = None
    "More prepared portraits by the name a Session picks one by; a Session that picks none shows avatar_dir."
    backgrounds: dict[str, str] | None = None
    "More backgrounds by the name a Session picks one by; a Session that picks none shows background."
    # note (XXXXRT666): listen and the frame size set the port the deployment declares, so they hold their defaults here rather than in the stage's factory.
    width: int = Field(default=FRAME_WIDTH, ge=16, le=FRAME_WIDTH)
    height: int = Field(default=FRAME_HEIGHT, ge=9, le=FRAME_HEIGHT)
    jpeg_quality: int | None = Field(default=None, ge=1, le=100)
    precision: Precision | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)
    listen: bool = True
    "Whether the avatar hears the user: it reacts to the user's audio before each chunk and moves while the agent is silent."
    guidance_own_speech: float | None = Field(default=None, ge=0)
    guidance_other_speech: float | None = Field(default=None, ge=0)
    guidance_identity: float | None = Field(default=None, ge=0)
    noise_alpha: float | None = Field(default=None, ge=0)
    noise_truncation: float | None = Field(default=None, gt=0)


class AvtrStageConfig(ChunkRendererStageConfig):
    factory: AvtrFactoryArgs = Field(default_factory=AvtrFactoryArgs)

    def check_launch_inputs(self) -> None:
        factory = self.factory
        width, height = factory.width, factory.height
        if factory.avatar_dir is None:
            raise ValueError(
                f"stage {self.name} needs factory.avatar_dir, a directory prepared with python -m sglang_omni.models.avtr.prepare"
            )
        elif factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it renders"
            )
        elif factory.background is None:
            raise ValueError(
                f"stage {self.name} needs factory.background, a picture to composite the avatar onto or {TRANSPARENT_BACKGROUND} for black"
            )
        elif width * FRAME_HEIGHT != height * FRAME_WIDTH:
            raise ValueError(
                f"stage {self.name} renders {FRAME_WIDTH}x{FRAME_HEIGHT} pictures, so factory.width and factory.height must be 16:9, not {width}x{height}"
            )
        else:
            pass
        # Note (Junnan Li): A file that is missing or cut short fails here, before any service starts.
        for directory in (factory.avatar_dir, *(factory.portraits or {}).values()):
            path = Path(directory) / AVATAR_FILE
            if not path.is_file():
                raise ValueError(
                    f"{directory} has no {AVATAR_FILE}; prepare it with python -m sglang_omni.models.avtr.prepare"
                )
            else:
                with safe_open(str(path), framework="np"):
                    pass
        for background in (factory.background, *(factory.backgrounds or {}).values()):
            if background == TRANSPARENT_BACKGROUND:
                pass
            elif not Path(background).is_file():
                raise ValueError(f"the background {background} is not a file")
            else:
                with Image.open(background) as picture:
                    picture.load()

    def session_ports(self) -> SessionPorts:
        # Note (Junnan Li): The chunk a Session that listens renders as a reply arrives does not speak it, so the reply can start a chunk later.
        factory = self.factory
        listening_chunk_ms = CHUNK_MS if factory.listen else 0
        portraits = factory.portraits or {}
        backgrounds = factory.backgrounds or {}
        input_sample_rate_hz = (
            SESSION_INPUT_SAMPLE_RATE_HZ
            if factory.input_sample_rate_hz is None
            else factory.input_sample_rate_hz
        )
        port = jpeg_frame_port(
            fps=FPS,
            width=factory.width,
            height=factory.height,
            chunk_ms=CHUNK_MS,
            lookahead_ms=LOOKAHEAD_MS,
            render_lead_ms=render_lead_or_chunk_ms(factory.render_lead_ms)
            + listening_chunk_ms,
            avatar_settings=avatar_settings_for(portraits, backgrounds),
        )
        choices = {
            AVATAR_NAME_LISTS["portrait"]: sorted(portraits),
            AVATAR_NAME_LISTS["background"]: sorted(backgrounds),
        }
        return SessionPorts(
            input=(AudioPort(PCM16, input_sample_rate_hz),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                replace(
                    port,
                    params={
                        **port.params,
                        **{key: names for key, names in choices.items() if names},
                    },
                ),
            ),
        )


def avtr_stage() -> AvtrStageConfig:
    return AvtrStageConfig(
        name=AVTR_STAGE,
        process=AVTR_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.avtr.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_FILE",
    "AVTR_REPO",
    "AVTR_REVISION",
    "AVTR_STAGE",
    "DITTO_REPO",
    "DITTO_REVISION",
    "TRANSPARENT_BACKGROUND",
    "AvtrFactoryArgs",
    "AvtrStageConfig",
    "Precision",
    "avatar_settings_for",
    "avtr_stage",
]
