# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.musetalk.avatar import check_avatar_size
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

SPEECH_VIDEO_STAGE = "speech_video"
FPS = 25
# Note (Junnan Li): a frame's audio prompt reads the Whisper features of two frames past it, so a chunk's window reads that much speech past its end.
LOOKAHEAD_FRAMES = 2
LOOKAHEAD_MS = LOOKAHEAD_FRAMES * 1000 / FPS
DEFAULT_VIDEO_SIZE = 512
DEFAULT_CHUNK_MS = 200.0
# note (ratish): MuseTalk renders every Session from the prepared avatar directory.
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ()


def render_lead_or_chunk_ms(chunk_ms: float, render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return chunk_ms if render_lead_ms is None else render_lead_ms


class SpeechVideoFactoryArgs(FactoryArgs):
    avatar_dir: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=16)
    height: int | None = Field(default=None, ge=16)
    chunk_ms: float | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)


class SpeechVideoStageConfig(ChunkRendererStageConfig):
    factory: SpeechVideoFactoryArgs = Field(default_factory=SpeechVideoFactoryArgs)

    def check_launch_inputs(self) -> None:
        factory = self.factory
        if factory.avatar_dir is None:
            raise ValueError(
                f"stage {self.name} needs factory.avatar_dir, a directory prepared with python -m sglang_omni.models.musetalk.prepare"
            )
        else:
            check_avatar_size(
                factory.avatar_dir,
                factory.width or DEFAULT_VIDEO_SIZE,
                factory.height or DEFAULT_VIDEO_SIZE,
            )

    def session_ports(self) -> SessionPorts:
        factory = self.factory
        chunk_ms = factory.chunk_ms or DEFAULT_CHUNK_MS
        return SessionPorts(
            input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                jpeg_frame_port(
                    fps=FPS,
                    width=factory.width or DEFAULT_VIDEO_SIZE,
                    height=factory.height or DEFAULT_VIDEO_SIZE,
                    chunk_ms=chunk_ms,
                    lookahead_ms=LOOKAHEAD_MS,
                    render_lead_ms=render_lead_or_chunk_ms(
                        chunk_ms, factory.render_lead_ms
                    ),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def speech_video_stage() -> SpeechVideoStageConfig:
    return SpeechVideoStageConfig(
        name=SPEECH_VIDEO_STAGE,
        process=SPEECH_VIDEO_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.musetalk.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "SPEECH_VIDEO_STAGE",
    "SpeechVideoFactoryArgs",
    "SpeechVideoStageConfig",
    "speech_video_stage",
]
