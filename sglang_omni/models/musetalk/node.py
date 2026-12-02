# SPDX-License-Identifier: Apache-2.0
"""The speech_video stage and what its node of a Session graph accepts and publishes."""

from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.musetalk.formats import jpeg_frame_port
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


def render_lead_or_chunk_ms(chunk_ms: float, render_lead_ms: float | None) -> float:
    return chunk_ms if render_lead_ms is None else render_lead_ms


class SpeechVideoFactoryArgs(FactoryArgs):
    avatar_dir: str | None = None
    "An avatar prepared by MuseTalk's realtime mode (scripts/realtime_inference.py, preparation: True)."
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    "The rate of the speech node's pcm_f32le reply audio."
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    "The rate of the Session input's pcm16 audio, 16 kHz unless the speech node takes another."
    width: int | None = Field(default=None, ge=16)
    height: int | None = Field(default=None, ge=16)
    chunk_ms: float | None = Field(default=None, gt=0)
    "A whole number of 40 ms frames."
    render_lead_ms: float | None = Field(default=None, ge=0)
    "How far past the frame the node has reached a reply starts: the time its first chunk has to render before that frame plays. One chunk by default."
    tail_ms: float | None = Field(default=None, ge=0)
    "Chunks keep rendering this long past a reply, so the mouth settles before the picture holds."
    max_open_sessions: int | None = Field(default=None, ge=1)


class SpeechVideoStageConfig(StageConfig):
    factory: SpeechVideoFactoryArgs = Field(default_factory=SpeechVideoFactoryArgs)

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
    "SPEECH_VIDEO_STAGE",
    "SpeechVideoFactoryArgs",
    "SpeechVideoStageConfig",
    "speech_video_stage",
]
