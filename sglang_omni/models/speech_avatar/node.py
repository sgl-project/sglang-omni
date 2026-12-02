# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.speech_avatar.formats import jpeg_frame_port
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

SPEECH_VIDEO_STAGE = "speech_video"
DEFAULT_VIDEO_FPS = 25
DEFAULT_VIDEO_SIZE = 512
DEFAULT_CHUNK_MS = 200.0
DEFAULT_LOOKAHEAD_MS = 0.0


def render_lead_or_chunk_ms(chunk_ms: float, render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A worker that keeps real time renders a chunk within one chunk's time.
    return chunk_ms if render_lead_ms is None else render_lead_ms


class SpeechVideoFactoryArgs(FactoryArgs):
    worker_urls: list[str] | None = Field(default=None, min_length=1)
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    fps: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=16)
    height: int | None = Field(default=None, ge=16)
    chunk_ms: float | None = Field(default=None, gt=0)
    lookahead_ms: float | None = Field(default=None, ge=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    sessions_per_worker: int | None = Field(default=None, ge=1)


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
                    fps=factory.fps or DEFAULT_VIDEO_FPS,
                    width=factory.width or DEFAULT_VIDEO_SIZE,
                    height=factory.height or DEFAULT_VIDEO_SIZE,
                    chunk_ms=chunk_ms,
                    lookahead_ms=factory.lookahead_ms or DEFAULT_LOOKAHEAD_MS,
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
        terminal=True,
        factory_path="sglang_omni.models.speech_avatar.worker.create_scheduler",
    )


__all__ = [
    "SPEECH_VIDEO_STAGE",
    "SpeechVideoFactoryArgs",
    "SpeechVideoStageConfig",
    "speech_video_stage",
]
