# SPDX-License-Identifier: Apache-2.0
"""The speech_video stage and what its node of a Session graph accepts and publishes."""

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
# The defaults describe a worker of 512x512 frames at 25 fps, five frames a chunk; the stage checks them against its workers' /info.
DEFAULT_VIDEO_FPS = 25
DEFAULT_VIDEO_SIZE = 512
DEFAULT_CHUNK_MS = 200.0
DEFAULT_LOOKAHEAD_MS = 0.0


def render_lead_or_chunk_ms(chunk_ms: float, render_lead_ms: float | None) -> float:
    """The render lead the stage uses: one chunk unless configured."""
    return chunk_ms if render_lead_ms is None else render_lead_ms


class SpeechVideoFactoryArgs(FactoryArgs):
    """A talking-head model's workers and the frames they encode."""

    worker_urls: list[str] | None = Field(default=None, min_length=1)
    "The model's worker services, one http://host:port each (examples/speech_avatar_workers); each renders one chunk at a time, of any Session."
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    "The rate of the speech node's pcm_f32le reply audio."
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    "The rate of the Session input's pcm16 audio, 16 kHz unless the speech node takes another."
    fps: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=16)
    height: int | None = Field(default=None, ge=16)
    chunk_ms: float | None = Field(default=None, gt=0)
    "How long the workers' chunk lasts; the stage checks it against their /info and announces it to clients."
    lookahead_ms: float | None = Field(default=None, ge=0)
    "How much of the agent's speech past a chunk its window reads."
    render_lead_ms: float | None = Field(default=None, ge=0)
    "How far past the frame the node has reached a reply starts: the time its first chunk has to render before that frame plays. One chunk by default, which a worker that keeps real time always renders within; the workers' chunk time on their GPU starts replies sooner."
    tail_ms: float | None = Field(default=None, ge=0)
    "Chunks keep rendering this long past a reply, so the mouth settles before the picture holds."
    sessions_per_worker: int | None = Field(default=None, ge=1)
    "Sessions one worker keeps at real time; the stage holds this many per worker."


class SpeechVideoStageConfig(StageConfig):
    factory: SpeechVideoFactoryArgs = Field(default_factory=SpeechVideoFactoryArgs)

    def session_ports(self) -> SessionPorts:
        """The node reads the Session input's audio as its clock and publishes one jpeg_frame port of its configured frames."""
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
