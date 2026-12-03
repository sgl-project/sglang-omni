# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.flashhead.formats import jpeg_frame_port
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
# Note (Junnan Li): The Lite release generates 33 frames at a time, the first 9 of them the previous chunk's last frames, so a chunk adds 24 new frames.
DEFAULT_CHUNK_MS = 960.0
# Note (Junnan Li): FlashHead's streaming mode reads no speech past a chunk's last frame.
LOOKAHEAD_MS = 0.0


def render_lead_or_chunk_ms(chunk_ms: float, render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return chunk_ms if render_lead_ms is None else render_lead_ms


class FlashHeadFactoryArgs(FactoryArgs):
    portrait: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    chunk_ms: float | None = Field(default=None, gt=0)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)


class FlashHeadStageConfig(StageConfig):
    factory: FlashHeadFactoryArgs = Field(default_factory=FlashHeadFactoryArgs)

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
                    width=VIDEO_SIZE,
                    height=VIDEO_SIZE,
                    chunk_ms=chunk_ms,
                    lookahead_ms=LOOKAHEAD_MS,
                    render_lead_ms=render_lead_or_chunk_ms(
                        chunk_ms, factory.render_lead_ms
                    ),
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
    "FLASHHEAD_STAGE",
    "FlashHeadFactoryArgs",
    "FlashHeadStageConfig",
    "flashhead_stage",
]
