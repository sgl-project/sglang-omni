# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.liveact.formats import jpeg_frame_port
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

LIVEACT_STAGE = "liveact"
FPS = 20
# Note (Junnan Li): A chunk is one model block of 8 latent frames.
CHUNK_FRAMES = 32
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): A block's speech window reaches two frames past its last frame.
LOOKAHEAD_FRAMES = 2
LOOKAHEAD_MS = LOOKAHEAD_FRAMES * 1000 / FPS
DEFAULT_WIDTH = 416
DEFAULT_HEIGHT = 720


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class LiveActFactoryArgs(FactoryArgs):
    image: str | None = None
    prompt: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=16)
    height: int | None = Field(default=None, ge=16)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)


class LiveActStageConfig(StageConfig):
    factory: LiveActFactoryArgs = Field(default_factory=LiveActFactoryArgs)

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
    "LIVEACT_STAGE",
    "LiveActFactoryArgs",
    "LiveActStageConfig",
    "liveact_stage",
]
