# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.liveavatar.formats import jpeg_frame_port
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

LIVEAVATAR_STAGE = "liveavatar"
FPS = 25
CHUNK_MS = 480.0
CONTEXT_MS = 1000.0
LOOKAHEAD_MS = 240.0
# Note (Junnan Li): the authors' real-time 720*400 area for a portrait reference such as their examples/fashion_blogger.jpg.
DEFAULT_WIDTH = 384
DEFAULT_HEIGHT = 704
# Note (Junnan Li): a block takes about 0.6 s through the DiT and the decoder, and a reply's first block also waits for its audio and look-ahead from the speech node.
RENDER_LEAD_MS = 1600.0
# Note (Junnan Li): the first block of a Session's second clip (the fifth) refills the attention sink and is slow, so primers render it before the first reply.
PRIME_CHUNKS = 5


class LiveAvatarFactoryArgs(FactoryArgs):
    image: str | None = None
    prompt: str | None = None
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    input_sample_rate_hz: int | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, ge=64, multiple_of=64)
    height: int | None = Field(default=None, ge=64, multiple_of=64)
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    prime_chunks: int | None = Field(default=None, ge=0)


class LiveAvatarStageConfig(StageConfig):
    factory: LiveAvatarFactoryArgs = Field(default_factory=LiveAvatarFactoryArgs)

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
                    render_lead_ms=(
                        RENDER_LEAD_MS
                        if factory.render_lead_ms is None
                        else factory.render_lead_ms
                    ),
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
    "LIVEAVATAR_STAGE",
    "LiveAvatarFactoryArgs",
    "LiveAvatarStageConfig",
    "liveavatar_stage",
]
