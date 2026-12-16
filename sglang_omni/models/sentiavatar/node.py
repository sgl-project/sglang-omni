# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pydantic import Field

from sglang_omni.config.schema import EngineStageConfig, FactoryArgs
from sglang_omni.models.sentiavatar.formats import bvh_motion_port
from sglang_omni.models.speech_video_common.node import ChunkRendererStageConfig
from sglang_omni.proto.avatar import AvatarSetting
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

SENTIAVATAR_STAGE = "sentiavatar"
# Note (Junnan Li): The motion codec decodes 20 fps frames; the release resamples them to 30 fps only on its way to a file.
FPS = 20
# Note (Junnan Li): The planner writes a keyframe every 4 audio tokens at 10 fps, so a chunk of two keyframe intervals starts on a keyframe.
KEYFRAME_MS = 400
CHUNK_FRAMES = 2 * KEYFRAME_MS * FPS // 1000
CHUNK_MS = CHUNK_FRAMES * 1000 / FPS
# Note (Junnan Li): One keyframe interval, so a chunk's last frames are infilled between planned keyframes instead of the release's repeated last frame.
DEFAULT_LOOKAHEAD_MS = KEYFRAME_MS
AVATAR_SETTINGS: tuple[AvatarSetting, ...] = ("seed",)


def render_lead_or_chunk_ms(render_lead_ms: float | None) -> float:
    # Note (Junnan Li): A renderer that keeps real time renders a chunk within one chunk's time.
    return CHUNK_MS if render_lead_ms is None else render_lead_ms


class SentiAvatarFactoryArgs(FactoryArgs):
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    action_text: str | None = None
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    lookahead_ms: int | None = Field(
        default=None, ge=KEYFRAME_MS, multiple_of=KEYFRAME_MS
    )
    render_lead_ms: float | None = Field(default=None, ge=0)
    tail_ms: float | None = Field(default=None, ge=0)
    max_open_sessions: int | None = Field(default=None, ge=1)
    meta_dir: str | None = None


class SentiAvatarStageConfig(ChunkRendererStageConfig, EngineStageConfig):
    factory: SentiAvatarFactoryArgs = Field(default_factory=SentiAvatarFactoryArgs)

    def check_launch_inputs(self) -> None:
        if self.factory.speech_sample_rate_hz is None:
            raise ValueError(
                f"stage {self.name} needs factory.speech_sample_rate_hz, the sample rate of the speech it animates"
            )
        else:
            pass

    def session_ports(self) -> SessionPorts:
        factory = self.factory
        return SessionPorts(
            input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
            output=None,
            unit_ms=SESSION_UNIT_MS,
            plugin_output=(
                bvh_motion_port(
                    fps=FPS,
                    chunk_ms=CHUNK_MS,
                    lookahead_ms=factory.lookahead_ms or DEFAULT_LOOKAHEAD_MS,
                    render_lead_ms=render_lead_or_chunk_ms(factory.render_lead_ms),
                    avatar_settings=AVATAR_SETTINGS,
                ),
            ),
        )


def sentiavatar_stage() -> SentiAvatarStageConfig:
    return SentiAvatarStageConfig(
        name=SENTIAVATAR_STAGE,
        process=SENTIAVATAR_STAGE,
        gpu=0,
        terminal=True,
        # Note (Junnan Li): The motion planner runs in an SGLang engine whose scheduler is a child process.
        allow_child_processes=True,
        factory_path="sglang_omni.models.sentiavatar.renderer.create_scheduler",
    )


__all__ = [
    "AVATAR_SETTINGS",
    "CHUNK_FRAMES",
    "CHUNK_MS",
    "DEFAULT_LOOKAHEAD_MS",
    "FPS",
    "SENTIAVATAR_STAGE",
    "SentiAvatarFactoryArgs",
    "SentiAvatarStageConfig",
    "sentiavatar_stage",
]
