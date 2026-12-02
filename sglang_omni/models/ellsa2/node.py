# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Literal

from pydantic import Field

from sglang_omni.config.schema import FactoryArgs, StageConfig
from sglang_omni.models.ellsa2.formats import SMPLH_FLAME_MOTION_PORT
from sglang_omni.proto.streams import (
    PCM16,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SESSION_UNIT_MS,
    AudioPort,
    SessionPorts,
)

MOTION_STAGE = "ellsa2_motion"
CHECKPOINT_REPO = "tsinghua-ee/ELLSA2"
DATA_REPO = "tsinghua-ee/ELLSA2_data"
DEFAULT_STYLE = "r2d_00073"
SESSION_PORTS = SessionPorts(
    input=(AudioPort(PCM16, SESSION_INPUT_SAMPLE_RATE_HZ),),
    output=None,
    unit_ms=SESSION_UNIT_MS,
    plugin_output=(SMPLH_FLAME_MOTION_PORT,),
)


class MotionFactoryArgs(FactoryArgs):
    model_path: str = CHECKPOINT_REPO
    data_path: str = DATA_REPO
    style: str = DEFAULT_STYLE
    speech_sample_rate_hz: int | None = Field(default=None, gt=0)
    encoder_attn_implementation: Literal["sdpa", "flash_attention_2"] = "sdpa"
    cudnn_attention: bool = False
    # Note (Junnan Li): Off runs the reference's path for parity checks; the batched path matches the reference's codes only in distribution.
    kv_batch: bool = True
    cuda_graphs: bool = True
    max_open_sessions: int | None = Field(default=None, ge=1)


class MotionStageConfig(StageConfig):
    factory: MotionFactoryArgs = Field(default_factory=MotionFactoryArgs)


def motion_stage() -> MotionStageConfig:
    return MotionStageConfig(
        name=MOTION_STAGE,
        process=MOTION_STAGE,
        gpu=0,
        terminal=True,
        factory_path="sglang_omni.models.ellsa2.session.create_scheduler",
    )
