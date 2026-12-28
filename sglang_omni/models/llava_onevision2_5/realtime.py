# SPDX-License-Identifier: Apache-2.0
"""What the server needs to know about LLaVA-OneVision-2.5 sessions: how much output may wait for a client, and that they are on /v1/session."""

from __future__ import annotations

from typing import NoReturn

from sglang_omni.client.client import Client
from sglang_omni.models.llava_onevision2_5.config import (
    LlavaOnevision25SessionPipelineConfig,
)
from sglang_omni.proto.session import SessionLimits
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.types import Capabilities, ProtocolError

# note (Yanchuan): three answers send up to 60 chunks per second, so a client that stops reading for little more than a second would lose its session at the default of 64.
MAX_UNREAD_OUTPUT_CHUNKS = 1024


def refuse_realtime_session() -> NoReturn:
    raise ProtocolError(
        "not_supported",
        "this deployment takes frames and text on /v1/session and does not serve /v1/realtime, which is timed by audio",
    )


def build_realtime_deployment(
    client: Client, pipeline_config: LlavaOnevision25SessionPipelineConfig
) -> RealtimeDeployment:
    """The limits of every session on /v1/session; client is required by the factory interface."""
    return RealtimeDeployment(
        capabilities=Capabilities(input_modalities=()),
        adapter_factory=refuse_realtime_session,
        limits=runtime_limits_for_pipeline(pipeline_config),
        session_limits=SessionLimits(max_output_chunks=MAX_UNREAD_OUTPUT_CHUNKS),
    )
