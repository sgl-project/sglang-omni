# SPDX-License-Identifier: Apache-2.0
"""Serve the voice variant of LLaVA-OneVision-2.5 on /v1/realtime, and tell its clients whether it speaks without being asked."""

from __future__ import annotations

from dataclasses import replace

from sglang_omni.client.client import Client
from sglang_omni.models.llava_onevision2_5.voice_pipeline import (
    LlavaOnevision25VoicePipelineConfig,
)
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.session_deployment import build_realtime_deployment


def build_voice_deployment(
    client: Client, pipeline_config: LlavaOnevision25VoicePipelineConfig
) -> RealtimeDeployment:
    deployment = build_realtime_deployment(client, pipeline_config)
    capabilities = replace(
        deployment.capabilities, proactive_output=pipeline_config.is_proactive
    )
    return replace(deployment, capabilities=capabilities)
