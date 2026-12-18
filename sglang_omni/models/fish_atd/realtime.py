# SPDX-License-Identifier: Apache-2.0
"""Serve the single-session ATD deployment over /v1/realtime."""

from dataclasses import replace

from sglang_omni.client.client import Client
from sglang_omni.models.fish_atd.config import FishAtdPipelineConfig
from sglang_omni.serve.realtime import session_deployment
from sglang_omni.serve.realtime.manager import RealtimeDeployment


def build_realtime_deployment(
    client: Client, pipeline_config: FishAtdPipelineConfig
) -> RealtimeDeployment:
    """One preloaded engine admits one connection; its ports declare the decisions."""
    return replace(
        session_deployment.build_realtime_deployment(client, pipeline_config),
        max_connections=pipeline_config.max_sessions,
    )
