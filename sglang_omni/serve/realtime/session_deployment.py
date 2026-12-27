# SPDX-License-Identifier: Apache-2.0
"""Serve an audio Session graph through its declared realtime ports."""

from sglang_omni.client.client import Client
from sglang_omni.config.session_audio import AudioSessionPipelineConfig
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.session_bridge import SessionBridge, capabilities_of


def build_realtime_deployment(
    client: Client, pipeline_config: AudioSessionPipelineConfig
) -> RealtimeDeployment:
    ports = pipeline_config.session_ports()
    graph = pipeline_config.session_graph()
    limits = pipeline_config.session_limits()
    supports_priority_output_control = (
        graph is not None
        and graph.reply_owner is not None
        and ports.output is not None
        and not ports.plugin_output
    )
    supports_tentative_barge_in = (
        supports_priority_output_control
        and graph.tentative_barge_in_sources is not None
    )
    return RealtimeDeployment(
        capabilities=capabilities_of(
            ports,
            supports_priority_output_control=supports_priority_output_control,
            supports_tentative_barge_in=supports_tentative_barge_in,
        ),
        adapter_factory=lambda: SessionBridge(client, ports, limits=limits),
        limits=runtime_limits_for_pipeline(pipeline_config),
        session_limits=limits,
    )
