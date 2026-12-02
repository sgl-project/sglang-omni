# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from sglang_omni.client.client import Client
from sglang_omni.models.miburi.config import MiburiPipelineConfig
from sglang_omni.models.personaplex.realtime import (
    create_realtime_deployment as create_speech_deployment,
)
from sglang_omni.serve.realtime.manager import RealtimeDeployment


def create_realtime_deployment(
    client: Client, pipeline_config: MiburiPipelineConfig
) -> RealtimeDeployment:
    # Note (Junnan Li): The PersonaPlex deployment lists voices from model_path, which must be the speech backbone here.
    return create_speech_deployment(
        client,
        pipeline_config.model_copy(
            update={"model_path": pipeline_config.speech_model_path}
        ),
    )


__all__ = ["create_realtime_deployment"]
