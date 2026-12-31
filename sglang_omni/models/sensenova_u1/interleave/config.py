# SPDX-License-Identifier: Apache-2.0
"""SenseNova-U1 interleaved serving: the shared UMM controller and one model stage per GPU replica."""

from __future__ import annotations

from sglang_omni.config import FactoryArgs, StageConfig
from sglang_omni.models.sensenova_u1.config import SenseNovaU1PipelineConfig
from sglang_omni.pipeline.umm import (
    CONTROLLER_FACTORY_PATH,
    OUTPUT_FACTORY_PATH,
    ROUTE_FN_PATH,
    STREAM_DONE_FN_PATH,
    UMMPipelineConfig,
)


class SenseNovaU1InterleavePipelineConfig(UMMPipelineConfig, SenseNovaU1PipelineConfig):
    """orchestrator (UMM controller with the SenseNova-U1 adapter) to interleave (the model's own loop, one request at a time per replica).

    Replicate the model with processes: {interleave: {num_replicas: N, replica_devices: [...]}}.
    """

    entry_stage: str = "orchestrator"
    stages: list[StageConfig] = [
        StageConfig(
            name="orchestrator",
            process="orchestrator",
            factory_path=CONTROLLER_FACTORY_PATH,
            factory=FactoryArgs(
                adapter="sglang_omni.models.sensenova_u1.interleave.umm.SenseNovaU1UMMAdapter",
                phases={"interleave": "interleave"},
                max_dispatches=1,
                # Up to 32 images and the text around each of them.
                max_outputs=65,
                max_active=256,
                # 32 inline 2048x2048 PNGs as base64 stay well below this.
                max_retained_bytes=2 * 1024 * 1024 * 1024,
                timeout_s=14400.0,
            ),
            next=["interleave", "output"],
            route_fn=ROUTE_FN_PATH,
            stream_to=["output"],
            stream_done_to_fn=STREAM_DONE_FN_PATH,
        ),
        StageConfig(
            name="output",
            process="orchestrator",
            factory_path=OUTPUT_FACTORY_PATH,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
        StageConfig(
            name="interleave",
            process="interleave",
            factory_path="sglang_omni.models.sensenova_u1.interleave.stage.create_interleave_scheduler",
            factory=FactoryArgs(),
            gpu=0,
            next="orchestrator",
        ),
    ]
