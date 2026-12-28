# SPDX-License-Identifier: Apache-2.0
"""Uploaded and live audio diarization using native Sortformer inference."""

from typing import ClassVar

from sglang_omni.config import FactoryArgs, PipelineConfig, StageConfig
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import bounded_intraop_threads

CPU_MAX_INTRAOP_THREADS = 32  # measured on Xeon 6980P: without the Intel OpenMP preload a 28 s upload takes 2.3 s with a NUMA node's 128 threads and 0.15 s with 32


class NemotronDiarizationPipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = "Nemotron3DiarizationForAudioFrameClassification"

    stages: list[StageConfig] = [
        StageConfig(
            name="diarization",
            process="diarization",
            factory_path="sglang_omni.models.nemotron_diarization.stages.create_diarization_executor",
            factory=FactoryArgs(
                profile="offline",
                max_concurrency=1,
                max_live_sessions=8,
                max_running_requests=16,
                max_queued_requests=64,
            ),
            gpu=0,
            terminal=True,
        )
    ]

    def resolved_env_defaults(self) -> dict[str, str]:
        if current_platform.is_cpu():
            thread_budget = bounded_intraop_threads(
                worker_count=1, max_threads=CPU_MAX_INTRAOP_THREADS
            )
            # Every concurrent chunk runs its own OpenMP team, so the teams share one budget.
            max_concurrency = self.stage_named("diarization").factory.max_concurrency
            thread_count = max(thread_budget // max(max_concurrency, 1), 1)
            return {"OMP_NUM_THREADS": str(thread_count), **self.env_defaults}
        else:
            return dict(self.env_defaults)


EntryClass = NemotronDiarizationPipelineConfig
