# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from sglang_omni.config import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.moss_transcribe_diarize import (  # noqa: F401
    hf_config as _hf_config,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import bounded_intraop_threads

_PKG = "sglang_omni.models.moss_transcribe_diarize"
_REQUEST_BUILD_MAX_WORKERS = 8
_ENCODER_MAX_BATCH_SIZE = 2
_ENCODER_CACHE_SIZE_BYTES = 4 * 1024**3
_MAX_PIPELINE_INTRAOP_THREADS = 8
CPU_MAX_RUNNING_REQUESTS = 4  # measured on Xeon 6980P: 56 GiB of host RAM at 131072 tokens each; 4 requests at once finish 2.5x sooner than back to back


class MossTDFactoryArgs(FactoryArgs):
    """MOSS-TD's own constructor knobs, typed like the shared ones."""

    encoder_cache_size_bytes: int | None = Field(default=None, ge=0)
    encoder_max_batch_size: int | None = Field(default=None, ge=1)
    enable_trimmed_fbank: bool = True


class MossTDStageConfig(EngineStageConfig):
    factory: MossTDFactoryArgs = Field(default_factory=MossTDFactoryArgs)


class MossTranscribeDiarizePipelineConfig(PipelineConfig):
    """Single-stage batched ASR/diarization pipeline for MOSS-TD checkpoints."""

    architecture: ClassVar[str] = "MossTranscribeDiarizeForConditionalGeneration"
    requires_model_capabilities: ClassVar[bool] = True
    server_warmup_request_factory: ClassVar[str] = (
        "sglang_omni.serve.server_warmup.build_transcription_warmup_request"
    )

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": MossTDStageConfig,
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        MossTDStageConfig(
            name="asr",
            process="asr",
            factory_path=f"{_PKG}.stages.create_sglang_moss_transcribe_diarize_executor",
            factory=MossTDFactoryArgs(
                encoder_cache_size_bytes=4 * 1024**3,
                encoder_max_batch_size=_ENCODER_MAX_BATCH_SIZE,
                request_build_max_workers=_REQUEST_BUILD_MAX_WORKERS,
                request_build_max_pending=16,
                prefill_coalesce_requests=4,
                prefill_coalesce_wait_ms=12,
                prefill_coalesce_when_idle=True,
                prefill_coalesce_requires_pending_builds=True,
            ),
            engine=EngineArgs(
                # Note (Jiaxin Deng): 16 left half of a C32 load queued behind
                # idle GPU time; 64 matches the other ASR stages.
                max_running_requests=64,
                enable_torch_compile=True,
                torch_compile_max_bs=4,
            ),
            gpu=0,
            terminal=True,
        )
    ]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, int]:
        if stage_name == "asr":
            return {"encoder_cache_size_bytes": _ENCODER_CACHE_SIZE_BYTES}
        else:
            pass
        return {}

    def model_post_init(self, __context: object = None) -> None:
        """On CPU, default to fewer running requests, each of which the engine builder sizes the KV pool to hold at full context; written stages keep their own value."""
        super().model_post_init(__context)
        if current_platform.is_cpu() and "stages" not in self.model_fields_set:
            self.stage_named("asr").engine.max_running_requests = (
                CPU_MAX_RUNNING_REQUESTS
            )
        else:
            pass

    def resolved_env_defaults(self) -> dict[str, str]:
        asr_stage = next(stage for stage in self.stages if stage.name == "asr")
        configured_workers = asr_stage.factory.request_build_max_workers
        request_build_workers = max(
            int(
                configured_workers
                if configured_workers is not None
                else _REQUEST_BUILD_MAX_WORKERS
            ),
            1,
        )
        # Request builders run torch/OpenMP-backed fbank extraction on CPU
        # threads inside the asr stage process. Without a bound, each of the
        # eight concurrent builders spawns a machine-sized OMP team; under a
        # cgroup CPU quota the oversubscription starves the scheduler thread
        # mid-prefill (50-300ms host stalls that gate streaming decode). The
        # env must be in place before the spawned stage process imports Torch.
        # Derived at launch so a rebuilt config re-derives from the resolved
        # worker count; a written env_defaults entry wins.
        derived = {
            "OMP_NUM_THREADS": str(
                bounded_intraop_threads(
                    worker_count=request_build_workers,
                    max_threads=_MAX_PIPELINE_INTRAOP_THREADS,
                )
            )
        }
        if current_platform.is_npu():
            # torch_npu reads its host task-queue mode once when the stage
            # process starts. The shared queue lets a decode-graph replay
            # overlap the graph update that rebinds the KV lengths, which
            # deadlocks the scheduler until the request times out.
            derived["PER_STREAM_QUEUE"] = "1"
        elif current_platform.is_cuda():
            # note (ratish): a graph load whose batch and token count are not padded skips the reset pass over its input slots, and its dense integer inputs copy in one launch.
            derived["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] = "1"
        else:
            pass
        return {**derived, **self.env_defaults}


EntryClass = MossTranscribeDiarizePipelineConfig
