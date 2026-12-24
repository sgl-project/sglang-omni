# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Qwen3-ASR."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar

from pydantic import Field

from sglang_omni.config import (
    AudioChunkingConfig,
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    RealtimeTranscriptionConfig,
    ResolvedAudioChunking,
    StageConfig,
)
from sglang_omni.models.qwen3_asr.audio_lengths import QWEN3_ASR_MAX_INPUT_SECONDS
from sglang_omni.models.qwen3_asr.streaming import Qwen3ASRStreamingStrategy
from sglang_omni.platforms import current_platform

_PKG = "sglang_omni.models.qwen3_asr"

QWEN3_ASR_AUDIO_CHUNKING = AudioChunkingConfig(
    max_audio_clip_s=30.0,
)

# The Torch MPS path is qualified only through this duration. Keep this
# backend limit separate from the operator's chunk size: the latter defaults
# to 30s for scheduling, while a stream can safely use the qualified 60s cap.
QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS = 60.0


class Qwen3ASRFactoryArgs(FactoryArgs):
    """Qwen3-ASR's own constructor knobs, typed like the shared ones."""

    enable_encoder_cuda_graph: bool | None = None
    enable_pre_lm_encoder: bool | None = None
    pre_lm_cache_max_entries: int | None = Field(default=None, ge=1)
    pre_lm_cache_size_bytes: int | None = Field(default=None, ge=1)
    pre_lm_max_batch_size: int | None = Field(default=None, ge=1)
    pre_lm_max_batch_wait_ms: int | None = Field(default=None, ge=0)


class Qwen3ASRStageConfig(EngineStageConfig):
    factory: Qwen3ASRFactoryArgs = Field(default_factory=Qwen3ASRFactoryArgs)


class Qwen3ASRPipelineConfig(PipelineConfig):
    """Single-stage batched ASR pipeline for Qwen3-ASR checkpoints."""

    architecture: ClassVar[str] = "Qwen3ASRForConditionalGeneration"
    allow_audio_chunking: ClassVar[bool] = True
    max_native_clip_s: ClassVar[float] = float(QWEN3_ASR_MAX_INPUT_SECONDS)
    audio_chunking: AudioChunkingConfig = QWEN3_ASR_AUDIO_CHUNKING
    realtime_transcription: ClassVar[RealtimeTranscriptionConfig] = (
        RealtimeTranscriptionConfig(
            strategy_cls=Qwen3ASRStreamingStrategy,
            server_vad=True,
            max_segment_s=30.0,
        )
    )

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": Qwen3ASRStageConfig,
    }

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        Qwen3ASRStageConfig(
            name="asr",
            process="asr",
            factory_path=f"{_PKG}.stages.create_sglang_qwen3_asr_executor",
            # Note (Jeffro): max_new_tokens is the floor for the per-request
            # output budget. The request builder will scale the actual budget
            # with audio duration.
            factory=Qwen3ASRFactoryArgs(
                max_new_tokens=128,
                enable_pre_lm_encoder=True,
                pre_lm_cache_max_entries=4096,
                pre_lm_cache_size_bytes=2 * 1024**3,
                pre_lm_max_batch_size=8,
                pre_lm_max_batch_wait_ms=0,
                request_build_max_workers=8,
                request_build_max_pending=32,
                prefill_coalesce_requests=16,
                prefill_coalesce_wait_ms=40,
                prefill_coalesce_when_idle=True,
                prefill_coalesce_requires_pending_builds=True,
            ),
            engine=EngineArgs(
                max_running_requests=64,
                enable_torch_compile=True,
                torch_compile_max_bs=2,
            ),
            gpu=0,
            terminal=True,
        )
    ]

    def stage_factory_kwargs(self, stage_name: str) -> Mapping[str, object]:
        if stage_name != "asr":
            return super().stage_factory_kwargs(stage_name)
        else:
            pass
        # Chat sends the whole clip in one pass, so it takes the streaming clip
        # limit and the operator's per-request total.
        chunking = self.resolved_audio_chunking
        max_chat_audio_s = chunking.stream_clip_limit_s
        if chunking.max_total_audio_s is not None:
            max_chat_audio_s = min(max_chat_audio_s, chunking.max_total_audio_s)
        else:
            pass
        kwargs: dict[str, object] = {"max_chat_audio_s": max_chat_audio_s}
        if current_platform.is_cpu():
            kwargs["enable_encoder_cuda_graph"] = False
        else:
            pass
        return kwargs

    def resolved_env_defaults(self) -> dict[str, str]:
        # Set before worker startup: torch_npu caches its Host queue settings.
        if current_platform.is_npu():
            return {"PER_STREAM_QUEUE": "1", **self.env_defaults}
        else:
            return dict(self.env_defaults)

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        env_defaults = super().resolved_stage_env_defaults(stage_name)
        env_defaults.setdefault("SGLANG_ENABLE_METADATA_GLUE_GRAPH", "1")
        # note (ratish): max-autotune races each kernel's configs at boot; the post-attention norm times 5 to 15 us per boot whatever the config, so a slower config can win and serve until restart.
        env_defaults.setdefault("SGLANG_TORCH_COMPILE_MODE", "default")
        if current_platform.is_cuda():
            # note (ratish): a graph load whose batch and token count are not padded skips the reset pass over its input slots, and its dense integer inputs copy in one launch.
            env_defaults.setdefault("SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH", "1")
        else:
            pass
        return env_defaults

    @property
    def resolved_audio_chunking(self) -> ResolvedAudioChunking:
        policy = super().resolved_audio_chunking
        if not current_platform.is_mps():
            return policy
        else:
            pass

        if policy.max_audio_clip_s > QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS:
            raise ValueError(
                "Qwen3-ASR Torch MPS supports "
                "audio_chunking.max_audio_clip_s up to "
                f"{QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS:g}s"
            )
        else:
            pass

        # Note (yexiaodong): Torch MPS currently uses one clip shape for the
        # encoder path. Keep its native and whole-upload limits within the
        # qualified cap, while retaining the independently configurable chunk
        # size for non-streaming scheduling.
        max_total_audio_s = policy.max_total_audio_s
        if (
            max_total_audio_s is None
            or max_total_audio_s > QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS
        ):
            max_total_audio_s = QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS
        else:
            pass
        return replace(
            policy,
            max_native_clip_s=QWEN3_ASR_TORCH_MPS_MAX_AUDIO_SECONDS,
            max_total_audio_s=max_total_audio_s,
        )


EntryClass = Qwen3ASRPipelineConfig
