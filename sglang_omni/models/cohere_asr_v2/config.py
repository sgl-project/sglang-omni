# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Cohere ASR v2."""

from __future__ import annotations

from typing import ClassVar

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)

PACKAGE = "sglang_omni.models.cohere_asr_v2"


class CohereAsrV2PipelineConfig(PipelineConfig):
    """Single-stage ASR pipeline for Cohere ASR v2 checkpoints."""

    architecture: ClassVar[str] = "CohereAsrV2ForConditionalGeneration"
    allow_audio_chunking: ClassVar[bool] = True
    # The feature extractor keeps clips up to max_audio_clip_s - overlap_chunk_second
    # (35 - 5 s in processor_config.json) whole and splits longer ones itself.
    max_native_clip_s: ClassVar[float] = 30.0
    # note (0xjeffro): the model card reports language detection degrading below
    # 4 s and advises merging shorter segments, so no final chunk is shorter.
    min_tail_s: ClassVar[float] = 4.0
    # A bounded WAV/FLAC header read costs less than the worker-thread hop it saves before admission.
    probe_wav_flac_duration_on_event_loop: ClassVar[bool] = True

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "asr": EngineStageConfig,
    }

    @classmethod
    def mem_fraction_role_to_stage(cls) -> dict[str, str]:
        return {"asr": "asr"}

    @classmethod
    def generation_sglang_role_to_stage(cls) -> dict[str, str]:
        return {"generation": "asr"}

    model_path: str
    entry_stage: str = "asr"
    stages: list[StageConfig] = [
        EngineStageConfig(
            name="asr",
            process="asr",
            factory_path=f"{PACKAGE}.stages.create_sglang_cohere_asr_v2_executor",
            factory=FactoryArgs(
                max_running_requests=64,
                stream_emit_interval_s=0.05,
                enable_pre_lm_encoder=True,
                pre_lm_max_batch_size=8,
                pre_lm_max_batch_wait_ms=0.0,
                enable_encoder_cuda_graph=True,
                wake_on_admission_ready=True,
                # Decode graph replays reuse the cross-attention plan of an unchanged batch.
                reuse_decode_cross_attention_plan=True,
                # Decode graph replays skip input writes whose bytes are already in place.
                fast_decode_replay_fill=True,
                # Decode graphs build the self-attention indices and record the
                # greedy argmax, so the host only plans changed self-attention.
                decode_in_graph_metadata=True,
                # Request builds (audio decode, plus resampling and log-mel
                # features where the encoder does not compute them on its device)
                # run on worker threads so the scheduler thread keeps decoding,
                # and the async decode lookahead overlaps the next step's host work.
                request_build_max_workers=4,
                request_build_max_pending=16,
                early_request_builds=True,
                enable_async_decode=True,
                async_decode_min_batch_size=1,
                # A prefill waits up to 6 ms for a second request whose build is
                # already running, so two clips share one prefill step instead of
                # two; it never waits when no build is pending.
                prefill_coalesce_requests=2,
                prefill_coalesce_wait_ms=6.0,
                prefill_coalesce_when_idle=True,
                prefill_coalesce_requires_pending_builds=True,
                prefill_coalesce_after_builds_during_decode=False,
                # Prefill replays the decoder body from breakable CUDA graphs,
                # one per admissible request count, with attention run eagerly
                # between the captured segments.
                enable_prefill_cuda_graph=True,
                # The encoder resamples audio and computes log-mel features on its device.
                enable_device_mel_features=True,
                enable_device_resample=True,
                # Each encoder graph replay computes those features before the encoder.
                encoder_graph_mel_frontend=True,
                # Fused encoder kernels that keep every bit: one rotary launch per
                # layer, the macaron scale folded into the feed-forward weights.
                encoder_exact_fusions=True,
                # A whole-prompt prefill joins the running decode rows in one
                # step instead of holding them back for a step.
                mixed_prefill_decode=True,
                # The scheduler thread does not log a line for every prefill batch; decode batch lines and metrics stay.
                skip_prefill_batch_log=True,
            ),
            gpu=0,
            terminal=True,
        )
    ]


EntryClass = CohereAsrV2PipelineConfig
