# SPDX-License-Identifier: Apache-2.0
"""Stage factory for SGLang-backed Cohere ASR v2 inference."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.models.cohere_asr_v2.engine_builder import CohereAsrV2EngineBuilder
from sglang_omni.models.cohere_asr_v2.request_builders import CohereAsrV2RequestData
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


def create_sglang_cohere_asr_v2_executor(
    model_path: str,
    *,
    max_running_requests: int,
    stream_emit_interval_s: float,
    enable_pre_lm_encoder: bool,
    pre_lm_max_batch_size: int,
    pre_lm_max_batch_wait_ms: float,
    enable_encoder_cuda_graph: bool,
    encoder_exact_fusions: bool = False,
    wake_on_admission_ready: bool = False,
    enable_prefill_cuda_graph: bool = False,
    reuse_decode_cross_attention_plan: bool = False,
    fast_decode_replay_fill: bool = False,
    decode_in_graph_metadata: bool = False,
    request_build_max_workers: int = 1,
    request_build_max_pending: int | None = None,
    early_request_builds: bool = False,
    enable_async_decode: bool = False,
    async_decode_min_batch_size: int = 1,
    prefill_drain_below_batch_size: int | None = None,
    async_decode_resolve_before_prefill: bool = False,
    prefill_coalesce_requests: int = 0,
    prefill_coalesce_wait_ms: float = 60.0,
    prefill_coalesce_when_idle: bool = False,
    prefill_coalesce_requires_pending_builds: bool = False,
    prefill_coalesce_after_builds_during_decode: bool = False,
    enable_device_mel_features: bool = False,
    enable_device_resample: bool = False,
    encoder_graph_mel_frontend: bool = False,
    mixed_prefill_decode: bool = False,
    skip_prefill_batch_log: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[CohereAsrV2RequestData]:
    return CohereAsrV2EngineBuilder(
        max_running_requests=max_running_requests,
        stream_emit_interval_s=stream_emit_interval_s,
        enable_pre_lm_encoder=enable_pre_lm_encoder,
        pre_lm_max_batch_size=pre_lm_max_batch_size,
        pre_lm_max_batch_wait_ms=pre_lm_max_batch_wait_ms,
        enable_encoder_cuda_graph=enable_encoder_cuda_graph,
        encoder_exact_fusions=encoder_exact_fusions,
        wake_on_admission_ready=wake_on_admission_ready,
        enable_prefill_cuda_graph=enable_prefill_cuda_graph,
        reuse_decode_cross_attention_plan=reuse_decode_cross_attention_plan,
        fast_decode_replay_fill=fast_decode_replay_fill,
        decode_in_graph_metadata=decode_in_graph_metadata,
        request_build_max_workers=request_build_max_workers,
        request_build_max_pending=request_build_max_pending,
        early_request_builds=early_request_builds,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        prefill_drain_below_batch_size=prefill_drain_below_batch_size,
        async_decode_resolve_before_prefill=async_decode_resolve_before_prefill,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        prefill_coalesce_when_idle=prefill_coalesce_when_idle,
        prefill_coalesce_requires_pending_builds=(
            prefill_coalesce_requires_pending_builds
        ),
        prefill_coalesce_after_builds_during_decode=(
            prefill_coalesce_after_builds_during_decode
        ),
        enable_device_mel_features=enable_device_mel_features,
        enable_device_resample=enable_device_resample,
        encoder_graph_mel_frontend=encoder_graph_mel_frontend,
        mixed_prefill_decode=mixed_prefill_decode,
        skip_prefill_batch_log=skip_prefill_batch_log,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
