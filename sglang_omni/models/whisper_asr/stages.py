# SPDX-License-Identifier: Apache-2.0
"""Stage factory for SGLang-backed Whisper ASR inference."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from sglang_omni.models.whisper_asr.config import WhisperASRFactoryArgs


def create_sglang_whisper_asr_executor(
    model_path: str,
    *,
    encoder_attention_backend: Literal["auto", "sdpa", "fa4"] | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "float16",
    max_running_requests: int = 64,
    max_new_tokens: int = 256,
    stream_emit_interval_s: float = 0.05,
    mem_fraction_static: float = 0.85,
    enable_encoder_cuda_graph: bool = False,
    enable_dense_prefill_cuda_graph: bool = False,
    enable_shared_beam_cross_attention: bool = False,
    cpu_intra_op_threads: int | None = None,
    encoder_graph_batch_buckets: list[int] | None = None,
    request_build_max_workers: int = 8,
    enable_async_decode: bool = True,
    async_decode_min_batch_size: int = 1,
    request_build_max_pending: int | None = 16,
    prefill_coalesce_requests: int = 2,
    prefill_coalesce_wait_ms: float = 6.0,
    prefill_coalesce_when_idle: bool = True,
    prefill_coalesce_requires_pending_builds: bool = True,
    prefill_coalesce_after_builds_during_decode: bool = False,
    pre_lm_pipeline_batches: bool = False,
    enable_pre_lm_encoder: bool = True,
    pre_lm_cache_max_entries: int = 1024,
    pre_lm_cache_size_bytes: int | None = None,
    pre_lm_max_batch_size: int = 8,
    pre_lm_max_batch_wait_ms: int = 0,
    pre_lm_cache_pin_host_memory: bool = True,
    total_gpu_memory_fraction: float | None = None,
    process_total_gpu_memory_fraction: float | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
):
    from sglang_omni.models.whisper_asr.engine_builder import WhisperASREngineBuilder

    if encoder_attention_backend is None:
        encoder_attention_backend = WhisperASRFactoryArgs().encoder_attention_backend
    else:
        pass
    memory_kwargs: dict[str, float] = {}
    if total_gpu_memory_fraction is not None:
        memory_kwargs["total_gpu_memory_fraction"] = total_gpu_memory_fraction
    else:
        pass
    if process_total_gpu_memory_fraction is not None:
        memory_kwargs["process_total_gpu_memory_fraction"] = (
            process_total_gpu_memory_fraction
        )
    else:
        pass
    return WhisperASREngineBuilder(
        encoder_attention_backend=encoder_attention_backend,
        max_running_requests=max_running_requests,
        mem_fraction_static=mem_fraction_static,
        max_new_tokens=max_new_tokens,
        stream_emit_interval_s=stream_emit_interval_s,
        enable_encoder_cuda_graph=enable_encoder_cuda_graph,
        enable_dense_prefill_cuda_graph=enable_dense_prefill_cuda_graph,
        enable_shared_beam_cross_attention=enable_shared_beam_cross_attention,
        cpu_intra_op_threads=cpu_intra_op_threads,
        encoder_graph_batch_buckets=encoder_graph_batch_buckets,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        request_build_max_workers=request_build_max_workers,
        request_build_max_pending=request_build_max_pending,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        prefill_coalesce_when_idle=prefill_coalesce_when_idle,
        prefill_coalesce_requires_pending_builds=(
            prefill_coalesce_requires_pending_builds
        ),
        prefill_coalesce_after_builds_during_decode=(
            prefill_coalesce_after_builds_during_decode
        ),
        pre_lm_pipeline_batches=pre_lm_pipeline_batches,
        enable_pre_lm_encoder=enable_pre_lm_encoder,
        pre_lm_cache_max_entries=pre_lm_cache_max_entries,
        pre_lm_cache_size_bytes=pre_lm_cache_size_bytes,
        pre_lm_max_batch_size=pre_lm_max_batch_size,
        pre_lm_max_batch_wait_ms=pre_lm_max_batch_wait_ms,
        pre_lm_cache_pin_host_memory=pre_lm_cache_pin_host_memory,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        **memory_kwargs,
    )


def create_whisper_asr_executor(*args, **kwargs):
    return create_sglang_whisper_asr_executor(*args, **kwargs)


create_sglang_whisper_asr_executor.supports_process_scoped_gpu_memory_fraction = True
create_whisper_asr_executor.supports_process_scoped_gpu_memory_fraction = True


__all__ = ["create_sglang_whisper_asr_executor", "create_whisper_asr_executor"]
