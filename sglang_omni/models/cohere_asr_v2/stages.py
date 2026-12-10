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
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
