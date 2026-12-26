# SPDX-License-Identifier: Apache-2.0
"""Run the built-in SGLang GLM-ASR model under the Omni scheduler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.models.glmasr import GlmAsrForConditionalGeneration
from transformers import GlmAsrConfig, GlmAsrProcessor

from sglang_omni.models.glm_asr.config import DEFAULT_MAX_RUNNING_REQUESTS
from sglang_omni.models.glm_asr.request_builders import (
    GlmAsrRequestBuilder,
    GlmAsrRequestData,
    GlmAsrTranscript,
    ResultAdapter,
)
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


@dataclass(kw_only=True)
class GlmAsrEngineBuilder(AsrEngineBuilder[GlmAsrRequestData]):
    model_name = "GLM-ASR"
    request_build_max_workers: int
    request_build_max_pending: int | None
    max_new_tokens: int
    stream_emit_interval_s: float
    processor: GlmAsrProcessor = field(init=False)
    transcript: GlmAsrTranscript = field(init=False)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        config = GlmAsrConfig.from_pretrained(checkpoint_dir)
        self.context_length = config.text_config.max_position_embeddings
        self.processor = GlmAsrProcessor.from_pretrained(checkpoint_dir)
        self.transcript = GlmAsrTranscript(
            self.processor.tokenizer, self.stream_emit_interval_s
        )

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "dtype": dtype,
            "max_running_requests": DEFAULT_MAX_RUNNING_REQUESTS,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "sampling_backend": "pytorch",
        }
        self.apply_platform_attention_defaults(defaults)
        return defaults

    def make_adapters(
        self, model: GlmAsrForConditionalGeneration
    ) -> tuple[GlmAsrRequestBuilder, ResultAdapter]:
        init_mm_embedding_cache(0)
        return (
            GlmAsrRequestBuilder(self.processor, model.config, self.max_new_tokens),
            self.transcript.result,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[GlmAsrRequestData]:
        return {
            "stream_output_builder": self.transcript,
            "request_build_max_workers": self.request_build_max_workers,
            "request_build_max_pending": self.request_build_max_pending,
        }


def create_glm_asr_executor(
    model_path: str,
    *,
    request_build_max_workers: int,
    request_build_max_pending: int | None = None,
    max_new_tokens: int,
    stream_emit_interval_s: float,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "auto",
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[GlmAsrRequestData]:
    return GlmAsrEngineBuilder(
        request_build_max_workers=request_build_max_workers,
        request_build_max_pending=request_build_max_pending,
        max_new_tokens=max_new_tokens,
        stream_emit_interval_s=stream_emit_interval_s,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
