# SPDX-License-Identifier: Apache-2.0
"""SGLang engine builder for Cohere ASR v2."""

from __future__ import annotations

from collections.abc import Callable

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    register_cohere_asr_v2_hf_config,
)
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.request_builders import (
    CohereAsrV2RequestData,
    CohereAsrV2StreamOutputBuilder,
    make_cohere_asr_v2_scheduler_adapters,
)
from sglang_omni.models.cohere_asr_v2.sglang_model import (
    CohereAsrV2ForConditionalGeneration,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend


class CohereAsrV2EngineBuilder(AsrEngineBuilder[CohereAsrV2RequestData]):
    model_name = "Cohere ASR v2"
    model_arch_override = "CohereAsrV2ForConditionalGeneration"

    def __init__(
        self, *, max_running_requests: int, stream_emit_interval_s: float
    ) -> None:
        self.max_running_requests = max_running_requests
        self.stream_emit_interval_s = stream_emit_interval_s
        self.context_length = 0

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_cohere_asr_v2_hf_config()
        self.hf_config = AutoConfig.from_pretrained(checkpoint_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.feature_extractor = CohereAsrFeatureExtractor.from_pretrained(
            checkpoint_dir
        )
        self.decoder_max_length = int(
            GenerationConfig.from_pretrained(checkpoint_dir).max_length
        )
        feature_extractor = self.feature_extractor
        longest_chunk_mel_frames = (
            int(feature_extractor.max_audio_clip_s * feature_extractor.sampling_rate)
            // feature_extractor.hop_length
            + 1
        )
        longest_chunk_encoder_frames = int(
            encoder_output_lengths(
                self.hf_config.encoder_config,
                torch.tensor([longest_chunk_mel_frames]),
            )[0]
        )
        self.context_length = longest_chunk_encoder_frames + self.decoder_max_length

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            # note (0xjeffro): SGLang writes a request's encoder frames into the KV
            # pool only in a prefill that starts at its first token, so a chunk may
            # not end inside them.
            "chunked_prefill_size": 0,
            # note (0xjeffro): without chunking SGLang sizes its activation reserve
            # from this cap
            "max_prefill_tokens": 6144,
            # note (0xjeffro): a cached prefix that covers only part of the encoder
            # frames trips SGLang's whole-encoder assertion, as for Whisper.
            "disable_radix_cache": True,
            "sampling_backend": "pytorch",
            "dtype": dtype,
            "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
        }
        attention_backend = current_platform.get_encoder_decoder_attention_backend()
        if attention_backend is not None:
            defaults["attention_backend"] = attention_backend
        elif current_platform.is_cuda():
            # note (0xjeffro): SGLang picks flashinfer for its own encoder-decoder
            # model by architecture name; cross-attention graphs need it here too.
            defaults["attention_backend"] = "flashinfer"
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if int(overrides.get("chunked_prefill_size") or 0) > 0:
            raise ValueError(
                f"{self.model_name} requires chunked_prefill_size=0 because each "
                "request's encoder frames must be admitted in one prefill"
            )
        else:
            pass

    def make_adapters(self, model: CohereAsrV2ForConditionalGeneration) -> tuple[
        Callable[[StagePayload], CohereAsrV2RequestData],
        Callable[[CohereAsrV2RequestData], StagePayload],
    ]:
        return make_cohere_asr_v2_scheduler_adapters(
            tokenizer=self.tokenizer,
            feature_extractor=self.feature_extractor,
            hf_config=model.config,
            decoder_max_length=self.decoder_max_length,
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[CohereAsrV2RequestData]:
        return {
            "stream_output_builder": CohereAsrV2StreamOutputBuilder(
                self.tokenizer, self.stream_emit_interval_s
            ),
        }
