# SPDX-License-Identifier: Apache-2.0
"""Build VibeVoice ASR requests for the SGLang scheduler."""

from __future__ import annotations

from array import array
from collections.abc import Mapping
from threading import Lock
from typing import Protocol

import numpy as np
import torch
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from sglang_omni.models.vibevoice_asr.sglang_model import (
    VibeVoiceAsrForConditionalGeneration,
)
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.utils.audio import audio_item_identity


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> SGLangARRequestData: ...


class ResultAdapter(Protocol):
    def __call__(self, request: SGLangARRequestData) -> StagePayload: ...


class VibeVoiceAsrEngineBuilder(AsrEngineBuilder[SGLangARRequestData]):
    model_name = "VibeVoice-ASR"
    model_arch_override = "VibeVoiceAsrForConditionalGeneration"
    supports_context_length_override = True

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        self.processor = AutoProcessor.from_pretrained(checkpoint_dir)
        self.config = AutoConfig.from_pretrained(checkpoint_dir)
        self.generation = GenerationConfig.from_pretrained(checkpoint_dir)
        self.context_length = self.config.text_config.max_position_embeddings

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "max_running_requests": 8,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "mem_fraction_static": 0.75,
            "max_prefill_tokens": 4096,
            "chunked_prefill_size": 4096,
            "sampling_backend": "pytorch",
            "dtype": dtype,
        }
        self.apply_platform_attention_defaults(defaults)
        return defaults

    def extra_scheduler_kwargs(self) -> SchedulerExtras[SGLangARRequestData]:
        return {"request_build_max_workers": 2, "request_build_max_pending": 1}

    def make_adapters(self, model: VibeVoiceAsrForConditionalGeneration) -> tuple[
        RequestBuilder,
        ResultAdapter,
    ]:
        init_mm_embedding_cache(0)
        self.model = model
        self.audio_encoder_lock = Lock()
        return self.build_request, self.build_result

    @torch.inference_mode()
    def build_request(self, payload: StagePayload) -> SGLangARRequestData:
        parameters = payload.request.params
        requested = parameters.get("max_new_tokens")
        if parameters.get("task", "transcribe") != "transcribe":
            raise ValueError("VibeVoice-ASR only supports transcription")
        elif requested is not None and requested <= 0:
            raise ValueError("max_new_tokens must be positive")
        else:
            pass
        audio = prepare_audio(
            payload,
            source_name=self.model_name,
            target_sample_rate=self.processor.feature_extractor.sampling_rate,
            max_duration_s=3600.0,
        )
        if not audio.waveform.size or not np.isfinite(audio.waveform).all():
            raise ValueError("VibeVoice-ASR expects nonempty, finite audio")
        else:
            pass
        hints = [
            hint
            for hint in (parameters.get("prompt"), *parameters.get("keyterms", []))
            if hint
        ]
        prompt = ", ".join(hints) or None
        if prompt and any(
            token in prompt
            for token in (
                *self.processor.tokenizer.all_special_tokens,
                "<|AUDIO_DURATION|>",
            )
        ):
            raise ValueError("Audio prompt cannot contain special tokens")
        else:
            pass
        inputs = self.processor.apply_transcription_request(
            audio=audio.waveform, prompt=prompt, return_tensors="pt"
        )
        token_ids = inputs.input_ids[0]
        positions = torch.where(token_ids == self.config.audio_token_id)[0]
        start = int(positions[0])
        end = int(positions[-1])
        if end - start + 1 != len(positions):
            raise ValueError("Expected exactly one audio span")
        else:
            pass
        remaining = self.context_length - len(token_ids)
        if remaining <= 0 or (requested is not None and requested > remaining):
            raise ValueError("VibeVoice-ASR request exceeds the context length")
        else:
            pass
        sampling = SamplingParams(
            temperature=parameters.get("temperature", 0.0),
            max_new_tokens=(
                min(self.generation.max_new_tokens, remaining)
                if requested is None
                else requested
            ),
            repetition_penalty=parameters.get("repetition_penalty", 1.0),
            stop_token_ids=[self.generation.eos_token_id],
        )
        sampling.normalize(self.processor.tokenizer)
        sampling.verify(self.config.text_config.vocab_size)
        audio_item = MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=inputs.input_values,
            offsets=[(start, end)],
        )
        # The acoustic encoder samples latents. All prefill chunks must use the same draw.
        audio_item.set_identity(audio_item_identity(payload.request_id))
        # An aborted build can still be encoding after its scheduler slot is freed.
        with self.audio_encoder_lock:
            device = self.model.audio.device
            try:
                embeddings = self.model.get_audio_feature([audio_item])
            finally:
                if device.type == "cuda":
                    torch.cuda.current_stream(device).synchronize()
                else:
                    pass
        if embeddings.shape[0] != len(positions):
            raise ValueError("Audio feature count does not match the prompt")
        else:
            pass
        audio_item.precomputed_embeddings = embeddings
        audio_item.feature = None
        token_ids[start : end + 1] = audio_item.pad_value
        request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", token_ids.tolist()),
            sampling_params=sampling,
            vocab_size=self.config.text_config.vocab_size,
            eos_token_ids={self.generation.eos_token_id},
            extra_key=payload.request_id,
        )
        request.multimodal_inputs = MultimodalInputs(
            mm_items=[audio_item],
            num_image_tokens=len(positions),
            audio_token_id=self.config.audio_token_id,
            audio_start_id=self.config.audio_bos_token_id,
            audio_end_id=self.config.audio_eos_token_id,
        )
        return SGLangARRequestData(
            input_ids=token_ids,
            req=request,
            max_new_tokens=sampling.max_new_tokens,
            temperature=sampling.temperature,
            repetition_penalty=sampling.repetition_penalty,
            output_ids=request.output_ids,
            stage_payload=payload,
        )

    def build_result(self, request: SGLangARRequestData) -> StagePayload:
        payload = request.stage_payload
        payload.data = {
            "text": self.processor.tokenizer.decode(
                request.output_ids, skip_special_tokens=True
            ),
            "finish_reason": request.finish_reason,
            "usage": {
                "prompt_tokens": len(request.input_ids),
                "completion_tokens": len(request.output_ids),
            },
        }
        return payload


def create_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[SGLangARRequestData]:
    return VibeVoiceAsrEngineBuilder().build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
