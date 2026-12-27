# SPDX-License-Identifier: Apache-2.0
"""Adapt uploaded audio and GLM-ASR transcripts to the Omni scheduler."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import GlmAsrConfig, GlmAsrProcessor, PreTrainedTokenizerBase

from sglang_omni.models.glm_asr.config import ENCODER_WINDOW_SECONDS
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.exact_text_streaming import ExactTextStreamState
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.request_data import (
    SGLangARRequestData,
    validate_prompt_token_ids,
)
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.utils.audio import audio_item_identity

ASSISTANT_PREFIXES = (
    "The spoken content of the audio is",
    "The transcription of the audio is",
    "The content of the input audio is",
)


@dataclass(kw_only=True)
class GlmAsrRequestData(SGLangARRequestData):
    audio_duration_s: float
    engine_start_s: float
    stream_state: ExactTextStreamState | None = None


class ResultAdapter(Protocol):
    def __call__(self, request_data: GlmAsrRequestData) -> StagePayload: ...


@dataclass(frozen=True)
class GlmAsrRequestBuilder:
    processor: GlmAsrProcessor
    config: GlmAsrConfig
    max_new_tokens: int

    def __call__(self, payload: StagePayload) -> GlmAsrRequestData:
        params = payload.request.params
        prompt = str(params.get("prompt") or "").strip()
        if self.processor.audio_token in prompt:
            raise ValueError(
                "GLM-ASR request: prompt cannot contain an audio placeholder"
            )
        elif any(
            token in prompt for token in self.processor.tokenizer.all_special_tokens
        ):
            raise ValueError(
                "GLM-ASR request: prompt contains a disallowed special token"
            )
        else:
            pass

        audio = prepare_audio(
            payload,
            source_name="GLM-ASR",
            target_sample_rate=self.processor.feature_extractor.sampling_rate,
            max_duration_s=ENCODER_WINDOW_SECONDS,
        )
        inputs = self.processor.apply_transcription_request(
            audio.waveform, prompt=prompt or None, return_tensors="pt"
        )
        text_config = self.config.text_config
        validate_prompt_token_ids(inputs.input_ids, text_config.vocab_size)
        input_ids = inputs.input_ids[0].tolist()
        audio_token_id = self.config.audio_token_id
        audio_token_count = input_ids.count(audio_token_id)
        if not audio_token_count:
            raise ValueError(
                "GLM-ASR request: audio is too short to produce an audio token"
            )
        else:
            pass

        max_new_tokens = int(params.get("max_new_tokens") or self.max_new_tokens)
        # OmniScheduler reserves one position when it sets max_req_len.
        usable_tokens = text_config.max_position_embeddings - 1
        if len(input_ids) + max_new_tokens > usable_tokens:
            raise ValueError(
                "GLM-ASR request: prompt and max_new_tokens exceed the context length "
                f"({len(input_ids)} input tokens + {max_new_tokens} output tokens "
                f"> {usable_tokens} usable tokens)"
            )
        else:
            pass
        audio_start = input_ids.index(audio_token_id)
        audio_end = audio_start + audio_token_count
        audio_item = MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=inputs.input_features,
            model_specific_data={"input_features_mask": inputs.input_features_mask},
            offsets=[(audio_start, audio_end - 1)],
        )
        audio_item.set_identity(audio_item_identity(audio.fingerprint))
        input_ids[audio_start:audio_end] = audio_item.padding_sequence(
            audio_token_count
        )

        temperature = float(params.get("temperature") or 0.0)
        stop_ids = text_config.eos_token_id
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=float(params.get("repetition_penalty") or 1.0),
            stop_token_ids=[stop_ids] if isinstance(stop_ids, int) else stop_ids,
        )
        sampling.normalize(tokenizer=None)
        request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling,
            vocab_size=text_config.vocab_size,
            extra_key=audio.fingerprint,
        )
        request.multimodal_inputs = MultimodalInputs(
            mm_items=[audio_item],
            num_image_tokens=audio_token_count,
            audio_token_id=audio_token_id,
        )
        return GlmAsrRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=request,
            max_new_tokens=max_new_tokens,
            enforce_request_limits=True,
            temperature=temperature,
            audio_duration_s=audio.duration_s,
            engine_start_s=time.perf_counter(),
            stage_payload=payload,
        )


@dataclass(frozen=True)
class GlmAsrTranscript:
    tokenizer: PreTrainedTokenizerBase
    interval_seconds: float

    def decode(self, token_ids: list[int], *, terminal: bool = False) -> str:
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        for prefix in ASSISTANT_PREFIXES:
            if text.startswith(prefix):
                content = text[len(prefix) :].strip()
                if content.startswith(('"', "'")):
                    quote = content[0]
                    content = content[1:].removesuffix(quote + ".").removesuffix(quote)
                else:
                    pass
                return content.strip()
            elif not terminal and prefix.startswith(text):
                return ""
            else:
                pass
        return text

    def result(self, request_data: GlmAsrRequestData) -> StagePayload:
        payload = request_data.stage_payload
        assert payload is not None
        elapsed_seconds = time.perf_counter() - request_data.engine_start_s
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "text": self.decode_final(request_data.output_ids),
                "duration_s": request_data.audio_duration_s,
                "asr_latency_s": elapsed_seconds,
                "usage": {"engine_time_s": elapsed_seconds},
                "finish_reason": request_data.finish_reason,
                "modality": "text",
            },
        )

    def __call__(
        self,
        request_id: str,
        request_data: GlmAsrRequestData,
        request_output: RequestOutput,
    ) -> list[OutgoingMessage]:
        payload = request_data.stage_payload
        if payload is None or not payload.request.params.get("stream"):
            return []
        elif request_data.stream_state is None:
            request_data.stream_state = ExactTextStreamState(
                self.decode, self.interval_seconds
            )
        else:
            pass

        token_id = None if request_output.data is None else int(request_output.data)
        state = request_data.stream_state
        if request_output.finished:
            state.decoder = self.decode_final
        else:
            pass
        delta = state.step(
            token_id, terminal=request_output.finished, now_seconds=time.perf_counter()
        )
        if not delta:
            return []
        else:
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    target=None,
                    data={"text": delta, "modality": "text", "stage_name": "asr"},
                    metadata={"modality": "text", "token_id": token_id},
                )
            ]

    def decode_final(self, token_ids: list[int]) -> str:
        return self.decode(token_ids, terminal=True)

    def flush(
        self, request_id: str, request_data: GlmAsrRequestData
    ) -> list[OutgoingMessage]:
        return self(
            request_id,
            request_data,
            RequestOutput(request_id=request_id, data=None, finished=True),
        )
