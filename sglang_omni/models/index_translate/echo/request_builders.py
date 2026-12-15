# SPDX-License-Identifier: Apache-2.0
"""Request/response adapters for Index-Echo speech translation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    Req,
)
from transformers import PreTrainedTokenizerBase, WhisperFeatureExtractor

from sglang_omni.models.index_translate.sampling import resolve_sampling_params
from sglang_omni.models.qwen3_asr import mrope_fast_path
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.audio import audio_fingerprint, audio_item_identity

from ..audio import (
    AUDIO_END,
    AUDIO_PAD,
    AUDIO_START,
    IM_END,
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    build_feature_extractor,
    num_audio_tokens,
)

CTX_MARK = "[Context]"
GLOSS_MARK = "[Glossary]"

TARGET_NAMES = {
    "en": "English",
    "ja": "Japanese",
    "es": "Spanish",
}
TARGET_INSTRUCTION = {
    lang: (
        "For each sentence, output three lines: the [MM:SS.CC-MM:SS.CC] timestamp, "
        f"the transcript, then the {name} translation."
    )
    for lang, name in TARGET_NAMES.items()
}


@dataclass(kw_only=True)
class IndexEchoRequestData(SGLangARRequestData):
    output_ids: list[int] | None = None
    audio_duration_s: float = 0.0
    target_language: str = "en"
    engine_start_s: float = 0.0


@dataclass(kw_only=True)
class IndexEchoRequestBuilder:
    tokenizer: PreTrainedTokenizerBase
    feature_extractor: WhisperFeatureExtractor
    max_new_tokens: int
    context_length: int
    audio_pad_id: int = field(init=False)
    im_end_id: int = field(init=False)
    stop_token_ids: list[int] = field(init=False)

    def __post_init__(self) -> None:
        audio_pad_id = self.tokenizer.convert_tokens_to_ids(AUDIO_PAD)
        if not isinstance(audio_pad_id, int) or audio_pad_id < 0:
            raise ValueError(f"tokenizer has no {AUDIO_PAD} token")
        else:
            pass
        im_end_id = self.tokenizer.convert_tokens_to_ids(IM_END)
        if not isinstance(im_end_id, int) or im_end_id < 0:
            raise ValueError(f"tokenizer has no {IM_END} token")
        else:
            pass
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Index-Echo tokenizer has no eos token")
        else:
            pass
        self.audio_pad_id = audio_pad_id
        self.im_end_id = im_end_id
        self.stop_token_ids = [int(self.tokenizer.eos_token_id), self.im_end_id]

    def prompt_text(
        self, audio_tokens: int, target_language: str, context: str, glossary: str
    ) -> tuple[list[int], int]:
        # Byte-for-byte the published infer.py template: audio block, optional
        # [Context]/[Glossary] slots, instruction, then the empty think skeleton.
        slots = ""
        if context:
            slots += f"{CTX_MARK}\n{context}\n\n"
        else:
            pass
        if glossary:
            slots += f"{GLOSS_MARK}\n{glossary}\n\n"
        else:
            pass
        text = (
            f"<|im_start|>user\n{AUDIO_START}{AUDIO_PAD * audio_tokens}{AUDIO_END}\n"
            f"{slots}{TARGET_INSTRUCTION[target_language]}"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        positions = [
            i for i, token in enumerate(input_ids) if token == self.audio_pad_id
        ]
        if len(positions) != audio_tokens:
            raise ValueError(
                f"tokenizer produced {len(positions)} audio pads, expected "
                f"{audio_tokens}; is {AUDIO_PAD} a registered special token?"
            )
        else:
            pass
        return input_ids, positions[0]

    def __call__(self, payload: StagePayload) -> IndexEchoRequestData:
        parameters = payload.request.params
        stage_parameters = parameters.get("stage_params")
        if isinstance(stage_parameters, dict):
            stage_asr = stage_parameters.get("asr")
            if isinstance(stage_asr, dict):
                parameters = {**parameters, **stage_asr}
            else:
                pass
        else:
            pass

        # /v1/audio/translations carries the source language and OpenAI's
        # convention is translation into English; an explicit target_language
        # overrides that.
        target_language = parameters.get("target_language")
        if not isinstance(target_language, str) or not target_language:
            if parameters.get("task") == "translate":
                target_language = "en"
            else:
                target_language = str(parameters.get("language") or "en")
        else:
            pass
        if target_language not in TARGET_INSTRUCTION:
            raise ValueError(
                "Index-Echo request rejected: supported target languages are "
                f"{sorted(TARGET_INSTRUCTION)}, got {target_language!r}"
            )
        else:
            pass

        prepared = prepare_audio(
            payload,
            source_name="Index-Echo",
            target_sample_rate=SAMPLE_RATE,
            max_duration_s=MAX_AUDIO_SECONDS,
        )
        extracted = self.feature_extractor(
            prepared.waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
            padding="longest",
            truncation=False,
        )
        mask = getattr(extracted, "attention_mask", None)
        features = extracted.input_features
        if mask is None:
            mel_frames = int(features.shape[-1])
            mask = torch.ones((1, mel_frames), dtype=torch.long)
        else:
            mel_frames = int(mask.sum().item())
        mel = features[0, :, :mel_frames].contiguous()
        audio_tokens = int(num_audio_tokens(mel_frames))

        input_ids, audio_start = self.prompt_text(
            audio_tokens,
            target_language,
            context=str(parameters.get("context") or "").strip(),
            glossary=str(parameters.get("glossary") or "").strip(),
        )

        max_new_tokens = int(parameters.get("max_new_tokens") or self.max_new_tokens)
        if len(input_ids) + max_new_tokens > self.context_length:
            raise ValueError(
                f"Index-Echo prompt ({len(input_ids)} tokens) + max_new_tokens "
                f"({max_new_tokens}) exceeds context {self.context_length}"
            )
        else:
            pass

        item = MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=mel,
            model_specific_data={"feature_attention_mask": mask},
        )
        item.set_identity(audio_item_identity(audio_fingerprint(prepared.waveform)))
        input_ids = [
            item.pad_value if token == self.audio_pad_id else token
            for token in input_ids
        ]
        item.offsets = [(audio_start, audio_start + audio_tokens - 1)]

        mm_inputs = MultimodalInputs(mm_items=[item], num_image_tokens=audio_tokens)
        mm_inputs.audio_token_id = self.audio_pad_id
        seq_len = len(input_ids)
        positions = torch.arange(seq_len, dtype=torch.long)
        mm_inputs.mrope_positions = positions.unsqueeze(0).expand(3, -1).clone()
        mm_inputs.mrope_position_delta = torch.zeros((1, 1), dtype=torch.long)
        setattr(mm_inputs, mrope_fast_path.DEGENERATE_MROPE_FLAG, True)

        sampling = resolve_sampling_params(
            parameters,
            max_new_tokens=max_new_tokens,
            stop_token_ids=self.stop_token_ids,
            vocab_size=len(self.tokenizer),
            model_name="Index-Echo",
        )
        temperature = float(parameters.get("temperature") or 0.0)
        request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling,
            vocab_size=len(self.tokenizer),
            extra_key=prepared.fingerprint,
        )
        request.multimodal_inputs = mm_inputs
        return IndexEchoRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=request,
            stage_payload=payload,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            repetition_penalty=sampling.repetition_penalty,
            return_logprob=bool(parameters.get("return_logprob", False)),
            audio_duration_s=prepared.duration_s,
            target_language=target_language,
            engine_start_s=time.perf_counter(),
        )


@dataclass(kw_only=True)
class IndexEchoResultAdapter:
    tokenizer: PreTrainedTokenizerBase

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def __call__(self, request: IndexEchoRequestData) -> StagePayload:
        payload = request.stage_payload
        assert payload is not None
        elapsed = time.perf_counter() - request.engine_start_s
        text = self.decode(request.output_ids or []).strip()
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "text": text,
                "target_language": request.target_language,
                "duration_s": request.audio_duration_s,
                "finish_reason": request.finish_reason,
                "modality": "text",
                "usage": {
                    "engine_time_s": elapsed,
                    "prompt_tokens": len(request.input_ids),
                    "completion_tokens": len(request.output_ids or []),
                },
            },
        )


__all__ = [
    "IndexEchoRequestBuilder",
    "IndexEchoRequestData",
    "IndexEchoResultAdapter",
    "build_feature_extractor",
]
