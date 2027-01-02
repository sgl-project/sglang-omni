# SPDX-License-Identifier: Apache-2.0
"""SGLang request adapters for ACE Music's text-generation stage."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from transformers import AutoTokenizer

from sglang_omni.models.ace_music_flash.constants import (
    MAX_CODE_NEW_TOKENS,
    MUSIC_TOKEN_END,
    MUSIC_TOKEN_RATE_HZ,
    MUSIC_TOKEN_START,
)
from sglang_omni.models.ace_music_flash.payload_types import AceMusicFlashState
from sglang_omni.models.ace_music_flash.request import (
    AceMusicFlashRequest,
    AceMusicFlashTokenizer,
    build_prompt,
    build_request,
    generated_condition_and_tokens,
)
from sglang_omni.models.ace_music_flash.sampling import AceMusicFlashLogitsProcessor
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import store_state
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData


@dataclass
class AceMusicFlashARRequestData(SGLangARRequestData):
    request: AceMusicFlashRequest | None = None


class AceMusicFlashResultAdapter(Protocol):
    def __call__(self, request_data: AceMusicFlashARRequestData) -> StagePayload: ...


class AceMusicFlashRequestBuilder:
    def __init__(
        self,
        checkpoint: Path,
        context_length: int,
        vocab_size: int,
    ) -> None:
        self.tokenizer: AceMusicFlashTokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            local_files_only=True,
            extra_special_tokens=[],
        )
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.end_token = self.tokenizer.eos_token_id
        if self.end_token is None:
            raise ValueError("ACE Music tokenizer must define an EOS token")
        else:
            pass
        self.think_start_ids = self.tokenizer.encode(
            "<think>", add_special_tokens=False
        )
        self.think_end_ids = self.tokenizer.encode("</think>", add_special_tokens=False)
        self.abc_end_ids = self.tokenizer.encode("</abc>", add_special_tokens=False)
        if not self.think_start_ids or not self.think_end_ids or not self.abc_end_ids:
            raise ValueError("ACE Music tokenizer is missing stage delimiters")
        else:
            pass

    def __call__(self, payload: StagePayload) -> AceMusicFlashARRequestData:
        request = build_request(payload)
        input_ids = self.tokenizer.encode(
            build_prompt(request), add_special_tokens=False
        )
        if len(input_ids) + request.max_new_tokens >= self.context_length:
            raise ValueError(
                "ACE Music prompt and generation budget exceed the model context"
            )
        else:
            pass
        sampling_params = SamplingParams(
            max_new_tokens=request.max_new_tokens,
            temperature=1.0,
            top_p=1.0,
            top_k=TOP_K_ALL,
            repetition_penalty=1.0,
            sampling_seed=request.seed,
            stop_token_ids={self.end_token},
            skip_special_tokens=False,
            custom_params={
                "think_start_ids": self.think_start_ids,
                "think_end_ids": self.think_end_ids,
                "abc_end_ids": self.abc_end_ids,
                "eos_token_id": self.end_token,
                "music_token_start": MUSIC_TOKEN_START,
                "music_token_end": MUSIC_TOKEN_END,
                "max_music_tokens": self.max_music_tokens(request),
                "use_abc": request.use_abc,
                "music_temperature": request.temperature,
                "music_top_p": request.top_p,
                "music_top_k": request.top_k,
            },
        )
        sampling_params.normalize(None)
        sampling_params.verify(self.vocab_size)
        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling_params,
            eos_token_ids={self.end_token},
            vocab_size=self.vocab_size,
            custom_logit_processor=AceMusicFlashLogitsProcessor.to_str(),
        )
        req.tokenizer = None
        return AceMusicFlashARRequestData(
            request=request,
            stage_payload=payload,
            req=req,
            input_ids=torch.tensor([input_ids], dtype=torch.long),
            output_ids=req.output_ids,
            max_new_tokens=request.max_new_tokens,
        )

    def result(self, request_data: AceMusicFlashARRequestData) -> StagePayload:
        if request_data.req is None or request_data.request is None:
            raise RuntimeError("ACE Music completed without an SGLang request")
        elif request_data.stage_payload is None:
            raise RuntimeError("ACE Music completed without its stage payload")
        else:
            pass
        condition, music_tokens = generated_condition_and_tokens(
            list(request_data.req.output_ids), self.tokenizer, request_data.request
        )
        state = AceMusicFlashState(
            condition_json=condition.to_json(),
            music_tokens=music_tokens[: self.max_music_tokens(request_data.request)],
            seed=request_data.request.seed,
            prompt_tokens=len(request_data.req.origin_input_ids),
            completion_tokens=len(request_data.req.output_ids),
            finish_reason=request_data.finish_reason or "stop",
        )
        return store_state(request_data.stage_payload, state)

    def max_music_tokens(self, request: AceMusicFlashRequest) -> int:
        token_limit = min(MAX_CODE_NEW_TOKENS, request.max_new_tokens)
        if request.duration_seconds is not None:
            token_limit = min(
                token_limit,
                max(2, round(request.duration_seconds * MUSIC_TOKEN_RATE_HZ)),
            )
        else:
            pass
        return token_limit


__all__ = ["AceMusicFlashARRequestData", "AceMusicFlashRequestBuilder"]
