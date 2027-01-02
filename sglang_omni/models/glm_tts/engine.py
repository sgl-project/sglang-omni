# SPDX-License-Identifier: Apache-2.0
"""The GLM-TTS Llama stage uses SGLang's stock model and KV scheduler."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.glm_tts.constants import (
    CONTEXT_LENGTH,
    END_OF_AUDIO,
    SPEECH_TOKEN_COUNT,
    SPEECH_TOKEN_START,
    VOCAB_SIZE,
)
from sglang_omni.models.glm_tts.preprocessing import GlmTtsState, speech_token_limits
from sglang_omni.models.glm_tts.sampling import HISTORY_SIZE, sample_speech
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.pipeline_state import load_state, store_state
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerRequest
from sglang_omni.utils.checkpoint import resolve_checkpoint


@dataclass(kw_only=True)
class GlmTtsRequest(SGLangARRequestData):
    stage_payload: StagePayload = field()
    min_speech_tokens: int = field()
    enforce_request_limits: bool = True


def build_request(payload: StagePayload) -> GlmTtsRequest:
    state = load_state(payload, GlmTtsState)
    sampling_params = SamplingParams(
        max_new_tokens=state.max_speech_tokens,
        stop_token_ids=[END_OF_AUDIO],
    )
    sampling_params.normalize(None)
    sampling_params.verify(VOCAB_SIZE)
    request = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=array("q", state.input_ids),
        sampling_params=sampling_params,
        eos_token_ids={END_OF_AUDIO},
        vocab_size=VOCAB_SIZE,
    )
    return GlmTtsRequest(
        req=request,
        stage_payload=payload,
        input_ids=torch.tensor(state.input_ids, dtype=torch.long),
        output_ids=request.output_ids,
        max_new_tokens=state.max_speech_tokens,
        min_speech_tokens=state.min_speech_tokens,
    )


def collect_speech(utterance: GlmTtsRequest) -> StagePayload:
    payload = utterance.stage_payload
    state = load_state(payload, GlmTtsState)
    tokens = utterance.output_ids
    if tokens and tokens[-1] == END_OF_AUDIO:
        tokens = tokens[:-1]
    else:
        pass
    codes = [token - SPEECH_TOKEN_START for token in tokens]
    if not codes or any(code < 0 or code >= SPEECH_TOKEN_COUNT for code in codes):
        raise RuntimeError("GLM-TTS returned empty or invalid speech codes")
    else:
        state.speech_codes = codes
    state.completion_tokens += len(utterance.output_ids)
    state.speech_output_tokens = (state.speech_output_tokens or 0) + len(codes)
    budget = payload.request.params.get("max_new_tokens")
    remaining = budget - state.completion_tokens if budget is not None else None
    if state.pending and (remaining is None or remaining > 0):
        state.previous_codes.append(codes)
        state.speech_codes = []
        state.input_ids, length = state.pending.pop(0)
        state.prompt_tokens += len(state.input_ids)
        state.min_speech_tokens, state.max_speech_tokens = speech_token_limits(
            length, len(state.input_ids), remaining
        )
    elif state.pending:
        state.pending.clear()
        state.finish_reason = "length"
        return store_state(payload, state)
    else:
        pass
    if state.finish_reason != "length":
        state.finish_reason = utterance.finish_reason or ""
    else:
        pass
    return store_state(payload, state)


class GlmTtsRunner(ModelRunner[GlmTtsRequest]):
    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        """Read histories from requests because batch slots can move between decoding steps."""
        logits = logits_output.next_token_logits
        rows: list[list[int]] = []
        for request in requests:
            utterance = request.data
            if not isinstance(utterance, GlmTtsRequest):
                raise TypeError("Expected a GLM-TTS scheduler request")
            else:
                recent = utterance.output_ids[-HISTORY_SIZE:]
            rows.append(
                [
                    int(len(utterance.output_ids) >= utterance.min_speech_tokens),
                    *recent,
                    *([-1] * (HISTORY_SIZE - len(recent))),
                ]
            )
        parameters = torch.tensor(rows, dtype=torch.int32, device="cpu").to(
            logits.device, non_blocking=True
        )
        return sample_speech(logits, parameters[:, 1:], parameters[:, 0].bool())


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> GlmTtsRequest: ...


class ResultAdapter(Protocol):
    def __call__(self, utterance: GlmTtsRequest) -> StagePayload: ...


class GlmTtsEngineBuilder(TtsEngineBuilder[GlmTtsRequest]):
    model_name: str = "GLM-TTS"
    context_length: int = CONTEXT_LENGTH

    def resolve_checkpoint(self, model_path: str) -> str:
        return str(Path(resolve_checkpoint(model_path)) / "llm")

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": 16,
            "dtype": dtype,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "trust_remote_code": False,
            "sampling_backend": "pytorch",
        }

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """A standard Llama checkpoint needs only a vocabulary check after loading."""
        model = model_worker.model_runner.model
        if model.config.vocab_size != VOCAB_SIZE:
            raise ValueError(f"GLM-TTS requires a vocabulary of {VOCAB_SIZE} tokens")
        else:
            model.eval()

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> GlmTtsRunner:
        return GlmTtsRunner(model_worker, output_proc)

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[RequestBuilder, ResultAdapter]:
        """Both adapters use token IDs directly, independent of the model instance."""
        return build_request, collect_speech
