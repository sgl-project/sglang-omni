# SPDX-License-Identifier: Apache-2.0
"""Chatterbox SGLang engine builder: the AR stage that turns text tokens into speech tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from transformers import AutoConfig
from typing_extensions import Unpack

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.chatterbox.hf_config import (
    ARCHITECTURE,
    COND_PREFIX_TOKENS,
    CONTEXT_LENGTH,
    MODEL_TYPE,
    SPEECH_EOS_TOKEN_ID,
    SPEECH_VOCAB_SIZE,
    TEXT_EOT_TOKEN_ID,
    TEXT_SOT_TOKEN_ID,
    ChatterboxConfig,
)
from sglang_omni.models.chatterbox.model_runner import (
    GUIDANCE_SUFFIX,
    ChatterboxModelRunner,
    ChatterboxRequestData,
    guidance_request_id,
)
from sglang_omni.models.chatterbox.payload_types import ChatterboxState
from sglang_omni.models.chatterbox.scheduler import ChatterboxScheduler
from sglang_omni.models.chatterbox.sglang_model import ChatterboxT3SGLangModel
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniSchedulerArguments
from sglang_omni.scheduling.pipeline_state import load_state, store_state
from sglang_omni.utils.checkpoint import resolve_checkpoint

REQUEST_ERROR_PREFIX = "Chatterbox request:"


class ChatterboxResultAdapter(Protocol):
    def __call__(self, request_data: ChatterboxRequestData) -> StagePayload: ...


class ChatterboxRequestBuilder:
    """Build one SGLang request row, plus its unconditional twin under CFG."""

    def __init__(
        self,
        *,
        vocab_size: int,
        context_length: int,
        max_rows: int,
    ) -> None:
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.max_rows = max_rows

    def __call__(self, payload: StagePayload) -> ChatterboxRequestData:
        if payload.request_id.endswith(GUIDANCE_SUFFIX):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} ids ending in {GUIDANCE_SUFFIX} are "
                "reserved for internal requests"
            )
        else:
            pass
        state = load_state(payload, ChatterboxState)
        text_token_ids = [TEXT_SOT_TOKEN_ID, *state.text_token_ids, TEXT_EOT_TOKEN_ID]
        cond_len = (
            COND_PREFIX_TOKENS if state.cond_prompt_speech_tokens is not None else 2
        )
        prompt_len = cond_len + len(text_token_ids) + 1
        max_new_tokens = min(
            int(state.max_new_tokens), self.context_length - prompt_len - 1
        )
        if max_new_tokens < 1:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the text is too long for the context "
                f"length {self.context_length}"
            )
        else:
            pass
        first = self.build_row(
            payload,
            state,
            text_token_ids,
            prompt_len,
            max_new_tokens,
            row_id=payload.request_id,
            is_cfg_uncond=False,
        )
        if state.cfg_weight > 0:
            if self.max_rows < 2:
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} classifier-free guidance needs "
                    "max_concurrency of at least 2"
                )
            else:
                pass
            first.cfg_scale = state.cfg_weight
            first.cfg_uncond = self.build_row(
                payload,
                state,
                text_token_ids,
                prompt_len,
                max_new_tokens,
                row_id=guidance_request_id(payload.request_id),
                is_cfg_uncond=True,
            )
        else:
            pass
        return first

    def build_row(
        self,
        payload: StagePayload,
        state: ChatterboxState,
        text_token_ids: list[int],
        prompt_len: int,
        max_new_tokens: int,
        *,
        row_id: str,
        is_cfg_uncond: bool,
    ) -> ChatterboxRequestData:
        # note: the runner applies the CFG synthesis and the sampler; SGLang only
        # stops on EOS or the cap.
        sampling_params = SamplingParams(
            max_new_tokens=max_new_tokens,
            stop_token_ids=[SPEECH_EOS_TOKEN_ID],
        )
        sampling_params.normalize(None)
        sampling_params.verify(self.vocab_size)
        # note: the prompt ids only size the KV allocation; the runner embeds the state's tensors
        sglang_request = Req(
            rid=row_id,
            origin_input_text="",
            origin_input_ids=[0] * prompt_len,
            sampling_params=sampling_params,
            vocab_size=self.vocab_size,
            eos_token_ids={SPEECH_EOS_TOKEN_ID},
        )
        sglang_request.tokenizer = None
        return ChatterboxRequestData(
            req=sglang_request,
            stage_payload=payload,
            state=state,
            text_token_ids=torch.tensor([text_token_ids], dtype=torch.long),
            speaker_emb=state.speaker_emb,
            cond_prompt_tokens=state.cond_prompt_speech_tokens,
            exaggeration=state.exaggeration,
            temperature=state.temperature,
            top_p=state.top_p,
            min_p=state.min_p,
            repetition_penalty=state.repetition_penalty,
            seed=state.seed,
            prompt_len=prompt_len,
            is_cfg_uncond=is_cfg_uncond,
        )

    def result(self, request_data: ChatterboxRequestData) -> StagePayload:
        """Put a finished row's speech tokens into its state, trailing EOS dropped."""
        payload = request_data.stage_payload
        state = request_data.state
        assert payload is not None and state is not None
        tokens = list(request_data.req.output_ids)
        stopped = bool(tokens) and tokens[-1] == SPEECH_EOS_TOKEN_ID
        if stopped:
            tokens = tokens[:-1]
        else:
            pass
        state.speech_tokens = tokens
        state.prompt_tokens = request_data.prompt_len
        state.completion_tokens = len(tokens)
        state.finish_reason = request_data.finish_reason or (
            "stop" if stopped else "length"
        )
        return store_state(payload, state)


class ChatterboxEngineBuilder(TtsEngineBuilder[ChatterboxRequestData]):
    """Single-GPU engine without radix cache, CUDA graphs or chunked prefill."""

    model_name = "chatterbox"
    model_arch_override = ARCHITECTURE
    context_length = CONTEXT_LENGTH

    def __init__(self, *, max_running_requests: int) -> None:
        if max_running_requests <= 0:
            raise ValueError("Chatterbox max_running_requests must be positive")
        else:
            self.max_running_requests = max_running_requests

    def resolve_checkpoint(self, model_path: str) -> str:
        return resolve_checkpoint(model_path)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        """Register the classes the checkpoint names; the directory is the contract."""
        del checkpoint_dir
        AutoConfig.register(MODEL_TYPE, ChatterboxConfig, exist_ok=True)
        ModelRegistry.models[ARCHITECTURE] = ChatterboxT3SGLangModel

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": True,
            "disable_overlap_schedule": True,
            # note: the prefill inputs are composed embeddings; radix prefixes would
            # alias rows whose ids are all zero.
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "enable_deterministic_inference": False,
            "chunked_prefill_size": -1,
            "mem_fraction_static": 0.30,
            "dtype": dtype,
            "trust_remote_code": False,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if int(overrides.get("tp_size", 1)) != 1:
            raise ValueError("Chatterbox does not support TP")
        else:
            pass
        requested = int(
            overrides.get("max_running_requests", self.max_running_requests)
        )
        if requested <= 0:
            raise ValueError("Chatterbox max_running_requests must be positive")
        else:
            pass
        self.max_running_requests = requested
        overrides["max_running_requests"] = requested
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = -1
        overrides["disable_cuda_graph"] = True

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Size the model's per-request state to the request pool."""
        del checkpoint_dir, device, gpu_id, server_args
        model = model_worker.model_runner.model
        assert isinstance(model, ChatterboxT3SGLangModel)
        model.allocate_request_state(
            model_worker.model_runner.req_to_token_pool.req_to_token.shape[0]
        )
        model.eval()

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: object
    ) -> ChatterboxModelRunner:
        return ChatterboxModelRunner(model_worker, output_proc)

    def make_adapters(
        self, model: ChatterboxT3SGLangModel
    ) -> tuple[ChatterboxRequestBuilder, ChatterboxResultAdapter]:
        del model
        builder = ChatterboxRequestBuilder(
            vocab_size=SPEECH_VOCAB_SIZE,
            context_length=self.context_length,
            max_rows=self.max_running_requests,
        )
        return builder, builder.result

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        **kwargs: Unpack[OmniSchedulerArguments[ChatterboxRequestData]],
    ) -> ChatterboxScheduler:
        return ChatterboxScheduler(tp_worker=model_worker, **kwargs)


def create_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    dtype: str = "bfloat16",
    max_running_requests: int = 4,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[ChatterboxRequestData]:
    """The T3 speech-token engine on SGLang."""
    del total_gpu_memory_fraction
    return ChatterboxEngineBuilder(max_running_requests=max_running_requests).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
