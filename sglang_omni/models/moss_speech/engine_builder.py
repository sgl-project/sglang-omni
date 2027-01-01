# SPDX-License-Identifier: Apache-2.0
"""BF16 decode-graph policy and adapters on the shared engine builder."""

from __future__ import annotations

from functools import partial
from typing import Protocol

import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.moss_speech.hf_config import (
    KV_RESERVE_TOKENS,
    MAX_CONTEXT_TOKENS,
    ensure_moss_speech_config_registered,
)
from sglang_omni.models.moss_speech.model_runner import MossSpeechModelRunner
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechSGLangRequestData,
    build_result,
    build_sglang_moss_request,
)
from sglang_omni.models.moss_speech.sglang_model import MossSpeechSGLangModel
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SGLangGenerationEngineBuilder,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor

REQUIRED_ENGINE_SETTINGS: dict[str, str | int | bool] = {
    "dtype": "bfloat16",
    "enable_torch_compile": False,
    "disable_radix_cache": True,
    "tp_size": 1,
    "chunked_prefill_size": -1,
    "trust_remote_code": False,
}


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> MossSpeechSGLangRequestData: ...


class ResultAdapter(Protocol):
    def __call__(self, request: MossSpeechSGLangRequestData) -> StagePayload: ...


class MossSpeechEngineBuilder(
    SGLangGenerationEngineBuilder[MossSpeechSGLangRequestData]
):
    model_name = "MOSS-Speech AR"
    context_length = MAX_CONTEXT_TOKENS
    model_arch_override = "MossSpeechForCausalLM"

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        ensure_moss_speech_config_registered()

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        max_running_requests = self.server_args_overrides.get("max_running_requests")
        if (
            isinstance(max_running_requests, bool)
            or not isinstance(max_running_requests, int)
            or max_running_requests <= 0
        ):
            raise ValueError(
                "MOSS-Speech requires a positive max_running_requests in the stage engine configuration"
            )
        else:
            return {
                "max_running_requests": max_running_requests,
                "attention_backend": "flashinfer",
                "cuda_graph_max_bs": max_running_requests,
                **REQUIRED_ENGINE_SETTINGS,
            }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if overrides.get("dtype") == "bf16":
            overrides["dtype"] = "bfloat16"
        else:
            pass
        for name, value in REQUIRED_ENGINE_SETTINGS.items():
            if overrides.setdefault(name, value) != value:
                raise ValueError(
                    f"MOSS-Speech requires {name}={value!r}, got {overrides[name]!r}"
                )
            else:
                pass
        if overrides.get("kv_cache_dtype", "auto") not in ("auto", "bfloat16", "bf16"):
            raise ValueError("MOSS-Speech requires BF16 KV storage")
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        configuration = resolved_view(server_args)
        attention_backends = attention_backends_of(configuration)
        if any(
            backend not in ("torch_native", "flashinfer")
            for backend in attention_backends
        ):
            raise ValueError(
                "MOSS-Speech requires flashinfer or torch_native attention"
            )
        elif (
            not configuration.disable_cuda_graph
            and attention_backends[1] != "flashinfer"
        ):
            raise ValueError(
                "MOSS-Speech decode CUDA graphs require flashinfer attention"
            )
        else:
            pass

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> MossSpeechModelRunner:
        return MossSpeechModelRunner(model_worker, output_proc)

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[MossSpeechSGLangRequestData],
        model_runner: MossSpeechModelRunner,
    ) -> None:
        assert scheduler.model_runner is model_runner
        context_tokens = min(
            scheduler.model_config.context_len,
            scheduler.max_total_num_tokens - KV_RESERVE_TOKENS,
        )
        # note (ratish): max_req_len caps the prompt plus the output, and the longest prompt leaves one token to generate.
        scheduler.max_req_len = context_tokens
        scheduler.max_req_input_len = context_tokens - 1

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[RequestBuilder, ResultAdapter]:
        assert isinstance(model, MossSpeechSGLangModel)
        model.config.validate_token_ids()
        return partial(build_sglang_moss_request, config=model.config), partial(
            build_result, config=model.config
        )
