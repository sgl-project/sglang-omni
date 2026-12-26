# SPDX-License-Identifier: Apache-2.0
"""Engine settings of the LLaVA-OneVision-2.5 language model stage."""

from __future__ import annotations

from typing import Protocol

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.llava_onevision2_5.constants import (
    ARCHITECTURE,
    DEFAULT_CONTEXT_LENGTH,
    ResolvedInputLimit,
)
from sglang_omni.models.llava_onevision2_5.device_turn import DeviceTurn
from sglang_omni.models.llava_onevision2_5.hf_config import (
    register_llava_onevision25_hf_config,
)
from sglang_omni.models.llava_onevision2_5.language_model_runner import (
    LlavaOnevision25ModelRunner,
)
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    SchedulerExtras,
    SGLangGenerationEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import (
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import StreamOutputBuilder

# note (Yanchuan): image pads have one id whatever they show, so a prompt must never find the KV of another one. The answers were compared with the reference under these settings, with whole prefills and one step at a time, and the recurrent state keeps the precision the checkpoint asks for.
FIXED_ENGINE_SETTINGS: dict[str, bool | int | str] = {
    "disable_radix_cache": True,
    "page_size": 1,
    "chunked_prefill_size": -1,
    "disable_overlap_schedule": True,
    "mamba_ssm_dtype": "float32",
}
# note (Yanchuan): a prefill with more tokens than this runs without a CUDA graph.
MAX_PREFILL_GRAPH_TOKENS = 2048


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> LlavaOnevision25RequestData: ...


class ResultAdapter(Protocol):
    def __call__(self, request_data: LlavaOnevision25RequestData) -> StagePayload: ...


class LlavaOnevision25EngineBuilder(
    SGLangGenerationEngineBuilder[LlavaOnevision25RequestData]
):
    model_name = "LLaVA-OneVision-2.5"
    model_arch_override = ARCHITECTURE
    context_length = DEFAULT_CONTEXT_LENGTH
    supports_context_length_override = True
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        request_builder: RequestBuilder,
        result_adapter: ResultAdapter,
        stream_output_builder: (
            StreamOutputBuilder[LlavaOnevision25RequestData] | None
        ) = None,
        resolved_input_limit: ResolvedInputLimit | None = None,
        device_turn: DeviceTurn | None = None,
    ) -> None:
        self.request_builder = request_builder
        self.result_adapter = result_adapter
        self.stream_output_builder = stream_output_builder
        self.resolved_input_limit = resolved_input_limit or ResolvedInputLimit()
        self.device_turn = device_turn

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_llava_onevision25_hf_config()

    def generation_defaults(self, *, dtype: str) -> dict[str, bool | int | str]:
        return {
            **FIXED_ENGINE_SETTINGS,
            "max_running_requests": 16,
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
            "cuda_graph_max_bs_prefill": MAX_PREFILL_GRAPH_TOKENS,
            "enable_torch_compile": False,
            "trust_remote_code": False,
            "dtype": dtype,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        resolved_settings = resolved_view(server_args)
        for name, required_value in FIXED_ENGINE_SETTINGS.items():
            value = getattr(resolved_settings, name)
            if value != required_value:
                raise ValueError(
                    f"{self.model_name} needs {name}={required_value!r}, but its engine settings resolve to {value!r}"
                )
            else:
                pass
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[LlavaOnevision25RequestData],
        model_runner: ModelRunner[LlavaOnevision25RequestData],
    ) -> None:
        # note (Yanchuan): only now is the size of the token pool known. The scheduler refuses a prompt from max_req_input_len tokens on.
        self.resolved_input_limit.token_count = scheduler.max_req_input_len - 1

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> LlavaOnevision25ModelRunner:
        return LlavaOnevision25ModelRunner(
            model_worker, output_proc, device_turn=self.device_turn
        )

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[RequestBuilder, ResultAdapter]:
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[LlavaOnevision25RequestData]:
        return {"stream_output_builder": self.stream_output_builder}
