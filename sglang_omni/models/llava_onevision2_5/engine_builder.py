# SPDX-License-Identifier: Apache-2.0
"""Engine settings of the LLaVA-OneVision-2.5 language model stage, and the capacity its sessions need."""

from __future__ import annotations

from typing import Protocol

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.llava_onevision2_5.config import AnswerHistory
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
from sglang_omni.models.llava_onevision2_5.session_adapter import (
    LlavaOnevision25SessionAdapter,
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
from sglang_omni.scheduling.sglang_backend.shared_session_history import (
    install_shared_session_history,
)
from sglang_omni.scheduling.types import StreamOutputBuilder

# note (Yanchuan): a background answer reads the KV rows of its session in place and copies its recurrent state when it starts, so those rows are not shared with other prompts or padded to a page, and no prefill is split or forward still in flight at that moment; the state keeps the precision the checkpoint asks for.
FIXED_ENGINE_SETTINGS: dict[str, bool | int | str] = {
    "disable_radix_cache": True,
    "page_size": 1,
    "chunked_prefill_size": -1,
    "disable_overlap_schedule": True,
    "mamba_ssm_dtype": "float32",
}
# note (Yanchuan): a prefill with more tokens than this runs without a CUDA graph.
MAX_PREFILL_GRAPH_TOKENS = 2048
# note (Yanchuan): about what a step with one full-size frame takes.
LIVE_STEP_TOKENS = 150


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
        request_builder: RequestBuilder | None,
        result_adapter: ResultAdapter | None,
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
    ) -> tuple[RequestBuilder | None, ResultAdapter | None]:
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[LlavaOnevision25RequestData]:
        # note (Yanchuan): a decode step launched ahead would already have moved the recurrent state an answer is about to copy.
        return {
            "enable_async_decode": False,
            "stream_output_builder": self.stream_output_builder,
        }


def required_session_kv_tokens(
    *,
    max_sessions: int,
    context_length: int,
    max_answers_per_session: int,
    answer_max_tokens: int,
    answer_history: AnswerHistory,
) -> int:
    """The KV tokens of all sessions at their largest: two histories each, because answers still read the old one after a rebuild, and every answer with the control it starts from."""
    answer_token_count = answer_max_tokens + 1
    if answer_history == "recomputed":
        answer_token_count += context_length
    else:
        pass
    return max_sessions * (
        2 * context_length + max_answers_per_session * answer_token_count
    )


class SessionSchedulerExtras(SchedulerExtras[LlavaOnevision25RequestData]):
    session_adapter: LlavaOnevision25SessionAdapter


class LlavaOnevision25SessionEngineBuilder(LlavaOnevision25EngineBuilder):
    """The engine of streaming sessions; it refuses to start unless every session and all its answers fit at once."""

    adapter: LlavaOnevision25SessionAdapter

    def __init__(
        self,
        *,
        tokenizer: PreTrainedTokenizerBase,
        max_sessions: int,
        max_answers_per_session: int,
        answer_max_tokens: int,
        answer_history: AnswerHistory,
    ) -> None:
        super().__init__(request_builder=None, result_adapter=None)
        self.tokenizer = tokenizer
        self.max_sessions = max_sessions
        self.max_answers_per_session = max_answers_per_session
        self.answer_max_tokens = answer_max_tokens
        self.answer_history = answer_history
        # note (Yanchuan): a session holds its history, the one before its latest rebuild, and its answers; SGLang makes at most one row per recurrent state slot, so the slots have to cover the reserved row as well.
        self.required_request_rows = (
            max_sessions * (2 + max_answers_per_session)
            + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        )

    def generation_defaults(self, *, dtype: str) -> dict[str, bool | int | str]:
        return {
            **super().generation_defaults(dtype=dtype),
            "enable_streaming_session": True,
            "max_running_requests": self.required_request_rows,
            "max_mamba_cache_size": self.required_request_rows,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        super().validate_before_infrastructure(server_args)
        # note (Yanchuan): a step runs only if the control it samples and a full answer still fit after it.
        step_tokens = LIVE_STEP_TOKENS + 1 + self.answer_max_tokens
        if step_tokens > self.context_length:
            raise ValueError(
                f"a step with an answer of {self.answer_max_tokens} tokens takes about {step_tokens} tokens, but the context has {self.context_length}; lower --answer_max_tokens or raise --thinker.engine.context_length"
            )
        else:
            pass

    def extra_scheduler_kwargs(self) -> SessionSchedulerExtras:
        return {
            **super().extra_scheduler_kwargs(),
            "session_adapter": self.adapter,
        }

    def build_runtime(
        self,
        *,
        model_worker: ModelWorker,
        model: torch.nn.Module,
        output_proc: SGLangOutputProcessor,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
    ) -> tuple[OmniScheduler[LlavaOnevision25RequestData], LlavaOnevision25ModelRunner]:
        assert isinstance(
            req_to_token_pool, HybridReqToTokenPool
        ), "a model with linear attention keeps its recurrent state beside the request rows"
        required_kv_tokens = required_session_kv_tokens(
            max_sessions=self.max_sessions,
            context_length=self.context_length,
            max_answers_per_session=self.max_answers_per_session,
            answer_max_tokens=self.answer_max_tokens,
            answer_history=self.answer_history,
        )
        for resource, required_count, available_count, remedy in (
            (
                "KV tokens",
                required_kv_tokens,
                token_to_kv_pool_allocator.size,
                "raise --thinker.engine.mem_fraction_static, and --thinker.engine.max_total_tokens if it is set, or lower --thinker.engine.context_length",
            ),
            (
                "recurrent state slots",
                self.required_request_rows,
                req_to_token_pool.mamba_pool.size,
                "raise --thinker.engine.max_mamba_cache_size",
            ),
            (
                "request rows",
                self.required_request_rows,
                req_to_token_pool.size,
                "raise --thinker.engine.max_running_requests",
            ),
        ):
            if available_count < required_count:
                raise ValueError(
                    f"{self.max_sessions} sessions with {self.max_answers_per_session} answers each need {required_count} {resource}, but the engine has {available_count}; {remedy}, or lower --max_sessions or --max_answers_per_session"
                )
            else:
                pass
        self.adapter = LlavaOnevision25SessionAdapter(
            self.tokenizer,
            model_config.vocab_size,
            context_length=self.context_length,
            answer_max_tokens=self.answer_max_tokens,
            max_answers_per_session=self.max_answers_per_session,
            max_open_sessions=self.max_sessions,
            answer_history=self.answer_history,
        )
        if self.answer_history == "shared":
            assert isinstance(
                tree_cache, UnifiedRadixCache
            ), "streaming sessions keep their history in the unified cache"
            install_shared_session_history(tree_cache)
        else:
            pass
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=output_proc,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )
