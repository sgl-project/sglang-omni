# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS SGLang engine builder: the AR stage that turns phones and a reference clip's semantic ids into semantic ids."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import uuid4

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from transformers import AutoConfig
from typing_extensions import Unpack

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.gpt_sovits.config import ATTENTION_BACKEND
from sglang_omni.models.gpt_sovits.hf_config import (
    ARCHITECTURE,
    MODEL_TYPE,
    GPTSoVITSConfig,
)
from sglang_omni.models.gpt_sovits.model_runner import (
    GPTSoVITSModelRunner,
    GPTSoVITSRequestData,
    TextToSemanticState,
)
from sglang_omni.models.gpt_sovits.payload_types import GPTSoVITSState
from sglang_omni.models.gpt_sovits.scheduler import GPTSoVITSScheduler
from sglang_omni.models.gpt_sovits.sglang_model import (
    GPTSoVITSTextToSemanticModel,
    residual_layer_norm,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.omni_scheduler import OmniSchedulerArguments
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.vendor.sglang.server_args import override_server_args

REQUEST_ERROR_PREFIX = "GPT-SoVITS request:"
# note (XXXXRT666): sampling seeds are int64 hash keys, so they stay below 2 ** SEED_BITS
SEED_BITS = 63
# note (XXXXRT666): 6 GiB of FP16 KV held 128 active rows on H200 for both punctuated and unpunctuated Chinese documents.
MAX_AUTOMATIC_KV_TOKENS = 131_072
CUDA_MAX_PREFILL_TOKENS = 40_960
# note (XXXXRT666): The generic full-prefill estimate exceeds 16 GiB even though the AR weights and 6 GiB KV pool fit.
CUDA_STATIC_MEMORY_FRACTION = 0.60
# note (siju-samuel): Measured on an Arc Pro B60 (23.91 GiB): the automatic fraction reserves activations for the whole unchunked prefill budget and resolves to -0.116.
XPU_STATIC_MEMORY_FRACTION = 0.60


class TextToSemanticRequestBuilder:
    """Build all the sentence rows before admitting any of them."""

    def __init__(
        self,
        *,
        config: GPTSoVITSConfig,
        context_length: int,
        unsplit_context_length: int,
        max_sentence_tokens: int,
    ) -> None:
        self.config = config
        self.split_context_length = context_length
        self.unsplit_context_length = unsplit_context_length
        self.max_sentence_tokens = max_sentence_tokens

    def __call__(self, payload: StagePayload) -> GPTSoVITSRequestData:
        assert isinstance(payload.data, GPTSoVITSState)
        sentences = payload.data.sentences[payload.data.ready_sentences :]
        assert sentences
        row_token_limit = min(
            payload.data.max_new_tokens, self.config.max_semantic_tokens
        )
        if payload.data.split_sentences:
            row_token_limit = min(row_token_limit, self.max_sentence_tokens)
            context_length = self.split_context_length
        else:
            context_length = self.unsplit_context_length
        first = self.build_sentence(
            payload, sentences[0], payload.request_id, row_token_limit, context_length
        )
        first.other_sentences = tuple(
            self.build_sentence(
                payload, sentence, uuid4().hex, row_token_limit, context_length
            )
            for sentence in sentences[1:]
        )
        return first

    def build_sentence(
        self,
        payload: StagePayload,
        state: TextToSemanticState,
        row_id: str,
        max_new_tokens: int,
        context_length: int,
    ) -> GPTSoVITSRequestData:
        config = self.config
        phone_count = state.phone_ids.shape[0]
        prompt_length = phone_count + state.prompt_semantic_ids.shape[0]
        if phone_count < 1:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} the text has no phones")
        elif tuple(state.bert_features.shape) != (
            config.bert_feature_size,
            phone_count,
        ):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} BERT features {tuple(state.bert_features.shape)} "
                f"do not cover {phone_count} phones"
            )
        elif prompt_length + max_new_tokens > context_length:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} {prompt_length} prompt tokens plus "
                f"{max_new_tokens} semantic tokens exceed the context "
                f"length {context_length}"
            )
        elif state.top_k < 1:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} top_k must be >= 1")
        elif not 0.0 < state.top_p <= 1.0:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} top_p must be in (0, 1]")
        elif state.temperature < 0.0:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} temperature must be >= 0")
        elif state.repetition_penalty <= 0.0:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} repetition_penalty must be > 0")
        elif state.seed is not None and not 0 <= state.seed < 2**SEED_BITS:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} seed must be in [0, 2**{SEED_BITS})"
            )
        else:
            pass
        # note (XXXXRT666): the runner applies the GPT-SoVITS sampler and stop rule; SGLang only stops on EOS or the cap
        sampling_params = SamplingParams(
            max_new_tokens=max_new_tokens,
            stop_token_ids=[config.eos_token_id],
        )
        sampling_params.normalize(None)
        sampling_params.verify(config.vocab_size)
        # note (XXXXRT666): the prompt ids only size the KV allocation; the runner embeds the state's tensors
        sglang_request = Req(
            rid=row_id,
            origin_input_text="",
            origin_input_ids=[0] * prompt_length,
            sampling_params=sampling_params,
            vocab_size=config.vocab_size,
            eos_token_ids={config.eos_token_id},
        )
        return GPTSoVITSRequestData(
            req=sglang_request,
            stage_payload=payload,
            max_new_tokens=max_new_tokens,
            text_to_semantic=state,
        )


class TextToSemanticResultAdapter:
    """Puts a finished request's semantic ids into its state, EOS dropped."""

    def __init__(self, *, eos_token_id: int) -> None:
        self.eos_token_id = eos_token_id

    def __call__(self, request_data: GPTSoVITSRequestData) -> StagePayload:
        payload = request_data.stage_payload
        state = request_data.text_to_semantic
        assert payload is not None and state is not None
        semantic_ids = request_data.output_ids
        if semantic_ids and semantic_ids[-1] == self.eos_token_id:
            semantic_ids = semantic_ids[:-1]
        else:
            pass
        # note (XXXXRT666): A blocking upload here also waits for the next decode already queued on this stream.
        device = state.prompt_semantic_ids.device
        state.semantic_ids = torch.tensor(
            semantic_ids, dtype=torch.int64, device="cpu"
        ).to(device, non_blocking=device.type == "cuda")
        state.finish_reason = request_data.finish_reason
        return payload


class GPTSoVITSEngineBuilder(TtsEngineBuilder[GPTSoVITSRequestData]):
    """Single-GPU engine without radix cache or chunked prefill: a prefill must see the whole prompt."""

    model_name = "GPT-SoVITS"
    model_arch_override = ARCHITECTURE

    def __init__(
        self,
        *,
        context_length: int,
        unsplit_context_length: int,
        max_sentence_tokens: int,
        max_running_requests: int,
        cuda_graph: bool,
        async_decode: bool,
        compile_sampler: bool,
        sampler_cuda_graph: bool,
    ) -> None:
        self.split_context_length = context_length
        self.unsplit_context_length = unsplit_context_length
        self.context_length = max(context_length, unsplit_context_length)
        self.max_sentence_tokens = max_sentence_tokens
        self.max_running_requests = max_running_requests
        self.cuda_graph = cuda_graph
        self.async_decode = async_decode
        self.compile_sampler = compile_sampler
        self.sampler_cuda_graph = sampler_cuda_graph
        self.model: GPTSoVITSTextToSemanticModel | None = None

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        """Register the config class config.json names; the directory is the interface contract."""
        AutoConfig.register(MODEL_TYPE, GPTSoVITSConfig, exist_ok=True)

    def resolve_context_length(
        self,
        checkpoint_dir: str,
        *,
        server_args_overrides: Mapping[str, object] | None = None,
    ) -> int:
        """Limit the scheduler's context to the checkpoint's sine position table."""
        positions = GPTSoVITSConfig.from_pretrained(
            checkpoint_dir
        ).max_position_embeddings
        if self.context_length > positions:
            raise ValueError(
                f"GPT-SoVITS context_length {self.context_length} exceeds the checkpoint's {positions} positions"
            )
        else:
            return self.context_length

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": not self.cuda_graph,
            "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
            # note (XXXXRT666): Omni's launch/resolve loop owns the in-flight prompt and decode steps.
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_mixed_chunk": False,
            "chunked_prefill_size": -1,
            "attention_backend": ATTENTION_BACKEND,
            "sampling_backend": "pytorch",
            "enable_torch_compile": False,
            "trust_remote_code": False,
            "dtype": dtype,
        }
        if current_platform.is_cuda():
            defaults["max_prefill_tokens"] = CUDA_MAX_PREFILL_TOKENS
            defaults["mem_fraction_static"] = CUDA_STATIC_MEMORY_FRACTION
        elif current_platform.is_xpu():
            defaults["mem_fraction_static"] = XPU_STATIC_MEMORY_FRACTION
        else:
            pass
        return defaults

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        chunked_prefill_size = server_args.chunked_prefill_size or 0
        if not server_args.disable_radix_cache:
            raise ValueError("GPT-SoVITS needs disable_radix_cache=True")
        elif chunked_prefill_size > 0 or server_args.enable_mixed_chunk:
            raise ValueError(
                "GPT-SoVITS needs chunked_prefill_size <= 0 and no mixed chunk: the "
                "prefix-LM prefill attends over the whole prompt"
            )
        elif not server_args.disable_overlap_schedule:
            raise ValueError("GPT-SoVITS uses Omni's async_decode for overlap")
        elif (server_args.tp_size, server_args.pp_size, server_args.dp_size) != (
            1,
            1,
            1,
        ):
            raise ValueError("GPT-SoVITS runs on one rank")
        else:
            pass
        resolved_server_args = resolved_view(server_args)
        if (
            resolved_server_args.max_total_tokens is None
            and peek_stage_kv_cache_bytes() is None
        ):
            decode_graph_config = resolved_server_args.cuda_graph_config.decode
            graph_batch_size = max(
                [
                    resolved_server_args.max_running_requests,
                    decode_graph_config.max_bs or 0,
                    *(decode_graph_config.bs or []),
                ]
            )
            # note (XXXXRT666): a single long unsplit request must fit even with a small running limit.
            batch_tokens = (
                resolved_server_args.max_running_requests * self.split_context_length
            )
            pool_tokens = (
                max(batch_tokens, self.unsplit_context_length) + graph_batch_size
            )
            override_server_args(
                server_args,
                "gpt_sovits.reachable_kv_capacity",
                max_total_tokens=min(pool_tokens, MAX_AUTOMATIC_KV_TOKENS),
            )
        else:
            pass

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Size the model's per-request state to the request pool before decode graphs capture it; the other arguments are the interface contract."""
        model_runner = model_worker.model_runner
        model = model_runner.model
        assert isinstance(model, GPTSoVITSTextToSemanticModel)
        model.allocate_request_state(
            model_runner.req_to_token_pool.req_to_token.shape[0]
        )
        self.model = model

    def compile_model(
        self, model: GPTSoVITSTextToSemanticModel, server_args: ServerArgs
    ) -> None:
        if (
            current_platform.is_cuda()
            and model.position_table.dtype == torch.float16
            and not resolved_view(server_args).disable_cuda_graph
        ):
            # note (XXXXRT666): graph warmup compiles both post-norm sites with the same FP16 residual rounding as eager.
            model.decode_norm = torch.compile(
                residual_layer_norm,
                dynamic=True,
                fullgraph=True,
                options={"emulate_precision_casts": True},
            )
        else:
            pass

    def make_model_runner(
        self, model_worker: ModelWorker, output_processor: SGLangOutputProcessor
    ) -> GPTSoVITSModelRunner:
        assert self.model is not None
        is_cuda = current_platform.is_cuda()
        return GPTSoVITSModelRunner(
            model_worker,
            output_processor,
            model=self.model,
            compile_sampler=self.compile_sampler and is_cuda,
            sampler_graph_batch_sizes=(
                sampler_graph_batch_sizes(self.max_running_requests)
                if self.sampler_cuda_graph
                and self.cuda_graph
                and (is_cuda or current_platform.is_npu())
                else ()
            ),
        )

    def make_adapters(
        self, model: GPTSoVITSTextToSemanticModel
    ) -> tuple[TextToSemanticRequestBuilder, TextToSemanticResultAdapter]:
        return (
            TextToSemanticRequestBuilder(
                config=model.config,
                context_length=self.split_context_length,
                unsplit_context_length=self.unsplit_context_length,
                max_sentence_tokens=self.max_sentence_tokens,
            ),
            TextToSemanticResultAdapter(eos_token_id=model.config.eos_token_id),
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[GPTSoVITSRequestData]:
        # note (XXXXRT666): the encoders and the vocoder share the GPU; the engine's decode steps go first
        # note (XXXXRT666): the sampler state lives on the GPU per pool row, so a step launched before the previous one resolves draws from current history
        return {
            "should_run_top_priority_stream": current_platform.is_cuda(),
            "enable_async_decode": self.async_decode,
            "async_prefill": self.async_decode
            and (current_platform.is_cuda() or current_platform.is_npu()),
        }

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        **kwargs: Unpack[OmniSchedulerArguments[GPTSoVITSRequestData]],
    ) -> GPTSoVITSScheduler:
        return GPTSoVITSScheduler(
            tp_worker=model_worker, **kwargs, **self.extra_scheduler_kwargs()
        )


def sampler_graph_batch_sizes(max_running_requests: int) -> tuple[int, ...]:
    """Powers of two below max_running_requests, then max_running_requests: a batch pads to the next size, at most doubling its rows."""
    batch_sizes = []
    batch_size = 1
    while batch_size < max_running_requests:
        batch_sizes.append(batch_size)
        batch_size *= 2
    return (*batch_sizes, max_running_requests)
