# SPDX-License-Identifier: Apache-2.0
"""Build the DuplexJev thinker stage of Sophon-Realtime."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from sglang.srt.hf_transformers import attach_additional_stop_token_ids
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.server_args import ServerArgs
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    WhisperFeatureExtractor,
)

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.sophon_realtime.hf_config import (
    HYBRID_TEXT_MODEL_TYPE,
    register_sophon_realtime_hf_config,
)
from sglang_omni.models.sophon_realtime.model_runner import SophonThinkerModelRunner
from sglang_omni.models.sophon_realtime.processing import DuplexJevAudioProcessor
from sglang_omni.models.sophon_realtime.request_builders import (
    SophonThinkerRequestBuilder,
    SophonThinkerRequestData,
    SophonThinkerResultAdapter,
    SophonVision,
    build_decode_result,
)
from sglang_omni.models.sophon_realtime.thinker_scheduler import SophonThinkerScheduler
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.streaming_detokenizer import StreamingDetokenizeScheduler

IM_END_TOKEN = "<|im_end|>"
MAX_PREFILL_TOKENS = 8192
# Requests built at once off the scheduler thread: decoding, resampling and mel features of every clip.
REQUEST_BUILD_WORKERS = 4


VISION_END_TOKEN = "<|vision_end|>"


def vision_overrides(vision_path: str) -> dict[str, object]:
    """The thinker config's vision fields, from the vision tower that Sophon-Realtime v2 ships beside its thinker."""
    config = json.loads((Path(vision_path) / "config.json").read_text())
    return {
        "vision_config": config["vision_config"],
        "image_token_id": config["image_token_id"],
        "vision_start_token_id": config["vision_start_token_id"],
        "vision_weights": str(Path(vision_path).resolve() / "visual.safetensors"),
    }


def im_end_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """The id that ends a turn: 151645 in the Qwen3 vocabulary, another in the Qwen3.5 one of Sophon-Realtime v2."""
    return int(tokenizer.convert_tokens_to_ids(IM_END_TOKEN))


class SophonThinkerEngineBuilder(AsrEngineBuilder[SophonThinkerRequestData]):
    model_name = "Sophon-Realtime thinker"
    model_arch_override = "DuplexJevForConditionalGeneration"
    supports_context_length_override = True

    def __init__(
        self,
        max_running_requests: int,
        max_new_tokens: int,
        mem_fraction_static: float | None,
        mm_embedding_cache_size_bytes: int,
        tp_rank: int,
        nccl_port: int | None,
        context_length: int,
        speech_pipeline: bool,
        spoken_decode_pause_ms: float,
        vision_path: str | None = None,
        thought_yield_s: float = 0.0,
    ) -> None:
        self.speech_pipeline = speech_pipeline
        self.thought_yield_s = thought_yield_s
        self.spoken_decode_pause_ms = spoken_decode_pause_ms
        self.vision_path = vision_path
        self.max_running_requests = max_running_requests
        self.max_new_tokens = max_new_tokens
        self.mem_fraction_static = mem_fraction_static
        self.mm_embedding_cache_size_bytes = mm_embedding_cache_size_bytes
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port
        self.context_length = context_length
        self.hybrid = False

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_sophon_realtime_hf_config()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        # The request carries the tokenizer for stop strings, and SGLang's finish check reads this attribute.
        attach_additional_stop_token_ids(tokenizer)
        config = AutoConfig.from_pretrained(checkpoint_dir)
        self.hybrid = config.text_config.model_type == HYBRID_TEXT_MODEL_TYPE
        self.request_builder = SophonThinkerRequestBuilder(
            tokenizer=tokenizer,
            audio_processor=DuplexJevAudioProcessor(
                WhisperFeatureExtractor.from_pretrained(checkpoint_dir),
                stack_factor=config.stack_factor,
                full_length=config.audio_full_length,
            ),
            audio_token_id=config.audio_token_index,
            max_new_tokens=self.max_new_tokens,
            context_length=self.context_length,
            stop_token_ids=[im_end_id(tokenizer)],
            vision=self.load_vision(tokenizer),
        )
        self.result_adapter = SophonThinkerResultAdapter(
            tokenizer=tokenizer, speech_pipeline=self.speech_pipeline
        )

    def load_vision(self, tokenizer: PreTrainedTokenizerBase) -> SophonVision | None:
        if self.vision_path is None:
            return None
        else:
            overrides = vision_overrides(self.vision_path)
            return SophonVision(
                image_processor=AutoImageProcessor.from_pretrained(self.vision_path),
                image_token_id=int(overrides["image_token_id"]),
                vision_start_token_id=int(overrides["vision_start_token_id"]),
                vision_end_token_id=int(
                    tokenizer.convert_tokens_to_ids(VISION_END_TOKEN)
                ),
                spatial_merge_size=int(
                    overrides["vision_config"].get("spatial_merge_size", 2)
                ),
            )

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": MAX_PREFILL_TOKENS,
            "chunked_prefill_size": MAX_PREFILL_TOKENS,
            "sampling_backend": "pytorch",
            "dtype": dtype,
            # note (BKtensor): the radix cache keeps attention KV but not the Gated DeltaNet state of the v2 backbone.
            "disable_radix_cache": self.hybrid,
        }

    def customize_server_args(self, server_args: ServerArgs) -> None:
        self.request_builder.context_length = int(server_args.context_length)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> SophonThinkerModelRunner:
        return SophonThinkerModelRunner(
            model_worker,
            output_proc,
            spoken_decode_pause_seconds=self.spoken_decode_pause_ms / 1000.0,
        )

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[SophonThinkerRequestBuilder, SophonThinkerResultAdapter]:
        init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[SophonThinkerRequestData]:
        return {
            "stream_output_builder": self.result_adapter.stream_builder(),
            "request_build_max_workers": REQUEST_BUILD_WORKERS,
        }

    def make_scheduler(
        self,
        *,
        model_worker,
        tree_cache,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        server_args,
        model_config,
        model_runner,
        request_builder,
        result_adapter,
        extra_scheduler_kwargs,
    ) -> OmniScheduler[SophonThinkerRequestData]:
        if self.thought_yield_s <= 0:
            return super().make_scheduler(
                model_worker=model_worker,
                tree_cache=tree_cache,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                server_args=server_args,
                model_config=model_config,
                model_runner=model_runner,
                request_builder=request_builder,
                result_adapter=result_adapter,
                extra_scheduler_kwargs=extra_scheduler_kwargs,
            )
        else:
            pass
        # The base builder's arguments, for the scheduler with the thinker's admission order.
        scheduler_kwargs = {
            "tp_worker": model_worker,
            "tree_cache": tree_cache,
            "req_to_token_pool": req_to_token_pool,
            "token_to_kv_pool_allocator": token_to_kv_pool_allocator,
            "server_args": server_args,
            "model_config": model_config,
            "model_runner": model_runner,
            "request_builder": request_builder,
            "result_adapter": result_adapter,
            "abort_callback": self.make_abort_callback(),
            "request_finished_callback": self.make_request_finished_callback(),
        }
        scheduler_kwargs.update(self.extra_scheduler_callbacks())
        scheduler_kwargs.update(extra_scheduler_kwargs)
        return SophonThinkerScheduler(
            thought_yield_s=self.thought_yield_s, **scheduler_kwargs
        )


def create_sophon_thinker_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    max_running_requests: int = 16,
    max_new_tokens: int = 240,
    mem_fraction_static: float | None = None,
    mm_embedding_cache_size_bytes: int = 0,
    context_length: int = 16384,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
    speech_pipeline: bool = False,
    spoken_decode_pause_ms: float = 0.0,
    thought_yield_s: float = 0.0,
    vision_path: str | None = None,
) -> OmniScheduler[SophonThinkerRequestData]:
    register_sophon_realtime_hf_config()
    overrides = {**(server_args_overrides or {}), "tp_size": tp_size}
    if vision_path is not None:
        overrides["json_model_override_args"] = json.dumps(
            vision_overrides(vision_path)
        )
    else:
        pass
    return SophonThinkerEngineBuilder(
        max_running_requests=max_running_requests,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=mem_fraction_static,
        mm_embedding_cache_size_bytes=mm_embedding_cache_size_bytes,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        context_length=context_length,
        speech_pipeline=speech_pipeline,
        spoken_decode_pause_ms=spoken_decode_pause_ms,
        thought_yield_s=thought_yield_s,
        vision_path=vision_path,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=overrides,
    )


def create_sophon_decode_executor(model_path: str) -> StreamingDetokenizeScheduler:
    """Decode stage of the speech pipeline: the reply text for the client, streamed when asked."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return StreamingDetokenizeScheduler(
        tokenizer,
        im_end_id(tokenizer),
        stage_name="decode",
        build_result=build_decode_result,
    )
