# SPDX-License-Identifier: Apache-2.0
"""Stage factory for Index-Echo on the shared SGLang AR scheduler."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.server_args import ServerArgs
from transformers import AutoTokenizer

from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler

from ..audio import num_audio_tokens
from ..checkpoint import prepare_sglang_view
from ..constants import ECHO_ARCH
from ..registration import register_multimodal_architectures
from ..sglang_model import IndexEchoForConditionalGeneration
from .request_builders import (
    IndexEchoRequestBuilder,
    IndexEchoRequestData,
    IndexEchoResultAdapter,
    build_feature_extractor,
)


def echo_checkpoint_directory(model_path: str) -> str:
    """Accept either the published Echo directory or a prepared view."""
    path = Path(model_path)
    config = path / "config.json"
    if config.is_file():
        data = json.loads(config.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("architectures") == [ECHO_ARCH]:
            return str(path)
        else:
            pass
    else:
        pass
    return str(prepare_sglang_view(path))


class IndexEchoEngineBuilder(AsrEngineBuilder[IndexEchoRequestData]):
    model_name = "Index-Echo-S2TT"
    model_arch_override = ECHO_ARCH
    supports_context_length_override = True

    def __init__(
        self,
        max_running_requests: int,
        max_new_tokens: int,
        mem_fraction_static: float | None,
        mm_embedding_cache_size_bytes: int,
        tp_rank: int,
        nccl_port: int | None,
    ) -> None:
        self.max_running_requests = max_running_requests
        self.max_new_tokens = max_new_tokens
        self.mem_fraction_static = mem_fraction_static
        self.mm_embedding_cache_size_bytes = mm_embedding_cache_size_bytes
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port
        self.context_length = 8192

    def resolve_checkpoint(self, model_path: str) -> str:
        return echo_checkpoint_directory(model_path)

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def resolve_context_length(
        self,
        checkpoint_dir: str,
        *,
        server_args_overrides: Mapping[str, object] | None = None,
    ) -> int:
        return self.context_length

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_multimodal_architectures()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.request_builder = IndexEchoRequestBuilder(
            tokenizer=tokenizer,
            feature_extractor=build_feature_extractor(),
            max_new_tokens=self.max_new_tokens,
            context_length=self.context_length,
        )
        self.result_adapter = IndexEchoResultAdapter(tokenizer=tokenizer)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            # The 2B smoke test values stability over throughput; cuda graphs
            # can be enabled once the model is validated.
            "disable_cuda_graph": True,
            "disable_overlap_schedule": True,
            # Qwen3.5 mixes linear-attention layers; the radix cache only
            # restores attention KV, not the GatedDeltaNet state.
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 8192,
            "chunked_prefill_size": 8192,
            "sampling_backend": "pytorch",
            # FlashInfer's SM 120 JIT path expects a matching CUDA toolkit;
            # the Triton attention backend needs no nvcc round-trip.
            "attention_backend": "triton",
            "dtype": dtype,
        }

    def customize_server_args(self, server_args: ServerArgs) -> None:
        self.request_builder.context_length = int(server_args.context_length)

    def make_adapters(
        self, model: IndexEchoForConditionalGeneration
    ) -> tuple[IndexEchoRequestBuilder, IndexEchoResultAdapter]:
        init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[IndexEchoRequestData]:
        return {}


def create_index_echo_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    max_running_requests: int = 4,
    max_new_tokens: int = 1024,
    mem_fraction_static: float | None = 0.5,
    mm_embedding_cache_size_bytes: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[IndexEchoRequestData]:
    return IndexEchoEngineBuilder(
        max_running_requests=max_running_requests,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=mem_fraction_static,
        mm_embedding_cache_size_bytes=mm_embedding_cache_size_bytes,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides={**(server_args_overrides or {}), "tp_size": tp_size},
    )


__all__ = ["create_index_echo_executor", "num_audio_tokens"]
