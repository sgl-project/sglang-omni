# SPDX-License-Identifier: Apache-2.0
"""Build Hy-SimulMT with the shared ASR scheduler."""

from collections.abc import Mapping

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.server_args import ServerArgs
from transformers import AutoConfig, AutoTokenizer, WhisperFeatureExtractor

from sglang_omni.models.hy_simulmt.request_builders import (
    HySimulMTRequestBuilder,
    HySimulMTRequestData,
    HySimulMTResultAdapter,
)
from sglang_omni.models.hy_simulmt.sglang_model import HYV3SpeechForCausalLM
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes


class HySimulMTEngineBuilder(AsrEngineBuilder[HySimulMTRequestData]):
    model_name = "Hy-SimulMT"
    model_arch_override = "HYV3SpeechForCausalLM"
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

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        config = AutoConfig.from_pretrained(checkpoint_dir)
        self.request_builder = HySimulMTRequestBuilder(
            tokenizer=tokenizer,
            feature_extractor=WhisperFeatureExtractor.from_pretrained(checkpoint_dir),
            max_new_tokens=self.max_new_tokens,
            context_length=self.context_length,
            audio_token_id=config.audio_token_id,
            stop_token_ids=[config.eos_token_id, config.turn_end_token_id],
        )
        self.result_adapter = HySimulMTResultAdapter(tokenizer=tokenizer)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": False,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 4096,
            "chunked_prefill_size": 4096,
            "sampling_backend": "pytorch",
            "dtype": dtype,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        """Cap the CPU KV pool, otherwise sized from host RAM, at a full context per running request."""
        if (
            current_platform.is_cpu()
            and overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = (
                overrides["max_running_requests"] * self.context_length
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if current_platform.is_cpu() and resolved_view(server_args).dtype in (
            "float",
            "float32",
        ):
            raise ValueError(
                "Hy-SimulMT on CPU requires dtype=bfloat16 because SGLang's CPU attention and normalization kernels have no float32 path."
            )
        else:
            super().validate_before_infrastructure(server_args)

    def customize_server_args(self, server_args: ServerArgs) -> None:
        self.request_builder.context_length = int(server_args.context_length)

    def make_adapters(
        self, model: HYV3SpeechForCausalLM
    ) -> tuple[HySimulMTRequestBuilder, HySimulMTResultAdapter]:
        assert model.config.audio_token_id == self.request_builder.audio_token_id
        init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[HySimulMTRequestData]:
        return {"stream_output_builder": self.result_adapter.stream_builder()}


def create_hy_simulmt_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    max_running_requests: int = 16,
    max_new_tokens: int = 256,
    mem_fraction_static: float | None = None,
    mm_embedding_cache_size_bytes: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[HySimulMTRequestData]:
    return HySimulMTEngineBuilder(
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
