# SPDX-License-Identifier: Apache-2.0
"""Build the Thinker stage of LLaDA3.0-Live realtime sessions."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs
from torch import nn

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.llada3_live.config import CONTEXT_LENGTH
from sglang_omni.models.llada3_live.duplex_live.llada_live_frontend import (
    LLaDA3LiveAdapter,
    LLaDA3LiveEngine,
    LLaDA3LiveRunner,
)
from sglang_omni.models.llada3_live.duplex_live.llada_live_model import (
    register_llada_live_backbone,
)
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

THINKER_SUBDIRECTORY = "thinker"


class LLaDA3LiveThinkerBuilder(TtsEngineBuilder[SGLangARRequestData]):
    model_name = "LLaDA3.0-Live"
    model_arch_override = "BailingMoeV3ForCausalLM"
    context_length = CONTEXT_LENGTH

    def __init__(
        self,
        *,
        max_sessions: int,
        system_prompt_date: date | None,
        tp_rank: int,
        nccl_port: int | None,
    ) -> None:
        self.max_sessions = max_sessions
        self.system_prompt_date = system_prompt_date
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port
        self.engine: LLaDA3LiveEngine

    def resolve_checkpoint(self, model_path: str) -> str:
        return str(Path(super().resolve_checkpoint(model_path)) / THINKER_SUBDIRECTORY)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_llada_live_backbone()

    def infra_kwargs(self) -> InfrastructureOptions:
        return {
            "tp_rank": self.tp_rank,
            "nccl_port": self.nccl_port,
            "weight_prefix": "thinker.language_model.",
            "enable_prefill_input_embeds": True,
        }

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "attention_backend": "triton",
            "chunked_prefill_size": 512,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_priority_preemption": True,
            "disable_radix_cache": True,
            "dtype": dtype,
            "enable_priority_scheduling": True,
            "enable_streaming_session": True,
            "enable_torch_compile": False,
            "max_prefill_tokens": 1024,
            "max_running_requests": (
                self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
            ),
            "max_total_tokens": self.max_sessions * CONTEXT_LENGTH,
            "moe_runner_backend": "triton",
            "prefill_decode_interval": 2,
            "schedule_low_priority_values_first": True,
            "trust_remote_code": False,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        config = resolved_view(server_args)
        if not config.enable_streaming_session or not config.disable_radix_cache:
            raise ValueError(
                "LLaDA3.0-Live requires streaming sessions with radix cache disabled"
            )
        elif not config.disable_overlap_schedule:
            raise ValueError("LLaDA3.0-Live requires synchronous inference")
        elif config.max_running_requests < (
            self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        ):
            raise ValueError(
                "LLaDA3.0-Live needs a free request slot alongside its retained sessions"
            )
        else:
            pass

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        # note (Junnan Li): The audio encoder and its graphs stay resident, so they load before the KV pool takes its share of the device.
        config = resolved_view(server_args)
        self.engine = LLaDA3LiveEngine(
            checkpoint_dir,
            device,
            system_prompt_date=self.system_prompt_date,
            vocabulary_size=model_worker.model_config.vocab_size,
            prefill_chunk_size=config.chunked_prefill_size,
            captures_audio_graphs=not config.disable_cuda_graph,
        )

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Nothing is left to set up: before_memory_pool built everything the stage keeps."""

    def make_adapters(self, model: nn.Module) -> tuple[None, None]:
        return None, None

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> LLaDA3LiveRunner:
        return LLaDA3LiveRunner(model_worker, output_proc, self.engine)

    def extra_scheduler_kwargs(self) -> dict[str, LLaDA3LiveAdapter]:
        return {"session_adapter": self.engine.adapter}


def create_thinker_executor(
    model_path: str,
    *,
    max_sessions: int,
    system_prompt_date: date | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    nccl_port: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[SGLangARRequestData]:
    builder = LLaDA3LiveThinkerBuilder(
        max_sessions=max_sessions,
        system_prompt_date=system_prompt_date,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
