# SPDX-License-Identifier: Apache-2.0
"""MiniMax Music 3 SGLang engine builder — OmniScheduler integration."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from typing_extensions import Unpack

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.minimax_music3.serial_offload import (
    get_coordinator,
    torch_memory_saver,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import build_default_cuda_graph_bs
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.scheduling.stage_residency import require_offload_memory_saver
from sglang_omni.scheduling.types import DeferredAdmission
from sglang_omni.scheduling.weight_cache import checkpoint_identity

logger = logging.getLogger(__name__)
if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM
    from sglang.srt.server_args import ServerArgs

    from sglang_omni.models.minimax_music3.model_runner import MiniMaxMusic3ModelRunner
    from sglang_omni.models.minimax_music3.scheduler import MiniMaxMusic3Scheduler
    from sglang_omni.models.minimax_music3.sglang_request_builder import (
        MiniMaxMusic3SGLangRequestData,
    )
    from sglang_omni.scheduling.sglang_backend import SGLangOutputProcessor
else:
    pass


class MiniMaxMusic3SchedulerArguments(TypedDict):
    model_worker: ModelWorker
    tree_cache: BasePrefixCache
    req_to_token_pool: ReqToTokenPool
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
    server_args: ServerArgs
    model_config: ModelConfig
    model_runner: ModelRunner[MiniMaxMusic3SGLangRequestData]
    request_builder: (
        Callable[
            [StagePayload],
            MiniMaxMusic3SGLangRequestData
            | DeferredAdmission[MiniMaxMusic3SGLangRequestData],
        ]
        | None
    )
    result_adapter: Callable[[MiniMaxMusic3SGLangRequestData], StagePayload] | None


def rvq_graph_buckets(max_running_requests: int) -> list[int]:
    """Batch buckets to capture the RVQ depth pass at."""
    buckets, size = [], 2
    while size < 2 * max_running_requests:
        buckets.append(size)
        size *= 2
    buckets.append(2 * max_running_requests)
    return buckets


class MiniMaxMusic3EngineBuilder(TtsEngineBuilder["MiniMaxMusic3SGLangRequestData"]):
    model_name = "minimax_music3"
    context_length = 10240

    def __init__(
        self,
        *,
        max_running_requests: int = 16,
        enable_serial_offload: bool = False,
        serial_offload_source: Literal["mmap", "ram"] = "mmap",
        serial_offload_cache_dir: str | None = None,
        enable_async_decode: bool,
    ) -> None:
        self.max_running_requests = int(max_running_requests)
        if self.max_running_requests <= 0:
            raise ValueError("MiniMax Music 3 max_running_requests must be positive")
        else:
            pass
        self.enable_serial_offload = bool(enable_serial_offload)
        self.serial_offload_source = serial_offload_source
        self.serial_offload_cache_dir = serial_offload_cache_dir
        self.enable_async_decode = bool(enable_async_decode)
        self.model_runner: MiniMaxMusic3ModelRunner | None = None
        self.checkpoint_root: str | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        from .checkpoint import resolve_checkpoint

        paths = resolve_checkpoint(model_path)
        self.checkpoint_root = str(paths.root)
        return str(paths.language_model_dir)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "enable_deterministic_inference": True,
            "max_running_requests": (
                1 if self.enable_serial_offload else self.max_running_requests
            ),
            "chunked_prefill_size": 0,
            "mem_fraction_static": 0.50,
            "dtype": dtype,
            "trust_remote_code": False,
        }
        if current_platform.is_cpu():
            # SGLang has no deterministic CPU attention backend, and the GPU colocation fraction refuses hosts whose NUMA nodes are half used.
            defaults["enable_deterministic_inference"] = False
            defaults.pop("mem_fraction_static")
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if int(overrides.get("tp_size", 1)) != 1:
            raise ValueError("MiniMax Music 3 does not support TP")
        else:
            pass
        requested = int(
            overrides.get("max_running_requests", self.max_running_requests)
        )
        if requested <= 0:
            raise ValueError("MiniMax Music 3 max_running_requests must be positive")
        else:
            pass
        if self.enable_serial_offload:
            # Note (Akazaakane): One CFG pair must finish before AR weights leave the GPU.
            requested = 1
            overrides["enable_memory_saver"] = True
            overrides["enable_weights_cpu_backup"] = False
            overrides["enable_torch_compile"] = False
            overrides["disable_overlap_schedule"] = True
            if not current_platform.supports_graph_replay_after_memory_remap():
                logger.warning(
                    "MiniMax Music 3 serial offload runs AR decode eagerly on "
                    f"{current_platform.device_type}: its graphs cannot replay after "
                    "the weights they read are swapped back"
                )
                overrides["disable_cuda_graph"] = True
                overrides.pop("cuda_graph_backend_decode", None)
                overrides.pop("cuda_graph_backend_prefill", None)
                overrides.pop("cuda_graph_config", None)
            else:
                pass
        else:
            pass
        self.max_running_requests = requested
        rows = 2 * requested
        overrides["max_running_requests"] = rows
        overrides["cuda_graph_max_bs"] = rows
        overrides["cuda_graph_bs"] = build_default_cuda_graph_bs(rows)
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = 0
        if (
            current_platform.is_cpu()
            and overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = rows * self.context_length
        else:
            pass
        if not bool(overrides.get("disable_cuda_graph", False)):
            overrides["enable_return_hidden_states"] = True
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
        del checkpoint_dir, device, gpu_id
        from sglang.srt.runtime_context import get_exec, get_schedule

        from sglang_omni.scheduling.generation_batch_policy import (
            get_decode_cuda_graph_max_bs,
        )

        from .sglang_model import (
            apply_batch_invariant_policy,
            attach_minimax_modules,
            enable_graph_feedback,
        )

        assert self.checkpoint_root is not None
        apply_batch_invariant_policy()
        model = model_worker.model_runner.model
        if self.enable_serial_offload:
            require_offload_memory_saver(next(model.parameters()).device, "Music3")
            with torch_memory_saver.region(tag="music3_audio", enable_cpu_backup=False):
                attach_minimax_modules(model, self.checkpoint_root)
        else:
            attach_minimax_modules(model, self.checkpoint_root)
        if not bool(get_exec().graph.disable_cuda_graph):
            enable_graph_feedback(
                model,
                max(
                    int(get_schedule().max_running_requests),
                    int(get_decode_cuda_graph_max_bs(server_args) or 0),
                ),
            )
        else:
            pass
        model.eval()

    def setup_model_resources(
        self,
        model: Qwen3ForCausalLM,
        server_args: ServerArgs,
        *,
        generation_cuda_graph_enabled: bool,
    ) -> None:
        del server_args
        if self.enable_serial_offload:
            assert self.checkpoint_root is not None
            paths = list(Path(self.checkpoint_root).rglob("*.safetensors"))
            paths.append(
                Path(self.checkpoint_root) / "qwen_7B" / "qwen_7B" / "config.json"
            )
            paths.append(Path(self.checkpoint_root) / "language_model" / "config.json")
            get_coordinator().register_ar(
                model,
                next(model.parameters()).device,
                source=self.serial_offload_source,
                cache_dir=self.serial_offload_cache_dir,
                checkpoint_contents=checkpoint_identity(paths),
            )
        else:
            pass
        from .sglang_model import enable_rvq_depth_cuda_graph

        if generation_cuda_graph_enabled:
            enable_rvq_depth_cuda_graph(
                model, rvq_graph_buckets(self.max_running_requests)
            )
        else:
            model.rvq_depth_graph = None

    def make_scheduler(
        self, **kwargs: Unpack[MiniMaxMusic3SchedulerArguments]
    ) -> MiniMaxMusic3Scheduler:
        from .scheduler import MiniMaxMusic3Scheduler

        return MiniMaxMusic3Scheduler(
            tp_worker=kwargs.pop("model_worker"),
            abort_callback=self.make_abort_callback(),
            request_finished_callback=self.make_request_finished_callback(),
            **kwargs,
            **self.extra_scheduler_kwargs(),
        )

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> MiniMaxMusic3ModelRunner:
        from .model_runner import MiniMaxMusic3ModelRunner

        self.model_runner = MiniMaxMusic3ModelRunner(model_worker, output_proc)
        return self.model_runner

    def make_adapters(self, model: object) -> tuple[
        Callable[[StagePayload], MiniMaxMusic3SGLangRequestData],
        Callable[[MiniMaxMusic3SGLangRequestData], StagePayload],
    ]:
        del model
        from transformers import AutoTokenizer

        from .checkpoint import resolve_checkpoint
        from .prompt import validate_tokenizer_ids
        from .sglang_request_builder import (
            apply_minimax_result,
            build_sglang_minimax_request,
        )

        assert self.checkpoint_root is not None
        paths = resolve_checkpoint(self.checkpoint_root)
        tokenizer = AutoTokenizer.from_pretrained(
            str(paths.tokenizer_dir), trust_remote_code=False
        )
        validate_tokenizer_ids(tokenizer)

        def build_request(payload: StagePayload) -> MiniMaxMusic3SGLangRequestData:
            return build_sglang_minimax_request(payload, tokenizer)

        return build_request, apply_minimax_result

    def make_abort_callback(self) -> Callable[[str], None]:
        assert self.model_runner is not None
        return self.model_runner.reset_request

    def make_request_finished_callback(self) -> Callable[[str], None]:
        return get_coordinator().cancel_ar

    def extra_scheduler_kwargs(self) -> SchedulerExtras[MiniMaxMusic3SGLangRequestData]:
        from .sglang_request_builder import build_stream_output

        return {
            "stream_output_builder": build_stream_output,
            # note (ruiling): launch frame N+1 before the host reads frame N; serial offload stays synchronous.
            "enable_async_decode": self.enable_async_decode
            and not self.enable_serial_offload,
        }


__all__ = ["MiniMaxMusic3EngineBuilder"]
