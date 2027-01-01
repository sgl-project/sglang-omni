# SPDX-License-Identifier: Apache-2.0
"""SGLang engine builder and stage factory for the YuE2 AR stage."""

from collections.abc import Mapping
from pathlib import Path

from sglang.srt import platforms as srt_platforms
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import cpu_has_amx_support

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.yue2.layers import Yue2ModelConfig
from sglang_omni.models.yue2.model_runner import Yue2ModelRunner
from sglang_omni.models.yue2.request import Yue2Tokenizer
from sglang_omni.models.yue2.scheduler import Yue2Scheduler
from sglang_omni.models.yue2.sglang_model import register_yue2_config
from sglang_omni.models.yue2.sglang_request_builder import (
    Yue2ARRequestData,
    Yue2RequestBuilder,
    Yue2ResultAdapter,
)
from sglang_omni.models.yue2.shared_weights import export_ar_weights
from sglang_omni.models.yue2.stages import serving_device
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import build_default_cuda_graph_bs
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.utils.checkpoint import resolve_checkpoint

DEFAULT_KV_CACHE_TOKENS = 65536


class Yue2EngineBuilder(TtsEngineBuilder[Yue2ARRequestData]):
    model_name = "yue2"

    def __init__(
        self, *, max_running_requests: int, shared_weights_dir: str | None = None
    ) -> None:
        if max_running_requests <= 0:
            raise ValueError("YuE2 max_running_requests must be positive")
        else:
            self.max_running_requests = max_running_requests
            self.shared_weights_dir = shared_weights_dir

    def resolve_checkpoint(self, model_path: str) -> str:
        directory = resolve_checkpoint(model_path)
        self.model_config = Yue2ModelConfig.model_validate_json(
            (Path(directory) / "config.json").read_text()
        )
        self.context_length = self.model_config.max_position_embeddings
        return directory

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        del checkpoint_dir
        register_yue2_config()

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "enable_deterministic_inference": False,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": 0,
            "mem_fraction_static": 0.5,
            "dtype": dtype,
            "trust_remote_code": False,
        }
        if current_platform.is_cpu():
            # The token cap already sizes the pool, and the GPU colocation fraction refuses to start on a half-used NUMA node.
            defaults.pop("mem_fraction_static")
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if int(overrides.get("tp_size", 1)) != 1:
            raise ValueError("YuE2 does not support TP")
        else:
            pass
        requested = int(
            overrides.get("max_running_requests", self.max_running_requests)
        )
        if requested <= 0:
            raise ValueError("YuE2 max_running_requests must be positive")
        else:
            pass
        self.max_running_requests = requested
        overrides["max_running_requests"] = requested
        overrides["cuda_graph_max_bs"] = requested
        overrides["cuda_graph_bs"] = build_default_cuda_graph_bs(requested)
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = 0
        # note (ruiling): the memory fraction alone reserved about 33 GB of KV on an H100 that 4 concurrent songs fill to about 5 GB; a full-context CFG pair still fits.
        # note (ruiling): a stage's engine.kv_cache_bytes sizes the pool itself, and a token cap on top of it would shrink the pool.
        if (
            overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = max(
                DEFAULT_KV_CACHE_TOKENS, 2 * self.context_length
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if (
            current_platform.is_cpu()
            and cpu_has_amx_support()
            and resolved_view(server_args).dtype.lower() in ("float", "float32")
        ):
            raise ValueError(
                "YuE2 on an AMX CPU requires a bfloat16 backbone because SGLang's "
                "AMX RMSNorm kernel has no float32 path. Set dtype=bfloat16."
            )
        elif (
            current_platform.is_cpu()
            and not cpu_has_amx_support()
            and "intel_amx" in attention_backends_of(resolved_view(server_args))
        ):
            raise ValueError(
                "YuE2 on a CPU without AMX cannot use intel_amx attention for "
                "prefill or decode. Use torch_native instead."
            )
        else:
            super().validate_before_infrastructure(server_args)

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        del device, gpu_id, server_args
        model = model_worker.model_runner.model
        model.eval()
        if self.shared_weights_dir is None:
            pass
        else:
            export_ar_weights(model, self.shared_weights_dir, checkpoint_dir)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> Yue2ModelRunner:
        return Yue2ModelRunner(model_worker, output_proc)

    def make_adapters(
        self, model: Qwen3ForCausalLM
    ) -> tuple[Yue2RequestBuilder, Yue2ResultAdapter]:
        del model
        builder = Yue2RequestBuilder(
            Yue2Tokenizer(Path(self.checkpoint_dir) / "qwen.tiktoken"),
            context_tokens=self.model_config.max_position_embeddings,
            vocab_size=self.model_config.vocab_size,
            max_rows=self.max_running_requests,
        )
        return builder, builder.result

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
        model_runner: ModelRunner[Yue2ARRequestData],
        request_builder: Yue2RequestBuilder | None,
        result_adapter: Yue2ResultAdapter | None,
        extra_scheduler_kwargs: SchedulerExtras[Yue2ARRequestData] | None = None,
    ) -> Yue2Scheduler:
        return Yue2Scheduler(
            tp_worker=model_worker,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
            model_runner=model_runner,
            request_builder=request_builder,
            result_adapter=result_adapter,
            **self.extra_scheduler_kwargs(),
        )

    def extra_scheduler_kwargs(self) -> SchedulerExtras[Yue2ARRequestData]:
        # note (ruiling): the scheduler launches the next decode step before it reads this step's tokens.
        return {"enable_async_decode": True}


def create_ar_executor(
    model_path: str,
    *,
    max_concurrency: int,
    gpu_id: int | None = None,
    device: str | None = None,
    shared_weights_dir: str | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[Yue2ARRequestData]:
    if (
        serving_device(device, gpu_id).type == "cpu"
        and not srt_platforms.current_platform.is_cpu()
    ):
        raise ValueError(
            "YuE2 on CPU requires both SGLang-Omni and SGLang to select CPU. "
            "Set SGLANG_USE_CPU_ENGINE=1 before launching, unset SGLANG_PLATFORM "
            "and SGLANG_OMNI_PLATFORM_SPEC if they select a non-CPU platform, and "
            "set SGLANG_PLUGINS to exclude any non-CPU platform plugin."
        )
    else:
        pass
    builder = Yue2EngineBuilder(
        max_running_requests=max_concurrency, shared_weights_dir=shared_weights_dir
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype="bfloat16",
        server_args_overrides=server_args_overrides,
    )
