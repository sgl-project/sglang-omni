# SPDX-License-Identifier: Apache-2.0
"""Fun-ASR SGLang engine builder."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from functools import partial
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from sglang.srt import platforms as srt_platforms
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.mem_cache.allocation_sizing import get_decode_reserve
from sglang.srt.runtime_context import get_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import get_available_gpu_memory
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.fun_asr import request_builders
from sglang_omni.models.fun_asr.configuration_fun_asr import FunAsrNanoFeatureExtractor
from sglang_omni.models.fun_asr.encoder_service import (
    FunASRPreLMEncoderService,
    build_cache_namespace,
)
from sglang_omni.models.fun_asr.pd import FunASRPDAdapter
from sglang_omni.models.fun_asr.tool_funcs.audio_lengths import (
    fun_asr_low_frame_rate_length,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.cuda import is_sm120_device
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pd_scheduler import (
    OmniDecodeScheduler,
    OmniPrefillScheduler,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.utils.gpu_compat import get_visible_gpu_sm_version

if TYPE_CHECKING:

    from sglang_omni.models.fun_asr.sglang_model import (
        FunAsrNanoForConditionalGeneration,
    )
    from sglang_omni.models.fun_asr.torch_mps_runner import FunASRTorchMpsModelRunner
else:
    pass

logger = logging.getLogger(__name__)

UNCOMPILED_ENCODER_BATCH_WAIT_MS = 10
# note (emre570): the free memory from which the default KV pool still leaves room for all 32 encoder graphs, measured on an RTX 5080 with part of its memory held. It leaves room for 32 graphs at 14.0 GB, 29 at 13.5, 25 at 13.0 and none at 12.5, where concurrency 16 drops from 208 to 116 req/s. The smaller pool stays also when a later memory check skips the compile.
SMALL_CARD_FREE_GB = 14.0


class FunASREngineBuilder(AsrEngineBuilder[request_builders.FunASRRequestData]):
    model_name = "Fun-ASR"
    model_arch_override = "FunAsrNanoForConditionalGeneration"
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        max_running_requests: int,
        max_new_tokens: int,
        mem_fraction_static: float | None,
        mm_embedding_cache_size_bytes: int,
        enable_torch_compile: bool | None,
        enable_encoder_torch_compile: bool | None,
        enable_encoder_cuda_graph: bool,
        enable_async_decode: bool,
        async_decode_min_batch_size: int,
        prefill_coalesce_requests: int,
        prefill_coalesce_wait_ms: float,
        prefill_coalesce_when_idle: bool,
        prefill_coalesce_requires_pending_builds: bool,
        prefill_coalesce_after_builds_during_decode: bool | None,
        mm_attention_backend: str | None,
        enable_pre_lm_encoder: bool,
        pre_lm_cache_max_entries: int,
        pre_lm_cache_size_bytes: int,
        pre_lm_max_batch_size: int,
        pre_lm_max_batch_wait_ms: int | None,
        request_build_max_workers: int,
        request_build_max_pending: int | None,
        early_request_builds: bool | None,
        stream_emit_interval_s: float,
        pd_role: Literal["prefill", "decode"] | None = None,
    ) -> None:
        if pd_role not in (None, "prefill", "decode"):
            raise ValueError(f"Invalid Fun-ASR PD role: {pd_role!r}")
        else:
            pass
        self.pd_role = pd_role
        self.max_running_requests = max_running_requests
        self.max_new_tokens = max_new_tokens
        self.mem_fraction_static = mem_fraction_static
        self.mm_embedding_cache_size_bytes = mm_embedding_cache_size_bytes
        self.enable_torch_compile = enable_torch_compile
        self.enable_encoder_torch_compile = enable_encoder_torch_compile
        self.enable_encoder_cuda_graph = enable_encoder_cuda_graph
        self.enable_async_decode = enable_async_decode
        self.async_decode_min_batch_size = async_decode_min_batch_size
        self.prefill_coalesce_requests = prefill_coalesce_requests
        self.prefill_coalesce_wait_ms = prefill_coalesce_wait_ms
        self.prefill_coalesce_when_idle = prefill_coalesce_when_idle
        self.prefill_coalesce_requires_pending_builds = (
            prefill_coalesce_requires_pending_builds
        )
        self.prefill_coalesce_after_builds_during_decode = (
            prefill_coalesce_after_builds_during_decode
        )
        self.mm_attention_backend = mm_attention_backend
        self.enable_pre_lm_encoder = enable_pre_lm_encoder
        self.pre_lm_cache_max_entries = pre_lm_cache_max_entries
        self.pre_lm_cache_size_bytes = pre_lm_cache_size_bytes
        self.pre_lm_max_batch_size = pre_lm_max_batch_size
        self.pre_lm_max_batch_wait_ms = pre_lm_max_batch_wait_ms
        self.request_build_max_workers = request_build_max_workers
        self.request_build_max_pending = request_build_max_pending
        self.early_request_builds = early_request_builds
        self.stream_emit_interval_s = stream_emit_interval_s
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.feature_extractor: FunAsrNanoFeatureExtractor | None = None
        self.audio_encoder_service: FunASRPreLMEncoderService | None = None
        self.device: str | None = None
        self.torch_mps_model_runner: FunASRTorchMpsModelRunner | None = None
        self.speculative_worker_class: type[BaseSpecWorker] | None = None
        self.draft_checkpoint: TemporaryDirectory[str] | None = None
        self.speculative_reserve_tokens = 0
        self.engine_context_padding = 0
        self.context_length = 0
        self.kv_pool_page_size: int | None = None

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_dir, trust_remote_code=True
        )
        self.feature_extractor = FunAsrNanoFeatureExtractor.from_pretrained(
            checkpoint_dir, trust_remote_code=True
        )
        encoder_token_count = int(
            fun_asr_low_frame_rate_length(self.feature_extractor.nb_max_frames)
        )
        prompt_overhead = request_builders.fun_asr_prompt_overhead_tokens(
            self.tokenizer
        )
        self.context_length = (
            encoder_token_count + self.max_new_tokens + prompt_overhead
        )

    def uses_torch_mps(self) -> bool:
        return self.device is not None and self.device.split(":")[0] == "mps"

    def resolve_encoder_compile(self) -> None:
        if self.enable_encoder_torch_compile is None:
            # note (emre570): on by default only on SM120, where it is measured, and inside the CUDA graphs that the encoder service captures at startup. CI sets 0 to keep the eager baseline.
            self.enable_encoder_torch_compile = (
                self.enable_encoder_cuda_graph
                and self.enable_pre_lm_encoder
                and current_platform.is_cuda()
                and is_sm120_device()
                # note (emre570): is_sm120_device checks the CUDA version, but it also accepts SM121, which is not measured.
                and get_visible_gpu_sm_version(self.gpu_id or 0) == 120
                and os.environ.get("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", "1") != "0"
            )
        else:
            pass

    def captures_compiled_encoder(self) -> bool:
        """True when startup compiles the encoder layers and captures them. Other platforms keep uncompiled graphs, also with an explicit enable_encoder_torch_compile."""
        return bool(
            self.enable_encoder_torch_compile
            and self.enable_encoder_cuda_graph
            and self.enable_pre_lm_encoder
            and current_platform.is_cuda()
        )

    def cap_kv_pool(self, overrides: dict[str, object], page_size: int) -> None:
        """Size the KV pool for the running requests at full context instead of a share of free memory."""
        # Pin the page size so the resolved size can be checked before allocation.
        overrides["page_size"] = page_size
        self.kv_pool_page_size = page_size
        pages_per_request = -(-self.context_length // page_size)
        # note (anupa): two extra pages cover the admission page and reserve for each request.
        tokens_per_request = (pages_per_request + 2) * page_size
        overrides["max_total_tokens"] = (
            overrides["max_running_requests"] * tokens_per_request
        )

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        self.resolve_encoder_compile()
        if self.uses_torch_mps():
            overrides["enable_torch_compile"] = False
        elif self.uses_cpu() and not (
            current_platform.is_cpu() and srt_platforms.current_platform.is_cpu()
        ):
            # SGLang picks its fused kernels by its own platform, which SGLANG_OMNI_PLATFORM_SPEC does not change.
            raise ValueError(
                f"{self.model_name} requires both SGLang-Omni and SGLang to select CPU. "
                "Set SGLANG_USE_CPU_ENGINE=1 before launching, unset SGLANG_PLATFORM "
                "and SGLANG_OMNI_PLATFORM_SPEC if they select a non-CPU platform, and "
                "set SGLANG_PLUGINS to exclude any non-CPU platform plugin."
            )
        elif self.uses_cpu():
            page_size = overrides.get("page_size")
            if page_size is None:
                page_size = 1
            elif (
                isinstance(page_size, bool)
                or not isinstance(page_size, int)
                or page_size < 1
            ):
                raise ValueError(
                    f"page_size must be a positive integer, got {page_size!r}"
                )
            else:
                pass
            if (
                overrides.get("max_total_tokens") is None
                and peek_stage_kv_cache_bytes() is None
            ):
                # The CPU KV pool would otherwise be sized from free host RAM.
                self.cap_kv_pool(overrides, page_size)
            else:
                pass
        else:
            pass

        draft_model_path = overrides.get("speculative_draft_model_path")
        speculative_algorithm = SpeculativeAlgorithm.from_string(
            overrides.get("speculative_algorithm")
        )
        if self.pd_role is not None and not speculative_algorithm.is_none():
            raise ValueError("Fun-ASR PD requires speculative decoding disabled")
        else:
            pass
        if speculative_algorithm.is_none():
            if draft_model_path is not None:
                raise ValueError(
                    "speculative_draft_model_path needs a speculative_algorithm"
                )
            else:
                pass
        elif not speculative_algorithm.is_dflash():
            raise ValueError(
                f"{self.model_name} speculative decoding supports DFLASH, "
                f"not {speculative_algorithm.name}"
            )
        elif draft_model_path is None:
            raise ValueError(
                "speculative_algorithm=DFLASH needs speculative_draft_model_path"
            )
        elif not (current_platform.is_cuda() or current_platform.is_xpu()):
            raise ValueError(f"{self.model_name} DFLASH needs a CUDA GPU or Intel XPU")
        else:
            # note (wilsonzheng0327): hosts without a draft never load its kernels.
            from sglang_omni.speculative.dflash_draft import (
                dflash_speculative_reserve_tokens,
                prepare_dflash_draft,
            )

            self.draft_checkpoint, self.speculative_worker_class = prepare_dflash_draft(
                overrides
            )
            # note (wilsonzheng0327): async decode under a draft means speculative
            # overlap, which this runner has not opted into.
            self.enable_async_decode = False
            # note (wilsonzheng0327): the compiled path made the draft half as fast as no draft at concurrency 1, while without a draft it still speeds up concurrency 1 by about 17%.
            overrides["enable_torch_compile"] = False
            # note (wilsonzheng0327): the context fits a 30 s clip and the full budget
            # exactly, and a draft request must stay two verify widths below the context.
            self.speculative_reserve_tokens = dflash_speculative_reserve_tokens(
                overrides, self.draft_checkpoint.name
            )
            self.engine_context_padding = self.speculative_reserve_tokens + 1
            self.context_length += self.engine_context_padding

        if (
            self.captures_compiled_encoder()
            and overrides.get("max_total_tokens") is None
            and overrides.get("mem_fraction_static") is None
            and peek_stage_kv_cache_bytes() is None
            and get_available_gpu_memory(
                "cuda", self.gpu_id or 0, distributed=False, empty_cache=False
            )
            < SMALL_CARD_FREE_GB
        ):
            # note (emre570): on a small card the default pool leaves no room for the encoder graphs. The draft block above already padded the context length.
            self.cap_kv_pool(overrides, overrides.get("page_size") or 1)
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if self.pd_role is not None and (
            not current_platform.is_cuda() or resolved_view(server_args).tp_size != 1
        ):
            raise ValueError("Fun-ASR PD requires CUDA and TP=1")
        else:
            pass
        if self.uses_torch_mps():
            if not current_platform.is_mps():
                raise ValueError("Fun-ASR Torch/MPS requires the Apple Metal platform")
            else:
                pass
            if server_args.max_running_requests != 1:
                raise ValueError(
                    "Fun-ASR Apple currently requires max_running_requests=1"
                )
            else:
                pass
            if (
                not server_args.disable_radix_cache
                or server_args.chunked_prefill_size != -1
            ):
                raise ValueError(
                    "Fun-ASR Apple requires disabled radix cache and chunked prefill"
                )
            else:
                pass
            if server_args.quantization is not None:
                raise ValueError(
                    "Fun-ASR Apple currently requires unquantized HF weights"
                )
            else:
                pass
        elif self.uses_cpu():
            view = resolved_view(server_args)
            backends = attention_backends_of(view)
            if any(
                backend not in ("intel_amx", "torch_native") for backend in backends
            ):
                raise ValueError(
                    f"{self.model_name} on CPU supports intel_amx or torch_native for "
                    f"both prefill and decode attention; got prefill {backends[0]} "
                    f"and decode {backends[1]}"
                )
            elif view.attention_backend == "ascend":
                raise ValueError(
                    f"{self.model_name} on CPU cannot use attention_backend ascend, "
                    "which selects the Ascend KV cache"
                )
            elif "intel_amx" in backends and not get_platform().has_amx:
                raise ValueError(
                    f"{self.model_name} on a CPU without AMX needs torch_native "
                    f"attention; got prefill {backends[0]} and decode {backends[1]}"
                )
            elif view.dtype in ("float", "float32"):
                raise ValueError(
                    f"{self.model_name} on CPU needs dtype bfloat16, since SGLang's CPU "
                    f"attention and RMSNorm kernels reject float32; got {view.dtype}"
                )
            else:
                pass
        else:
            pass
        if self.kv_pool_page_size is not None:
            resolved_page_size = resolved_view(server_args).page_size
            if resolved_page_size != self.kv_pool_page_size:
                raise ValueError(
                    f"{self.model_name} capped the KV pool for page_size "
                    f"{self.kv_pool_page_size}, but SGLang resolved page_size "
                    f"{resolved_page_size}; set page_size to {resolved_page_size} or set "
                    "max_total_tokens"
                )
            else:
                pass
        else:
            pass
        super().validate_before_infrastructure(server_args)

    def infra_kwargs(self) -> InfrastructureOptions:
        if self.speculative_worker_class is None:
            return {}
        else:
            return {
                "supports_speculative_decoding": True,
                "speculative_worker_class": self.speculative_worker_class,
            }

    def validate_after_model_setup(
        self, model: FunAsrNanoForConditionalGeneration, server_args: ServerArgs
    ) -> None:
        del model, server_args
        # note (wilsonzheng0327): the reserve was sized before the server args resolved.
        if self.speculative_worker_class is None:
            pass
        elif get_decode_reserve() != self.speculative_reserve_tokens:
            raise RuntimeError(
                f"{self.model_name} sized its context for a "
                f"{self.speculative_reserve_tokens}-token speculative reserve, but "
                f"the scheduler reserves {get_decode_reserve()}"
            )
        else:
            pass

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> ModelRunner[request_builders.FunASRRequestData]:
        if self.uses_torch_mps():
            from .torch_mps_runner import FunASRTorchMpsModelRunner

            self.torch_mps_model_runner = FunASRTorchMpsModelRunner(
                model_worker, output_proc
            )
            return self.torch_mps_model_runner
        else:
            pass
        model_runner = super().make_model_runner(model_worker, output_proc)
        # note (wilsonzheng0327, siju-samuel): the shared verify penalty is validated on CUDA and Intel XPU, where Fun-ASR's draft runs; realtime requests with a prefix set repetition_penalty.
        model_runner.speculative_repetition_penalty_owner = (
            "verify_logits"
            if current_platform.is_cuda() or current_platform.is_xpu()
            else None
        )
        return model_runner

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        if self.uses_torch_mps():
            from .torch_mps_runner import install_torch_mps_language_model

            install_torch_mps_language_model(
                model_worker.model_runner.model, checkpoint_dir
            )
        else:
            pass

    def make_abort_callback(self) -> Callable[[str], None] | None:
        return (
            self.torch_mps_model_runner.abort_request
            if self.torch_mps_model_runner is not None
            else None
        )

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        if self.uses_torch_mps():
            # Audio embeddings are inserted only at first prefill. Token-only
            # prefix reuse and split prefill cannot reconstruct that sidecar.
            return {
                "max_running_requests": 1,
                "disable_cuda_graph": True,
                "disable_overlap_schedule": True,
                "disable_radix_cache": True,
                "enable_torch_compile": False,
                "max_total_tokens": max(2048, self.context_length),
                "max_prefill_tokens": self.context_length,
                "chunked_prefill_size": -1,
                "attention_backend": "torch_native",
                "mm_attention_backend": "sdpa",
                "sampling_backend": "pytorch",
                "mem_fraction_static": self.mem_fraction_static,
                "dtype": dtype,
            }
        else:
            pass
        defaults: GenerationDefaults = {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "enable_torch_compile": self.enable_torch_compile,
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 4096,
            "chunked_prefill_size": 4096,
            # Qualified capture budget; longer prefills run eager.
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
            "cuda_graph_bs_prefill": build_default_prefill_cuda_graph_bs(256),
            "sampling_backend": "pytorch",
            "dtype": dtype,
        }
        self.apply_platform_attention_defaults(defaults)
        if self.mm_attention_backend is not None:
            defaults["mm_attention_backend"] = self.mm_attention_backend
        else:
            sm_version = get_visible_gpu_sm_version(self.gpu_id)
            if sm_version is not None and sm_version >= 100:
                defaults["mm_attention_backend"] = "triton_attn"
            else:
                pass
        return defaults

    def setup_model_resources(
        self,
        model: FunAsrNanoForConditionalGeneration | None,
        server_args: ServerArgs,
        *,
        generation_cuda_graph_enabled: bool,
    ) -> None:
        if self.uses_torch_mps() or self.pd_role == "decode":
            return
        else:
            pass
        del generation_cuda_graph_enabled
        if self.enable_encoder_cuda_graph:
            from sglang_omni.models.fun_asr.encoder_cuda_graph import (
                FunASREncoderCudaGraphRunner,
            )

            device = next(model.audio_tower.parameters()).device
            graph_backend = current_platform.get_device_graph_backend(device)
            if graph_backend is None:
                logger.info(
                    f"Fun-ASR encoder CUDA graphs are unavailable on {device}; "
                    f"the encoder runs eager"
                )
            else:
                model.encoder_cuda_graph_runner = FunASREncoderCudaGraphRunner(
                    model.audio_tower,
                    model.multi_modal_projector,
                    graph_backend=graph_backend,
                    is_encoder_compiled=self.captures_compiled_encoder(),
                    max_batch_size=self.pre_lm_max_batch_size,
                )
                if not self.captures_compiled_encoder():
                    logger.info(
                        f"Fun-ASR encoder CUDA graphs enabled: uncompiled layers, captured on the first request of each bucket, max_batch={self.pre_lm_max_batch_size}"
                    )
                else:
                    pass
        elif self.enable_encoder_torch_compile:
            from sglang_omni.models.fun_asr.stages import compile_fun_asr_audio_encoder

            compile_fun_asr_audio_encoder(
                model,
                warmup_inference_mode=self.enable_pre_lm_encoder,
            )
        else:
            pass
        init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)

    def setup_runtime_resources(
        self,
        model: FunAsrNanoForConditionalGeneration | None,
        server_args: ServerArgs | None,
    ) -> None:
        if (
            self.uses_torch_mps()
            or not self.enable_pre_lm_encoder
            or self.pd_role == "decode"
        ):
            return
        else:
            pass
        runner = getattr(model, "encoder_cuda_graph_runner", None)
        has_graphs = runner is not None and runner.enough_free_gb()[0]
        if runner is None:
            is_compiled = (
                self.enable_encoder_torch_compile and not self.enable_encoder_cuda_graph
            )
            layers = "compiled" if is_compiled else "eager"
            logger.info(f"Fun-ASR encoder: no CUDA graphs, {layers} layers")
        elif not has_graphs:
            logger.info(
                "Fun-ASR encoder: free memory is too low for the CUDA graphs, eager layers"
            )
        elif self.captures_compiled_encoder():
            start = time.perf_counter()
            runner.precapture(int(model.config.audio_config.input_size))
            # note (emre570): the memory check runs again before each capture and can reject every bucket.
            has_graphs = bool(runner.graphs)
            logger.info(
                f"Fun-ASR encoder: {len(runner.graphs)} graphs ready in {time.perf_counter() - start:.1f} s, compiled={runner.compiled_layers is not None}"
            )
        else:
            pass
        if self.pre_lm_max_batch_wait_ms is None:
            # note (emre570): with the compiled graphs, measured on SM120, waiting for more clips costs more than it saves. With uncompiled graphs and 0 ms the H100 CI at concurrency 96 fell below its speed limit, so every other encoder keeps the wait.
            if has_graphs and runner.compiled_layers is not None:
                self.pre_lm_max_batch_wait_ms = 0
            else:
                self.pre_lm_max_batch_wait_ms = UNCOMPILED_ENCODER_BATCH_WAIT_MS
        else:
            pass
        self.audio_encoder_service = FunASRPreLMEncoderService(
            model,
            cache_namespace=build_cache_namespace(
                model,
                model_path=self.checkpoint_dir,
                feature_extractor=self.feature_extractor,
                mm_attention_backend=server_args.mm_attention_backend,
            ),
            cache_max_entries=self.pre_lm_cache_max_entries,
            cache_max_bytes=self.pre_lm_cache_size_bytes,
            max_batch_size=self.pre_lm_max_batch_size,
            max_batch_wait_ms=self.pre_lm_max_batch_wait_ms,
        )

    def make_adapters(self, model: object) -> tuple[
        Callable[[StagePayload], request_builders.FunASRRequestData],
        Callable[[request_builders.FunASRRequestData], StagePayload],
    ]:
        del model
        return request_builders.make_fun_asr_scheduler_adapters(
            tokenizer=self.tokenizer,
            feature_extractor=self.feature_extractor,
            max_new_tokens=self.max_new_tokens,
            # note (wilsonzheng0327): requests keep the limit they have without a
            # draft; only the engine holds the reserve.
            context_length=self.context_length - self.engine_context_padding,
            audio_encoder_service=self.audio_encoder_service,
            greedy_only=self.uses_torch_mps(),
        )

    def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None] | None]:
        return {
            "shutdown_callback": (
                self.audio_encoder_service.close
                if self.audio_encoder_service is not None
                else None
            )
        }

    def cleanup_build_failure(self) -> None:
        if self.audio_encoder_service is not None:
            self.audio_encoder_service.close()
        else:
            pass

    def scheduler_factory(
        self,
    ) -> (
        type[OmniScheduler[request_builders.FunASRRequestData]]
        | partial[OmniScheduler[request_builders.FunASRRequestData]]
    ):
        if self.pd_role is None:
            return super().scheduler_factory()
        else:
            pass
        adapter = FunASRPDAdapter()
        if self.pd_role == "prefill":
            return partial(
                OmniPrefillScheduler,
                stage_name="asr",
                partner_stage="asr_decode",
                state_builder=adapter.build_state,
            )
        else:
            return partial(
                OmniDecodeScheduler,
                stage_name="asr_decode",
                resume_schema=adapter.schema,
                state_restorer=adapter.restore_state,
                emit_transferred_token=True,
            )

    def extra_scheduler_kwargs(
        self,
    ) -> SchedulerExtras[request_builders.FunASRRequestData]:
        return {
            "stream_output_builder": (
                None
                if self.pd_role == "prefill"
                else request_builders.make_fun_asr_stream_output_builder(
                    tokenizer=self.tokenizer,
                    min_emit_interval_s=self.stream_emit_interval_s,
                )
            ),
            "enable_async_decode": (
                False
                if self.uses_torch_mps() or self.uses_cpu()
                else self.enable_async_decode
            ),
            "async_decode_min_batch_size": self.async_decode_min_batch_size,
            "prefill_coalesce_requests": (
                0 if self.uses_torch_mps() else self.prefill_coalesce_requests
            ),
            "prefill_coalesce_wait_ms": self.prefill_coalesce_wait_ms,
            "prefill_coalesce_when_idle": self.prefill_coalesce_when_idle,
            "prefill_coalesce_requires_pending_builds": (
                self.prefill_coalesce_requires_pending_builds
            ),
            # note (wilsonzheng0327): with the draft a decode round is a whole verify round, so by default a ready prefill is no longer held during decode, as for Qwen3-ASR and MOSS-TD.
            "prefill_coalesce_after_builds_during_decode": (
                self.speculative_worker_class is None
                if self.prefill_coalesce_after_builds_during_decode is None
                else self.prefill_coalesce_after_builds_during_decode
            ),
            "request_build_max_workers": (
                1 if self.uses_torch_mps() else self.request_build_max_workers
            ),
            "request_build_max_pending": self.request_build_max_pending,
            # note (wilsonzheng0327): only with the draft by default, where a request would otherwise wait for the rest of a verify round before its build starts; without it, early builds made Fun-ASR's first output later.
            "early_request_builds": (
                self.speculative_worker_class is not None
                if self.early_request_builds is None
                else self.early_request_builds
            ),
        }
