# SPDX-License-Identifier: Apache-2.0
"""dots.tts SGLang engine builder."""

from __future__ import annotations

import logging
from typing import Protocol

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.dots_tts.hf_config import (
    DOTS_TTS_MODEL_ARCH_OVERRIDE,
    register_dots_tts_hf_config,
)
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.request_builders import (
    DotsTTSSGLangRequestData,
    apply_latent_result,
    build_sglang_dots_tts_request,
    build_stream_output,
)
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.models.dots_tts.stages import configure_optimized_kernels
from sglang_omni.models.dots_tts.tail import DEFAULT_GUIDANCE_SCALE, DotsTtsAcousticTail
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import get_decode_cuda_graph_max_bs
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.step_scheduler import ShutdownCallback

logger = logging.getLogger(__name__)


class DotsRequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> DotsTTSSGLangRequestData: ...


class DotsResultAdapter(Protocol):
    def __call__(self, data: DotsTTSSGLangRequestData) -> StagePayload: ...


class DotsAbortCallback(Protocol):
    def __call__(self, request_id: str) -> None: ...


class DotsTTSEngineBuilder(TtsEngineBuilder[DotsTTSSGLangRequestData]):
    model_name = "dots.tts"
    context_length = 2048

    def __init__(
        self,
        *,
        optimize: bool = True,
        num_steps: int = 4,
        max_audio_patches: int = 500,
        max_running_requests: int = 16,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        dit_patch_capacity: int | None = None,
        max_total_tokens: int | None = None,
    ) -> None:
        self.model_arch_override = DOTS_TTS_MODEL_ARCH_OVERRIDE
        self.optimize = bool(optimize)
        self.num_steps = int(num_steps)
        self.max_audio_patches = int(max_audio_patches)
        self.max_running_requests = int(max_running_requests)
        if min(self.num_steps, self.max_audio_patches, self.max_running_requests) <= 0:
            raise ValueError("dots.tts batching limits must be positive")
        else:
            pass
        if dit_patch_capacity is not None and int(dit_patch_capacity) <= 0:
            raise ValueError("dots.tts dit_patch_capacity must be positive")
        else:
            pass
        if max_total_tokens is not None and int(max_total_tokens) <= 0:
            raise ValueError("dots.tts max_total_tokens must be positive")
        else:
            pass
        self.guidance_scale = float(guidance_scale)
        self.dit_patch_capacity = (
            None if dit_patch_capacity is None else int(dit_patch_capacity)
        )
        self.max_total_tokens = (
            None if max_total_tokens is None else int(max_total_tokens)
        )
        self.is_acoustic_tail_prepared: bool = False
        self.model_runner: DotsTTSModelRunner | None = None
        self.acoustic_tail: DotsTtsAcousticTail | None = None

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_dots_tts_hf_config()

    def customize_server_args(self, server_args: ServerArgs | None) -> None:
        cfg = resolved_view(server_args)
        # The single-request compile policy must be active before SGLang constructs the model.
        if (
            self.optimize
            and int(cfg.max_running_requests) == 1
            and not current_platform.is_npu()
        ):
            configure_optimized_kernels()
        else:
            pass

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "disable_cuda_graph": True,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": 0,
            "mem_fraction_static": 0.20,
            "dtype": dtype,
            "trust_remote_code": False,
        }
        if self.max_total_tokens is not None:
            defaults["max_total_tokens"] = self.max_total_tokens
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if int(overrides.get("tp_size", 1)) != 1:
            raise ValueError("dots.tts base support does not implement TP")
        else:
            pass
        requested = int(
            overrides.get("max_running_requests", self.max_running_requests)
        )
        if requested <= 0:
            raise ValueError("dots.tts max_running_requests must be positive")
        else:
            pass
        self.max_running_requests = requested
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = 0
        if bool(overrides.get("enable_torch_compile", False)):
            raise ValueError(
                "dots.tts uses its DiT compile path; SGLang backbone compile is disabled"
            )
        else:
            pass
        if not bool(overrides.get("disable_cuda_graph", True)):
            # note (luojiaxuan): the decode graph must be captured with hidden states (FULL);
            # its can_run gate requires an exact hidden-mode match with the
            # acoustic tail's per-step request.
            overrides["enable_return_hidden_states"] = True
        else:
            pass

    def prepare_acoustic_tail(
        self, model: DotsTTSSGLangModel, max_running_requests: int
    ) -> None:
        model.flow.optimize = self.optimize and max_running_requests == 1
        model.eval()
        if max_running_requests > 1:
            model.flow.init_batched_tail(
                num_slots=max_running_requests,
                nfe=self.num_steps,
                max_audio_patches=self.max_audio_patches,
                optimize=self.optimize,
                guidance_scale=self.guidance_scale,
                dit_patch_capacity=self.dit_patch_capacity,
            )
            self.acoustic_tail = model.flow.batched_tail
        else:
            pass

        self.is_acoustic_tail_prepared = True

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        model = model_worker.model_runner.model
        self.prepare_acoustic_tail(model, int(get_schedule().max_running_requests))

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        model = model_worker.model_runner.model
        max_running_requests = int(get_schedule().max_running_requests)
        if not bool(get_exec().graph.disable_cuda_graph):
            # note (luojiaxuan): installed before init_cuda_graphs so capture bakes the buffer
            # address into the decode graph. Generously sized: rows are tiny
            # (hidden_size elements) and capture may pad above
            # max_running_requests.
            model.enable_graph_feedback(
                max(
                    max_running_requests,
                    int(get_decode_cuda_graph_max_bs(server_args) or 0),
                    256,
                )
            )
        else:
            pass
        if not self.is_acoustic_tail_prepared:
            self.prepare_acoustic_tail(model, max_running_requests)
        else:
            pass
        if self.acoustic_tail is None:
            if model.flow.optimize and not current_platform.is_npu():
                tail_backend = "compiled single-request DiT/semantic encoder"
            elif model.flow.optimize:
                tail_backend = "cached single-request DiT/semantic encoder"
            else:
                tail_backend = "eager single-request DiT/semantic encoder"
        else:
            tail_backend = self.acoustic_tail.backend
        logger.info(
            f"dots.tts latent engine backend: {tail_backend} (optimize={self.optimize}, "
            f"max_running_requests={max_running_requests}, num_steps={self.num_steps})"
        )
        decode_backend = (
            "eager"
            if get_exec().graph.disable_cuda_graph
            else "SGLang device graph with model-owned feedback buffer"
        )
        logger.info(f"dots.tts backbone decode: {decode_backend}")

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> DotsTTSModelRunner:
        self.model_runner = DotsTTSModelRunner(model_worker, output_proc)
        return self.model_runner

    def make_adapters(self, model: DotsTTSSGLangModel) -> tuple[
        DotsRequestBuilder,
        DotsResultAdapter,
    ]:
        def build_request(payload: StagePayload) -> DotsTTSSGLangRequestData:
            data = build_sglang_dots_tts_request(payload)
            model.flow.validate_request(
                num_steps=data.state.num_steps,
                ode_method=data.state.ode_method,
                prompt_patch_count=int(data.prompt_span_positions.numel()),
                total_span_count=int(data.span_positions.numel()),
            )
            return data

        return build_request, apply_latent_result

    def make_abort_callback(self) -> DotsAbortCallback:
        assert self.model_runner is not None
        return self.model_runner.reset_request

    def extra_scheduler_callbacks(self) -> dict[str, ShutdownCallback]:
        if self.acoustic_tail is None:
            return {}
        else:
            pass
        return {"shutdown_callback": self.acoustic_tail.log_graph_counters}

    def extra_scheduler_kwargs(self) -> SchedulerExtras[DotsTTSSGLangRequestData]:
        return {
            "stream_output_builder": build_stream_output,
            "enable_async_decode": False,
        }


__all__ = ["DotsTTSEngineBuilder"]
