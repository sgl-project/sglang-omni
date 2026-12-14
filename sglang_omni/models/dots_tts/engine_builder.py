# SPDX-License-Identifier: Apache-2.0
"""dots.tts SGLang engine builder."""

from __future__ import annotations

import json
import logging
import os
from functools import cache
from importlib import import_module
from threading import Lock
from typing import Protocol

import torch
from safetensors import safe_open
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.hf_config import (
    DOTS_TTS_MODEL_ARCH_OVERRIDE,
    DotsTTSCheckpointPaths,
    register_dots_tts_hf_config,
    resolve_dots_tts_checkpoint_paths,
)
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.request_builders import (
    DotsTTSSGLangRequestData,
    apply_latent_result,
    build_sglang_dots_tts_request,
    build_stream_output,
)
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.models.dots_tts.tail import DotsTtsAcousticTail
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    get_decode_cuda_graph_max_bs,
)
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.step_scheduler import ShutdownCallback

logger = logging.getLogger(__name__)
KERNEL_CONFIGURATION_LOCK = Lock()


@cache
def configure_optimized_kernels() -> None:
    """Compile only the recurrent DiT step."""
    import_dots_tts()
    dit_inference = import_module("dots_tts.modules.backbone.dit_inference")
    inference_utils = import_module("dots_tts.modules.backbone.inference_utils")

    set_torch_compile_config()
    inference_utils._COMPILE_OPTIONS["mode"] = (
        os.environ.get(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            "SGLANG_TORCH_COMPILE_MODE", "max-autotune-no-cudagraphs"
        )
    )
    os.environ.setdefault("DOTS_TTS_DELAYED_DIT_BACKEND", "sdpa")
    compile_module_forward = dit_inference.compile_module_forward

    def compile_dit_step(module: torch.nn.Module) -> torch.nn.Module:
        if isinstance(
            module,
            (dit_inference.FirstPatchStep, dit_inference.KvPrefillStep),
        ):
            return module
        else:
            pass
        return compile_module_forward(module)

    dit_inference.compile_module_forward = compile_dit_step


class DotsTTSSessionAdapterFactory(Protocol):
    def __call__(
        self, model: DotsTTSSGLangModel, model_runner: DotsTTSModelRunner
    ) -> ARSessionAdapter: ...


class DotsRequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> DotsTTSSGLangRequestData: ...


class DotsResultAdapter(Protocol):
    def __call__(self, data: DotsTTSSGLangRequestData) -> StagePayload: ...


class DotsAbortCallback(Protocol):
    def __call__(self, request_id: str) -> None: ...


class DotsSchedulerExtras(SchedulerExtras[DotsTTSSGLangRequestData], total=False):
    session_adapter: ARSessionAdapter


class DotsTTSEngineBuilder(TtsEngineBuilder[DotsTTSSGLangRequestData]):
    model_name = "dots.tts"
    context_length = 2048
    supports_breakable_prefill_cuda_graph = True

    def __init__(
        self,
        *,
        optimize: bool = True,
        num_steps: int | None = None,
        max_audio_patches: int = 500,
        max_running_requests: int = 16,
        dit_patch_capacity: int | None = None,
        enable_streaming_session: bool = False,
        session_adapter_factory: DotsTTSSessionAdapterFactory | None = None,
        checkpoint_paths: DotsTTSCheckpointPaths | None = None,
    ) -> None:
        self.model_arch_override = DOTS_TTS_MODEL_ARCH_OVERRIDE
        self.optimize = bool(optimize)
        self.num_steps = None if num_steps is None else int(num_steps)
        self.max_audio_patches = int(max_audio_patches)
        self.max_running_requests = int(max_running_requests)
        if min(self.max_audio_patches, self.max_running_requests) <= 0 or (
            self.num_steps is not None and self.num_steps <= 0
        ):
            raise ValueError("dots.tts batching limits must be positive")
        else:
            pass
        if dit_patch_capacity is not None and int(dit_patch_capacity) <= 0:
            raise ValueError("dots.tts dit_patch_capacity must be positive")
        else:
            pass
        if dit_patch_capacity is not None and not enable_streaming_session:
            raise ValueError("dit_patch_capacity requires a streaming session")
        else:
            pass
        self.dit_patch_capacity = (
            None if dit_patch_capacity is None else int(dit_patch_capacity)
        )
        self.enable_streaming_session = bool(enable_streaming_session)
        self.session_adapter_factory = session_adapter_factory
        self.checkpoint_paths = checkpoint_paths
        self.is_acoustic_tail_prepared: bool = False
        self.model: DotsTTSSGLangModel | None = None
        self.model_runner: DotsTTSModelRunner | None = None
        self.session_adapter: ARSessionAdapter | None = None
        self.acoustic_tail: DotsTtsAcousticTail | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        if self.checkpoint_paths is None:
            self.checkpoint_paths = resolve_dots_tts_checkpoint_paths(
                super().resolve_checkpoint(model_path)
            )
        else:
            pass
        return str(self.checkpoint_paths.base_dir)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_dots_tts_hf_config()

    def customize_server_args(self, server_args: ServerArgs | None) -> None:
        cfg = resolved_view(server_args)
        # note (yutong): Only single-request non-streaming DiT needs compile policy before model construction.
        if (
            self.optimize
            and int(cfg.max_running_requests) == 1
            and not self.enable_streaming_session
            and not current_platform.is_npu()
        ):
            with KERNEL_CONFIGURATION_LOCK:
                configure_optimized_kernels()
        else:
            pass

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "disable_cuda_graph": True,
            "cuda_graph_backend_prefill": (
                CudaGraphBackend.BREAKABLE
                if current_platform.is_cuda()
                else CudaGraphBackend.DISABLED
            ),
            "cuda_graph_bs_prefill": build_default_prefill_cuda_graph_bs(
                self.context_length
            ),
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": 0,
            "mem_fraction_static": 0.20,
            "dtype": dtype,
            "trust_remote_code": False,
        }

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
        if self.enable_streaming_session or not bool(
            overrides.get("disable_cuda_graph", True)
        ):
            # note (luojiaxuan): the decode graph must be captured with hidden states (FULL);
            # its can_run gate requires an exact hidden-mode match with the
            # acoustic tail's per-step request.
            overrides["enable_return_hidden_states"] = True
        else:
            pass
        if (
            self.checkpoint_paths is not None
            and self.checkpoint_paths.core_weights_path is not None
            and self.checkpoint_paths.vocab_size_override is not None
        ):
            # note (yutong): SGLang applies these after DotsTTSConfig.from_dict, so a
            # nested dict updates llm_config in place.
            raw_override = overrides.get("json_model_override_args")
            if isinstance(raw_override, str) and raw_override:
                model_overrides = dict(json.loads(raw_override))
            elif isinstance(raw_override, dict):
                model_overrides = dict(raw_override)
            else:
                model_overrides = {}
            llm_overrides = dict(model_overrides.get("llm_config") or {})
            llm_overrides["vocab_size"] = self.checkpoint_paths.vocab_size_override
            model_overrides["llm_config"] = llm_overrides
            model_overrides["allow_short_embed_padding"] = True
            overrides["json_model_override_args"] = json.dumps(model_overrides)
        else:
            pass
        if self.enable_streaming_session:
            overrides["enable_streaming_session"] = True
        else:
            pass

    def resolve_num_steps(self, model: DotsTTSSGLangModel) -> int:
        if self.num_steps is not None:
            return self.num_steps
        elif model.flow.mode == "flow_matching":
            raise ValueError(
                "dots.tts flow_matching requires explicit num_steps. Use "
                "--config examples/configs/dots_tts_soar.yaml or set "
                "--latent_engine.factory.num_steps."
            )
        else:
            return 4

    def prepare_acoustic_tail(
        self, model: DotsTTSSGLangModel, max_running_requests: int, num_steps: int
    ) -> None:
        model.flow.optimize = (
            self.optimize
            and max_running_requests == 1
            and not self.enable_streaming_session
        )
        model.eval()
        if max_running_requests > 1 or self.enable_streaming_session:
            model.flow.init_batched_tail(
                num_slots=max_running_requests,
                nfe=num_steps,
                max_audio_patches=self.max_audio_patches,
                optimize=self.optimize,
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
        if (
            self.checkpoint_paths is not None
            and self.checkpoint_paths.core_weights_path is not None
        ):
            model.allow_short_embed_padding = (
                self.checkpoint_paths.vocab_size_override is not None
            )
            try:
                with safe_open(
                    self.checkpoint_paths.core_weights_path,
                    framework="pt",
                    device="cpu",
                ) as weights:
                    model.load_weights(
                        (name, weights.get_tensor(name)) for name in weights.keys()
                    )
            finally:
                model.allow_short_embed_padding = False
        else:
            pass
        # note (yutong): Only session tails count as resident memory during KV sizing; standalone TTS defers to setup_model.
        if self.enable_streaming_session:
            self.prepare_acoustic_tail(
                model,
                int(get_schedule().max_running_requests),
                self.resolve_num_steps(model),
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
        model = model_worker.model_runner.model
        self.model = model
        num_steps = self.resolve_num_steps(model)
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
            self.prepare_acoustic_tail(model, max_running_requests, num_steps)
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
            f"max_running_requests={max_running_requests}, num_steps={num_steps})"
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
        DotsRequestBuilder | None,
        DotsResultAdapter | None,
    ]:
        if self.session_adapter_factory is not None:
            assert self.model_runner is not None
            self.session_adapter = self.session_adapter_factory(
                model, self.model_runner
            )
            return None, None
        else:
            pass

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

    def extra_scheduler_kwargs(self) -> DotsSchedulerExtras:
        if self.session_adapter is not None:
            return {
                "session_adapter": self.session_adapter,
                "request_build_max_workers": 1,
                "enable_async_decode": False,
            }
        else:
            pass
        return {
            "stream_output_builder": build_stream_output,
            "enable_async_decode": False,
        }


__all__ = ["DotsTTSEngineBuilder", "DotsTTSSessionAdapterFactory"]
