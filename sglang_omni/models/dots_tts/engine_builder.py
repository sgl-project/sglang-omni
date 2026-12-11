# SPDX-License-Identifier: Apache-2.0
"""dots.tts SGLang engine builder."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from safetensors import safe_open
from sglang.srt.runtime_context import get_exec, get_schedule

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.dots_tts.hf_config import (
    DOTS_TTS_MODEL_ARCH_OVERRIDE,
    DotsTTSCheckpointPaths,
    register_dots_tts_hf_config,
    resolve_dots_tts_checkpoint_paths,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

    from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
    from sglang_omni.models.dots_tts.request_builders import DotsTTSSGLangRequestData
    from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
    from sglang_omni.models.dots_tts.tail import DotsTtsAcousticTail
    from sglang_omni.scheduling.sglang_backend.output_processor import (
        SGLangOutputProcessor,
    )
else:
    pass


logger = logging.getLogger(__name__)


class DotsTTSSessionAdapterFactory(Protocol):
    def __call__(
        self, model: DotsTTSSGLangModel, model_runner: DotsTTSModelRunner
    ) -> ARSessionAdapter:
        pass


class DotsTTSEngineBuilder(TtsEngineBuilder["DotsTTSSGLangRequestData"]):
    model_name = "dots.tts"
    context_length = 2048

    def __init__(
        self,
        *,
        optimize: bool = True,
        num_steps: int = 4,
        max_audio_patches: int = 500,
        max_running_requests: int = 16,
        guidance_scale: float = 1.0,
        dit_patch_capacity: int | None = None,
        max_total_tokens: int | None = None,
        enable_streaming_session: bool = False,
        session_adapter_factory: DotsTTSSessionAdapterFactory | None = None,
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
        self.enable_streaming_session = bool(enable_streaming_session)
        self.session_adapter_factory = session_adapter_factory
        self.checkpoint_paths: DotsTTSCheckpointPaths | None = None
        self.model: DotsTTSSGLangModel | None = None
        self.model_runner: DotsTTSModelRunner | None = None
        self.session_adapter: ARSessionAdapter | None = None
        self.acoustic_tail: DotsTtsAcousticTail | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        paths = resolve_dots_tts_checkpoint_paths(
            super().resolve_checkpoint(model_path)
        )
        self.checkpoint_paths = paths
        return str(paths.base_dir)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        del checkpoint_dir
        register_dots_tts_hf_config()

    def customize_server_args(self, server_args: ServerArgs | None) -> None:
        from sglang.srt.arg_groups.model_override_base import resolved_view

        cfg = resolved_view(server_args)
        # The compiled DiT path only serves max_running_requests=1; the batched
        # tail is eager, so skip the process-global compile policy otherwise.
        # The policy must exist before SGLang builds the model; applying it in
        # setup_model nests Dynamo under FX.
        if (
            self.optimize
            and int(cfg.max_running_requests) == 1
            and not self.enable_streaming_session
            and not current_platform.is_npu()
        ):
            from sglang_omni.models.dots_tts.stages import configure_optimized_kernels

            configure_optimized_kernels()
        else:
            pass

    def generation_defaults(self, *, dtype: str) -> dict[str, str | int | float | bool]:
        defaults: dict[str, str | int | float | bool] = {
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
        if self.enable_streaming_session:
            defaults["enable_streaming_session"] = True
            defaults["enable_return_hidden_states"] = True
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
        if (
            self.checkpoint_paths is not None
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
            overrides["json_model_override_args"] = json.dumps(model_overrides)
        else:
            pass
        if self.enable_streaming_session:
            overrides["enable_streaming_session"] = True
            overrides["enable_return_hidden_states"] = True
        else:
            pass

    def prepare_acoustic_tail(
        self, model: DotsTTSSGLangModel, max_running_requests: int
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
                nfe=self.num_steps,
                max_audio_patches=self.max_audio_patches,
                optimize=self.optimize,
                guidance_scale=self.guidance_scale,
                dit_patch_capacity=self.dit_patch_capacity,
            )
            self.acoustic_tail = model.flow.batched_tail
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
        del checkpoint_dir, device, gpu_id, server_args
        model = model_worker.model_runner.model
        self.model = model
        if (
            self.checkpoint_paths is not None
            and self.checkpoint_paths.core_weights_path is not None
        ):
            with safe_open(
                self.checkpoint_paths.core_weights_path, framework="pt", device="cpu"
            ) as weights:
                model.load_weights(
                    (name, weights.get_tensor(name)) for name in weights.keys()
                )
        else:
            pass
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
        del checkpoint_dir, device, gpu_id
        model = model_worker.model_runner.model
        self.model = model
        max_running_requests = int(get_schedule().max_running_requests)
        if not bool(get_exec().graph.disable_cuda_graph):
            from sglang_omni.scheduling.generation_batch_policy import (
                get_decode_cuda_graph_max_bs,
            )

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
        if self.acoustic_tail is None:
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
            tail_backend = model.flow.batched_tail.backend
        logger.info(
            "dots.tts latent engine backend: %s (optimize=%s, "
            "max_running_requests=%d, num_steps=%d)",
            tail_backend,
            self.optimize,
            max_running_requests,
            self.num_steps,
        )
        logger.info(
            "dots.tts backbone decode: %s",
            (
                "SGLang device graph with model-owned feedback buffer"
                if not bool(get_exec().graph.disable_cuda_graph)
                else "eager"
            ),
        )

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> DotsTTSModelRunner:
        from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner

        self.model_runner = DotsTTSModelRunner(model_worker, output_proc)
        return self.model_runner

    def make_adapters(self, model: DotsTTSSGLangModel | None) -> tuple[
        Callable[[StagePayload], DotsTTSSGLangRequestData] | None,
        Callable[[DotsTTSSGLangRequestData], StagePayload] | None,
    ]:
        self.model = model
        if self.session_adapter_factory is not None:
            assert model is not None and self.model_runner is not None
            self.session_adapter = self.session_adapter_factory(
                model, self.model_runner
            )
            return None, None
        else:
            pass
        from sglang_omni.models.dots_tts.request_builders import (
            apply_latent_result,
            build_sglang_dots_tts_request,
        )

        def _build_request(payload: StagePayload) -> DotsTTSSGLangRequestData:
            data = build_sglang_dots_tts_request(payload)
            model.flow.validate_request(
                num_steps=data.state.num_steps,
                ode_method=data.state.ode_method,
                prompt_patch_count=int(data.prompt_span_positions.numel()),
                total_span_count=int(data.span_positions.numel()),
            )
            return data

        return _build_request, apply_latent_result

    def make_abort_callback(self) -> Callable[[str], None]:
        assert self.model_runner is not None
        return self.model_runner.reset_request

    def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None]]:
        if self.acoustic_tail is None:
            return {}
        else:
            pass
        return {"shutdown_callback": self.acoustic_tail.log_graph_counters}

    def extra_scheduler_kwargs(self) -> SchedulerExtras[DotsTTSSGLangRequestData]:
        if self.session_adapter is not None:
            return {
                "session_adapter": self.session_adapter,
                "request_build_max_workers": 1,
                "enable_async_decode": False,
            }
        else:
            pass
        from sglang_omni.models.dots_tts.request_builders import build_stream_output

        return {
            "stream_output_builder": build_stream_output,
            "enable_async_decode": False,
        }


__all__ = ["DotsTTSEngineBuilder", "DotsTTSSessionAdapterFactory"]
