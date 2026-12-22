# SPDX-License-Identifier: Apache-2.0
"""Voxtral TTS SGLang generation engine builder."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.srt.configs.model_config_parser_registry import (
    ModelConfigParserBase,
    register_model_config_parser,
)
from sglang.srt.server_args import ServerArgs
from torch import Tensor
from transformers import PretrainedConfig

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxtral_tts import request_builders
from sglang_omni.models.voxtral_tts.model_runner import VoxtralTTSModelRunner
from sglang_omni.models.voxtral_tts.pipeline import stages as voxtral_stages
from sglang_omni.models.voxtral_tts.request_builders import VoxtralSGLangRequestData
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import (
    get_decode_cuda_graph_bs,
    normalize_positive_int,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes

if TYPE_CHECKING:

    from sglang_omni.models.voxtral_tts.sglang_model import VoxtralSGLangTTSModel
else:
    pass

VOXTRAL_CONFIG_PARSER = "voxtral_tts"


class VoxtralConfigParser(ModelConfigParserBase):
    """Builds the config from params.json, the checkpoint having no config.json."""

    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        **kwargs: str,
    ) -> PretrainedConfig:
        del trust_remote_code, revision, kwargs
        return voxtral_stages.build_voxtral_sglang_config(str(model))


class VoxtralTtsEngineBuilder(TtsEngineBuilder[VoxtralSGLangRequestData]):
    model_name = "Voxtral TTS"
    context_length = 8192

    def __init__(
        self, *, enable_async_decode: bool, async_decode_min_batch_size: int
    ) -> None:
        self.voice_embeddings: dict[str, Tensor] = {}
        self.enable_async_decode: bool = enable_async_decode
        self.async_decode_min_batch_size: int = async_decode_min_batch_size

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        del checkpoint_dir
        register_model_config_parser(VOXTRAL_CONFIG_PARSER)(VoxtralConfigParser)

    def generation_defaults(
        self,
        *,
        dtype: str,
    ) -> GenerationDefaults:
        del dtype
        # Note (jianan): Only eager generation was validated on B60. Verify
        # graph replay and torch.compile on XPU before enabling either by default.
        # On CPU, keep the validated eager default. Enabling compile also opts
        # into Voxtral's TRITON/ATEN GEMM autotuning during startup.
        is_xpu = current_platform.is_xpu()
        return {
            "max_running_requests": 16,
            "torch_compile_max_bs": 16,
            "dtype": "bfloat16",
            "disable_cuda_graph": is_xpu,
            "disable_overlap_schedule": True,
            "model_config_parser": VOXTRAL_CONFIG_PARSER,
            "enable_torch_compile": not (is_xpu or self.uses_cpu()),
            "mem_fraction_static": 0.85,
            "max_prefill_tokens": 8192,
            "sampling_backend": "pytorch",
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if (
            self.uses_cpu()
            and overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            max_running_requests = normalize_positive_int(
                "max_running_requests", overrides["max_running_requests"]
            )
            overrides["max_total_tokens"] = max_running_requests * self.context_length
        else:
            pass

    def customize_server_args(self, server_args: ServerArgs) -> None:
        if server_args.enable_torch_compile:
            voxtral_stages.enable_inductor_gemm_autotune()
        else:
            pass

    def setup_model(
        self,
        *,
        model_worker: object,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: object,
    ) -> None:
        del model_worker, gpu_id, server_args
        self.voice_embeddings = voxtral_stages.load_voxtral_voice_embeddings(
            checkpoint_dir,
            device,
        )

    def post_cuda_graph_setup(
        self, model: VoxtralSGLangTTSModel, server_args: ServerArgs
    ) -> None:
        # Note (Jiaxin Deng): eager, the 7-step flow-matching loop is launch bound
        # (~10 ms per decode step at any batch size); replay takes ~3.6 ms on H200.
        batch_sizes = get_decode_cuda_graph_bs(server_args)
        if batch_sizes and self.device.startswith("cuda"):
            model.init_acoustic_graphs(list(batch_sizes))
        else:
            pass

    def make_model_runner(
        self,
        model_worker: ModelWorker,
        output_proc: SGLangOutputProcessor,
    ) -> VoxtralTTSModelRunner:
        model_runner_mod = importlib.import_module(
            "sglang_omni.models.voxtral_tts.model_runner"
        )

        return model_runner_mod.VoxtralTTSModelRunner(model_worker, output_proc)

    def extra_scheduler_kwargs(self) -> SchedulerExtras[VoxtralSGLangRequestData]:
        return {
            "stream_output_builder": request_builders.VoxtralStreamOutput(),
            "enable_async_decode": self.enable_async_decode,
            "async_decode_min_batch_size": self.async_decode_min_batch_size,
            "async_decode_resolve_before_prefill": True,
        }

    def make_adapters(self, model: VoxtralSGLangTTSModel | None) -> tuple[
        Callable[[StagePayload], VoxtralSGLangRequestData],
        Callable[[VoxtralSGLangRequestData], StagePayload],
    ]:
        return request_builders.make_voxtral_scheduler_adapters(
            model=model,
            voice_embeddings=self.voice_embeddings,
        )
