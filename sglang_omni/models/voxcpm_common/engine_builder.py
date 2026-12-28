# SPDX-License-Identifier: Apache-2.0
"""OmniScheduler/SGLang engine builder shared by both VoxCPM generations."""

from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_exec
from sglang.srt.server_args import ServerArgs
from transformers import PretrainedConfig

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.engine_io import (
    CJKSplitTokenizer,
    RequestBuilder,
    ResetRequest,
    ResultAdapter,
    VoxCPMSGLangRequestData,
    load_voxcpm_tokenizer,
    make_voxcpm_scheduler_adapters,
)
from sglang_omni.models.voxcpm_common.hf_config import (
    VoxCPM2Config,
    VoxCPMConfig,
    register_voxcpm_configs,
)
from sglang_omni.models.voxcpm_common.model import VoxCPMModelBase
from sglang_omni.models.voxcpm_common.model_runner import VoxCPMModelRunner
from sglang_omni.models.voxcpm_common.scheduler import (
    DEFAULT_LENGTH_AGING_PATCHES_PER_STEP,
    DEFAULT_MAX_BACKFILL_BYPASSES,
    VoxCPMScheduler,
)
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.json import JsonValue
from sglang_omni.vendor.sglang.server_args import override_server_args


def config_value(
    config: PretrainedConfig | dict[str, JsonValue] | None,
    name: str,
    default: JsonValue = None,
) -> JsonValue | PretrainedConfig:
    if config is None:
        return default
    else:
        pass
    value = (
        config.get(name, default)
        if isinstance(config, dict)
        else getattr(config, name, default)
    )
    return default if value is None else value


def as_bool(value: JsonValue, name: str) -> bool:
    if isinstance(value, bool):
        return value
    else:
        pass
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    else:
        pass
    if isinstance(value, str):
        lowered = value.lower().strip()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        else:
            pass
        if lowered in {"false", "0", "no", "off"}:
            return False
        else:
            pass
    else:
        pass
    raise ValueError(f"{name} must be boolean")


class VoxCPMEngineBuilder(TtsEngineBuilder):
    model_name = "VoxCPM"
    context_length = 32768

    def __init__(
        self,
        *,
        variant: str,
        total_gpu_memory_fraction: float | None = None,
        length_aware_scheduling: bool = False,
        length_aging_patches_per_step: float = DEFAULT_LENGTH_AGING_PATCHES_PER_STEP,
        max_backfill_bypasses: int = DEFAULT_MAX_BACKFILL_BYPASSES,
    ) -> None:
        if variant not in {"voxcpm", "voxcpm2"}:
            raise ValueError(f"unsupported VoxCPM variant: {variant}")
        elif not isinstance(length_aware_scheduling, bool):
            raise ValueError("length_aware_scheduling must be boolean")
        elif (
            isinstance(length_aging_patches_per_step, bool)
            or not isinstance(length_aging_patches_per_step, (int, float))
            or not math.isfinite(length_aging_patches_per_step)
            or (not length_aware_scheduling and length_aging_patches_per_step < 0)
        ):
            raise ValueError(
                "length_aging_patches_per_step must be finite and nonnegative"
            )
        elif length_aware_scheduling and length_aging_patches_per_step <= 0:
            raise ValueError(
                "length_aging_patches_per_step must be positive when length_aware_scheduling is enabled"
            )
        elif (
            isinstance(max_backfill_bypasses, bool)
            or not isinstance(max_backfill_bypasses, int)
            or max_backfill_bypasses < 0
        ):
            raise ValueError("max_backfill_bypasses must be a nonnegative integer")
        else:
            self.length_aware_scheduling = length_aware_scheduling
            self.length_aging_patches_per_step = length_aging_patches_per_step
            self.max_backfill_bypasses = max_backfill_bypasses
        self.variant: Literal["voxcpm", "voxcpm2"] = (
            "voxcpm2" if variant == "voxcpm2" else "voxcpm"
        )
        self.model_name = "VoxCPM2" if variant == "voxcpm2" else "VoxCPM1.5"
        self.model_arch_override = (
            "VoxCPM2SGLangModel" if variant == "voxcpm2" else "VoxCPMSGLangModel"
        )
        self.total_gpu_memory_fraction = total_gpu_memory_fraction
        self.vae_warmup: dict[str, int] | None = None
        self.config: VoxCPMConfig | VoxCPM2Config | None = None
        self.tokenizer: CJKSplitTokenizer | None = None
        self.vae: AudioVAE | AudioVAEV2 | None = None
        self.runner: VoxCPMModelRunner | None = None
        self.decrypted_config_file: str | None = None
        self.has_audio_vae_arena = False

    def resolve_checkpoint(self, model_path: str) -> str:
        checkpoint_directory = Path(super().resolve_checkpoint(model_path)).resolve()
        with (checkpoint_directory / "config.json").open(
            encoding="utf-8"
        ) as config_file:
            configuration = json.load(config_file)
        configuration["model_type"] = self.variant
        configuration["architectures"] = [self.model_arch_override]
        # note (koppx): Early SGLang configuration resolution bypasses decrypted_config_file.
        shim_directory = Path(tempfile.mkdtemp(prefix=f"{self.variant}_checkpoint_"))
        atexit.register(shutil.rmtree, shim_directory, ignore_errors=True)
        for checkpoint_file in checkpoint_directory.iterdir():
            if checkpoint_file.name != "config.json":
                (shim_directory / checkpoint_file.name).symlink_to(
                    checkpoint_file, target_is_directory=checkpoint_file.is_dir()
                )
            else:
                pass
        (shim_directory / "config.json").write_text(
            json.dumps(configuration), encoding="utf-8"
        )
        return str(shim_directory)

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_voxcpm_configs()
        config_path = os.path.join(checkpoint_dir, "config.json")
        with open(config_path, encoding="utf-8") as config_file:
            raw_config = json.load(config_file)
        raw_config["model_type"] = self.variant
        raw_config["architectures"] = [self.model_arch_override]
        config_cls = VoxCPM2Config if self.variant == "voxcpm2" else VoxCPMConfig
        configuration = config_cls.from_dict(raw_config)
        assert isinstance(configuration, (VoxCPMConfig, VoxCPM2Config))
        self.config = configuration
        self.decrypted_config_file = config_path
        lm_config = config_value(self.config, "lm_config")
        self.context_length = int(
            config_value(
                lm_config,
                "max_position_embeddings",
                config_value(self.config, "max_position_embeddings", 32768),
            )
        )

    def generation_defaults(self, *, dtype: str) -> dict[str, JsonValue]:
        defaults = {
            "max_running_requests": 8,
            "dtype": dtype,
            "disable_cuda_graph": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "chunked_prefill_size": 0,
            "max_prefill_tokens": min(self.context_length, 8192),
            "sampling_backend": "pytorch",
            "trust_remote_code": False,
            "decrypted_config_file": self.decrypted_config_file,
        }
        if self.total_gpu_memory_fraction is not None:
            defaults["mem_fraction_static"] = float(self.total_gpu_memory_fraction)
        else:
            pass
        return defaults

    def adjust_overrides(self, overrides: dict[str, JsonValue]) -> None:
        if "disable_radix_cache" in overrides and not as_bool(
            overrides["disable_radix_cache"], "disable_radix_cache"
        ):
            raise ValueError(
                "VoxCPM continuous latent prompts require disable_radix_cache=true"
            )
        else:
            pass
        if int(overrides.get("chunked_prefill_size", 0) or 0) != 0:
            raise ValueError("VoxCPM does not support chunked prefill")
        else:
            pass
        if not as_bool(
            overrides.get("disable_overlap_schedule", True),
            "disable_overlap_schedule",
        ):
            raise ValueError("VoxCPM requires overlap scheduling to be disabled")
        else:
            pass
        if as_bool(
            overrides.get("enable_torch_compile", False), "enable_torch_compile"
        ):
            raise ValueError("VoxCPM torch.compile is not supported")
        else:
            pass
        overrides["disable_radix_cache"] = True
        overrides["chunked_prefill_size"] = 0
        overrides["disable_overlap_schedule"] = True
        overrides["enable_torch_compile"] = False
        overrides["tp_size"] = 1

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        resolved_server_args = resolved_view(server_args)
        if resolved_server_args.max_total_tokens is None:
            decode_graph_config = resolved_server_args.cuda_graph_config.decode
            graph_batch_size = max(
                [
                    resolved_server_args.max_running_requests,
                    decode_graph_config.max_bs or 0,
                    *(decode_graph_config.bs or []),
                ]
            )
            # note (0xtoward): without radix cache only active requests and one graph padding row hold KV.
            override_server_args(
                server_args,
                "voxcpm-reachable-kv-capacity",
                max_total_tokens=(
                    resolved_server_args.max_running_requests * self.context_length
                    + graph_batch_size
                ),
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
        del gpu_id, server_args
        model = model_worker.model_runner.model
        model.eval()
        self.tokenizer = load_voxcpm_tokenizer(checkpoint_dir)
        vae_config = config_value(self.config, "audio_vae_config")
        self.vae = (
            AudioVAEV2(config=vae_config)
            if self.variant == "voxcpm2"
            else AudioVAE(config=vae_config)
        )
        self.vae.to(device=device, dtype=torch.float32).eval()
        model.load_audiovae(self.vae, checkpoint_dir, strict=True)
        assert model.model.vae_streaming_decoder is not None
        decoder = model.model.vae_streaming_decoder
        decoder.decode_policy = (
            "zero_context" if self.variant == "voxcpm2" else "window"
        )
        if device.startswith(("cuda", "xpu")):
            # note (koppx): The 16 kHz VoxCPM 1.0 checkpoint repeats short prompts with fused inference.
            if self.variant == "voxcpm2" or self.vae.out_sample_rate != 16000:
                model.model.prepare_for_inference(compile_local=True)
                self.vae.optimize_for_inference(
                    cast_decoder_bf16=self.variant == "voxcpm2"
                )
            elif device.startswith("xpu"):
                # note (siju-samuel): folding weight_norm stops XPU recomputing the AudioVAE weights on every decode.
                self.vae.optimize_for_inference()
            else:
                pass
            if self.variant == "voxcpm2":
                model.model.attach_audio_vae_arena()
                self.has_audio_vae_arena = True
            else:
                pass
            decoder_frames = int(model.model.patch_size)
            with torch.inference_mode():
                self.vae.decode(
                    torch.zeros(
                        1,
                        int(self.vae.latent_dim),
                        decoder_frames,
                        device=device,
                        dtype=torch.float32,
                    )
                )
            torch.get_device_module(device).synchronize()
        else:
            pass

    def get_model_buffer_bs(self, model: VoxCPMModelBase) -> int | None:
        return int(model.model.state_pool.capacity)

    def post_cuda_graph_setup(
        self, model: VoxCPMModelBase, server_args: ServerArgs
    ) -> None:
        requested = list(get_exec().graph.cuda_graph_config.decode.bs)
        max_bs = max(requested)
        diffusion_buckets = [
            bs for bs in requested if bs <= 8 or bs % 16 == 0 or bs == max_bs
        ]
        model.init_diffusion_graphs(diffusion_buckets)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> VoxCPMModelRunner:
        self.runner = VoxCPMModelRunner(model_worker, output_proc)
        return self.runner

    def make_adapters(
        self, model: VoxCPMModelBase
    ) -> tuple[RequestBuilder, ResultAdapter]:
        assert self.tokenizer is not None
        assert self.vae is not None
        assert self.runner is not None
        return make_voxcpm_scheduler_adapters(
            model=model,
            tokenizer=self.tokenizer,
            vae=self.vae,
            variant=self.variant,
            reset_request=self.runner.reset_request,
            decode_whole_utterance=(
                False
                if self.has_audio_vae_arena
                else os.environ.get("SGLANG_VOXCPM_WHOLE_UTTERANCE", "1") == "1"
            ),
            flush_audio=self.runner.flush_audio_queue,
        )

    def make_abort_callback(self) -> ResetRequest:
        assert self.runner is not None
        return self.runner.reset_request

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
        model_runner: VoxCPMModelRunner,
        request_builder: RequestBuilder | None,
        result_adapter: ResultAdapter | None,
    ) -> OmniScheduler[VoxCPMSGLangRequestData]:
        if not self.length_aware_scheduling:
            return super().make_scheduler(
                model_worker=model_worker,
                tree_cache=tree_cache,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                server_args=server_args,
                model_config=model_config,
                model_runner=model_runner,
                request_builder=request_builder,
                result_adapter=result_adapter,
            )
        else:
            assert self.vae is not None
            model = model_worker.model_runner.model
            patch_duration_seconds = (
                int(model.model.patch_size) * int(self.vae.decoder_chunk_size)
            ) / float(self.vae.out_sample_rate)
            return VoxCPMScheduler(
                patch_duration_seconds=patch_duration_seconds,
                length_aging_patches_per_step=self.length_aging_patches_per_step,
                max_backfill_bypasses=self.max_backfill_bypasses,
                tp_worker=model_worker,
                tree_cache=tree_cache,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                server_args=server_args,
                model_config=model_config,
                model_runner=model_runner,
                request_builder=request_builder,
                result_adapter=result_adapter,
                abort_callback=self.make_abort_callback(),
                request_finished_callback=self.make_request_finished_callback(),
                **self.extra_scheduler_callbacks(),
                **self.extra_scheduler_kwargs(),
            )

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[VoxCPMSGLangRequestData],
        model_runner: VoxCPMModelRunner,
    ) -> None:
        model_runner.set_stream_outbox(
            scheduler.outbox,
            scheduler.request_admission_lock,
            scheduler.aborted_request_ids,
        )


__all__ = ["VoxCPMEngineBuilder"]
