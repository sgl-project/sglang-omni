# SPDX-License-Identifier: Apache-2.0
"""OmniScheduler/SGLang engine builder shared by both VoxCPM generations."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.runtime_context import get_exec
from sglang.srt.server_args import ServerArgs
from transformers import PretrainedConfig

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxcpm2.sglang_model import VoxCPM2SGLangModel
from sglang_omni.models.voxcpm.sglang_model import VoxCPMSGLangModel
from sglang_omni.models.voxcpm_common.audio_vae import (
    AudioVAE,
    AudioVAEV2,
    Snake1d,
    isolate_encoder_snake,
)
from sglang_omni.models.voxcpm_common.core import LocalAttention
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
from sglang_omni.models.voxcpm_common.model_runner import VoxCPMModelRunner
from sglang_omni.models.voxcpm_common.numerical_attention import (
    VoxCPMNumericalAttention,
)
from sglang_omni.scheduling.engine_factory import TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.json import JsonValue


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


SCRIPTED_ENCODER_INITIALIZATION_PASSES = 3


class VoxCPMEngineBuilder(TtsEngineBuilder):
    model_name = "VoxCPM"
    context_length = 32768

    def __init__(
        self, *, variant: str, total_gpu_memory_fraction: float | None = None
    ) -> None:
        if variant not in {"voxcpm", "voxcpm2"}:
            raise ValueError(f"unsupported VoxCPM variant: {variant}")
        else:
            pass
        self.variant: Literal["voxcpm", "voxcpm2"] = (
            "voxcpm2" if variant == "voxcpm2" else "voxcpm"
        )
        self.model_name = "VoxCPM2" if variant == "voxcpm2" else "VoxCPM1.5"
        self.model_arch_override = (
            "VoxCPM2SGLangModel" if variant == "voxcpm2" else "VoxCPMSGLangModel"
        )
        self.total_gpu_memory_fraction = total_gpu_memory_fraction
        self.vae_warmup: dict[str, int] | None = None
        self.request_local_numerics = (
            os.environ.get("SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS") == "1"
        )
        self.use_public_sdpa = os.environ.get("SGLANG_VOXCPM_USE_PUBLIC_SDPA") == "1"
        if self.use_public_sdpa and (
            not self.request_local_numerics
            or os.environ.get("SGLANG_VOXCPM_ENABLE_KV_REPLAY") != "1"
        ):
            raise ValueError(
                "VoxCPM public SDPA requires request-local numerics and KV replay"
            )
        else:
            pass
        self.use_native_gqa = os.environ.get("SGLANG_VOXCPM_NATIVE_GQA") == "1"
        self.use_striped_decode = os.environ.get("SGLANG_VOXCPM_STRIPED_DECODE") == "1"
        if self.use_native_gqa and not self.use_public_sdpa:
            raise ValueError("VoxCPM native GQA requires public SDPA")
        elif self.use_striped_decode and not self.use_public_sdpa:
            raise ValueError("VoxCPM striped decode requires public SDPA")
        elif self.use_native_gqa and self.use_striped_decode:
            raise ValueError("VoxCPM native GQA conflicts with striped decode")
        elif (self.use_native_gqa or self.use_striped_decode) and any(
            os.environ.get(flag) == "1"
            for flag in (
                "SGLANG_VOXCPM_BOUNDED_FOLD",
                "SGLANG_VOXCPM_FIXED_ORDER_DECODE",
            )
        ):
            raise ValueError(
                "VoxCPM attention selection conflicts with other decode policies"
            )
        else:
            pass
        self.rotate_v1_mass_panels = (
            os.environ.get("SGLANG_VOXCPM_V1_ROTATE_MASS_PANELS") == "1"
        )
        if self.rotate_v1_mass_panels and not self.use_striped_decode:
            raise ValueError("VoxCPM V1 mass rotation requires striped decode")
        else:
            pass
        self.use_tiled_attention = (
            self.variant == "voxcpm2"
            and os.environ.get("SGLANG_VOXCPM_V2_TILED_ATTENTION") == "1"
        )
        if self.use_tiled_attention and not self.use_striped_decode:
            raise ValueError("VoxCPM2 tiled attention requires striped decode")
        elif (
            self.use_tiled_attention
            and os.environ.get("SGLANG_VOXCPM_USE_LOCAL_FLASH") == "1"
        ):
            raise ValueError("VoxCPM2 tiled attention conflicts with local Flash")
        else:
            pass
        self.numerical_attention_enabled = (
            self.request_local_numerics
            or os.environ.get("SGLANG_VOXCPM_ENABLE_NUMERICAL_ATTENTION") == "1"
        )
        self.config: VoxCPMConfig | VoxCPM2Config | None = None
        self.tokenizer: CJKSplitTokenizer | None = None
        self.vae: AudioVAE | AudioVAEV2 | None = None
        self.runner: VoxCPMModelRunner | None = None
        self.decrypted_config_file: str | None = None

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
        if self.numerical_attention_enabled:
            if (
                int(overrides.get("tp_size", 1) or 1) != 1
                or overrides.get("quantization") is not None
                or overrides.get("kv_cache_dtype", "auto")
                not in (None, "auto", "bfloat16")
                or overrides.get("speculative_algorithm") not in (None, "NONE")
                or os.environ.get("SGLANG_VOXCPM_ENABLE_ASYNC_DECODE") == "1"
            ):
                raise ValueError(
                    "VoxCPM numerical attention requires single-GPU unquantized synchronous decoding"
                )
            else:
                pass
        else:
            pass
        if os.environ.get("SGLANG_VOXCPM_ENABLE_KV_REPLAY") == "1" and overrides.get(
            "speculative_algorithm"
        ) not in (None, "NONE"):
            raise ValueError("VoxCPM KV replay does not support speculative decoding")
        else:
            pass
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
        if (
            self.use_striped_decode
            and model.get_input_embeddings().weight.dtype != torch.bfloat16
        ):
            raise ValueError("VoxCPM striped decode requires BF16 weights")
        elif self.use_striped_decode and not device.startswith("cuda"):
            raise ValueError("VoxCPM striped decode requires CUDA")
        else:
            pass
        use_local_flash = (
            self.variant == "voxcpm2"
            and self.use_public_sdpa
            and device.startswith("cuda")
            and os.environ.get("SGLANG_VOXCPM_USE_LOCAL_FLASH") == "1"
        )
        use_bounded_fold = (
            self.variant == "voxcpm"
            and self.use_public_sdpa
            and device.startswith("cuda")
            and model.model.patch_size == 2
            and os.environ.get("SGLANG_VOXCPM_BOUNDED_FOLD") == "1"
        )
        use_fixed_order_decode = (
            self.variant == "voxcpm"
            and self.use_public_sdpa
            and device.startswith("cuda")
            and model.model.patch_size == 4
            and os.environ.get("SGLANG_VOXCPM_FIXED_ORDER_DECODE") == "1"
        )
        model.model.request_local_numerics = self.request_local_numerics
        for module in model.model.modules():
            if isinstance(module, LocalAttention):
                module.request_local_numerics = self.request_local_numerics
                module.use_public_sdpa = self.use_public_sdpa
                module.use_acoustic_flash = use_local_flash
                module.use_tiled_attention = self.use_tiled_attention
            else:
                pass
        if self.numerical_attention_enabled:
            native_runner = model_worker.model_runner
            kv_pool = native_runner.token_to_kv_pool
            if type(kv_pool) is not MHATokenToKVPool:
                raise ValueError(
                    "VoxCPM numerical attention requires an unquantized MHA KV pool"
                )
            else:
                pass
            assert native_runner.req_to_token_pool is not None
            for backbone in (model.model.base_lm, model.model.residual_lm):
                for layer in backbone.layers:
                    attention = layer.self_attn
                    attention.numerical_attention = VoxCPMNumericalAttention(
                        request_to_token=native_runner.req_to_token_pool.req_to_token,
                        kv_pool=kv_pool,
                        layer_id=attention.attn.layer_id,
                        capacity=int(native_runner.model_config.context_len),
                        query_heads=attention.num_heads,
                        kv_heads=attention.num_kv_heads,
                        head_width=attention.head_dim,
                        request_local_numerics=self.request_local_numerics,
                        use_public_sdpa=self.use_public_sdpa,
                        use_native_gqa=self.use_native_gqa,
                        use_striped_decode=self.use_striped_decode,
                        use_tiled_attention=self.use_tiled_attention,
                        rotate_mass_panels=self.use_tiled_attention
                        or (
                            self.rotate_v1_mass_panels
                            and self.variant == "voxcpm"
                            and model.model.patch_size == 2
                            and attention.head_dim == 64
                        ),
                        use_flash_prefill=use_local_flash,
                        use_bounded_fold=use_bounded_fold and attention.head_dim == 64,
                        use_fixed_order_decode=use_fixed_order_decode
                        and attention.head_dim == 64,
                    )
        else:
            pass
        self.tokenizer = load_voxcpm_tokenizer(checkpoint_dir)
        vae_config = config_value(self.config, "audio_vae_config")
        self.vae = (
            AudioVAEV2(config=vae_config)
            if self.variant == "voxcpm2"
            else AudioVAE(config=vae_config)
        )
        # The causal vocoder is numerically sensitive and official weights are fp32.
        self.vae.to(device=device, dtype=torch.float32).eval()
        model.load_audiovae(self.vae, checkpoint_dir, strict=True)
        assert model.model.vae_streaming_decoder is not None
        decoder = model.model.vae_streaming_decoder
        decoder.request_local_numerics = self.request_local_numerics
        if self.variant == "voxcpm2":
            # Continuation audio conditions the LM, not the V2 streaming convolution state.
            decoder.decode_policy = "zero_context"
            decoder.use_native_convolution = (
                self.request_local_numerics
                and device.startswith("cuda")
                and os.environ.get("SGLANG_VOXCPM_NATIVE_DECODER_CONV") == "1"
            )
        elif model.model.patch_size == 2 and self.vae.out_sample_rate == 16000:
            decoder.decode_policy = "window"
        elif model.model.patch_size == 4 and self.vae.out_sample_rate == 44100:
            decoder.decode_policy = (
                "stateful"
                if os.environ.get("SGLANG_VOXCPM_V15_WINDOW_DECODER") == "0"
                else "window"
            )
        elif self.request_local_numerics:
            raise ValueError("unsupported VoxCPM request-local decoder configuration")
        else:
            pass
        if self.request_local_numerics:
            for module in self.vae.modules():
                if isinstance(module, Snake1d):
                    module.request_local_numerics = True
                else:
                    pass
        else:
            pass
        self.vae_warmup = None
        if device.startswith("cuda"):
            encoder_passes = 0
            samples_per_pass = 0
            decoder_frames = int(model.model.patch_size)
            with torch.inference_mode():
                if self.request_local_numerics:
                    if (
                        self.variant == "voxcpm2"
                        and os.environ.get("SGLANG_VOXCPM_PROJECT_ENCODER_WINDOWS")
                        == "1"
                    ):
                        self.vae.encoder.enable_window_projections()
                    else:
                        pass
                    # Warm the same JIT executor that will encode the first reference.
                    if (
                        self.variant == "voxcpm2"
                        and os.environ.get("SGLANG_VOXCPM_ISOLATE_ENCODER_SNAKE") == "1"
                    ):
                        isolate_encoder_snake(self.vae.encoder)
                    else:
                        pass
                    synthetic_audio = torch.zeros(
                        1,
                        1,
                        int(self.vae.sample_rate),
                        device=device,
                        dtype=torch.float32,
                    )
                    samples_per_pass = synthetic_audio.size(-1)
                    for _ in range(SCRIPTED_ENCODER_INITIALIZATION_PASSES):
                        self.vae.encoder(synthetic_audio)
                        encoder_passes += 1
                else:
                    pass
                self.vae.decode(
                    torch.zeros(
                        1,
                        int(self.vae.latent_dim),
                        decoder_frames,
                        device=device,
                        dtype=torch.float32,
                    )
                )
            torch.cuda.synchronize()
            self.vae_warmup = {
                "encoder_passes": encoder_passes,
                "samples_per_pass": samples_per_pass,
                "decoder_frames": decoder_frames,
            }
        else:
            pass

    def get_model_buffer_bs(
        self, model: VoxCPMSGLangModel | VoxCPM2SGLangModel
    ) -> int | None:
        return int(model.model.state_pool.capacity)

    def post_cuda_graph_setup(
        self, model: VoxCPMSGLangModel | VoxCPM2SGLangModel, server_args: ServerArgs
    ) -> None:
        if os.environ.get("SGLANG_VOXCPM_DISABLE_DIFFUSION_GRAPH") == "1":
            return
        else:
            pass
        requested = list(get_exec().graph.cuda_graph_config.decode.bs)
        max_bs = max(requested)
        diffusion_buckets = [
            bs for bs in requested if bs <= 8 or bs % 16 == 0 or bs == max_bs
        ]
        model.init_diffusion_graphs(diffusion_buckets)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> VoxCPMModelRunner:
        self.runner = VoxCPMModelRunner(model_worker, output_proc, variant=self.variant)
        return self.runner

    def make_adapters(
        self, model: VoxCPMSGLangModel | VoxCPM2SGLangModel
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
            decode_whole_utterance=os.environ.get("SGLANG_VOXCPM_WHOLE_UTTERANCE", "1")
            == "1",
            context_capacity=(
                int(self.runner.tp_worker.model_runner.model_config.context_len)
                if model.model.base_lm.layers[0].self_attn.numerical_attention
                is not None
                else None
            ),
        )

    def make_abort_callback(self) -> ResetRequest:
        assert self.runner is not None
        return self.runner.reset_request

    def extra_scheduler_kwargs(self) -> dict[str, JsonValue]:
        if (
            os.environ.get("SGLANG_VOXCPM_ENABLE_KV_REPLAY") == "1"
            and os.environ.get("SGLANG_VOXCPM_ENABLE_ASYNC_DECODE") == "1"
        ):
            raise ValueError("VoxCPM KV replay does not support async decode")
        else:
            pass
        return {
            "enable_async_decode": (
                os.environ.get("SGLANG_VOXCPM_ENABLE_ASYNC_DECODE") == "1"
            ),
            "async_decode_min_batch_size": 16,
        }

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
