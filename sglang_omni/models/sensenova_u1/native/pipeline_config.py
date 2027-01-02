# SPDX-License-Identifier: Apache-2.0
"""Validate deployment options for native SenseNova generation."""
import math
from dataclasses import dataclass
from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    pad_vocab_size,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from transformers import AutoConfig

from sglang_omni.models.sensenova_u1.native.cache_dit import (
    check_environment_cache_dit_params,
)
from sglang_omni.models.sensenova_u1.native.options import (
    DEFAULT_THINK_MODE,
    RESOLUTION_ALIGNMENT,
)
from sglang_omni.vendor.sensenova_u1.configuration_neo_chat import (
    NEOLLMConfig,
    NEOMoELLMConfig,
)


def check_tensor_parallel_size(
    language_config: NEOLLMConfig | NEOMoELLMConfig, tensor_parallel_size: int
) -> None:
    """Reject a tensor parallel size the language backbone cannot be split by."""
    if isinstance(language_config, NEOMoELLMConfig):
        raise ValueError(
            "SenseNova tensor parallelism requires a dense language backbone."
        )
    elif language_config.tie_word_embeddings:
        raise ValueError(
            "SenseNova tensor parallelism requires separate embedding and LM head "
            "weights (tie_word_embeddings=False)."
        )
    else:
        pass
    # note (Wes): The embedding splits its rows after padding them to a multiple of 64; the LM head splits the vocabulary unpadded.
    embedding_rows = pad_vocab_size(
        language_config.vocab_size, DEFAULT_VOCAB_PADDING_SIZE
    )
    shared_divisor = math.gcd(
        language_config.num_attention_heads,
        language_config.num_key_value_heads,
        language_config.intermediate_size,
        language_config.vocab_size,
        embedding_rows,
    )
    if shared_divisor % tensor_parallel_size:
        supported_sizes = [
            size for size in range(1, shared_divisor + 1) if shared_divisor % size == 0
        ]
        raise ValueError(
            f"SenseNova tp_size={tensor_parallel_size} must divide the "
            f"{language_config.num_attention_heads} attention heads, "
            f"{language_config.num_key_value_heads} KV heads, MLP width "
            f"{language_config.intermediate_size}, vocabulary size "
            f"{language_config.vocab_size} and its {embedding_rows} padded "
            f"embedding rows; this checkpoint supports tp_size in "
            f"{supported_sizes}."
        )
    else:
        pass


def check_lora_support(server_args: ServerArgs) -> None:
    if (server_args.component_residency or {}).get("model") == LAYERWISE_OFFLOAD:
        raise ValueError("SenseNova LoRA does not support model=layerwise-offload.")
    else:
        pass


def is_runtime_option_requested(
    option_value: (
        str
        | bool
        | int
        | dict[str, str]
        | list[str]
        | tuple[str, ...]
        | set[str]
        | None
    ),
) -> bool:
    if option_value is None:
        return False
    elif isinstance(option_value, bool):
        return option_value
    elif isinstance(option_value, (dict, list, tuple, set)):
        return bool(option_value)
    else:
        return True


def set_compatible_runtime_defaults(server_args: ServerArgs) -> None:
    compatible_defaults = {
        "component_residency": None,
        "cpu_offload_components": None,
        "dit_cpu_offload": False,
        "text_encoder_cpu_offload": False,
        "image_encoder_cpu_offload": False,
        "vae_cpu_offload": False,
        "dit_layerwise_offload": False,
        "layerwise_offload_components": None,
        "quantization": None,
        "quantization_ignored_layers": None,
        "transformer_weights_path": None,
        "component_paths": {},
        "component_weights_paths": {},
        "component_quantizations": {},
        "component_quantization_ignored_layers": {},
        "component_precisions": {},
        "attention_backend": None,
        "component_attention_backends": {},
        "attention_backend_config": None,
    }
    for option_name, option_value in compatible_defaults.items():
        if not server_args.is_arg_explicitly_set(option_name):
            setattr(server_args, option_name, option_value)
        else:
            pass


@dataclass
class SenseNovaU1PipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.T2I
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.T2I,
        ModelTaskType.TI2I,
    )
    model_precision: str = "bf16"
    should_use_guidance: bool = True
    supports_cfg_parallel: bool = False

    def get_supported_task_types(self) -> tuple[ModelTaskType, ...]:
        if current_platform.is_xpu() or current_platform.is_cpu():
            return (ModelTaskType.T2I,)
        else:
            return super().get_supported_task_types()

    def supports_dynamic_batching(self) -> bool:
        return True

    def supports_dynamic_batching_for_request(self, batch: Req) -> bool:
        sampling_params = batch.sampling_params
        return sampling_params.image_path is None and not bool(
            getattr(sampling_params, "think_mode", DEFAULT_THINK_MODE)
        )

    def estimate_request_cost(self, batch: Req) -> float:
        image_token_count = (int(batch.width) // RESOLUTION_ALIGNMENT) * (
            int(batch.height) // RESOLUTION_ALIGNMENT
        )
        guidance_branch_count = 2 if float(batch.guidance_scale) > 1 else 1
        return float(
            image_token_count
            * int(batch.num_inference_steps)
            * guidance_branch_count
            * int(batch.num_outputs_per_prompt)
        )

    def supports_disaggregation(self) -> bool:
        return False

    def supports_sequential_multi_output_inference(self) -> bool:
        return True

    def validate_server_args(self, server_args: ServerArgs) -> None:
        tp_size = server_args.tp_size
        if (
            server_args.num_gpus != tp_size
            or server_args.dp_size != 1
            or server_args.sp_degree != 1
        ):
            raise ValueError(
                "SenseNova requires num_gpus=tp_size, dp_size=1 and sp_degree=1."
            )
        elif tp_size > 1 and current_platform.is_xpu():
            raise ValueError("SenseNova on Intel XPU requires tp_size=1.")
        elif tp_size > 1 and server_args.batching_max_size > 1:
            raise ValueError("SenseNova TP requires batching_max_size=1.")
        elif tp_size > 1:
            checkpoint_config = AutoConfig.from_pretrained(
                server_args.model_path,
                trust_remote_code=server_args.trust_remote_code,
                revision=server_args.revision,
            )
            check_tensor_parallel_size(checkpoint_config.llm_config, tp_size)
        else:
            pass
        if server_args.enable_torch_compile:
            raise ValueError(
                "SenseNovaU1Pipeline does not support torch.compile yet. "
                "Please omit --enable-torch-compile."
            )
        else:
            pass
        set_compatible_runtime_defaults(server_args)
        if server_args.lora_path is not None:
            check_lora_support(server_args)
        else:
            pass
        for component_name, residency_mode in (
            server_args.component_residency or {}
        ).items():
            is_supported_residency = residency_mode == RESIDENT or (
                component_name == "model"
                and residency_mode == LAYERWISE_OFFLOAD
                and tp_size == 1
                and (current_platform.is_cuda() or current_platform.is_npu())
            )
            if not is_supported_residency:
                raise ValueError(
                    "SenseNovaU1Pipeline does not support component residency "
                    f"{component_name}={residency_mode}. Layerwise offload is "
                    "available for the model on CUDA or Ascend NPU with tp_size=1."
                )
            else:
                pass
        unsupported_runtime_options = {
            "cpu_offload_components": "CPU offload",
            "dit_cpu_offload": "DiT CPU offload",
            "text_encoder_cpu_offload": "text encoder CPU offload",
            "image_encoder_cpu_offload": "image encoder CPU offload",
            "vae_cpu_offload": "VAE CPU offload",
            "dit_layerwise_offload": "DiT layerwise offload",
            "layerwise_offload_components": (
                "layerwise offload component selection; use "
                "--component-residency model=layerwise-offload"
            ),
            "quantization": "quantization",
            "quantization_ignored_layers": "quantization ignored layers",
            "transformer_weights_path": "pre-quantized transformer weights",
            "component_paths": "component path overrides",
            "component_weights_paths": "component weight path overrides",
            "component_quantizations": "component quantization",
            "component_quantization_ignored_layers": (
                "component quantization ignored layers"
            ),
            "component_precisions": "component precision overrides",
            "use_fsdp_inference": "FSDP inference",
        }
        for option_name, option_description in unsupported_runtime_options.items():
            if server_args.is_arg_explicitly_set(
                option_name
            ) and is_runtime_option_requested(getattr(server_args, option_name)):
                raise ValueError(
                    f"SenseNovaU1Pipeline does not support {option_description} yet. "
                    f"Please omit --{option_name.replace('_', '-')}."
                )
            else:
                pass
        if server_args.is_arg_explicitly_set(
            "attention_backend"
        ) and is_runtime_option_requested(server_args.attention_backend):
            raise ValueError(
                "SenseNovaU1Pipeline does not support custom attention backends yet. "
                "Please omit --attention-backend."
            )
        else:
            pass
        if server_args.is_arg_explicitly_set(
            "component_attention_backends"
        ) and is_runtime_option_requested(server_args.component_attention_backends):
            raise ValueError(
                "SenseNovaU1Pipeline does not support component attention backends yet. "
                "Please omit --component-attention-backends."
            )
        else:
            pass
        if server_args.is_arg_explicitly_set(
            "attention_backend_config"
        ) and is_runtime_option_requested(server_args.attention_backend_config):
            raise ValueError(
                "SenseNovaU1Pipeline does not support attention backend config yet. "
                "Please omit --attention-backend-config."
            )
        else:
            pass
        check_environment_cache_dit_params()

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(
            speed_mode_enable_torch_compile_by_default=False,
            keep_resident_min_available_gb=80,
            auto_enable_cfg_parallel=False,
            supports_cfg_parallel=False,
        )
