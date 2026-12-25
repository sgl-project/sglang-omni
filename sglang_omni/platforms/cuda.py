from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from sglang.kernels.ops.attention.flash_attention_v3 import _is_fa3_supported
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.platforms.cuda import CudaDeviceMixin

from sglang_omni.platforms.interface import (
    JointRopeInplaceKernel,
    JointRopeInplaceWithKVCacheKernel,
    OmniPlatform,
    RMSNormKernel,
)
from sglang_omni.quantization import resolve_quant_config
from sglang_omni.utils.misc import model_config_has_moe, normalize_quantization
from sglang_omni.vendor.sglang.server_args import override_server_args

if TYPE_CHECKING:
    from sglang_omni.pipeline.stage_workers import StageLaunchConfig
    from sglang_omni.platforms.device_graph import DeviceGraphBackend
else:
    pass

logger = logging.getLogger(__name__)

# note (ratish): the FA3 package is absent on some hosts; its presence cannot change while the process lives.
HAS_FA3_WHEEL = find_spec("sgl_fa3") is not None


def is_h20_device() -> bool:
    """True only on NVIDIA H20 (word-boundary match so "H200" isn't caught)."""
    try:
        if not torch.cuda.is_available():
            return False
        else:
            pass
        return bool(re.search(r"\bH20\b", torch.cuda.get_device_name(0)))
    except Exception:
        return False


def is_fp8_cutlass_moe_supported() -> bool:
    """Mirror SGLang's CUTLASS FP8 MoE assertions."""
    from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported
    from sglang.srt.utils import (
        is_sm90_supported,
        is_sm100_supported,
        is_sm120_supported,
    )

    return bool(
        cutlass_fp8_supported()
        and (is_sm90_supported() or is_sm100_supported() or is_sm120_supported())
    )


MODELOPT_FP4_QUANTIZATIONS = frozenset({"modelopt", "modelopt_fp4", "modelopt_mixed"})
TRTLLM_MOE_BACKENDS = frozenset({"flashinfer_trtllm", "flashinfer_trtllm_routed"})
TRTLLM_NVFP4_HIDDEN_ALIGNMENT = 512
NON_GATED_MOE_ACTIVATIONS = frozenset({"relu2"})


def is_sm100_device() -> bool:
    """True on SM100-class Blackwell GPUs, excluding SM120."""
    from sglang.srt.utils import is_sm100_supported

    return bool(is_sm100_supported())


def is_sm120_device() -> bool:
    """True on SM120-class Blackwell GPUs (RTX PRO 5000/6000, RTX 5090)."""
    from sglang.srt.utils import is_sm120_supported

    return bool(is_sm120_supported())


def trtllm_nvfp4_non_gated_alignment(*, is_serialized: bool = True) -> int:
    """Return SGLang's active TRT-LLM NVFP4 hidden alignment for non-gated MoE."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        trtllm_nvfp4_hidden_alignment,
    )

    use_per_token = bool(
        is_serialized and envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
    )
    return int(
        trtllm_nvfp4_hidden_alignment(
            use_per_token_activation=use_per_token,
            is_gated=False,
        )
    )


def is_flashinfer_cutedsl_nvfp4_w4a16_enabled() -> bool:
    """True when the operator opted into CuTe-DSL W4A16 NVFP4 kernels."""
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get())


def resolve_modelopt_quant_dict(
    model_config: ModelConfig,
    quant_dict: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    """Resolve ModelOpt quant metadata from hf_config or hf_quant_config.json."""
    if isinstance(quant_dict, Mapping):
        return quant_dict
    else:
        pass
    model_path = getattr(model_config, "model_path", None)
    if isinstance(model_path, str):
        quant_file = os.path.join(model_path, "hf_quant_config.json")
        if os.path.isfile(quant_file):
            import json

            with open(quant_file, encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, Mapping):
                return loaded
            else:
                pass
        else:
            pass
    else:
        pass
    return None


def modelopt_quant_section_and_algo(
    quant_dict: Mapping[str, object] | None,
) -> tuple[Mapping[str, object] | None, str]:
    """Extract the inner ModelOpt quant section and upper-cased quant_algo."""
    quant_section: Mapping[str, object] | None = None
    if isinstance(quant_dict, Mapping):
        nested = quant_dict.get("quantization")
        quant_section = nested if isinstance(nested, Mapping) else quant_dict
    else:
        pass
    quant_algo = (
        str(quant_section.get("quant_algo") or "").upper()
        if quant_section is not None
        else ""
    )
    return quant_section, quant_algo


def is_modelopt_nvfp4_serialized(
    effective_quantization: str | None,
    quant_dict: Mapping[str, object] | None,
) -> bool:
    """True when ModelOpt NVFP4 weights come from serialized checkpoint scales."""
    if effective_quantization not in MODELOPT_FP4_QUANTIZATIONS:
        return False
    else:
        pass
    quant_section, quant_algo = modelopt_quant_section_and_algo(quant_dict)
    if quant_algo == "MIXED_PRECISION" or "NVFP4" in quant_algo:
        return True
    else:
        pass
    return effective_quantization == "modelopt_mixed" and quant_section is None


def model_config_is_bfloat16(model_config: ModelConfig) -> bool:
    """True when the resolved model activation dtype is torch.bfloat16."""
    return getattr(model_config, "dtype", None) is torch.bfloat16


def has_modelopt_w4a4_nvfp4_layers(
    effective_quantization: str | None,
    quant_dict: Mapping[str, object] | None,
    *,
    experts_only: bool = False,
) -> bool:
    """True when the checkpoint runs ModelOpt W4A4 NVFP4 on the target layers."""
    if effective_quantization not in MODELOPT_FP4_QUANTIZATIONS:
        return False
    else:
        pass

    quant_section, quant_algo = modelopt_quant_section_and_algo(quant_dict)
    if effective_quantization == "modelopt":
        if quant_algo in ("NVFP4", "NVFP4_AWQ"):
            return True
        elif quant_algo != "MIXED_PRECISION":
            return False
        else:
            pass
    elif effective_quantization == "modelopt_fp4":
        if quant_algo == "W4A16_NVFP4":
            return False
        elif quant_algo in ("NVFP4", "NVFP4_AWQ"):
            return True
        elif quant_algo != "MIXED_PRECISION":
            return experts_only
        else:
            pass
    else:
        pass

    quantized_layers = (
        quant_section.get("quantized_layers") if quant_section is not None else None
    )
    if not isinstance(quantized_layers, Mapping) or not quantized_layers:
        return True
    else:
        pass

    for layer_name, layer_info in quantized_layers.items():
        if not isinstance(layer_info, Mapping):
            continue
        else:
            pass
        is_expert_layer = layer_name.endswith(".experts") or ".experts." in layer_name
        if is_expert_layer != experts_only:
            continue
        else:
            pass
        layer_algo = str(layer_info.get("quant_algo") or "").upper()
        if layer_algo in ("NVFP4", "NVFP4_AWQ"):
            return True
        else:
            pass
    return False


def model_config_non_gated_moe_hidden_size(model_config: ModelConfig) -> int | None:
    """Return hidden_size when the text config uses a non-gated MoE activation."""
    text_config = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if text_config is None:
        return None
    else:
        pass
    activation = getattr(text_config, "mlp_hidden_act", None)
    if activation is None:
        activation = getattr(text_config, "hidden_act", None)
    else:
        pass
    if normalize_quantization(activation) not in NON_GATED_MOE_ACTIVATIONS:
        return None
    else:
        pass
    hidden_size = getattr(text_config, "hidden_size", None)
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int):
        hidden_size = getattr(model_config, "hidden_size", None)
    else:
        pass
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size <= 0
    ):
        return None
    else:
        return hidden_size


class CUDAOmniPlatform(CudaDeviceMixin, OmniPlatform):
    def _get_device_graph_backend(self) -> DeviceGraphBackend:
        from sglang_omni.platforms.device_graph import CudaDeviceGraphBackend

        return CudaDeviceGraphBackend()

    def enable_codec_decode_graph(self) -> bool:
        return True

    def supports_paged_fa3(self, device: torch.device) -> bool:
        # note (ratish): the architecture is the process's, not this device's; a host that mixes GPU generations is outside this check.
        return device.type == "cuda" and HAS_FA3_WHEEL and _is_fa3_supported()

    def get_stage_process_env(
        self,
        spec: StageLaunchConfig,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        if spec.allow_child_processes and spec.owned_gpu_ids:
            # Native children inherit this, and host threads that touch an
            # unpinned device stay on the stage's own GPUs.
            from sglang_omni.utils.gpu_memory import narrow_visible_devices

            source_env = env if env is not None else os.environ
            return {
                "CUDA_VISIBLE_DEVICES": narrow_visible_devices(
                    source_env.get("CUDA_VISIBLE_DEVICES"),
                    spec.owned_gpu_ids,
                    "CUDA_VISIBLE_DEVICES",
                )
            }
        elif spec.tp_size <= 1:
            return {}
        else:
            pass

        source_env = env if env is not None else os.environ
        original_visible = source_env.get("CUDA_VISIBLE_DEVICES")
        if spec.gpu_id is None:
            raise ValueError(f"tp stage {spec.stage_name!r} requires a GPU id")
        else:
            pass
        if original_visible:
            visible_devices = [item.strip() for item in original_visible.split(",")]
            if spec.gpu_id >= len(visible_devices):
                raise ValueError(
                    f"tp stage {spec.stage_name!r} assigned gpu_id={spec.gpu_id}, "
                    f"but CUDA_VISIBLE_DEVICES only exposes {visible_devices}"
                )
            else:
                pass
            mapped_gpu = visible_devices[spec.gpu_id]
        else:
            mapped_gpu = str(spec.gpu_id)

        env_updates = {
            "CUDA_VISIBLE_DEVICES": mapped_gpu,
            "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "true",
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
        }
        if (
            source_env.get(
                "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS",
                spec.env_defaults.get("SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"),
            )
            == "false"
        ):
            # note (Anmuliar): symmetric memory needs consistent device ordinals across ranks.
            env_updates.pop("CUDA_VISIBLE_DEVICES")
            env_updates["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "false"
        elif "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2" not in source_env and (
            "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2" not in spec.env_defaults
        ):
            # note (wilsonzheng0327): the symmetric memory all-reduce cannot rendezvous across ranks that each see one device and falls back to NCCL, which cost ZONOS3-Small a fifth of its greedy chat throughput at TP 2 on H200; the IPC all-reduce works here and matches the NCCL outputs. A value from the shell or the stage configuration stands.
            env_updates["SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"] = "0"
        else:
            pass
        # note (ratish): NVLS multicast binding is not available on every host,
        # and NCCL 2.29 fails communicator init instead of falling back. A
        # value from the shell or the stage configuration stands.
        if "NCCL_NVLS_ENABLE" not in source_env and (
            "NCCL_NVLS_ENABLE" not in spec.env_defaults
        ):
            env_updates["NCCL_NVLS_ENABLE"] = "0"
        else:
            pass
        return env_updates

    def get_intra_node_transport(self) -> TransportKind:
        from sglang_omni.comm.data_ref import TransportKind

        return TransportKind.CUDA_IPC

    def get_fused_qk_norm_rope(self):
        from sgl_kernel import fused_qk_norm_rope

        return fused_qk_norm_rope

    def get_rmsnorm(self) -> RMSNormKernel:
        from sgl_kernel import rmsnorm

        return rmsnorm

    def get_joint_rope_inplace_kernel(self) -> JointRopeInplaceKernel | None:
        if self.is_cuda():
            from sglang.kernels.ops.attention.rope import apply_rope_inplace

            return apply_rope_inplace
        else:
            return None

    def get_joint_rope_inplace_with_kvcache_kernel(
        self,
    ) -> JointRopeInplaceWithKVCacheKernel | None:
        if self.is_cuda():
            from sglang.kernels.ops.attention.rope import (
                apply_rope_inplace_with_kvcache,
            )

            return apply_rope_inplace_with_kvcache
        else:
            return None

    def apply_model_worker_backend_policy(
        self,
        server_args: ServerArgs,
        model_config: ModelConfig,
        model_arch_override: str | None,
    ) -> str | None:

        effective_quantization = super().apply_model_worker_backend_policy(
            server_args, model_config, model_arch_override
        )

        cfg = resolved_view(server_args)
        moe_runner_backend = cfg.moe_runner_backend
        is_qwen3_omni_arch = model_arch_override in (
            "Qwen3OmniTalker",
            "Qwen3OmniThinkerForCausalLM",
        )
        has_moe = model_config_has_moe(model_config)
        quant_dict = resolve_quant_config(model_config.hf_config)
        has_native_fp8_block_quant = (
            quant_dict is not None
            and normalize_quantization(quant_dict.get("quant_method")) == "fp8"
            and quant_dict.get("weight_block_size") is not None
        )

        if (
            model_arch_override == "Qwen3OmniTalker"
            and effective_quantization is None
            and moe_runner_backend == "auto"
        ):
            # Note:(Chenchen Hong) flashinfer_cutlass MoE deadlocks CUDA-graph
            # capture on H20 (no H20 kernel coverage); triton captures cleanly there.
            moe_runner_backend = "triton" if is_h20_device() else "flashinfer_cutlass"
            override_server_args(
                server_args,
                "sglang-omni-qwen3-backend-policy",
                moe_runner_backend=moe_runner_backend,
            )
        else:
            pass

        if (
            is_qwen3_omni_arch
            and effective_quantization == "fp8"
            and has_moe
            and moe_runner_backend == "auto"
            and has_native_fp8_block_quant
            and is_fp8_cutlass_moe_supported()
        ):
            moe_runner_backend = "cutlass"
            override_server_args(
                server_args,
                "sglang-omni-qwen3-backend-policy",
                moe_runner_backend=moe_runner_backend,
            )
        else:
            pass

        if (
            is_qwen3_omni_arch
            and effective_quantization == "fp8"
            and has_moe
            and moe_runner_backend == "cutlass"
        ):
            if not has_native_fp8_block_quant:
                raise ValueError(
                    "Qwen3-Omni FP8 CUTLASS MoE requires a native serialized "
                    "block-FP8 checkpoint with weight_block_size."
                )
            else:
                pass
        else:
            pass

        if (
            is_qwen3_omni_arch
            and effective_quantization == "fp8"
            and moe_runner_backend == "flashinfer_cutlass"
        ):
            raise ValueError(
                "Qwen3-Omni native FP8 checkpoints cannot use "
                "moe_runner_backend='flashinfer_cutlass'. Leave the backend as "
                "'auto' so Omni selects a native-FP8-compatible MoE runner."
            )
        else:
            pass

        fp8_gemm_backend = normalize_quantization(cfg.fp8_gemm_runner_backend)
        if (
            is_qwen3_omni_arch
            and effective_quantization == "fp8"
            and has_native_fp8_block_quant
            and fp8_gemm_backend in (None, "auto")
        ):
            # Prefill has request-dependent FP8 dense GEMM shapes outside CUDA
            # graph replay, and DeepGEMM compiles one kernel per shape after
            # readiness. note (ratish): on H100 the thinker measured 3 to 6
            # percent more throughput on Triton at c1 and c16 with equal
            # accuracy over 5000 MMSU prompts, and no post-ready compiles.
            fp8_gemm_backend = "triton"
            override_server_args(
                server_args,
                "sglang-omni-qwen3-backend-policy",
                fp8_gemm_runner_backend=fp8_gemm_backend,
            )
        else:
            pass

        fp4_gemm_backend = normalize_quantization(
            getattr(cfg, "fp4_gemm_runner_backend", None)
        )
        if (
            effective_quantization in MODELOPT_FP4_QUANTIZATIONS
            and has_moe
            and is_sm120_device()
            and moe_runner_backend in (None, "auto")
        ):
            modelopt_quant_dict = resolve_modelopt_quant_dict(model_config, quant_dict)
            if has_modelopt_w4a4_nvfp4_layers(
                effective_quantization, modelopt_quant_dict, experts_only=True
            ):
                # Work around sgl-project/sglang#48108 (auto skips TRT-LLM weight prep
                # on SM120); retire once upstream auto routes SM120 NVFP4 MoE cleanly.
                moe_runner_backend = "marlin"
                override_server_args(
                    server_args,
                    "sglang-omni-sm120-fp4-backend-policy",
                    moe_runner_backend=moe_runner_backend,
                )
            else:
                pass
        else:
            pass

        if effective_quantization in MODELOPT_FP4_QUANTIZATIONS and is_sm100_device():
            modelopt_quant_dict = resolve_modelopt_quant_dict(model_config, quant_dict)
            is_serialized_nvfp4 = is_modelopt_nvfp4_serialized(
                effective_quantization, modelopt_quant_dict
            )
            moe_a2a_backend = getattr(cfg, "moe_a2a_backend", "none")
            non_gated_hidden_size = (
                model_config_non_gated_moe_hidden_size(model_config)
                if has_moe
                and moe_a2a_backend != "megamoe"
                and has_modelopt_w4a4_nvfp4_layers(
                    effective_quantization, modelopt_quant_dict, experts_only=True
                )
                else None
            )
            if (
                non_gated_hidden_size is not None
                and non_gated_hidden_size % TRTLLM_NVFP4_HIDDEN_ALIGNMENT != 0
                and trtllm_nvfp4_non_gated_alignment(is_serialized=is_serialized_nvfp4)
                % TRTLLM_NVFP4_HIDDEN_ALIGNMENT
                != 0
            ):
                raw_moe_backend = getattr(server_args, "moe_runner_backend", "auto")
                if raw_moe_backend in (None, "auto") and moe_runner_backend in (
                    None,
                    "auto",
                    *TRTLLM_MOE_BACKENDS,
                ):
                    # Upstream TRT-LLM NVFP4 MoE leaves non-gated hidden sizes
                    # unpadded whenever static activation scaling applies,
                    # corrupting SM100 outputs. Retires once alignment is 512.
                    moe_runner_backend = "flashinfer_cutlass"
                    moe_overrides: dict[str, object] = {
                        "moe_runner_backend": moe_runner_backend,
                    }
                    if (
                        getattr(server_args, "speculative_moe_runner_backend", None)
                        is None
                        and getattr(cfg, "speculative_moe_runner_backend", None)
                        in TRTLLM_MOE_BACKENDS
                    ):
                        moe_overrides["speculative_moe_runner_backend"] = (
                            moe_runner_backend
                        )
                    else:
                        pass
                    override_server_args(
                        server_args,
                        "sglang-omni-sm100-fp4-backend-policy",
                        **moe_overrides,
                    )
                elif moe_runner_backend in TRTLLM_MOE_BACKENDS:
                    per_token_hint = (
                        "set SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1"
                        if is_serialized_nvfp4
                        else "use quantization='nvfp4_online'"
                    )
                    raise ValueError(
                        f"SM100 {moe_runner_backend!r} NVFP4 MoE silently corrupts "
                        f"non-gated MoE layers with hidden_size={non_gated_hidden_size} "
                        f"(requires a multiple of {TRTLLM_NVFP4_HIDDEN_ALIGNMENT}) "
                        "without per-token activation scaling. Use "
                        "moe_runner_backend='flashinfer_cutlass', 'flashinfer_cutedsl', "
                        f"or 'marlin', or {per_token_hint}."
                    )
                else:
                    pass
            else:
                pass

            if (
                fp4_gemm_backend in (None, "auto")
                and model_config_is_bfloat16(model_config)
                and has_modelopt_w4a4_nvfp4_layers(
                    effective_quantization, modelopt_quant_dict, experts_only=False
                )
                and not is_flashinfer_cutedsl_nvfp4_w4a16_enabled()
            ):
                # Variable multimodal prefill shapes miss CuTe-DSL startup
                # autotune buckets and trigger live JIT compiles inside
                # daemonic stage workers on SM100 BF16 W4A4 dense layers.
                fp4_gemm_backend = "flashinfer_trtllm"
                override_server_args(
                    server_args,
                    "sglang-omni-sm100-fp4-backend-policy",
                    fp4_gemm_runner_backend=fp4_gemm_backend,
                )
            else:
                pass
        else:
            pass

        server_quantization = cfg.quantization
        logger.info(
            f"Configured SGLang backend policy: arch={model_arch_override} "
            f"effective_quantization={effective_quantization} "
            f"server_quantization={server_quantization} "
            f"moe_runner_backend={moe_runner_backend} "
            f"fp8_gemm_backend={fp8_gemm_backend} "
            f"fp4_gemm_backend={fp4_gemm_backend}"
        )
        return effective_quantization
