# SPDX-License-Identifier: Apache-2.0
"""Shared ServerArgs construction for SGLang AR engines."""
from __future__ import annotations

import os

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs, reject_removed_kwargs

from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.utils.gpu_compat import apply_torch_compile_cache_env
from sglang_omni.vendor.sglang.server_args import override_server_args

_DECODE_CUDA_GRAPH_ALIASES = {
    "cuda_graph_max_bs": "cuda_graph_max_bs_decode",
    "cuda_graph_bs": "cuda_graph_bs_decode",
}


def platform_device_type() -> str:
    from sglang_omni.platforms import current_platform

    return current_platform.device_type


def normalize_decode_cuda_graph_overrides(kwargs: dict[str, object]) -> None:
    """Translate Omni's legacy public knobs to SGLang's decode fields."""
    for legacy_name, decode_name in _DECODE_CUDA_GRAPH_ALIASES.items():
        if legacy_name not in kwargs:
            continue
        else:
            pass
        legacy_value = kwargs.pop(legacy_name)
        if decode_name in kwargs and kwargs[decode_name] != legacy_value:
            raise ValueError(
                f"Conflicting {legacy_name} and {decode_name} values: "
                f"{legacy_value!r} != {kwargs[decode_name]!r}"
            )
        else:
            pass
        kwargs[decode_name] = legacy_value


def pin_resolved_device_type(overrides: dict[str, object], resolved_type: str) -> None:
    """Write the placement-resolved device type into ServerArgs overrides."""
    requested_type = overrides.get("device")
    if requested_type is not None and requested_type != resolved_type:
        raise ValueError(
            f"server_args_overrides set device={requested_type!r}, but stage placement "
            f"resolved to {resolved_type!r}. Drop the "
            f"override or set device={resolved_type!r}."
        )
    else:
        pass
    overrides["device"] = resolved_type


def apply_platform_decode_cuda_graph_backend(kwargs: dict[str, object]) -> None:
    """SGLang applies this after its disable switches, and a stage may name cpu
    on an accelerator host, so both are checked before it is set."""
    from sglang_omni.platforms import current_platform

    backend = current_platform.get_decode_cuda_graph_backend()
    if backend is None:
        return
    else:
        pass
    device = str(kwargs.get("device") or "").split(":")[0]
    if device != current_platform.device_type:
        return
    else:
        pass
    if kwargs.get("disable_cuda_graph") or kwargs.get("disable_decode_cuda_graph"):
        return
    else:
        pass
    kwargs.setdefault("cuda_graph_backend_decode", backend)


def build_sglang_server_args(
    model_path: str,
    context_length: int | None,
    *,
    chunked_prefill_size: int | None = None,
    max_prefill_tokens: int = 16384,
    max_running_requests: int = 16,
    mem_fraction_static: float | None = None,
    **overrides: object,
) -> ServerArgs:
    """Build ServerArgs with shared defaults for all SGLang AR engines."""
    if overrides.get("lora_paths") or overrides.get("enable_lora"):
        raise ValueError(
            "SGLang-Omni's autoregressive engines do not support LoRA. "
            "Remove engine.lora_paths and engine.enable_lora."
        )
    else:
        pass

    kwargs: dict[str, object] = {
        "model_path": model_path,
        "trust_remote_code": True,
        "tp_size": 1,
        "pp_size": 1,
        "chunked_prefill_size": chunked_prefill_size,
        "max_prefill_tokens": max_prefill_tokens,
        "max_running_requests": max_running_requests,
        "random_seed": 123,
        "context_length": context_length,
    }
    if mem_fraction_static is not None:
        kwargs["mem_fraction_static"] = mem_fraction_static
    else:
        pass
    kwargs.update(overrides)
    normalize_decode_cuda_graph_overrides(kwargs)
    # Existing Omni models remain eager-prefill by default. Models that have
    # adapted SGLang's phase-specific prefill contract opt in explicitly
    # through their generation defaults / server overrides.
    kwargs.setdefault("cuda_graph_backend_prefill", CudaGraphBackend.DISABLED)
    if kwargs.get("mem_fraction_static") is None:
        kwargs.pop("mem_fraction_static", None)
    else:
        pass
    host_device_type = platform_device_type()
    kwargs.setdefault("device", host_device_type)
    if kwargs.get("enable_torch_compile") is None:
        # note (zhaochenyang20): CI sets 0 to keep the eager baseline its speed thresholds use.
        kwargs["enable_torch_compile"] = (
            os.environ.get("SGLANG_OMNI_TORCH_COMPILE_DEFAULT", "1") != "0"
        )
    else:
        pass
    apply_torch_compile_cache_env()
    apply_platform_decode_cuda_graph_backend(kwargs)
    if (
        kwargs.get("enable_deterministic_inference")
        and kwargs.get("attention_backend") is None
        and host_device_type == "xpu"
        and str(kwargs.get("device") or "").split(":")[0] == "xpu"
    ):
        kwargs["attention_backend"] = "triton"
    else:
        pass
    reject_removed_kwargs(ServerArgs, kwargs)
    server_args = ServerArgs(**kwargs)
    server_args.resolve_once()
    resolved = resolved_view(server_args)
    # DP attention is unsupported; reject at configuration time. Mixed
    # chunked prefill stays allowed (the bridge handles it natively).
    if resolved.attn_dp_size > 1:
        raise ValueError("sglang-omni does not support attention data parallelism")
    else:
        pass
    # note (ratish): NVLS is controlled through the process environment and
    # symmetric memory is never set up, so either flag would run without effect.
    if resolved.enable_nccl_nvls or resolved.enable_symm_mem:
        raise ValueError(
            "enable_nccl_nvls and enable_symm_mem are not supported; remove them. "
            "NVLS is enabled with NCCL_NVLS_ENABLE=1 in the shell or the stage "
            "env. Symmetric memory is not available."
        )
    else:
        pass
    # Overlapped startup weight load leaves sentinel weights until the scheduler
    # calls finalize_startup_weight_load after capture; omni's bootstrap never
    # does, so profiling, weight sharing and capture would run on the sentinels.
    if resolved.startup_weight_load_mode == "overlap":
        raise ValueError(
            "sglang-omni does not support startup_weight_load_mode='overlap'"
        )
    else:
        pass
    # note (ratish): the bootstrap allocates the KV pool without the
    # resident-weight accounting an IPC-cached engine needs.
    if resolved.weight_cache_mode != "off":
        raise ValueError(
            "sglang-omni does not support "
            f"weight_cache_mode={resolved.weight_cache_mode!r}"
        )
    else:
        pass
    # note (ratish): a stage prepares its next batch before the previous step's result is processed, which a pool that moves pages does not allow; its prefix cache choice, startup and budget are written for the static pools.
    if resolved.enable_unified_memory:
        raise ValueError("sglang-omni does not support enable_unified_memory")
    else:
        pass
    # sglang-omni never builds a hisparse_coordinator and serves no sparse-attention
    # models supported by HiSparse; reject early instead of failing during KV pool
    # allocation.
    if resolved.enable_hisparse:
        raise ValueError(
            "sglang-omni does not support enable_hisparse. "
            "Remove engine.enable_hisparse."
        )
    else:
        pass
    return server_args


def apply_encoder_mem_reserve(
    server_args: ServerArgs,
    encoder_mem_reserve: float,
) -> None:
    """Subtract Qwen external encoder headroom from an auto-selected SGLang budget."""
    if not 0.0 <= encoder_mem_reserve < 1.0:
        raise ValueError("encoder_mem_reserve must be in [0, 1)")
    else:
        pass
    if encoder_mem_reserve == 0:
        return
    else:
        pass

    cfg = resolved_view(server_args)
    current = cfg.mem_fraction_static
    if current is None:
        return
    else:
        pass

    reserved = current - encoder_mem_reserve
    if reserved < 0.1:
        raise ValueError(
            f"auto mem_fraction_static {current:.3f} minus encoder_mem_reserve "
            f"{encoder_mem_reserve:.3f} = {reserved:.3f} is below the safe "
            "floor 0.1; lower encoder_mem_reserve or pin mem_fraction_static "
            "explicitly."
        )
    else:
        pass
    override_server_args(
        server_args,
        "sglang_omni.encoder_mem_reserve",
        mem_fraction_static=round(reserved, 3),
    )
