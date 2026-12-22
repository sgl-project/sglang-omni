# SPDX-License-Identifier: Apache-2.0
"""GPU-specific runtime compatibility helpers."""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path

from sglang_omni.utils.gpu_memory import (
    get_device_handle,
    parse_cuda_visible_devices,
    resolve_visible_device_id,
    shutdown_nvml,
    try_import_pynvml,
)

logger = logging.getLogger(__name__)

DEFAULTED_JIT_CACHE_DIR: str | None = None
DEFAULT_TORCH_COMPILE_MODE = "default"

_FLASHINFER_USE_CUDA_NORM = "FLASHINFER_USE_CUDA_NORM"
_FLASHINFER_CUDA_ARCH_LIST = "FLASHINFER_CUDA_ARCH_LIST"

_GPU_ARCHITECTURES = {
    89: "ada",
    90: "hopper",
    100: "blackwell",
    103: "blackwell",
    120: "blackwell",
}


def gpu_architecture_for_sm(sm_version: int | None) -> str:
    """Return the CUDA architecture family for a detected SM version."""
    if sm_version is None:
        return "unknown"
    else:
        pass
    return _GPU_ARCHITECTURES.get(sm_version, f"sm{sm_version}")


def is_hip_torch_build() -> bool:
    """Return whether the imported PyTorch runtime targets ROCm HIP."""
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return False
        else:
            raise
    return torch.version.hip is not None


def get_compute_capability(
    logical_gpu_id: int,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int] | None:
    if is_hip_torch_build():
        return None
    else:
        pass
    source_env = os.environ if env is None else env
    visible_devices = parse_cuda_visible_devices(
        source_env.get("CUDA_VISIBLE_DEVICES") or ""
    )
    try:
        device_id = resolve_visible_device_id(logical_gpu_id, visible_devices)
    except Exception:
        return None

    pynvml = try_import_pynvml()
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            if visible_devices:
                handle = get_device_handle(pynvml, device_id)
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(logical_gpu_id)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return int(major), int(minor)
        except Exception as exc:
            logger.debug(
                "NVML compute capability query failed for gpu_id=%s: %s",
                logical_gpu_id,
                exc,
            )
        finally:
            shutdown_nvml(pynvml)
    else:
        pass

    if source_env.get("CUDA_VISIBLE_DEVICES") != os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None
    else:
        pass

    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(logical_gpu_id)
            return int(properties.major), int(properties.minor)
        else:
            pass
    except Exception as exc:
        logger.debug(
            "PyTorch compute capability query failed for gpu_id=%s: %s",
            logical_gpu_id,
            exc,
        )
    return None


def get_cuda_device_count() -> int | None:
    if is_hip_torch_build():
        return None
    else:
        pass
    pynvml = try_import_pynvml()
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            return int(pynvml.nvmlDeviceGetCount())
        except Exception as exc:
            logger.debug("NVML device count query failed: %s", exc)
        finally:
            shutdown_nvml(pynvml)
    else:
        pass

    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
        else:
            pass
    except Exception as exc:
        logger.debug("PyTorch CUDA device count query failed: %s", exc)
    return None


def visible_gpu_ids(env: Mapping[str, str] | None = None) -> list[int]:
    source_env = os.environ if env is None else env
    visible_devices = parse_cuda_visible_devices(
        source_env.get("CUDA_VISIBLE_DEVICES") or ""
    )
    if visible_devices:
        return list(range(len(visible_devices)))
    else:
        pass
    device_count = get_cuda_device_count()
    if device_count is not None:
        return list(range(device_count))
    else:
        pass
    return [0]


def get_visible_gpu_sm_version(
    logical_gpu_id: int,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Return the CUDA SM version for a logical visible GPU."""
    source_env = os.environ if env is None else env
    capability = get_compute_capability(logical_gpu_id, source_env)
    if capability is None:
        return None
    else:
        pass
    major, minor = capability
    return major * 10 + minor


def visible_gpus_need_flashinfer_cuda_norm(
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether any visible CUDA device needs the FlashInfer CUDA norm workaround."""
    source_env = os.environ if env is None else env
    for gpu_id in visible_gpu_ids(source_env):
        sm_version = get_visible_gpu_sm_version(gpu_id, source_env)
        if sm_version is not None and sm_version >= 100:
            return True
        else:
            pass
    return False


def get_gpu_compat_env_defaults(
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return env overrides needed for the current visible GPU topology."""
    source_env = os.environ if env is None else env
    defaults: dict[str, str] = {}
    if source_env.get(
        _FLASHINFER_USE_CUDA_NORM
    ) is None and visible_gpus_need_flashinfer_cuda_norm(source_env):
        defaults[_FLASHINFER_USE_CUDA_NORM] = "1"
    else:
        pass
    if source_env.get(_FLASHINFER_CUDA_ARCH_LIST) is None:
        # note (Junnan Li): on SM120 the model runner targets 12.0a and FlashInfer alone 12.0f in one
        # JIT cache, so stages with and without a model runner rebuild each other's ops.
        capability = get_compute_capability(0, source_env)
        if capability is not None:
            major, minor = capability
            defaults[_FLASHINFER_CUDA_ARCH_LIST] = (
                f"{major}.{minor}{'a' if major >= 9 else ''}"
            )
        else:
            pass
    else:
        pass
    return defaults


def apply_sglang_jit_cache_env(
    env: MutableMapping[str, str] | None = None,
) -> None:
    # note (0xtoward): SGLang 1.0 redirects third-party caches but its native JIT ignores SGLANG_CACHE_DIR.
    global DEFAULTED_JIT_CACHE_DIR
    target_env = os.environ if env is None else env
    cache_root = target_env.get("SGLANG_CACHE_DIR")
    if not cache_root or target_env.get("SGLANG_JIT_CACHE_DIR"):
        return
    else:
        target_env["SGLANG_JIT_CACHE_DIR"] = str(Path(cache_root).expanduser() / "jit")
    if target_env is os.environ:
        DEFAULTED_JIT_CACHE_DIR = target_env["SGLANG_JIT_CACHE_DIR"]
    else:
        pass


def apply_torch_compile_cache_env(
    env: MutableMapping[str, str] | None = None,
) -> str | None:
    """Keep the Omni fallback when SGLang has no configured cache root."""
    target_env = os.environ if env is None else env
    if target_env.get("SGLANG_CACHE_DIR") or "TORCHINDUCTOR_CACHE_DIR" in target_env:
        return target_env.get("TORCHINDUCTOR_CACHE_DIR")
    else:
        cache_directory = str(Path.home() / ".cache" / "sglang-omni" / "torchinductor")
        target_env["TORCHINDUCTOR_CACHE_DIR"] = cache_directory
        logger.info(f"Torch compile cache directory: {cache_directory}")
        return cache_directory


def apply_torch_compile_mode_env(
    env: MutableMapping[str, str] | None = None,
) -> str:
    """Default SGLANG_TORCH_COMPILE_MODE to default unless explicitly set."""
    target_env = os.environ if env is None else env
    existing_mode = target_env.get("SGLANG_TORCH_COMPILE_MODE")
    if existing_mode:
        return existing_mode
    else:
        # note (0xtoward): SGLang defaults to max-autotune-no-cudagraphs, which
        # benchmarks 19 Triton GEMM configs per bucket on cold boot and causes
        # boot-to-boot variance; explicit environment overrides still win.
        target_env["SGLANG_TORCH_COMPILE_MODE"] = DEFAULT_TORCH_COMPILE_MODE
        return DEFAULT_TORCH_COMPILE_MODE


def apply_gpu_compat_env_defaults(
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Apply GPU compatibility env overrides to the current process."""
    target_env = os.environ if env is None else env
    overrides = get_gpu_compat_env_defaults(target_env)
    for key, value in overrides.items():
        target_env[key] = value
        logger.info(f"Applied GPU compatibility env override: {key}={value}")
    apply_sglang_jit_cache_env(target_env)
    apply_torch_compile_cache_env(target_env)
    return overrides


def gpu_ids_support_p2p_mesh(
    logical_gpu_ids: Sequence[int],
    env: Mapping[str, str] | None = None,
) -> bool | None:
    """Return whether the given logical GPUs form a full peer-to-peer mesh.

    Custom (P2P/NVLink) all-reduce only works when every tensor-parallel rank can
    directly access every other rank's memory. This queries NVML's pairwise P2P
    status (so it does not create a CUDA context in the caller) for all ordered
    pairs of the given logical GPU ids (resolved through CUDA_VISIBLE_DEVICES).

    Returns True only when every pair reports P2P-capable, False when any
    pair is not, and None when the topology cannot be determined (pynvml
    missing, NVML query error, or fewer than two distinct GPUs).
    """
    ids = list(dict.fromkeys(int(g) for g in logical_gpu_ids))
    if len(ids) < 2:
        return None
    else:
        pass

    pynvml = try_import_pynvml()
    if pynvml is None:
        return None
    else:
        pass

    get_status = getattr(pynvml, "nvmlDeviceGetP2PStatus", None)
    if get_status is None:
        return None
    else:
        pass
    status_ok = getattr(pynvml, "NVML_P2P_STATUS_OK", 0)
    read_index = getattr(pynvml, "NVML_P2P_CAPS_INDEX_READ", 0)
    # note (luojiaxuan): nvidia-ml-py 13.595.45 ships a stray trailing comma
    # (= 0,), making this constant a 1-tuple;
    # nvmlDeviceGetP2PStatus needs a plain int.
    if isinstance(read_index, tuple):
        read_index = read_index[0]
    else:
        pass

    source_env = os.environ if env is None else env
    visible_devices = parse_cuda_visible_devices(
        source_env.get("CUDA_VISIBLE_DEVICES") or ""
    )

    try:
        pynvml.nvmlInit()
        handles = []
        for logical_id in ids:
            device_id = resolve_visible_device_id(logical_id, visible_devices)
            handles.append(get_device_handle(pynvml, device_id))
        for i, handle_i in enumerate(handles):
            for j, handle_j in enumerate(handles):
                if i == j:
                    continue
                else:
                    pass
                if get_status(handle_i, handle_j, read_index) != status_ok:
                    return False
                else:
                    pass
        return True
    except Exception as exc:
        logger.warning(
            f"NVML P2P mesh query failed for gpus={ids}: {exc}; keeping custom all-reduce disabled",
        )
        return None
    finally:
        shutdown_nvml(pynvml)


def should_disable_custom_all_reduce_for_gpus(
    logical_gpu_ids: Sequence[int] | None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether to disable SGLang custom all-reduce for a TP thinker.

    Custom all-reduce requires a direct P2P mesh between the tensor-parallel GPUs;
    on topologies without it (or that can't be confirmed) it must fall back to
    NCCL. This returns True (disable) unless NVML confirms a full P2P mesh,
    so the safe default is preserved and custom all-reduce is only enabled on
    capable topologies (e.g. NVLink).
    """
    if not logical_gpu_ids:
        return True
    else:
        pass
    return gpu_ids_support_p2p_mesh(logical_gpu_ids, env) is not True
