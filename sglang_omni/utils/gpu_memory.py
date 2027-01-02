# SPDX-License-Identifier: Apache-2.0
"""Process-scoped GPU memory accounting helpers."""

from __future__ import annotations

import importlib
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from ctypes import _Pointer as Pointer
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:

    from pynvml import struct_c_nvmlDevice_t
else:
    pass

logger = logging.getLogger(__name__)

STARTUP_LOCK_POLL_INTERVAL_SECONDS = 0.5


class StartupLockWaitCallback(Protocol):
    def __call__(self) -> None:
        """Run once per poll while another process holds the startup lock."""


class ProcessMemoryQuery(Protocol):
    def __call__(self, logical_gpu_id: int) -> int | None:
        """Return active GPU memory bytes for this process on logical_gpu_id."""


class DeviceInfoQuery(Protocol):
    def __call__(self, logical_gpu_id: int) -> GpuDeviceInfo:
        """Return GPU metadata for logical_gpu_id."""


class InvalidGpuDeviceError(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuDeviceInfo:
    logical_gpu_id: int
    device_id: int | str | None
    name: str | None
    total_memory_bytes: int | None


def parse_cuda_visible_devices(value: str | None = None) -> list[int | str]:
    """Parse CUDA_VISIBLE_DEVICES into physical indices, UUIDs, or MIG ids."""

    if value is None:
        value = os.environ.get("CUDA_VISIBLE_DEVICES")
    else:
        pass
    if not value:
        return []
    else:
        pass

    devices: list[int | str] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        else:
            pass
        try:
            devices.append(int(item))
        except ValueError:
            devices.append(item)
    return devices


def narrow_visible_devices(
    visible: str | None, gpu_ids: Sequence[int], variable: str
) -> str:
    """The variable value that exposes only gpu_ids, in their order.

    The ids index the devices that visible lists, or the physical
    devices when it is unset.
    """
    if not visible:
        return ",".join(str(gpu_id) for gpu_id in gpu_ids)
    else:
        pass
    devices = [item.strip() for item in visible.split(",") if item.strip()]
    if max(gpu_ids) >= len(devices):
        raise ValueError(
            f"GPUs {list(gpu_ids)} need {max(gpu_ids) + 1} visible devices, "
            f"but {variable} only exposes {devices}"
        )
    else:
        pass
    return ",".join(devices[gpu_id] for gpu_id in gpu_ids)


def resolve_visible_device_id(
    logical_gpu_id: int,
    visible_devices: list[int | str],
) -> int | str:
    """Map a CUDA logical GPU id to the corresponding NVML device id."""

    if logical_gpu_id < 0:
        raise InvalidGpuDeviceError(f"Invalid GPU device {logical_gpu_id}")
    else:
        pass
    if not visible_devices:
        return logical_gpu_id
    else:
        pass
    if logical_gpu_id >= len(visible_devices):
        raise InvalidGpuDeviceError(
            f"Invalid GPU device {logical_gpu_id}. CUDA_VISIBLE_DEVICES exposes "
            f"{len(visible_devices)} device(s): {visible_devices}"
        )
    else:
        pass
    return visible_devices[logical_gpu_id]


def is_process_scoped_memory_available() -> bool:
    """Return whether NVML process-scoped memory queries are available."""

    pynvml = try_import_pynvml()
    if pynvml is None:
        return False
    else:
        pass
    try:
        pynvml.nvmlInit()
        return True
    except Exception:
        return False
    finally:
        shutdown_nvml(pynvml)


def get_process_gpu_memory_bytes(logical_gpu_id: int) -> int | None:
    """Return current-process GPU memory on a CUDA logical device.

    The returned value is in bytes. None means NVML is unavailable or the
    process-scoped query failed. Invalid device mappings raise RuntimeError
    because those are launch/configuration errors.
    """

    visible_devices = parse_cuda_visible_devices()
    device_id = resolve_visible_device_id(logical_gpu_id, visible_devices)

    pynvml = try_import_pynvml()
    if pynvml is None:
        return None
    else:
        pass

    try:
        pynvml.nvmlInit()
    except Exception as exc:
        logger.debug("NVML init failed; process GPU memory is unavailable: %s", exc)
        return None

    try:
        if visible_devices:
            try:
                handle = get_device_handle(pynvml, device_id)
            except Exception as exc:
                raise InvalidGpuDeviceError(
                    f"Failed to get NVML handle for visible device {device_id!r} "
                    f"(logical_gpu_id={logical_gpu_id}). Check CUDA_VISIBLE_DEVICES "
                    "and stage GPU placement."
                ) from exc
        else:
            device_count = pynvml.nvmlDeviceGetCount()
            if logical_gpu_id >= device_count:
                raise InvalidGpuDeviceError(
                    f"Invalid GPU device {logical_gpu_id}. Only {device_count} "
                    "GPU(s) are visible to NVML."
                )
            else:
                pass
            handle = pynvml.nvmlDeviceGetHandleByIndex(logical_gpu_id)

        pid = os.getpid()
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if proc.pid == pid:
                return int(proc.usedGpuMemory)
            else:
                pass
        return 0
    except InvalidGpuDeviceError:
        raise
    except Exception as exc:
        logger.debug("NVML query failed; process GPU memory is unavailable: %s", exc)
        return None
    finally:
        shutdown_nvml(pynvml)


def get_gpu_device_info(logical_gpu_id: int) -> GpuDeviceInfo:
    """Return best-effort CUDA device metadata.

    NVML is preferred because it follows CUDA_VISIBLE_DEVICES mappings for
    physical ids and UUIDs. If NVML metadata is unavailable, PyTorch CUDA
    metadata is used for total memory when possible.
    """

    info = GpuDeviceInfo(
        logical_gpu_id=logical_gpu_id,
        device_id=None,
        name=None,
        total_memory_bytes=None,
    )
    visible_devices = parse_cuda_visible_devices()
    try:
        device_id = resolve_visible_device_id(logical_gpu_id, visible_devices)
    except InvalidGpuDeviceError as exc:
        logger.debug(f"GPU device metadata is unavailable: {exc}")
        return info

    pynvml = try_import_pynvml()
    if pynvml is None:
        return get_torch_gpu_device_info(logical_gpu_id, device_id)
    else:
        pass

    try:
        pynvml.nvmlInit()
    except Exception as exc:
        logger.debug(
            f"NVML init failed; using PyTorch GPU metadata if available: {exc}"
        )
        return get_torch_gpu_device_info(logical_gpu_id, device_id)

    try:
        handle = get_device_handle(pynvml, device_id)
        name = decode_nvml_string(pynvml.nvmlDeviceGetName(handle))
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return GpuDeviceInfo(
            logical_gpu_id=logical_gpu_id,
            device_id=device_id,
            name=name,
            total_memory_bytes=int(memory_info.total),
        )
    except Exception as exc:
        logger.debug(
            f"NVML metadata query failed; using PyTorch GPU metadata if available: "
            f"{exc}"
        )
        return get_torch_gpu_device_info(logical_gpu_id, device_id)
    finally:
        shutdown_nvml(pynvml)


def get_torch_gpu_device_info(
    logical_gpu_id: int,
    device_id: int | str | None,
) -> GpuDeviceInfo:
    """Return accelerator device metadata available through PyTorch."""
    try:
        torch = importlib.import_module("torch")
        device_module = torch.get_device_module()
        if not device_module.is_available():
            raise RuntimeError(f"{device_module.__name__} is unavailable")
        else:
            pass
        properties = device_module.get_device_properties(logical_gpu_id)
        return GpuDeviceInfo(
            logical_gpu_id=logical_gpu_id,
            device_id=device_id,
            name=getattr(properties, "name", None),
            total_memory_bytes=int(properties.total_memory),
        )
    except Exception as exc:
        logger.debug(f"PyTorch GPU device metadata is unavailable: {exc}")
        return GpuDeviceInfo(
            logical_gpu_id=logical_gpu_id,
            device_id=device_id,
            name=None,
            total_memory_bytes=None,
        )


def format_bytes_gib(value: int | None) -> str:
    if value is None:
        return "None"
    else:
        pass
    return f"{value / (1024**3):.2f}GiB"


def calculate_stage_budget_available_bytes(
    *,
    total_memory_bytes: int,
    accounted_memory_bytes: int,
    memory_fraction: float,
    accounted_memory_label: str = "accounted_used",
) -> int:
    """Return stage KV headroom under a total GPU memory fraction."""
    if total_memory_bytes <= 0:
        raise ValueError("total_memory_bytes must be positive")
    else:
        pass
    if accounted_memory_bytes < 0:
        raise ValueError("accounted_memory_bytes must be non-negative")
    else:
        pass
    if not 0.0 < memory_fraction <= 1.0:
        raise ValueError("memory_fraction must be in (0, 1]")
    else:
        pass

    requested_bytes = int(total_memory_bytes * memory_fraction)
    available_bytes = requested_bytes - accounted_memory_bytes
    if available_bytes <= 0:
        raise RuntimeError(
            "Colocated GPU memory budget leaves no KV-cache headroom: "
            f"total={format_bytes_gib(total_memory_bytes)}, "
            f"fraction={memory_fraction:.3f}, "
            f"budget={format_bytes_gib(requested_bytes)}, "
            f"{accounted_memory_label}={format_bytes_gib(accounted_memory_bytes)}"
        )
    else:
        pass
    return available_bytes


def calculate_stage_load_delta_bytes(
    *,
    pre_model_load_memory_gib: float,
    post_model_load_memory_gib: float,
) -> int:
    """Return GPU memory consumed between two free-memory samples."""
    if pre_model_load_memory_gib < 0:
        raise ValueError("pre_model_load_memory_gib must be non-negative")
    else:
        pass
    if post_model_load_memory_gib < 0:
        raise ValueError("post_model_load_memory_gib must be non-negative")
    else:
        pass
    if post_model_load_memory_gib > pre_model_load_memory_gib:
        raise RuntimeError(
            "Stage load memory delta is negative: "
            f"pre_load={pre_model_load_memory_gib:.2f}GiB, "
            f"post_load={post_model_load_memory_gib:.2f}GiB"
        )
    else:
        pass

    return int((pre_model_load_memory_gib - post_model_load_memory_gib) * (1024**3))


def get_gpu_startup_lock_path(
    logical_gpu_id: int,
    *,
    env: dict[str, str] | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Return the launch-time lock path for a CUDA logical GPU id."""

    source_env = env if env is not None else os.environ
    visible_devices = parse_cuda_visible_devices(source_env.get("CUDA_VISIBLE_DEVICES"))
    visible_device = resolve_visible_device_id(logical_gpu_id, visible_devices)
    safe_device = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(visible_device)).strip("_")
    if not safe_device:
        safe_device = str(logical_gpu_id)
    else:
        pass
    lock_dir = Path(base_dir) if base_dir is not None else Path(tempfile.gettempdir())
    return lock_dir / f"sglang_omni_gpu_{safe_device}_startup.lock"


class ProcessGpuMemoryUnavailableError(RuntimeError):
    """Raised when process-scoped GPU memory accounting is required but unavailable."""


@dataclass(frozen=True)
class ProcessGpuMemoryBudget:
    """Measured NVML process GPU memory and derived KV-cache headroom."""

    gpu_id: int
    total_memory_bytes: int
    process_memory_bytes: int
    memory_fraction: float
    available_bytes: int


def profile_process_gpu_memory_budget(
    logical_gpu_id: int,
    *,
    memory_fraction: float,
    require_process_memory: bool | None = None,
    get_process_memory: ProcessMemoryQuery | None = None,
    get_device_info: DeviceInfoQuery | None = None,
) -> ProcessGpuMemoryBudget | None:
    """Compute KV headroom from total GPU memory minus this PID's NVML footprint.

    Returns None when NVML process attribution is unavailable and process-scoped
    accounting is not required; raises ProcessGpuMemoryUnavailableError when
    strict attribution is required.
    """
    strict = (
        is_process_scoped_gpu_memory_required()
        if require_process_memory is None
        else require_process_memory
    )
    query_process_memory = (
        get_process_gpu_memory_bytes
        if get_process_memory is None
        else get_process_memory
    )
    query_device_info = (
        get_gpu_device_info if get_device_info is None else get_device_info
    )
    process_memory = query_process_memory(logical_gpu_id)
    total_memory = query_device_info(logical_gpu_id).total_memory_bytes

    if total_memory is None:
        raise RuntimeError(
            "Colocated SGLang AR stage requires total GPU memory for "
            f"gpu_id={logical_gpu_id}. Check CUDA_VISIBLE_DEVICES and CUDA "
            "device visibility."
        )
    else:
        pass

    if process_memory is None or process_memory <= 0:
        if strict:
            raise ProcessGpuMemoryUnavailableError(
                f"NVML reported no active GPU memory for PID on gpu_id={logical_gpu_id}"
            )
        else:
            return None
    else:
        pass

    available_bytes = calculate_stage_budget_available_bytes(
        total_memory_bytes=total_memory,
        accounted_memory_bytes=process_memory,
        memory_fraction=memory_fraction,
        accounted_memory_label="process_used",
    )
    return ProcessGpuMemoryBudget(
        gpu_id=logical_gpu_id,
        total_memory_bytes=total_memory,
        process_memory_bytes=process_memory,
        memory_fraction=memory_fraction,
        available_bytes=available_bytes,
    )


class ProcessScopedMemoryRequirement(threading.local):
    depth: int = 0


PROCESS_SCOPED_MEMORY_REQUIREMENT = ProcessScopedMemoryRequirement()


@contextmanager
def require_process_scoped_gpu_memory() -> Generator[None, None, None]:
    """Forbid silent fallback to device-wide memory deltas on this thread."""

    PROCESS_SCOPED_MEMORY_REQUIREMENT.depth += 1
    try:
        yield
    finally:
        PROCESS_SCOPED_MEMORY_REQUIREMENT.depth -= 1


def is_process_scoped_gpu_memory_required() -> bool:
    """Return whether this thread forbids device-wide free-memory fallback."""

    return PROCESS_SCOPED_MEMORY_REQUIREMENT.depth > 0


def can_account_process_gpu_memory(logical_gpu_id: int) -> bool:
    """Return whether NVML attributes active GPU memory on logical_gpu_id to this PID."""

    if not is_process_scoped_memory_available():
        return False
    else:
        pass
    if get_gpu_device_info(logical_gpu_id).total_memory_bytes is None:
        return False
    else:
        pass
    process_memory = get_process_gpu_memory_bytes(logical_gpu_id)
    return process_memory is not None and process_memory > 0


@contextmanager
def gpu_startup_lock(
    logical_gpu_id: int,
    startup_lock_wait_callback: StartupLockWaitCallback | None = None,
    *,
    shared: bool = False,
) -> Generator[Path, None, None]:
    """Coordinate heavyweight scheduler construction on one visible GPU."""

    import fcntl

    lock_mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    lock_path = get_gpu_startup_lock_path(logical_gpu_id)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lock_file:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), lock_mode | fcntl.LOCK_NB)
            except BlockingIOError:
                if startup_lock_wait_callback is not None:
                    startup_lock_wait_callback()
                else:
                    pass
                time.sleep(STARTUP_LOCK_POLL_INTERVAL_SECONDS)
            else:
                break
        try:
            yield lock_path
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def try_import_pynvml() -> ModuleType | None:
    try:
        return importlib.import_module("pynvml")
    except ModuleNotFoundError:
        return None


def get_device_handle(
    pynvml: ModuleType, device_id: int | str
) -> "Pointer[struct_c_nvmlDevice_t]":
    if isinstance(device_id, int):
        return pynvml.nvmlDeviceGetHandleByIndex(device_id)
    else:
        pass

    get_by_uuid = pynvml.nvmlDeviceGetHandleByUUID
    try:
        return get_by_uuid(device_id)
    except TypeError:
        return get_by_uuid(device_id.encode("utf-8"))


def decode_nvml_string(value: str | bytes) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    else:
        pass
    return value


def shutdown_nvml(pynvml: ModuleType) -> None:
    try:
        pynvml.nvmlShutdown()
    except Exception as exc:
        logger.debug(f"NVML shutdown failed: {exc}")
