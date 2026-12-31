# SPDX-License-Identifier: Apache-2.0
"""CPU capacity helpers that honor both affinity and cgroup quotas."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import platform
import struct
from collections.abc import Container, Iterable
from pathlib import Path
from typing import Protocol

from sglang_omni.config.schema import PipelineConfig, stage_process_name
from sglang_omni.utils.gpu_memory import (
    get_device_handle,
    parse_cuda_visible_devices,
    resolve_visible_device_id,
    shutdown_nvml,
    try_import_pynvml,
)

logger = logging.getLogger(__name__)

GPU_LOCAL_CPUS_ENV = "SGLANG_OMNI_BIND_GPU_LOCAL_CPUS"
LAUNCHER_CPUS_ENV = "SGLANG_OMNI_LAUNCHER_CPUS"
SCHEDULER_SLICE_ENV = "SGLANG_OMNI_SCHEDULER_SLICE_US"
DEFAULT_SCHEDULER_SLICE_US = 100
# sched_setattr has no libc wrapper; its number and that of sched_getattr follow the machine.
SCHED_ATTR_SYSCALLS = {"x86_64": (314, 315), "aarch64": (274, 275)}
# size, policy, flags, nice, priority, runtime, deadline, period
SCHED_ATTR_FORMAT = "IIQiIQQQ"
SCHED_OTHER = 0
PROC_SELF_TASKS = Path("/proc/self/task")
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
PCI_DEVICES_ROOT = Path("/sys/bus/pci/devices")
# note (ratish): 16 beat the reader's own 8 threads on Video-MME CI videos; larger values are unmeasured.
MAX_VIDEO_DECODE_THREADS = 16
# Memory bandwidth limits the LM stages, so more threads than this add little.
CPU_STAGE_MAX_THREADS = 32
# libgomp stops spinning at barriers once a process has more OpenMP threads than allowed CPUs, which made small operators 40 times slower. An engine runs two OpenMP pools, and two engines may share a node.
CPU_NODE_POOLS = 4


def read_self_cgroup_paths(
    proc_self_cgroup: Path, controller: str
) -> tuple[str | None, str | None]:
    """Return the process's cgroup-v2 path and its cgroup-v1 path for *controller*."""
    v2_path: str | None = None
    v1_controller_path: str | None = None
    try:
        lines = proc_self_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return v2_path, v1_controller_path

    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        else:
            pass
        _hierarchy_id, controllers, relative_path = parts
        if not controllers:
            v2_path = relative_path
        elif controller in controllers.split(","):
            v1_controller_path = relative_path
        else:
            pass
    return v2_path, v1_controller_path


def relative_cgroup_path(path: str | None) -> Path:
    if not path:
        return Path()
    else:
        pass
    return Path(path.lstrip("/"))


def read_v2_quota(path: Path) -> int | None:
    try:
        quota_text, period_text = path.read_text(encoding="utf-8").split()[:2]
        if quota_text == "max":
            return None
        else:
            pass
        quota = int(quota_text)
        period = int(period_text)
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    else:
        pass
    return max(math.ceil(quota / period), 1)


def read_v1_quota(directory: Path) -> int | None:
    try:
        quota = int(
            (directory / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip()
        )
        period = int(
            (directory / "cpu.cfs_period_us").read_text(encoding="utf-8").strip()
        )
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    else:
        pass
    return max(math.ceil(quota / period), 1)


def cgroup_cpu_quota_count(
    *,
    cgroup_root: Path = _CGROUP_ROOT,
    proc_self_cgroup: Path = _PROC_SELF_CGROUP,
) -> int | None:
    """Return the cgroup CPU quota as a CPU count, or None if unlimited."""
    v2_path, v1_cpu_path = read_self_cgroup_paths(proc_self_cgroup, "cpu")

    quota_counts: list[int] = []
    v2_relative = relative_cgroup_path(v2_path)
    v2_directories = [
        cgroup_root.joinpath(*v2_relative.parts[:part_count])
        for part_count in range(len(v2_relative.parts), -1, -1)
    ]
    seen: set[Path] = set()
    for directory in v2_directories:
        candidate = directory / "cpu.max"
        if candidate in seen:
            continue
        else:
            pass
        seen.add(candidate)
        if candidate.is_file():
            quota_count = read_v2_quota(candidate)
            if quota_count is not None:
                quota_counts.append(quota_count)
            else:
                pass
        else:
            pass
    if quota_counts:
        return min(quota_counts)
    else:
        pass

    v1_relative = relative_cgroup_path(v1_cpu_path)
    v1_roots = [cgroup_root / "cpu", cgroup_root]
    seen.clear()
    for controller_root in v1_roots:
        directories = [
            controller_root.joinpath(*v1_relative.parts[:part_count])
            for part_count in range(len(v1_relative.parts), -1, -1)
        ]
        for directory in directories:
            if directory in seen:
                continue
            else:
                pass
            seen.add(directory)
            if (directory / "cpu.cfs_quota_us").is_file():
                quota_count = read_v1_quota(directory)
                if quota_count is not None:
                    quota_counts.append(quota_count)
                else:
                    pass
            else:
                pass
    return min(quota_counts) if quota_counts else None


def read_cgroup_bytes(path: Path) -> int | None:
    """A cgroup byte counter, or None when the file is missing, unlimited ("max") or beyond any real limit."""
    try:
        value = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return value if 0 <= value < 1 << 60 else None


def read_cgroup_stat(path: Path, key: str) -> int:
    """A counter from a cgroup memory.stat file, 0 when it is missing."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value)
            else:
                pass
    except (OSError, ValueError):
        pass
    return 0


def cgroup_memory_limits_and_usage(
    *,
    cgroup_root: Path = _CGROUP_ROOT,
    proc_self_cgroup: Path = _PROC_SELF_CGROUP,
) -> list[tuple[int, int]]:
    """Limit and usage of the process's cgroup and of every ancestor that has a limit.

    Each limit caps the process, and which one is tightest depends on the fraction applied
    to it, so the caller sizes against all of them. Usage leaves out inactive file cache,
    which the kernel reclaims before it fails an allocation.
    """
    v2_path, v1_memory_path = read_self_cgroup_paths(proc_self_cgroup, "memory")
    if v2_path is None and v1_memory_path is None:
        return []
    else:
        pass

    v1_files = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
    limits_and_usage: list[tuple[int, int]] = []
    # A v1 memory hierarchy is mounted at memory/ or, alone, at the cgroup root itself.
    for relative, controller_root, (limit_name, usage_name, cache_name) in (
        (v2_path, cgroup_root, ("memory.max", "memory.current", "inactive_file")),
        (v1_memory_path, cgroup_root / "memory", v1_files),
        (v1_memory_path, cgroup_root, v1_files),
    ):
        parts = relative_cgroup_path(relative).parts
        for part_count in range(len(parts), -1, -1):
            directory = controller_root.joinpath(*parts[:part_count])
            limit = read_cgroup_bytes(directory / limit_name)
            usage = read_cgroup_bytes(directory / usage_name)
            if limit is not None and usage is not None:
                usage = max(
                    usage - read_cgroup_stat(directory / "memory.stat", cache_name), 0
                )
                limits_and_usage.append((limit, usage))
            else:
                pass
    return limits_and_usage


def effective_cpu_count() -> int:
    """Return usable CPU capacity, bounded by affinity and cgroup quota."""
    affinity_count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    quota_count = cgroup_cpu_quota_count()
    if quota_count is None:
        return max(int(affinity_count), 1)
    else:
        pass
    return max(min(int(affinity_count), quota_count), 1)


def bounded_intraop_threads(*, worker_count: int, max_threads: int) -> int:
    """Size a shared intra-op pool after accounting for outer request workers."""
    if worker_count < 1:
        raise ValueError("worker_count must be >= 1")
    else:
        pass
    if max_threads < 1:
        raise ValueError("max_threads must be >= 1")
    else:
        pass
    return min(max(effective_cpu_count() // worker_count, 1), max_threads)


class ThreadBudgetPlatform(Protocol):
    def is_cpu(self) -> bool: ...

    def get_process_thread_budget(self) -> int | None: ...


def compute_thread_defaults(
    stage_name: str,
    model_stages: Container[str],
    platform: ThreadBudgetPlatform,
    pools: int = CPU_NODE_POOLS,
) -> dict[str, str]:
    """OpenMP default for a pipeline's model stages on CPU, with a node's cores split over *pools* OpenMP pools."""
    if platform.is_cpu() and stage_name in model_stages:
        node_cores = platform.get_process_thread_budget()
        cores = effective_cpu_count()
        if node_cores is not None:
            cores = min(cores, node_cores)
        else:
            pass
        return {
            "OMP_NUM_THREADS": str(min(max(cores // pools, 1), CPU_STAGE_MAX_THREADS))
        }
    else:
        return {}


def compute_process_thread_defaults(
    config: PipelineConfig,
    stage_name: str,
    model_stages: Container[str],
    platform: ThreadBudgetPlatform,
    pools: int = CPU_NODE_POOLS,
) -> dict[str, str]:
    """The OpenMP default of compute_thread_defaults, unless a stage of the same process sets OMP_NUM_THREADS."""
    process_name = stage_process_name(config.stage_named(stage_name))
    if any(
        "OMP_NUM_THREADS" in stage.env
        for stage in config.stages
        if stage_process_name(stage) == process_name
    ):
        return {}
    else:
        return compute_thread_defaults(stage_name, model_stages, platform, pools)


def automatic_video_decode_threads(worker_count: int) -> int:
    """FFmpeg threads each of a preprocessing stage's request workers decodes its videos with when the stage sets none."""
    return bounded_intraop_threads(
        worker_count=worker_count, max_threads=MAX_VIDEO_DECODE_THREADS
    )


# Native multimodal_gen gives each of num_gpus colocated GPU workers
# min(16, cpu_count // num_gpus) intra-op threads when OMP_NUM_THREADS is
# unset (gpu_worker._worker_cpu_intra_op_threads in SGLang).
NATIVE_WORKER_MAX_INTRAOP_THREADS = 16


def native_worker_intraop_threads(worker_count: int) -> int:
    """Intra-op threads for each of a native engine's GPU workers.

    Omni sets OMP_NUM_THREADS in every stage process, which native children
    inherit as an explicit choice, so their own default no longer applies.
    """
    return bounded_intraop_threads(
        worker_count=worker_count, max_threads=NATIVE_WORKER_MAX_INTRAOP_THREADS
    )


def parse_cpu_list(text: str) -> set[int]:
    """CPUs of a kernel CPU list such as 0-3,8,10-11."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        else:
            pass
        first, _dash, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def pci_local_cpus(bus_id: str | bytes) -> set[int] | None:
    """The CPUs sysfs lists as local to a PCI device, None when unreadable."""
    if isinstance(bus_id, bytes):
        bus_id = bus_id.decode()
    else:
        pass
    # Sysfs uses a minimum of four hex digits for the PCI domain.
    domain, _colon, address = bus_id.lower().partition(":")
    try:
        path = PCI_DEVICES_ROOT / f"{int(domain, 16):04x}:{address}" / "local_cpulist"
        return parse_cpu_list(path.read_text())
    except (OSError, ValueError):
        return None


def gpu_local_cpus(logical_gpu_ids: Iterable[int]) -> set[int]:
    """CPUs NVML reports as closest to the given logical GPUs, empty when unknown."""
    pynvml = try_import_pynvml()
    if pynvml is None:
        return set()
    else:
        pass
    visible = parse_cuda_visible_devices()
    cpus: set[int] = set()
    words = ((os.cpu_count() or 1) + 63) // 64
    try:
        pynvml.nvmlInit()
        for gpu_id in logical_gpu_ids:
            handle = get_device_handle(
                pynvml, resolve_visible_device_id(gpu_id, visible)
            )
            # note (rsi): use the kernel's local CPU list, falling back to NVML.
            local_cpus = pci_local_cpus(pynvml.nvmlDeviceGetPciInfo(handle).busId)
            if local_cpus is not None:
                cpus.update(local_cpus)
                continue
            else:
                pass
            for index, word in enumerate(
                pynvml.nvmlDeviceGetCpuAffinity(handle, words)
            ):
                cpus.update(
                    index * 64 + bit for bit in range(64) if (int(word) >> bit) & 1
                )
    except Exception as exc:
        logger.debug(
            f"NVML CPU affinity query failed for gpus={logical_gpu_ids}: {exc}"
        )
        return set()
    finally:
        shutdown_nvml(pynvml)
    return cpus


def gpu_local_affinity(logical_gpu_ids: Iterable[int]) -> frozenset[int] | None:
    """The CPUs a stage process on these GPUs should run on, or None to leave it.

    That is the current affinity narrowed to the CPUs near the GPUs, never
    widened, so a taskset or a container cpuset stays in force. None when
    SGLANG_OMNI_BIND_GPU_LOCAL_CPUS is 0, or when those CPUs are unknown or do
    not overlap the current affinity.
    """
    if os.environ.get(GPU_LOCAL_CPUS_ENV, "1").strip() == "0" or not hasattr(
        os, "sched_getaffinity"
    ):
        return None
    else:
        pass
    current = os.sched_getaffinity(0)
    target = current & gpu_local_cpus(logical_gpu_ids)
    if not target:
        return None
    else:
        pass
    return frozenset(target)


def shorten_scheduler_slice() -> bool:
    """Give every thread of this process a short scheduler slice, which threads started later inherit.

    A thread that waits for a device by yielding loses its CPU for one slice at each yield, about 3 ms by default. The share of the CPU stays the same and no privilege is needed. Linux honors the slice from 6.12 on. SGLANG_OMNI_SCHEDULER_SLICE_US sets it in microseconds; 0 keeps the kernel's own.
    """
    slice_us = int(os.environ.get(SCHEDULER_SLICE_ENV, DEFAULT_SCHEDULER_SLICE_US))
    if slice_us <= 0 or platform.machine() not in SCHED_ATTR_SYSCALLS:
        return False
    else:
        set_attributes, get_attributes = SCHED_ATTR_SYSCALLS[platform.machine()]
    libc = ctypes.CDLL(None, use_errno=True)
    attributes = ctypes.create_string_buffer(struct.calcsize(SCHED_ATTR_FORMAT))
    for task in PROC_SELF_TASKS.iterdir():
        thread_id = int(task.name)
        if libc.syscall(get_attributes, thread_id, attributes, len(attributes), 0):
            continue
        else:
            size, policy, flags, nice, priority, *_ = struct.unpack(
                SCHED_ATTR_FORMAT, attributes.raw
            )
        if policy != SCHED_OTHER:
            continue
        else:
            struct.pack_into(
                SCHED_ATTR_FORMAT,
                attributes,
                0,
                size,
                policy,
                flags,
                nice,
                priority,
                slice_us * 1000,
                0,
                0,
            )
        if libc.syscall(set_attributes, thread_id, attributes, 0):
            logger.warning(
                f"Keeping the default scheduler slice: {os.strerror(ctypes.get_errno())}"
            )
            return False
        else:
            pass
    logger.info(f"Scheduler slice of this process's threads: {slice_us} us")
    return True
