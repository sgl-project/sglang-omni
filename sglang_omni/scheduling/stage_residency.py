# SPDX-License-Identifier: Apache-2.0
"""Stable-address device weight residency shared by serial pipelines."""

from __future__ import annotations

import logging
import os
import time
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import torch

try:
    from torch_memory_saver import torch_memory_saver
except ModuleNotFoundError as failure:
    if failure.name != "torch_memory_saver":
        raise
    else:
        torch_memory_saver = None

from sglang_omni.scheduling.weight_cache import RuntimeWeights, StagingRing

logger = logging.getLogger(__name__)
BYTES_PER_GIB = 1024.0**3
OFFLOAD_DEVICE_TYPES = frozenset({"cuda", "xpu"})


def offload_environment(environment: dict[str, str]) -> dict[str, str]:
    """Install the allocator hook before a worker imports torch.

    XPU hooks the allocator in-process, so only CUDA needs a preload library.
    """
    package = find_spec("torch_memory_saver")
    if torch.version.cuda is None and torch.version.xpu is not None:
        if package is None:
            raise RuntimeError("XPU offload requires torch_memory_saver built for XPU")
        else:
            return dict(environment)
    elif package is None or package.origin is None or torch.version.cuda is None:
        raise RuntimeError("CUDA offload requires torch_memory_saver==0.0.10")
    else:
        pass
    package_directory = Path(package.origin).parent
    cuda_major = torch.version.cuda.split(".")[0]
    pattern = f"torch_memory_saver_hook_mode_preload_cu{cuda_major}.*.so"
    libraries = [
        library
        for directory in (package_directory, package_directory.parent)
        for library in directory.glob(pattern)
    ]
    if len(libraries) != 1:
        raise RuntimeError(f"Offload requires one allocator library matching {pattern}")
    else:
        pass
    preload = ":".join(
        value
        for value in (
            environment.get("LD_PRELOAD", ""),
            os.environ.get("LD_PRELOAD", ""),
        )
        if value
    )
    library_path = str(libraries[0])
    if "torch_memory_saver" not in preload:
        preload = f"{library_path}:{preload}" if preload else library_path
    else:
        pass
    return {**environment, "LD_PRELOAD": preload}


def require_offload_memory_saver(device: torch.device, label: str) -> None:
    """Fail unless this device's allocator hook can pause tagged regions."""
    if device.type not in OFFLOAD_DEVICE_TYPES:
        raise ValueError(f"{label} serial offload requires CUDA or XPU, got {device}")
    elif torch_memory_saver is None:
        raise RuntimeError(
            f"{label} {device.type.upper()} offload requires torch_memory_saver"
        )
    elif device.type == "cuda" and version("torch_memory_saver") != "0.0.10":
        raise RuntimeError(f"{label} CUDA offload requires torch_memory_saver==0.0.10")
    elif device.type == "xpu":
        try:
            torch_memory_saver.hook_mode = "torch"
        except AttributeError:
            # note (siju): SGLang's memory saver adapter already initialized it in this mode.
            pass
    else:
        pass


def device_fingerprint(device: torch.device) -> str:
    """Name the hardware a folded-weight cache was produced on."""
    if device.type == "cuda":
        return str(torch.cuda.get_device_capability(device))
    else:
        return torch.get_device_module(device).get_device_name(device)


def synchronize_device(device: torch.device) -> None:
    if device.type in OFFLOAD_DEVICE_TYPES:
        torch.get_device_module(device).synchronize(device)
    else:
        pass


def gpu_memory_note(device: torch.device) -> str:
    """Report allocator and device occupancy, including memory outside torch."""
    if device.type not in OFFLOAD_DEVICE_TYPES:
        return "cpu"
    else:
        pass
    device_module = torch.get_device_module(device)
    free_bytes, total_bytes = device_module.mem_get_info(device)
    return (
        f"free={free_bytes / BYTES_PER_GIB:.2f}/{total_bytes / BYTES_PER_GIB:.2f}GiB "
        f"torch_allocated={device_module.memory_allocated(device) / BYTES_PER_GIB:.2f}GiB "
        f"torch_reserved={device_module.memory_reserved(device) / BYTES_PER_GIB:.2f}GiB"
    )


class StageResidency:
    """Release physical pages and restore values into unchanged virtual storage."""

    def __init__(
        self,
        modules: dict[str, torch.nn.Module],
        device: torch.device,
        *,
        label: str = "stage",
        tags: tuple[str, ...] = (),
        source: Literal["mmap", "ram"] = "ram",
        cache_dir: str | None = None,
        checkpoint_contents: dict[str, str] | None = None,
        folding_backend: str = "none",
        staging_ring: StagingRing | None = None,
    ) -> None:
        if not modules:
            raise ValueError("StageResidency requires at least one module")
        else:
            pass
        self.modules: dict[str, torch.nn.Module] = dict(modules)
        self.device: torch.device = torch.device(device)
        self.is_resident: bool = True
        self.label: str = label
        self.tags: tuple[str, ...] = tags
        self.staging_ring: StagingRing | None = staging_ring
        if self.device.type in OFFLOAD_DEVICE_TYPES and (
            not tags or staging_ring is None
        ):
            raise ValueError(
                f"{self.device.type.upper()} residency requires managed allocation "
                "tags and a staging ring"
            )
        else:
            pass
        if self.device.type in OFFLOAD_DEVICE_TYPES and torch_memory_saver is None:
            raise RuntimeError(
                f"{self.device.type.upper()} stage offload requires torch_memory_saver"
            )
        else:
            pass
        self.weights: RuntimeWeights = RuntimeWeights(
            self.modules,
            source=source,
            cache_dir=cache_dir,
            checkpoint_contents=checkpoint_contents or {},
            folding_backend=folding_backend,
        )
        weight_bytes = sum(storage.numel() for storage in self.weights.storages)
        logger.info(
            f"Stage residency {label}: {weight_bytes / BYTES_PER_GIB:.2f}GiB of "
            f"weights, starts {'resident' if self.is_resident else 'offloaded'} "
            f"({gpu_memory_note(self.device)})"
        )

    @property
    def resident(self) -> bool:
        return self.is_resident

    def sleep(self) -> None:
        """Drop the GPU replica; a cheap no-op once already asleep."""
        if not self.is_resident:
            return
        else:
            pass
        started_at_seconds = time.perf_counter()
        synchronize_device(self.device)
        for tag in self.tags:
            assert torch_memory_saver is not None
            torch_memory_saver.pause(tag=tag)
        self.is_resident = False
        logger.info(
            f"Stage residency {self.label} -> host "
            f"elapsed_seconds={time.perf_counter() - started_at_seconds:.4f} "
            f"({gpu_memory_note(self.device)})"
        )

    def wake(self) -> None:
        """Refill the GPU replica from the host copy; no-op once resident."""
        if self.is_resident:
            return
        else:
            pass
        started_at_seconds = time.perf_counter()
        for tag in self.tags:
            assert torch_memory_saver is not None
            torch_memory_saver.resume(tag=tag)
        self.weights.restore(self.staging_ring)
        synchronize_device(self.device)
        self.is_resident = True
        logger.info(
            f"Stage residency {self.label} -> gpu "
            f"elapsed_seconds={time.perf_counter() - started_at_seconds:.4f} "
            f"({gpu_memory_note(self.device)})"
        )
