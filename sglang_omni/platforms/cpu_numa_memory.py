# SPDX-License-Identifier: Apache-2.0
"""Memory accounting of a CPU worker over the NUMA nodes it is bound to, and the env the launcher sizes it with."""

from __future__ import annotations

import os
from collections.abc import Mapping

NODE_SHARE_ENV = "SGLANG_OMNI_CPU_NODE_MEM_SHARE"
KV_WORKER_COUNT_ENV = "SGLANG_OMNI_CPU_KV_WORKER_COUNT"
MEM_FRACTION_STATIC_SET_ENV = "SGLANG_OMNI_CPU_MEM_FRACTION_STATIC_SET"


def read_node_meminfo_kibibytes(node: int) -> dict[str, int] | None:
    """Fields of /sys/devices/system/node/node<N>/meminfo in kibibytes."""
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as meminfo_file:
            lines = meminfo_file.read().splitlines()
    except OSError:
        return None
    fields_kibibytes: dict[str, int] = {}
    for line in lines:
        parts = line.split()
        # "Node 0 MemTotal:   123 kB"
        if len(parts) == 5 and parts[4] == "kB":
            fields_kibibytes[parts[2].rstrip(":")] = int(parts[3])
        else:
            pass
    return fields_kibibytes


def bound_node_total_bytes(nodes: list[int]) -> int | None:
    """Total memory of the nodes, the CPU counterpart of a GPU's total memory; None when a node cannot be read."""
    total_kibibytes = 0
    for node in nodes:
        meminfo = read_node_meminfo_kibibytes(node)
        if meminfo is None or "MemTotal" not in meminfo:
            return None
        else:
            pass
        total_kibibytes += meminfo["MemTotal"]
    return total_kibibytes * 1024 if total_kibibytes else None


def bound_node_free_bytes(nodes: list[int]) -> int | None:
    """Memory the nodes can still hand out: MemFree plus inactive file cache, which the kernel reclaims on demand; None when a node cannot be read."""
    free_kibibytes = 0
    for node in nodes:
        meminfo = read_node_meminfo_kibibytes(node)
        if meminfo is None or "MemFree" not in meminfo:
            return None
        else:
            pass
        free_kibibytes += meminfo["MemFree"] + meminfo.get("Inactive(file)", 0)
    return free_kibibytes * 1024


def process_node_bytes(nodes: list[int]) -> int:
    """Bytes this process holds on the nodes, from numa_maps; falls back to its RSS."""
    node_prefixes = tuple(f"N{node}=" for node in nodes)
    default_page_kibibytes = os.sysconf("SC_PAGE_SIZE") // 1024
    total_kibibytes = 0
    try:
        with open("/proc/self/numa_maps") as numa_maps_file:
            for line in numa_maps_file:
                fields = line.split()
                page_kibibytes = next(
                    (
                        int(field.partition("=")[2])
                        for field in fields
                        if field.startswith("kernelpagesize_kB=")
                    ),
                    default_page_kibibytes,
                )
                total_kibibytes += page_kibibytes * sum(
                    int(field.partition("=")[2])
                    for field in fields
                    if field.startswith(node_prefixes)
                )
        return total_kibibytes * 1024
    except (OSError, ValueError):
        pass
    return process_resident_bytes()


def process_resident_bytes() -> int:
    """Resident memory of this process, from /proc/self/status."""
    with open("/proc/self/status") as status_file:
        for line in status_file:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
            else:
                pass
    return 0


def node_memory_share(env: Mapping[str, str] | None = None) -> float:
    """Share of the bound nodes' memory this process may use, 1 / the KV workers pinned to its node; 1 when the launcher did not set it."""
    raw = (env if env is not None else os.environ).get(NODE_SHARE_ENV)
    if raw is None:
        return 1.0
    else:
        pass
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{NODE_SHARE_ENV} must be a number, got {raw!r}") from exc
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{NODE_SHARE_ENV} must be in (0, 1], got {raw!r}")
    else:
        pass
    return value
