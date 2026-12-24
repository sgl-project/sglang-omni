# SPDX-License-Identifier: Apache-2.0
"""CPU NUMA topology, binding, and node-map parsing."""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Mapping

from sglang_omni.utils.cpu import parse_cpu_list

logger = logging.getLogger(__name__)

THREADS_BIND_ENV = "SGLANG_CPU_OMP_THREADS_BIND"
EFFECTIVE_THREADS_BIND_ENV = "SGLANG_OMNI_CPU_EFFECTIVE_THREADS_BIND"
NUMA_MAP_ENV = "SGLANG_OMNI_CPU_NUMA_MAP"


def parse_numa_map(raw: str | None) -> dict[str, tuple[int, ...]]:
    """Parse "thinker=0+1,talker=2" into {"thinker": (0, 1), "talker": (2,)}, one node per tp rank."""
    mapping: dict[str, tuple[int, ...]] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        else:
            pass
        name, separator, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name or not value:
            raise ValueError(
                f"{NUMA_MAP_ENV} entries must look like '<stage>=<node>' or '<stage>=<node>+<node>', got {item!r}"
            )
        else:
            pass
        mapping[name] = parse_node_list(NUMA_MAP_ENV, name, value)
    return mapping


def parse_node_list(source: str, stage_name: str, value: str) -> tuple[int, ...]:
    """Parse "0+1" into (0, 1), one node per tp rank."""
    try:
        nodes = tuple(int(part) for part in value.split("+"))
    except ValueError as exc:
        raise ValueError(
            f"{source} nodes for stage {stage_name!r} must be integers joined by '+', got {value!r}"
        ) from exc
    if min(nodes) < 0:
        raise ValueError(
            f"{source} nodes for stage {stage_name!r} must be >= 0, got {value!r}"
        )
    else:
        pass
    return nodes


def read_lscpu() -> list[tuple[int, int, int, int]]:
    """Allowed CPUs as (cpu, core, socket, node), the node being the NODE column lscpu reports."""
    try:
        output = subprocess.check_output(
            ["lscpu", "-p=CPU,Core,Socket,Node"], text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not run lscpu: {exc}") from exc
    allowed = os.sched_getaffinity(0)
    rows = []
    for line in output.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        else:
            pass
        parts = line.split(",")
        try:
            cpu, core, socket = (int(part) for part in parts[:3])
        except ValueError as exc:
            raise RuntimeError(f"Unexpected lscpu line {line!r}") from exc
        # lscpu leaves the node empty on hosts without NUMA information.
        node = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
        # Only allowed CPUs are kept, so a core whose first thread is not allowed still counts through its other sibling.
        if cpu in allowed:
            rows.append((cpu, core, socket, node))
        else:
            pass
    return rows


def numa_nodes() -> dict[int, str]:
    """Physical-core CPU lists of the NUMA nodes that have allowed CPUs, keyed by the node id lscpu reports, which need not be contiguous.

    SGLang's own helper keys by cache block on hosts with more L3 blocks than nodes, so the NODE column is read directly.
    """
    first_cpu_of_core: dict[tuple[int, int, int], int] = {}
    for cpu, core, socket, node in read_lscpu():
        first_cpu_of_core.setdefault((node, socket, core), cpu)
    by_node: dict[int, set[int]] = {}
    for (node, _, _), cpu in first_cpu_of_core.items():
        by_node.setdefault(node, set()).add(cpu)
    return {
        node: ",".join(map(str, sorted(cpus))) for node, cpus in sorted(by_node.items())
    }


def read_numa_nodes(consequence: str) -> dict[int, str] | None:
    """The NUMA topology, or None with a warning naming what is skipped when lscpu cannot be read."""
    try:
        return numa_nodes()
    except (RuntimeError, OSError) as exc:
        logger.warning(f"Could not read the NUMA topology ({exc}); {consequence}.")
        return None


def bound_cpus(env: Mapping[str, str]) -> set[int] | None:
    """CPUs SGLang binds a worker to, its first bind entry, since CPU engines always run with gpu_id 0."""
    raw = env.get(THREADS_BIND_ENV, "").strip()
    if not raw or raw == "all":
        return None
    else:
        pass
    try:
        cpus = parse_cpu_list(raw.split("|")[0])
    except ValueError:
        return None
    return cpus or None


def allowed_memory_nodes() -> set[int] | None:
    """Return the kernel's memory cpuset, independent of CPU affinity."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("Mems_allowed_list:"):
                    return parse_cpu_list(line.partition(":")[2])
                else:
                    pass
    except (OSError, ValueError) as exc:
        logger.warning(f"Could not read Mems_allowed_list: {exc}")
    return None


def binding_range(env: Mapping[str, str] | None = None) -> list[int] | None:
    """Node range implied by the CPU binding, before applying the memory cpuset.

    SGLang binds an inclusive node range, which may contain memory-only nodes but also gaps in the node IDs.
    """
    source_env = env if env is not None else os.environ
    cpus = (
        bound_cpus({THREADS_BIND_ENV: source_env.get(EFFECTIVE_THREADS_BIND_ENV, "")})
        if source_env.get(THREADS_BIND_ENV) == "all"
        else bound_cpus(source_env)
    )
    if not cpus:
        return None
    else:
        pass
    return cpu_binding_nodes(cpus)[1]


def cpu_binding_nodes(cpus: set[int]) -> tuple[set[int], list[int] | None]:
    """Return the CPUs' nodes and the inclusive range used by native membind."""
    try:
        node_of_cpu = {cpu: node for cpu, _, _, node in read_lscpu()}
    except (RuntimeError, OSError) as exc:
        logger.warning(f"Could not read the NUMA topology ({exc}).")
        return set(), None
    # The topology lists the CPUs the launcher may use, so bind entries outside it are skipped.
    visible_cpus = cpus & node_of_cpu.keys()
    if not visible_cpus:
        return set(), None
    else:
        pass
    first_node = node_of_cpu[min(visible_cpus)]
    last_node = node_of_cpu[max(visible_cpus)]
    nodes = range(min(first_node, last_node), max(first_node, last_node) + 1)
    existing = [
        node for node in nodes if os.path.isdir(f"/sys/devices/system/node/node{node}")
    ]
    return {node_of_cpu[cpu] for cpu in visible_cpus}, existing or None


def bound_nodes(env: Mapping[str, str] | None = None) -> list[int] | None:
    """Allowed memory nodes used for a worker with a known CPU binding."""
    nodes = binding_range(env)
    if not nodes:
        return None
    else:
        pass
    allowed = allowed_memory_nodes()
    return sorted(allowed) if allowed else nodes


def node_core_count() -> int | None:
    """Cores of the smallest NUMA node, the most one bound process or one tp rank runs OMP threads on."""
    topology = read_numa_nodes("no per-node thread limit")
    if not topology:
        return None
    else:
        pass
    return min(len(parse_cpu_list(ids)) for ids in topology.values()) or None
