# SPDX-License-Identifier: Apache-2.0
"""NUMA placement for CPU stage worker processes.

CPU has no device index to place a stage with, so placement is the thread binding SGLang derives from SGLANG_CPU_OMP_THREADS_BIND. The binding unit is the OS process: stages sharing a process share its node, and a request that would split one process across nodes is rejected.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections import Counter
from collections.abc import Mapping, Sequence

import sglang.srt.distributed.bootstrap as sglang_bootstrap
import torch
from sglang.srt.utils import get_cpu_ids_by_node

from sglang_omni.config.schema import parse_replica_instance_name
from sglang_omni.utils.cpu import LAUNCHER_CPUS_ENV, parse_cpu_list

logger = logging.getLogger(__name__)

THREADS_BIND_ENV = "SGLANG_CPU_OMP_THREADS_BIND"
NUMA_MAP_ENV = "SGLANG_OMNI_CPU_NUMA_MAP"
NODE_SHARE_ENV = "SGLANG_OMNI_CPU_NODE_MEM_SHARE"
KV_WORKER_COUNT_ENV = "SGLANG_OMNI_CPU_KV_WORKER_COUNT"
WIDEN_HOOK_MARKER = "omni_widen_hooked"

node_by_process_name: dict[str, int] = {}
node_usage: Counter[int] = Counter()
tp_group_nodes: dict[str, list[int]] = {}
mapped_nodes: set[int] = set()
kv_process_names: set[str] = set()
stage_gpu_nodes: dict[str, tuple[int, ...]] = {}
node_assignment_lock = threading.Lock()


class NumaPlacementConflict(ValueError):
    """Two stages in one process were asked for different NUMA nodes."""


def parse_numa_map(raw: str | None) -> dict[str, tuple[int, ...]]:
    """Parse "thinker=0+1,talker=2" into {"thinker": (0, 1), "talker": (2,)}, one node per tp rank."""
    mapping: dict[str, tuple[int, ...]] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, separator, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name or not value:
            raise ValueError(
                f"{NUMA_MAP_ENV} entries must look like '<stage>=<node>' or '<stage>=<node>+<node>', got {item!r}"
            )
        try:
            nodes = tuple(int(part) for part in value.split("+"))
        except ValueError as exc:
            raise ValueError(
                f"{NUMA_MAP_ENV} nodes for stage {name!r} must be integers joined by '+', got {value!r}"
            ) from exc
        if min(nodes) < 0:
            raise ValueError(
                f"{NUMA_MAP_ENV} nodes for stage {name!r} must be >= 0, got {value!r}"
            )
        mapping[name] = nodes
    return mapping


def set_stage_gpu_nodes(stage_gpus: Mapping[str, int | Sequence[int]]) -> None:
    """Take the device ids the command line gives stages as their NUMA nodes, beneath any NUMA map a worker's env sets."""
    stage_gpu_nodes.clear()
    for name, gpus in stage_gpus.items():
        stage_gpu_nodes[name] = (gpus,) if isinstance(gpus, int) else tuple(gpus)


def effective_numa_map(env: Mapping[str, str]) -> dict[str, tuple[int, ...]]:
    """The NUMA map of one worker: the nodes its env names for a stage win over the command line's device ids."""
    return {**stage_gpu_nodes, **parse_numa_map(env.get(NUMA_MAP_ENV))}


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


def nodes_of_cpus(cpus: set[int]) -> set[int] | None:
    """NUMA nodes any of the CPUs sit on, SMT siblings included; None with a warning when lscpu cannot be read."""
    try:
        return {node for cpu, _, _, node in read_lscpu() if cpu in cpus}
    except RuntimeError as exc:
        logger.warning(
            "Could not read the NUMA topology (%s); the nodes of the bound CPUs are unknown.",
            exc,
        )
        return None


def read_numa_nodes(consequence: str) -> dict[int, str] | None:
    """The NUMA topology, or None with a warning naming what is skipped when lscpu cannot be read."""
    try:
        return numa_nodes()
    except (RuntimeError, OSError) as exc:
        logger.warning("Could not read the NUMA topology (%s); %s.", exc, consequence)
        return None


def reset_assignment() -> None:
    """Forget recorded placements, for tests and for a changed topology or map."""
    with node_assignment_lock:
        node_by_process_name.clear()
        node_usage.clear()
        tp_group_nodes.clear()
        mapped_nodes.clear()
        kv_process_names.clear()


def assign_node(
    process_name: str,
    stage_names: list[str],
    tp_size: int,
    tp_rank: int,
    user_map: Mapping[str, tuple[int, ...]],
    topology: Mapping[int, str],
) -> int:
    """Pick and record the node of one process; the caller holds node_assignment_lock."""
    node_ids = sorted(topology)
    group = ",".join(stage_names)
    reserved = mapped_nodes | {node for nodes in user_map.values() for node in nodes}
    free_nodes = [n for n in node_ids if n not in reserved] or node_ids
    by_load = sorted(free_nodes, key=lambda n: (node_usage[n], n))
    requested: dict[str, int] = {}
    for name in stage_names:
        # A replica instance such as talker@r0 takes its own entry, else its logical stage's.
        nodes = user_map.get(name) or user_map.get(parse_replica_instance_name(name)[0])
        if nodes is None:
            continue
        if len(nodes) not in (1, tp_size):
            raise ValueError(
                f"{NUMA_MAP_ENV} lists {len(nodes)} nodes for stage {name!r}, which has tp_size {tp_size}."
            )
        requested[name] = nodes[tp_rank] if len(nodes) > 1 else nodes[0]

    if not requested and tp_size > 1:
        planned = tp_group_nodes.get(group)
        if planned is None:
            planned = sorted(by_load[rank % len(by_load)] for rank in range(tp_size))
            tp_group_nodes[group] = planned
            if any(node_usage[node] for node in planned):
                logger.warning(
                    "Tensor-parallel ranks of %s share NUMA nodes with other worker processes; spread them with %s.",
                    group,
                    NUMA_MAP_ENV,
                )
            node_usage.update(planned)
        node = planned[tp_rank]
    else:
        for name, requested_node in requested.items():
            if requested_node not in topology:
                raise ValueError(
                    f"{NUMA_MAP_ENV} asks for node {requested_node} for stage {name!r}, but "
                    f"this host has NUMA node(s) {node_ids} with CPUs."
                )
        if len(set(requested.values())) > 1:
            raise NumaPlacementConflict(
                f"{NUMA_MAP_ENV} asks to split one process across NUMA nodes: "
                + ", ".join(
                    f"{name}->node {node}" for name, node in sorted(requested.items())
                )
                + ". Stages sharing a process share its binding."
            )
        node = next(iter(requested.values())) if requested else by_load[0]
        if node_usage[node]:
            logger.warning(
                "Process %s shares NUMA node %d with another worker process; "
                "their OMP threads are pinned to the same cores. Spread them with %s.",
                process_name,
                node,
                NUMA_MAP_ENV,
            )
        node_usage[node] += 1
    node_by_process_name[process_name] = node
    return node


def reserve_mapped_nodes(env: Mapping[str, str]) -> None:
    """Keep the nodes one worker's NUMA map names away from the automatic placement of the others; a worker with its own bind list ignores the map."""
    if env.get(THREADS_BIND_ENV):
        return
    nodes = {node for ids in effective_numa_map(env).values() for node in ids}
    with node_assignment_lock:
        mapped_nodes.update(nodes)


def claim_explicit_nodes(process_name: str, env: Mapping[str, str]) -> None:
    """Count the nodes a user-set bind list covers, so auto placement does not stack other workers on them."""
    claimed = bound_cpus(env)
    if not claimed:
        return
    covered = nodes_of_cpus(claimed)
    if covered is None:
        return
    covered = sorted(covered)
    with node_assignment_lock:
        if covered and process_name not in node_by_process_name:
            node_usage.update(covered)
            node_by_process_name[process_name] = covered[0]


def threads_bind_env(
    *,
    process_name: str,
    stage_names: list[str],
    tp_size: int = 1,
    tp_rank: int = 0,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the SGLANG_CPU_OMP_THREADS_BIND override for one process.

    CPU engines always hand SGLang gpu_id 0, so a single entry is enough. Each tp rank is its own process and gets its own node.
    """
    source_env = env if env is not None else os.environ
    topology = read_numa_nodes(f"leaving {THREADS_BIND_ENV} unset")
    if not topology:
        return {}
    if source_env.get(THREADS_BIND_ENV):
        claim_explicit_nodes(process_name, source_env)
        return explicit_bind_memory_env(source_env)

    user_map = effective_numa_map(source_env)
    with node_assignment_lock:
        node = node_by_process_name.get(process_name)
        if node is None:
            node = assign_node(
                process_name,
                stage_names,
                tp_size,
                tp_rank,
                user_map,
                topology,
            )
    logger.info(
        "Binding CPU process %s (stages: %s) to NUMA node %d (of %d with CPUs).",
        process_name,
        ", ".join(stage_names) or "<none>",
        node,
        len(topology),
    )
    return {THREADS_BIND_ENV: topology[node], **memory_share_env([node])}


def memory_share_env(nodes: Sequence[int]) -> dict[str, str]:
    """The node share and KV-worker count of a process bound to *nodes*, all processes when none is marked. Every process is planned before any spawns, so the counts are final."""
    with node_assignment_lock:
        processes_on_node = max(max(node_usage[node] for node in nodes), 1)
        kv_worker_count = len(kv_process_names) or len(node_by_process_name)
    return {
        NODE_SHARE_ENV: f"{1 / processes_on_node:.6f}",
        KV_WORKER_COUNT_ENV: str(kv_worker_count),
    }


def explicit_bind_memory_env(env: Mapping[str, str]) -> dict[str, str]:
    """The memory env of a worker with its own bind list: the bind stays as set, and its share is that of the most crowded node of the range SGLang binds its memory to."""
    nodes = bound_nodes(env)
    return memory_share_env(nodes) if nodes else {}


def bound_cpus(env: Mapping[str, str]) -> set[int] | None:
    """CPUs SGLang binds a worker to, its first bind entry, since CPU engines always run with gpu_id 0."""
    raw = env.get(THREADS_BIND_ENV, "").strip()
    if not raw or raw == "all":
        return None
    try:
        cpus = parse_cpu_list(raw.split("|")[0])
    except ValueError:
        return None
    return cpus or None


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
    return fields_kibibytes


def bound_nodes(env: Mapping[str, str] | None = None) -> list[int] | None:
    """Node range this process may allocate from; None when it is unbound or the topology cannot be read.

    SGLang's init_cpu_threads_env strictly binds memory to every node between the nodes of the first and the last bound CPU, whichever has the lower id.
    """
    cpus = bound_cpus(env if env is not None else os.environ)
    if not cpus:
        return None
    try:
        node_of_cpu = {cpu: node for cpu, _, _, node in read_lscpu()}
    except (RuntimeError, OSError) as exc:
        logger.warning("Could not read the NUMA topology (%s).", exc)
        return None
    # The topology lists the CPUs the launcher may use, so bind entries outside it are skipped.
    visible_cpus = cpus & node_of_cpu.keys()
    if not visible_cpus:
        return None
    first_node = node_of_cpu[min(visible_cpus)]
    last_node = node_of_cpu[max(visible_cpus)]
    return list(range(min(first_node, last_node), max(first_node, last_node) + 1))


def bound_node_total_bytes(nodes: list[int]) -> int | None:
    """Total memory of the nodes, the CPU counterpart of a GPU's total memory; None when a node cannot be read."""
    total_kibibytes = 0
    for node in nodes:
        meminfo = read_node_meminfo_kibibytes(node)
        if meminfo is None or "MemTotal" not in meminfo:
            return None
        total_kibibytes += meminfo["MemTotal"]
    return total_kibibytes * 1024 if total_kibibytes else None


def bound_node_free_bytes(nodes: list[int]) -> int | None:
    """Memory the nodes can still hand out: MemFree plus inactive file cache, which the kernel reclaims on demand; None when a node cannot be read."""
    free_kibibytes = 0
    for node in nodes:
        meminfo = read_node_meminfo_kibibytes(node)
        if meminfo is None or "MemFree" not in meminfo:
            return None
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
    with open("/proc/self/status") as status_file:
        for line in status_file:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def node_memory_share(env: Mapping[str, str] | None = None) -> float:
    """Share of the bound nodes' memory this process may use, 1 / the processes pinned to its node; 1 when the launcher did not set it."""
    raw = (env if env is not None else os.environ).get(NODE_SHARE_ENV)
    if raw is None:
        return 1.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{NODE_SHARE_ENV} must be a number, got {raw!r}") from exc
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{NODE_SHARE_ENV} must be in (0, 1], got {raw!r}")
    return value


def apply_bound_affinity() -> None:
    """Move the worker onto its bound CPUs before anything creates threads, for workers that never start SGLang's own pinning."""
    cpus = bound_cpus(os.environ)
    # Pop even without a bind so the variable never leaks to child processes.
    launcher_cpus = os.environ.pop(LAUNCHER_CPUS_ENV, "")
    if cpus is None:
        return
    spawned_cpus = os.sched_getaffinity(0)
    allowed_cpus = parse_cpu_list(launcher_cpus) if launcher_cpus else spawned_cpus
    try:
        # SGLang caches the topology intersected with the current affinity, so cache it under the launcher's mask, which the spawn narrowed away.
        if launcher_cpus:
            os.sched_setaffinity(0, allowed_cpus)
        sglang_node_count = len(get_cpu_ids_by_node())
        omni_node_count = len(numa_nodes())
    except (RuntimeError, OSError) as exc:
        logger.warning("Could not cache the NUMA topology (%s).", exc)
        if launcher_cpus:
            os.sched_setaffinity(0, spawned_cpus)
        return
    if sglang_node_count != omni_node_count:
        logger.warning(
            "SGLang sees %d NUMA nodes but %d have allowed CPUs, for example when only some SMT siblings of a core are allowed or SGLang groups CPUs by cache block; its per-node memory budget may be off.",
            sglang_node_count,
            omni_node_count,
        )
    else:
        pass
    target_cpus = cpus & allowed_cpus
    if not target_cpus:
        logger.warning(
            "The bound CPUs are outside the launcher's allowed CPUs; keeping the spawned mask."
        )
        os.sched_setaffinity(0, spawned_cpus)
        return
    try:
        os.sched_setaffinity(0, target_cpus)
    except OSError as exc:
        logger.warning("Could not apply the bound CPU range (%s).", exc)
        os.sched_setaffinity(0, spawned_cpus)


def node_core_count() -> int | None:
    """Cores of the smallest NUMA node, the most one bound process or one tp rank runs OMP threads on."""
    topology = read_numa_nodes("no per-node thread limit")
    if not topology:
        return None
    return min(len(parse_cpu_list(ids)) for ids in topology.values()) or None


def spans_one_node(cpus: set[int]) -> bool:
    """Whether the CPUs sit on a single NUMA node; False when the topology cannot be read."""
    nodes = nodes_of_cpus(cpus)
    return nodes is not None and len(nodes) <= 1


def install_binding_hook() -> bool:
    """Keep SGLang's thread binding inside the worker's CPUs and thread budget.

    The bind list is cut to the allowed CPUs, and when it sits on one node to OMP_NUM_THREADS of them, before SGLang pins OMP threads to it and sets the thread count to its length. init_cpu_threads_env also pins the main thread to a single core, and every thread created afterwards inherits that mask, so the main thread is widened back to the bound range. OMP workers keep their own per-core affinity, so that does not disturb them.
    """
    original = getattr(sglang_bootstrap, "_init_cpu_threads_env", None)
    if original is None:
        logger.warning(
            "SGLang has no _init_cpu_threads_env to hook; the main thread stays pinned to one core after thread binding."
        )
        return False
    if getattr(sglang_bootstrap, WIDEN_HOOK_MARKER, False):
        return False

    def widen_after_binding(
        *, local_omp_cpuid: str | list[int] | None, **kwargs
    ) -> None:
        if not local_omp_cpuid:
            original(local_omp_cpuid=local_omp_cpuid, **kwargs)
            return
        allowed_cpus = os.sched_getaffinity(0)
        cpus = (
            parse_cpu_list(local_omp_cpuid)
            if isinstance(local_omp_cpuid, str)
            else set(local_omp_cpuid)
        ) & allowed_cpus
        if not cpus:
            raise RuntimeError(
                f"The bound CPUs {local_omp_cpuid} are outside the CPUs this worker may use ({sorted(allowed_cpus)})."
            )
        # SGLang sets the OMP and torch thread count to the length of the list it pins, so hand it only as many CPUs as the thread budget.
        # It also derives the memory nodes from the list, so a list spanning nodes is kept whole rather than losing nodes.
        threads = os.environ.get("OMP_NUM_THREADS", "")
        pinned = sorted(cpus)
        if threads.isdigit() and spans_one_node(cpus):
            pinned = pinned[: max(1, int(threads))]
        original(
            local_omp_cpuid=(
                ",".join(map(str, pinned))
                if isinstance(local_omp_cpuid, str)
                else pinned
            ),
            **kwargs,
        )
        if torch.get_num_threads() != len(pinned):
            logger.warning(
                "SGLang left %d compute threads for %d pinned CPUs.",
                torch.get_num_threads(),
                len(pinned),
            )
        try:
            os.sched_setaffinity(0, cpus)
        except OSError as exc:
            logger.warning("Could not widen the CPU mask to the bound range (%s).", exc)

    sglang_bootstrap._init_cpu_threads_env = widen_after_binding
    setattr(sglang_bootstrap, WIDEN_HOOK_MARKER, True)
    return True
