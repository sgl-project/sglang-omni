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

from sglang.srt.utils import get_cpu_ids_by_node

from sglang_omni.config.schema import parse_replica_instance_name
from sglang_omni.platforms.cpu_numa_memory import KV_WORKER_COUNT_ENV, NODE_SHARE_ENV
from sglang_omni.utils.cpu import parse_cpu_list

logger = logging.getLogger(__name__)

THREADS_BIND_ENV = "SGLANG_CPU_OMP_THREADS_BIND"
EFFECTIVE_THREADS_BIND_ENV = "SGLANG_OMNI_CPU_EFFECTIVE_THREADS_BIND"
NUMA_MAP_ENV = "SGLANG_OMNI_CPU_NUMA_MAP"
# Set in a stage's env by sgl-omni serve when the command line gives the stage a gpu, which names NUMA nodes on CPU.
STAGE_NODES_ENV = "SGLANG_OMNI_CPU_STAGE_NODES"


class NumaPlacementConflict(ValueError):
    """Two stages in one process were asked for different NUMA nodes."""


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


def nodes_of_cpus(cpus: set[int]) -> set[int] | None:
    """NUMA nodes any of the CPUs sit on, SMT siblings included; None with a warning when lscpu cannot be read."""
    try:
        return {node for cpu, _, _, node in read_lscpu() if cpu in cpus}
    except RuntimeError as exc:
        logger.warning(
            f"Could not read the NUMA topology ({exc}); the nodes of the bound CPUs are unknown."
        )
        return None


def read_numa_nodes(consequence: str) -> dict[int, str] | None:
    """The NUMA topology, or None with a warning naming what is skipped when lscpu cannot be read."""
    try:
        return numa_nodes()
    except (RuntimeError, OSError) as exc:
        logger.warning(f"Could not read the NUMA topology ({exc}); {consequence}.")
        return None


def logical_stage_name(stage_name: str) -> str:
    """The stage a replica instance such as talker@r0 belongs to."""
    return parse_replica_instance_name(stage_name)[0]


class NumaPlacementPlan:
    """NUMA nodes of one launch's worker processes. Every process is planned before any spawns, so the node counts its memory env reads are final."""

    def __init__(
        self,
        *,
        kv_process_names: frozenset[str] = frozenset(),
        stage_nodes: Mapping[str, tuple[int, ...]] | None = None,
        process_cpu_affinities: Mapping[str, frozenset[int] | None] | None = None,
    ) -> None:
        self.kv_process_names = kv_process_names
        self.stage_nodes = dict(stage_nodes or {})
        self.process_cpu_affinities = dict(process_cpu_affinities or {})
        self.nodes_by_process_name: dict[str, list[int]] = {}
        self.node_usage: Counter[int] = Counter()
        self.tp_group_nodes: dict[str, list[int]] = {}
        self.mapped_nodes: set[int] = set()
        # Processes whose bind list the user set, which the plan never splits.
        self.explicit_process_names: set[str] = set()
        self.lock = threading.Lock()

    def effective_numa_map(self, env: Mapping[str, str]) -> dict[str, tuple[int, ...]]:
        """The NUMA map of one worker: the nodes its env names for a stage win over the command line's device ids."""
        return {
            **self.stage_nodes,
            **parse_numa_map(env.get(NUMA_MAP_ENV)),
        }

    def assign_node(
        self,
        process_name: str,
        stage_names: list[str],
        tp_size: int,
        tp_rank: int,
        env_map: Mapping[str, tuple[int, ...]],
        topology: Mapping[int, str],
    ) -> int:
        """Pick and record the node of one process; the caller holds the lock.

        *env_map* is the NUMA map the worker's env sets, which wins over the command line's device ids.
        """
        node_ids = sorted(topology)
        user_map = {**self.stage_nodes, **env_map}
        group = ",".join(stage_names)
        # Planning reserves the nodes each stage resolves to; a command-line node another stage's env overrides is not one.
        reserved = self.mapped_nodes | {
            node for nodes in env_map.values() for node in nodes
        }
        free_nodes = [n for n in node_ids if n not in reserved] or node_ids
        by_load = sorted(free_nodes, key=lambda n: (self.node_usage[n], n))
        requested: dict[str, int] = {}
        # Errors name the knob the entry came from, which a user may never have set as the map.
        sources: dict[str, str] = {}
        for name in stage_names:
            # A replica instance such as talker@r0 takes its own entry, else its logical stage's.
            logical_name = logical_stage_name(name)
            nodes = user_map.get(name) or user_map.get(logical_name)
            if nodes is None:
                continue
            else:
                pass
            sources[name] = (
                NUMA_MAP_ENV
                if name in env_map or logical_name in env_map
                else f"--{logical_name}.gpu"
            )
            if len(nodes) not in (1, tp_size):
                raise ValueError(
                    f"{sources[name]} lists {len(nodes)} nodes for stage {name!r}, which has tp_size {tp_size}."
                )
            else:
                pass
            requested[name] = nodes[tp_rank] if len(nodes) > 1 else nodes[0]

        if not requested and tp_size > 1:
            planned = self.tp_group_nodes.get(group)
            if planned is None:
                planned = sorted(
                    by_load[rank % len(by_load)] for rank in range(tp_size)
                )
                self.tp_group_nodes[group] = planned
                if any(self.node_usage[node] for node in planned):
                    logger.warning(
                        f"Tensor-parallel ranks of {group} share NUMA nodes with other worker processes; spread them with {NUMA_MAP_ENV}."
                    )
                else:
                    pass
                self.node_usage.update(planned)
            else:
                pass
            node = planned[tp_rank]
        else:
            for name, requested_node in requested.items():
                if requested_node not in topology:
                    raise ValueError(
                        f"{sources[name]} asks for node {requested_node} for stage {name!r}, but "
                        f"this host has NUMA node(s) {node_ids} with CPUs."
                    )
                else:
                    pass
            if len(set(requested.values())) > 1:
                raise NumaPlacementConflict(
                    "The NUMA placement asks to split one process across NUMA nodes: "
                    + ", ".join(
                        f"{name}->node {node} ({sources[name]})"
                        for name, node in sorted(requested.items())
                    )
                    + ". Stages sharing a process share its binding."
                )
            else:
                pass
            node = next(iter(requested.values())) if requested else by_load[0]
            self.warn_kv_workers_sharing(process_name, node)
            self.node_usage[node] += 1
        self.nodes_by_process_name[process_name] = [node]
        return node

    def warn_kv_workers_sharing(self, process_name: str, node: int) -> None:
        """Warn when a KV worker joins another on *node*; light workers are not pinned per core, so they are no concern. The caller holds the lock."""
        if process_name not in self.kv_process_names:
            return
        else:
            pass
        peers = sorted(
            name
            for name, nodes in self.nodes_by_process_name.items()
            if name in self.kv_process_names and node in nodes
        )
        splitting = [name for name in peers if name not in self.explicit_process_names]
        overlapping = [name for name in peers if name in self.explicit_process_names]
        if splitting:
            logger.warning(
                f"KV worker {process_name} shares NUMA node {node} with KV worker(s) {', '.join(splitting)}; "
                f"their engines split its cores. Spread them with {NUMA_MAP_ENV}."
            )
        else:
            pass
        if overlapping:
            logger.warning(
                f"KV worker {process_name} shares NUMA node {node} with {', '.join(overlapping)}, whose own "
                f"{THREADS_BIND_ENV} may pin the same cores. Spread them with {NUMA_MAP_ENV}."
            )
        else:
            pass

    def reserve_mapped_nodes(
        self, env: Mapping[str, str], stage_names: Sequence[str]
    ) -> None:
        """Keep the nodes one worker's own stages are mapped to away from the automatic placement of the others; a worker with its own bind list ignores the map."""
        if env.get(THREADS_BIND_ENV):
            return
        else:
            pass
        numa_map = self.effective_numa_map(env)
        nodes = {
            node
            for name in stage_names
            for node in (
                numa_map.get(name) or numa_map.get(logical_stage_name(name)) or ()
            )
        }
        with self.lock:
            self.mapped_nodes.update(nodes)

    def effective_bind_env(
        self, process_name: str, env: Mapping[str, str]
    ) -> dict[str, str]:
        """Resolve SGLang's default engine binding without overriding the user's setting."""
        if (
            env.get(THREADS_BIND_ENV) != "all"
            or process_name not in self.kv_process_names
        ):
            return {}
        else:
            pass
        try:
            cpu_ids_by_node = get_cpu_ids_by_node()
        except (OSError, RuntimeError) as exc:
            logger.warning(f"Could not resolve SGLang's default CPU binding: {exc}")
            return {}
        process_affinity = self.process_cpu_affinities.get(process_name)
        allowed_cpus = (
            process_affinity & os.sched_getaffinity(0) if process_affinity else None
        )
        if allowed_cpus:
            cpu_ids_by_node = [
                ",".join(map(str, sorted(cpus)))
                for group in cpu_ids_by_node
                if (cpus := parse_cpu_list(group) & allowed_cpus)
            ]
        else:
            pass
        return (
            {EFFECTIVE_THREADS_BIND_ENV: cpu_ids_by_node[0]} if cpu_ids_by_node else {}
        )

    def claim_explicit_nodes(self, process_name: str, env: Mapping[str, str]) -> None:
        """Count the nodes a user-set bind list binds memory to, so auto placement does not stack other workers on them."""
        covered = bound_nodes({**env, **self.effective_bind_env(process_name, env)})
        if not covered:
            return
        else:
            pass
        with self.lock:
            if process_name not in self.nodes_by_process_name:
                self.node_usage.update(covered)
                self.nodes_by_process_name[process_name] = covered
                self.explicit_process_names.add(process_name)
            else:
                pass

    def threads_bind_env(
        self,
        *,
        process_name: str,
        stage_names: list[str],
        tp_size: int = 1,
        tp_rank: int = 0,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Return the SGLANG_CPU_OMP_THREADS_BIND override and memory env of one process.

        CPU engines always hand SGLang gpu_id 0, so a single entry is enough. Each tp rank is its own process and gets its own node.
        """
        source_env = env if env is not None else os.environ
        topology = read_numa_nodes(f"leaving {THREADS_BIND_ENV} unset")
        if not topology:
            return self.kv_worker_count_env()
        else:
            pass
        if source_env.get(THREADS_BIND_ENV):
            effective_env = self.effective_bind_env(process_name, source_env)
            resolved_env = {**source_env, **effective_env}
            self.claim_explicit_nodes(process_name, resolved_env)
            nodes = bound_nodes(resolved_env)
            return {
                **effective_env,
                **(
                    self.memory_share_env(process_name, nodes)
                    if nodes
                    else self.kv_worker_count_env()
                ),
            }
        else:
            pass

        env_map = parse_numa_map(source_env.get(NUMA_MAP_ENV))
        with self.lock:
            nodes = self.nodes_by_process_name.get(process_name)
            node = (
                nodes[0]
                if nodes is not None
                else self.assign_node(
                    process_name, stage_names, tp_size, tp_rank, env_map, topology
                )
            )
        logger.info(
            f"Binding CPU process {process_name} (stages: {', '.join(stage_names) or '<none>'}) "
            f"to NUMA node {node} (of {len(topology)} with CPUs)."
        )
        return {
            THREADS_BIND_ENV: self.node_cpus_of(process_name, node, topology[node]),
            **self.memory_share_env(process_name, [node]),
        }

    def node_cpus_of(self, process_name: str, node: int, node_cpus: str) -> str:
        """The CPUs of *node* a process binds to.

        KV workers placed on one node split its cores, so their engines never pin the same ones; any other process keeps the whole node.
        """
        with self.lock:
            kv_on_node = sorted(
                name
                for name, nodes in self.nodes_by_process_name.items()
                if name in self.kv_process_names
                and name not in self.explicit_process_names
                and node in nodes
            )
        if process_name not in kv_on_node or len(kv_on_node) == 1:
            return node_cpus
        else:
            pass
        cpus = sorted(parse_cpu_list(node_cpus))
        index, count = kv_on_node.index(process_name), len(kv_on_node)
        share = cpus[index * len(cpus) // count : (index + 1) * len(cpus) // count]
        return ",".join(map(str, share or [cpus[index % len(cpus)]]))

    def reserved_threads(self, process_name: str) -> int | None:
        """Cores a placed KV worker's engine owns on its node; None for any other process."""
        nodes = self.nodes_by_process_name.get(process_name)
        if (
            not nodes
            or process_name not in self.kv_process_names
            or process_name in self.explicit_process_names
        ):
            return None
        else:
            pass
        topology = read_numa_nodes("keeping the host-wide thread share")
        if not topology or nodes[0] not in topology:
            return None
        else:
            return len(
                parse_cpu_list(
                    self.node_cpus_of(process_name, nodes[0], topology[nodes[0]])
                )
            )

    def kv_worker_count_env(self) -> dict[str, str]:
        """The KV-worker count alone, for a process left unbound: a container limit is still shared by every KV worker."""
        if self.kv_process_names:
            return {KV_WORKER_COUNT_ENV: str(len(self.kv_process_names))}
        else:
            return {}

    def memory_share_env(
        self, process_name: str, nodes: Sequence[int]
    ) -> dict[str, str]:
        """The node share and KV-worker count of a process bound to *nodes*.

        Only KV workers size a pool against the node, so the share is 1 / the KV workers on its most crowded node; every process counts when none is marked.
        """
        with self.lock:
            sizing_processes = [
                name
                for name in self.nodes_by_process_name
                if not self.kv_process_names or name in self.kv_process_names
            ]
            processes_on_node = max(
                max(
                    sum(
                        node in self.nodes_by_process_name[name]
                        for name in sizing_processes
                    )
                    for node in nodes
                ),
                1,
            )
        return {
            NODE_SHARE_ENV: f"{(1_000_000 // processes_on_node) / 1_000_000:.6f}",
            KV_WORKER_COUNT_ENV: str(
                len(self.kv_process_names) or len(sizing_processes)
            ),
        }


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


def bound_nodes(env: Mapping[str, str] | None = None) -> list[int] | None:
    """Node range this process may allocate from; None when it is unbound or the topology cannot be read.

    SGLang's init_cpu_threads_env strictly binds memory to every node between the nodes of the first and the last bound CPU, whichever has the lower id.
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
    try:
        node_of_cpu = {cpu: node for cpu, _, _, node in read_lscpu()}
    except (RuntimeError, OSError) as exc:
        logger.warning(f"Could not read the NUMA topology ({exc}).")
        return None
    # The topology lists the CPUs the launcher may use, so bind entries outside it are skipped.
    visible_cpus = cpus & node_of_cpu.keys()
    if not visible_cpus:
        return None
    else:
        pass
    first_node = node_of_cpu[min(visible_cpus)]
    last_node = node_of_cpu[max(visible_cpus)]
    return list(range(min(first_node, last_node), max(first_node, last_node) + 1))


def node_core_count() -> int | None:
    """Cores of the smallest NUMA node, the most one bound process or one tp rank runs OMP threads on."""
    topology = read_numa_nodes("no per-node thread limit")
    if not topology:
        return None
    else:
        pass
    return min(len(parse_cpu_list(ids)) for ids in topology.values()) or None
