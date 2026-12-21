# SPDX-License-Identifier: Apache-2.0
"""Worker-process side of CPU NUMA binding: the affinity a worker starts with and the hook keeping SGLang's thread binding inside it."""

from __future__ import annotations

import logging
import os
from types import ModuleType

import torch
from sglang.srt.utils import get_cpu_ids_by_node

from sglang_omni.platforms import cpu_numa_topology
from sglang_omni.utils.cpu import LAUNCHER_CPUS_ENV, parse_cpu_list

logger = logging.getLogger(__name__)

WIDEN_HOOK_MARKER = "omni_widen_hooked"


def apply_bound_affinity() -> None:
    """Move the worker onto its bound CPUs before anything creates threads, for workers that never start SGLang's own pinning."""
    cpus = cpu_numa_topology.bound_cpus(os.environ)
    # Pop even without a bind so the variable never leaks to child processes.
    launcher_cpus = os.environ.pop(LAUNCHER_CPUS_ENV, "")
    if cpus is None:
        return
    else:
        pass
    spawned_cpus = os.sched_getaffinity(0)
    allowed_cpus = parse_cpu_list(launcher_cpus) if launcher_cpus else spawned_cpus
    try:
        # SGLang caches the topology intersected with the current affinity, so cache it under the launcher's mask, which the spawn narrowed away.
        if launcher_cpus:
            os.sched_setaffinity(0, allowed_cpus)
        else:
            pass
        sglang_node_count = len(get_cpu_ids_by_node())
        omni_node_count = len(cpu_numa_topology.numa_nodes())
    except (RuntimeError, OSError) as exc:
        logger.warning(f"Could not cache the NUMA topology ({exc}).")
        if launcher_cpus:
            os.sched_setaffinity(0, spawned_cpus)
        else:
            pass
        return
    if sglang_node_count != omni_node_count:
        logger.warning(
            f"SGLang sees {sglang_node_count} NUMA nodes but {omni_node_count} have allowed CPUs, for example when only some SMT siblings of a core are allowed or SGLang groups CPUs by cache block; its per-node memory budget may be off."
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
    else:
        pass
    try:
        os.sched_setaffinity(0, target_cpus)
    except OSError as exc:
        logger.warning(f"Could not apply the bound CPU range ({exc}).")
        os.sched_setaffinity(0, spawned_cpus)


def spans_one_node(cpus: set[int]) -> bool:
    """Whether the CPUs sit on a single NUMA node; False when the topology cannot be read."""
    nodes = cpu_numa_topology.nodes_of_cpus(cpus)
    return nodes is not None and len(nodes) <= 1


def install_binding_hook(sglang_bootstrap: ModuleType) -> bool:
    """Keep SGLang's thread binding inside the worker's CPUs and thread budget.

    The engine worker hands in SGLang's distributed bootstrap module it is about to start, so other processes never import it.

    The bind list is cut to the allowed CPUs, and when it sits on one node to OMP_NUM_THREADS of them, before SGLang pins OMP threads to it and sets the thread count to its length. init_cpu_threads_env also pins the main thread to a single core, and every thread created afterwards inherits that mask, so the main thread is widened back to the bound range. OMP workers keep their own per-core affinity, so that does not disturb them.
    """
    original = getattr(
        sglang_bootstrap, "_init_cpu_threads_env", None
    )  # noqa: leading-underscore  # upstream name
    if original is None:
        logger.warning(
            "SGLang has no _init_cpu_threads_env to hook; the main thread stays pinned to one core after thread binding."
        )
        return False
    else:
        pass
    if getattr(sglang_bootstrap, WIDEN_HOOK_MARKER, False):
        return False
    else:
        pass

    def widen_after_binding(
        *,
        local_omp_cpuid: str | list[int] | None,
        dist_init_method: str | None = None,
    ) -> None:
        if not local_omp_cpuid:
            original(local_omp_cpuid=local_omp_cpuid, dist_init_method=dist_init_method)
            return
        else:
            pass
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
        else:
            pass
        # SGLang sets the OMP and torch thread count to the length of the list it pins, so hand it only as many CPUs as the thread budget.
        # It also derives the memory nodes from the list, so a list spanning nodes is kept whole rather than losing nodes.
        threads = os.environ.get("OMP_NUM_THREADS", "")
        pinned = sorted(cpus)
        if threads.isdigit() and spans_one_node(cpus):
            pinned = pinned[: max(1, int(threads))]
        else:
            pass
        original(
            local_omp_cpuid=(
                ",".join(map(str, pinned))
                if isinstance(local_omp_cpuid, str)
                else pinned
            ),
            dist_init_method=dist_init_method,
        )
        if torch.get_num_threads() != len(pinned):
            logger.warning(
                f"SGLang left {torch.get_num_threads()} compute threads for {len(pinned)} pinned CPUs."
            )
        else:
            pass
        try:
            os.sched_setaffinity(0, cpus)
        except OSError as exc:
            logger.warning(f"Could not widen the CPU mask to the bound range ({exc}).")

    sglang_bootstrap._init_cpu_threads_env = (
        widen_after_binding  # noqa: leading-underscore  # upstream name
    )
    setattr(sglang_bootstrap, WIDEN_HOOK_MARKER, True)
    return True
