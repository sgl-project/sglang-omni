from __future__ import annotations

import copy
import dataclasses
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

import torch
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.graph_memory_usage import (
    replace_graph_memory_usage,
    replace_graph_time_usage,
)
from sglang.srt.model_executor.model_runner import ModelRunner, ModelRunnerOutput
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    build_attention_backends,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    AttentionAndMoeLayers,
)
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_model,
    get_parallel,
    get_schedule,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import get_available_gpu_memory
from torch import nn

from sglang_omni.model_runner.jit_warmup import start_jit_kernel_warmup
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.platforms import cpu_numa_memory, cpu_numa_topology, current_platform
from sglang_omni.scheduling.stage_kv_budget import current_stage_fraction_budget
from sglang_omni.utils.cpu import cgroup_memory_limits_and_usage
from sglang_omni.utils.gpu_memory import (
    ProcessGpuMemoryUnavailableError,
    calculate_stage_budget_available_bytes,
    calculate_stage_load_delta_bytes,
    format_bytes_gib,
    get_gpu_device_info,
    get_process_gpu_memory_bytes,
    is_process_scoped_gpu_memory_required,
    profile_process_gpu_memory_budget,
)

if current_platform.is_cuda():
    from sglang_omni.vendor.flashinfer.norm import keep_norm_kernel_choice
else:
    pass

logger = logging.getLogger(__name__)


class KVBudgetSizer(Protocol):
    """One rank's KV-cache budget in bytes."""

    def __call__(self) -> int: ...


_PREFILL_RUNNER_DISPATCH_LOCK = Lock()
# Stands for "no container limit" in the TP-rank MIN reduction of the container cap.
NO_CONTAINER_CAP_BYTES = torch.iinfo(torch.int64).max
_PREFILL_RUNNER_DISPATCH_DEFAULT: type | None = None


def install_prefill_runner_dispatch() -> None:
    """Let each model runner pick its own prefill graph runner class."""
    global _PREFILL_RUNNER_DISPATCH_DEFAULT
    from sglang.srt.model_executor.model_runner_components import cuda_graph_setup

    with _PREFILL_RUNNER_DISPATCH_LOCK:
        if _PREFILL_RUNNER_DISPATCH_DEFAULT is not None:
            return
        else:
            pass
        default_cls = cuda_graph_setup.PrefillCudaGraphRunner

        def _dispatch_prefill_runner(model_runner):
            select = getattr(model_runner, "prefill_cuda_graph_runner_cls", None)
            runner_cls = select() if select is not None else None
            return (runner_cls or default_cls)(model_runner)

        cuda_graph_setup.PrefillCudaGraphRunner = _dispatch_prefill_runner
        _PREFILL_RUNNER_DISPATCH_DEFAULT = default_cls


def filter_weights_by_prefix(
    weights: Iterator[tuple[str, torch.Tensor]],
    prefix: str | None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Filter weight iterator by prefix, stripping matched prefix from names."""
    if not prefix:
        yield from weights
        return
    else:
        pass
    for name, tensor in weights:
        if name.startswith(prefix):
            yield name[len(prefix) :], tensor
        else:
            pass


def free_gpu_memory_bytes(device: str, gpu_id: int) -> int:
    """Currently free GPU memory in bytes, min-reduced across the world group."""
    world_group = get_parallel().world_group
    free_gib = get_available_gpu_memory(
        device,
        gpu_id,
        distributed=world_group.world_size > 1,
        cpu_group=world_group.cpu_group,
    )
    return int(free_gib * (1 << 30))


def is_serving_stack_import_error(error: ImportError) -> bool:
    """True when the failed import names a module of the serving stack itself."""
    return error.name is not None and error.name.partition(".")[0] in (
        "sglang",
        "sglang_omni",
    )


@dataclass(slots=True, kw_only=True)
class OmniKVCacheConfigurator(KVCacheConfigurator):
    """KV-cache configurator that honors an Omni colocated-stage memory budget.

    super() is deliberately spelled out below: @dataclass(slots=True)
    rebuilds the class object, which leaves the zero-arg super() closure
    cell pointing at the pre-rebuild class.
    """

    total_gpu_memory_fraction: float | None = None
    process_total_gpu_memory_fraction: float | None = None
    kv_cache_bytes: int | None = None
    mem_fraction_static_explicit: bool = False
    # Container cap on the budget SGLang splits between the hybrid state pool and the KV pool.
    native_budget_cap_bytes: int | None = dataclasses.field(default=None, init=False)

    def process_memory_fraction(self) -> float | None:
        process_fraction = getattr(self, "process_total_gpu_memory_fraction", None)
        if process_fraction is not None:
            return process_fraction
        else:
            return self.total_gpu_memory_fraction

    def stage_memory_fraction(self) -> float | None:
        if self.total_gpu_memory_fraction is not None:
            return self.total_gpu_memory_fraction
        else:
            return getattr(self, "process_total_gpu_memory_fraction", None)

    def _profile_available_bytes(self, pre_model_load_memory: float) -> int:
        """Profile KV-cache headroom for colocated SGLang AR stages.

        Upstream SGLang profiles from global free-memory deltas. That is valid
        for a single AR engine, but colocated Omni stages can load multiple
        SGLang engines in separate processes on the same GPU. In that case
        another process can change global free memory while this process is
        loading weights, making the global delta too small or negative.

        When kv_cache_bytes is declared it is authoritative: it becomes the
        KV pool budget directly, with an explicit free-memory check so an
        over-committed card fails with actionable numbers instead of a bare
        CUDA OOM during pool allocation. The check covers pool allocation only;
        later capture-time pressure is handled by the post-capture guard.
        kv_cache_bytes is a per-rank pool size: every TP rank's engine
        allocates the full amount on its assigned GPU.

        When a stage total-memory budget is provided, compute cache headroom as
        total GPU memory times that budget minus this stage's measured memory.
        NVML process accounting is preferred. If NVML cannot identify the
        current process, use the stage-local load delta measured inside
        SGLang's serialized initialization window. A hybrid linear-attention
        model then sizes its recurrent-state pool out of that headroom, as
        upstream profiling does, and the KV pool gets the rest. Without a stage
        budget, keep upstream SGLang profiling semantics for ordinary
        non-colocated AR serving.
        """
        if self.kv_cache_bytes is not None:
            if self.kv_cache_bytes <= 0:
                raise ValueError("kv_cache_bytes must be positive")
            else:
                pass
            if self.mambaish_config is not None:
                # Note (Jiaxin Deng): the byte branch bypasses upstream's mamba
                # cache derivation; refuse rather than boot with it unsized.
                raise ValueError(
                    "engine.kv_cache_bytes does not support "
                    "mamba/hybrid models yet; use fraction-based sizing"
                )
            else:
                pass
            free_bytes = self.free_gpu_memory_bytes()
            if free_bytes < self.kv_cache_bytes:
                raise ValueError(
                    "Insufficient free GPU memory for the declared KV byte "
                    f"budget after model load: requested kv_cache_bytes="
                    f"{format_bytes_gib(self.kv_cache_bytes)} "
                    f"({self.kv_cache_bytes} bytes), free="
                    f"{format_bytes_gib(free_bytes)} ({free_bytes} bytes) on "
                    f"gpu_id={self.gpu_id}. Lower engine.kv_cache_bytes "
                    "or free memory on this GPU."
                )
            else:
                pass
            logger.info(
                f"SGLang AR memory profile: gpu_mem_accounting=kv_cache_bytes "
                f"gpu_id={self.gpu_id} "
                f"kv_cache_bytes={format_bytes_gib(self.kv_cache_bytes)} "
                f"free={format_bytes_gib(free_bytes)}"
            )
            # note (ratish): a draft's KV ring is a fixed allocation of this stage, so it comes out of the declared bytes.
            draft_ring_bytes = (
                self._dflash_draft_kv_ring_bytes()
            )  # noqa: leading-underscore  # upstream name
            if self.kv_cache_bytes <= draft_ring_bytes:
                raise ValueError(
                    "engine.kv_cache_bytes leaves no KV pool after the draft KV "
                    f"ring: kv_cache_bytes={self.kv_cache_bytes} bytes, "
                    f"ring={draft_ring_bytes} bytes. Raise engine.kv_cache_bytes."
                )
            else:
                pass
            return self.kv_cache_bytes - draft_ring_bytes
        else:
            pass

        # Like the GPU path, an explicit static fraction without a stage budget keeps SGLang's own sizing.
        process_fraction = OmniKVCacheConfigurator.process_memory_fraction(self)
        cpu_budget = (
            self.profile_available_bytes_from_numa_nodes()
            if str(self.device) == "cpu"
            and (process_fraction is not None or not self.mem_fraction_static_explicit)
            else None
        )
        if cpu_budget is not None:
            available_bytes = cpu_budget
        elif process_fraction is None or str(self.device) == "cpu":
            if str(self.device) != "cpu":
                if is_process_scoped_gpu_memory_required():
                    raise ProcessGpuMemoryUnavailableError(
                        "Cannot fall back to device-wide free-memory KV profiling "
                        "while holding a shared GPU startup lock"
                    )
                else:
                    return KVCacheConfigurator._profile_available_bytes(
                        self, pre_model_load_memory
                    )
            else:
                pass

            # SGLang reads the host's free memory, not a container limit. On CPU the limit
            # only ever lowers the size SGLang chose for the fraction the user passed.
            def container_cap_bytes() -> int:
                cap_bytes = self.cgroup_budget_bytes(
                    cpu_numa_memory.process_resident_bytes()
                )
                return NO_CONTAINER_CAP_BYTES if cap_bytes is None else cap_bytes

            # The ranks agree on the cap before any enters SGLang's own reductions, so a failing
            # rank cannot leave its peers in a different collective, and all size the same state pool.
            shared_cap_bytes = self.shared_budget(container_cap_bytes)
            cgroup_available_bytes = (
                None if shared_cap_bytes == NO_CONTAINER_CAP_BYTES else shared_cap_bytes
            )

            def capped_bytes() -> int:
                # The cap goes in before SGLang carves the hybrid state pool and draft ring out of the budget.
                self.native_budget_cap_bytes = cgroup_available_bytes
                try:
                    native_bytes = KVCacheConfigurator._profile_available_bytes(
                        self, pre_model_load_memory
                    )
                    cap_applied = self.native_budget_cap_bytes is None
                finally:
                    self.native_budget_cap_bytes = None
                if cgroup_available_bytes is None or cap_applied:
                    return native_bytes
                else:
                    draft_ring_bytes = (
                        self._dflash_draft_kv_ring_bytes()
                    )  # noqa: leading-underscore  # upstream name
                    return min(native_bytes, cgroup_available_bytes - draft_ring_bytes)

            return self.shared_budget(capped_bytes)
        else:
            budget = profile_process_gpu_memory_budget(
                self.gpu_id,
                memory_fraction=process_fraction,
                get_process_memory=get_process_gpu_memory_bytes,
                get_device_info=get_gpu_device_info,
            )
            if budget is None:
                total_memory = get_gpu_device_info(self.gpu_id).total_memory_bytes
                assert total_memory is not None
                available_bytes = self.profile_available_bytes_from_stage_load_delta(
                    pre_model_load_memory,
                    total_memory,
                )
            else:
                available_bytes = budget.available_bytes
                logger.info(
                    f"SGLang AR memory profile: gpu_mem_accounting=nvml_process "
                    f"gpu_id={self.gpu_id} "
                    f"total_gpu_memory_fraction={process_fraction:.3f} "
                    f"mem_fraction_static={get_schedule().mem_fraction_static:.3f} "
                    f"total={format_bytes_gib(budget.total_memory_bytes)} "
                    f"process_used={format_bytes_gib(budget.process_memory_bytes)} "
                    f"available_for_kv={format_bytes_gib(available_bytes)}"
                )

        draft_ring_bytes = (
            self._dflash_draft_kv_ring_bytes()
        )  # noqa: leading-underscore  # upstream name
        if self.mambaish_config is None:
            return available_bytes - draft_ring_bytes
        else:
            pass
        kv_bytes = int(
            self._handle_max_mamba_cache(  # noqa: leading-underscore  # upstream name
                available_bytes / (1 << 30)
            )
            * (1 << 30)
        )
        state_bytes = available_bytes - kv_bytes
        kv_bytes -= draft_ring_bytes
        if kv_bytes <= 0:
            raise RuntimeError(
                "Colocated GPU memory budget leaves no KV-cache headroom after the "
                f"hybrid state cache: state={format_bytes_gib(state_bytes)}, "
                f"budget={format_bytes_gib(available_bytes)}. Raise the stage memory "
                "fraction or lower max_running_requests."
            )
        else:
            pass
        logger.info(
            f"SGLang AR memory profile: hybrid_state={format_bytes_gib(state_bytes)} "
            f"available_for_kv={format_bytes_gib(kv_bytes)}"
        )
        return kv_bytes

    def _handle_max_mamba_cache(  # noqa: leading-underscore  # upstream name
        self, total_rest_memory: float
    ) -> float:
        """Upstream hybrid state sizing, over a budget a pending container cap lowers first."""
        if self.native_budget_cap_bytes is not None:
            total_rest_memory = min(
                total_rest_memory, self.native_budget_cap_bytes / (1 << 30)
            )
            self.native_budget_cap_bytes = None
        else:
            pass
        return KVCacheConfigurator._handle_max_mamba_cache(  # noqa: leading-underscore  # upstream name
            self, total_rest_memory
        )

    def free_gpu_memory_bytes(self) -> int:
        return free_gpu_memory_bytes(self.device, self.gpu_id)

    def shared_budget(self, compute: KVBudgetSizer) -> int:
        """Run one rank's sizing and share the smallest result across the TP ranks.

        A rank whose sizing fails still joins the reduction, or its peers hang in it; every rank then raises.
        """
        failure = None
        try:
            available_bytes = compute()
        except Exception as exc:
            failure = exc
            available_bytes = 0
        available_bytes = self.min_across_tp_ranks(available_bytes)
        if available_bytes <= 0:
            raise failure or RuntimeError(
                "A tensor-parallel rank has no KV-cache headroom."
            )
        else:
            return available_bytes

    @staticmethod
    def min_across_tp_ranks(available_bytes: int) -> int:
        """Each rank samples its own node and container usage, but every tensor-parallel rank must size the same pool."""
        world_group = get_parallel().world_group
        if world_group.world_size > 1:
            budget_tensor = torch.tensor(available_bytes, dtype=torch.int64)
            torch.distributed.all_reduce(
                budget_tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=world_group.cpu_group,
            )
            return int(budget_tensor.item())
        else:
            return available_bytes

    def cgroup_budget_bytes(self, process_memory: int) -> int | None:
        """What container memory limits leave for this worker's KV cache; None without a limit.

        Node sysfs ignores container limits. Each limited cgroup is one pool every worker draws
        on, so what it has left after everything already loaded is split among the KV workers.
        The fraction makes a different cgroup the tightest, so every limited one is sized.
        """
        limits_and_usage = cgroup_memory_limits_and_usage()
        if not limits_and_usage:
            return None
        else:
            pass
        kv_worker_count = max(
            int(os.environ.get(cpu_numa_memory.KV_WORKER_COUNT_ENV, "1")), 1
        )
        budgets = []
        process_fraction = OmniKVCacheConfigurator.process_memory_fraction(self)
        for cgroup_limit_bytes, cgroup_usage_bytes in limits_and_usage:
            if process_fraction is not None:
                # A declared fraction is the stage's own share of the limit, as on a GPU.
                available_bytes = min(
                    calculate_stage_budget_available_bytes(
                        total_memory_bytes=cgroup_limit_bytes,
                        accounted_memory_bytes=process_memory,
                        memory_fraction=process_fraction,
                        accounted_memory_label="process_used",
                    ),
                    (cgroup_limit_bytes - cgroup_usage_bytes) // kv_worker_count,
                )
            else:
                available_bytes = (
                    int(cgroup_limit_bytes * get_schedule().mem_fraction_static)
                    - cgroup_usage_bytes
                ) // kv_worker_count
            budgets.append((available_bytes, cgroup_limit_bytes, cgroup_usage_bytes))
        available_bytes, cgroup_limit_bytes, cgroup_usage_bytes = min(budgets)
        if available_bytes <= 0:
            raise RuntimeError(
                "The cgroup memory limit leaves no KV-cache headroom: "
                f"limit={format_bytes_gib(cgroup_limit_bytes)}, "
                f"used={format_bytes_gib(cgroup_usage_bytes)}, "
                f"kv_workers={kv_worker_count}"
            )
        else:
            pass
        return available_bytes

    def profile_available_bytes_from_numa_nodes(self) -> int | None:
        """CPU counterpart of the colocated GPU budget, over the allowed memory nodes.

        Total memory is that of the allowed nodes. The budget fraction is the stage's
        total_gpu_memory_fraction or, by default, the static memory fraction divided by the
        number of KV workers. The memory already used is what this process
        holds on those nodes. The result is also capped by this worker's share of each node's
        free memory after the non-static slack, and takes the minimum across
        tensor-parallel ranks so they size the same pool. Returns None on every rank when any
        tensor-parallel rank is not bound to nodes.
        """
        nodes = cpu_numa_topology.bound_nodes()
        # The ranks agree first, or a bound rank waits in a sizing reduction an unbound peer skips.
        if self.min_across_tp_ranks(0 if nodes is None else 1) == 0:
            return None
        else:
            pass
        fraction = node_share = process_memory = node_free_bytes = total_memory = None

        def sized_bytes() -> int:
            nonlocal fraction, node_share, process_memory, node_free_bytes, total_memory
            if not cpu_numa_topology.allowed_memory_nodes():
                raise RuntimeError("Cannot read the allowed NUMA memory nodes.")
            else:
                pass
            meminfo_by_node = {
                node: cpu_numa_memory.read_node_meminfo_kibibytes(node)
                for node in nodes
            }
            if any(
                meminfo is None or "MemTotal" not in meminfo
                for meminfo in meminfo_by_node.values()
            ):
                raise RuntimeError("Cannot read NUMA node total memory.")
            else:
                pass
            total_memory = (
                sum(meminfo["MemTotal"] for meminfo in meminfo_by_node.values()) * 1024
            )
            if not total_memory:
                raise RuntimeError("Cannot read NUMA node total memory.")
            else:
                pass
            # The static fraction leaves the activation and runtime reserve SGLang sizes for the node.
            node_share = cpu_numa_memory.node_memory_share()
            process_fraction = OmniKVCacheConfigurator.process_memory_fraction(self)
            fraction = (
                process_fraction
                if process_fraction is not None
                else node_share * get_schedule().mem_fraction_static
            )
            process_memory = cpu_numa_memory.process_node_bytes(nodes)
            node_free = [
                (
                    (meminfo["MemFree"] + meminfo.get("Inactive(file)", 0)) * 1024
                    if "MemFree" in meminfo
                    else None
                )
                for meminfo in meminfo_by_node.values()
            ]
            node_free_bytes = (
                sum(node_free) if all(free is not None for free in node_free) else None
            )
            available_bytes = calculate_stage_budget_available_bytes(
                total_memory_bytes=total_memory,
                accounted_memory_bytes=process_memory,
                memory_fraction=fraction,
                accounted_memory_label="process_used",
            )
            # Pages may concentrate on any one allowed node, even when membind was requested.
            if node_free_bytes is not None:
                for node, free in zip(nodes, node_free):
                    node_total = meminfo_by_node[node]["MemTotal"] * 1024
                    if not node_total:
                        raise RuntimeError(f"Cannot read NUMA node {node} memory.")
                    else:
                        pass
                    non_static_slack_bytes = (
                        0
                        if process_fraction is not None
                        else int(node_total * (1 - get_schedule().mem_fraction_static))
                    )
                    available_bytes = min(
                        available_bytes,
                        int((free - non_static_slack_bytes) * node_share),
                    )
                    if available_bytes <= 0:
                        raise RuntimeError(
                            "NUMA nodes leave no KV-cache headroom: "
                            f"node={node}, free={format_bytes_gib(free)}, "
                            f"non_static_slack={format_bytes_gib(non_static_slack_bytes)}"
                        )
                    else:
                        pass
            else:
                raise RuntimeError("Cannot read NUMA node free memory.")
            cgroup_available_bytes = self.cgroup_budget_bytes(
                cpu_numa_memory.process_resident_bytes()
            )
            if cgroup_available_bytes is not None:
                available_bytes = min(available_bytes, cgroup_available_bytes)
            else:
                pass
            return available_bytes

        available_bytes = self.shared_budget(sized_bytes)
        logger.info(
            f"SGLang AR memory profile: gpu_mem_accounting=numa_process "
            f"nodes={nodes} node_memory_share={node_share:.3f} "
            f"budget_fraction={fraction:.3f} "
            f"total={format_bytes_gib(total_memory)} "
            f"process_used={format_bytes_gib(process_memory)} "
            f"node_free={format_bytes_gib(node_free_bytes)} "
            f"available_for_kv={format_bytes_gib(available_bytes)}"
        )
        return available_bytes

    def profile_available_bytes_from_stage_load_delta(
        self,
        pre_model_load_memory: float,
        total_memory: int,
    ) -> int:
        """Profile colocated KV headroom from this stage's load-time delta."""
        world_group = get_parallel().world_group
        post_model_load_memory = get_available_gpu_memory(
            self.device,
            self.gpu_id,
            distributed=world_group.world_size > 1,
            cpu_group=world_group.cpu_group,
        )
        stage_load_bytes = calculate_stage_load_delta_bytes(
            pre_model_load_memory_gib=pre_model_load_memory,
            post_model_load_memory_gib=post_model_load_memory,
        )
        stage_fraction = OmniKVCacheConfigurator.stage_memory_fraction(self)
        available_bytes = calculate_stage_budget_available_bytes(
            total_memory_bytes=total_memory,
            accounted_memory_bytes=stage_load_bytes,
            memory_fraction=stage_fraction,
            accounted_memory_label="stage_load_used",
        )
        logger.info(
            f"SGLang AR memory profile: gpu_mem_accounting=stage_load_fallback "
            f"gpu_id={self.gpu_id} "
            f"total_gpu_memory_fraction={stage_fraction:.3f} "
            f"mem_fraction_static={get_schedule().mem_fraction_static:.3f} "
            f"total={format_bytes_gib(total_memory)} "
            f"stage_load_used={format_bytes_gib(stage_load_bytes)} "
            f"available_for_kv={format_bytes_gib(available_bytes)}"
        )
        return available_bytes

    def profile_available_bytes_from_process_memory(
        self,
        total_memory: int,
        process_memory: int,
    ) -> int:
        process_fraction = OmniKVCacheConfigurator.process_memory_fraction(self)
        available_bytes = calculate_stage_budget_available_bytes(
            total_memory_bytes=total_memory,
            accounted_memory_bytes=process_memory,
            memory_fraction=process_fraction,
            accounted_memory_label="process_used",
        )
        logger.info(
            f"SGLang AR memory profile: gpu_mem_accounting=nvml_process "
            f"gpu_id={self.gpu_id} "
            f"total_gpu_memory_fraction={process_fraction:.3f} "
            f"mem_fraction_static={get_schedule().mem_fraction_static:.3f} "
            f"total={format_bytes_gib(total_memory)} "
            f"process_used={format_bytes_gib(process_memory)} "
            f"available_for_kv={format_bytes_gib(available_bytes)}"
        )
        return available_bytes


def finalize_fraction_kv_available_bytes(
    configurator: KVCacheConfigurator,
    available_bytes: int,
) -> int:
    """Subtract draft KV ring and hybrid state cache from a fraction budget."""
    draft_ring_bytes = (
        configurator._dflash_draft_kv_ring_bytes()
    )  # noqa: leading-underscore  # upstream name
    if configurator.mambaish_config is None:
        kv_bytes = available_bytes - draft_ring_bytes
        if kv_bytes <= 0:
            raise RuntimeError(
                "Colocated GPU memory budget leaves no KV-cache headroom after the "
                f"draft KV ring: budget={format_bytes_gib(available_bytes)}, "
                f"ring={format_bytes_gib(draft_ring_bytes)}."
            )
        else:
            return kv_bytes
    else:
        pass
    kv_bytes = int(
        configurator._handle_max_mamba_cache(  # noqa: leading-underscore  # upstream name
            available_bytes / (1 << 30)
        )
        * (1 << 30)
    )
    state_bytes = available_bytes - kv_bytes
    kv_bytes -= draft_ring_bytes
    if kv_bytes <= 0:
        raise RuntimeError(
            "Colocated GPU memory budget leaves no KV-cache headroom after the "
            f"hybrid state cache: state={format_bytes_gib(state_bytes)}, "
            f"budget={format_bytes_gib(available_bytes)}. Raise the stage memory "
            "fraction or lower max_running_requests."
        )
    else:
        pass
    logger.info(
        f"SGLang AR memory profile: hybrid_state={format_bytes_gib(state_bytes)} "
        f"available_for_kv={format_bytes_gib(kv_bytes)}"
    )
    return kv_bytes


def profile_scoped_gpu_kv_available_bytes(
    configurator: KVCacheConfigurator,
    pre_model_load_memory: float,
) -> int:
    """Profile KV headroom for an external SGLang scheduler under stage_kv_budget.

    Reuses the same stage_kv_budget fraction scope, NVML process-accounting
    contract, and draft/hybrid deductions as OmniKVCacheConfigurator.
    """
    scoped = current_stage_fraction_budget()
    process_fraction = None if scoped is None else scoped.effective_process_fraction()
    if process_fraction is None or str(configurator.device) == "cpu":
        if (
            is_process_scoped_gpu_memory_required()
            and str(configurator.device) != "cpu"
        ):
            raise ProcessGpuMemoryUnavailableError(
                "Cannot fall back to device-wide free-memory KV profiling "
                "while holding a shared GPU startup lock"
            )
        else:
            return KVCacheConfigurator._profile_available_bytes(  # noqa: leading-underscore  # upstream name
                configurator, pre_model_load_memory
            )
    else:
        pass

    def compute_rank_bytes() -> int:
        budget = profile_process_gpu_memory_budget(
            configurator.gpu_id,
            memory_fraction=process_fraction,
            get_process_memory=get_process_gpu_memory_bytes,
            get_device_info=get_gpu_device_info,
        )
        if budget is None:
            stage_fraction = (
                process_fraction
                if scoped is None or scoped.effective_stage_fraction() is None
                else scoped.effective_stage_fraction()
            )
            assert stage_fraction is not None
            total_memory = get_gpu_device_info(configurator.gpu_id).total_memory_bytes
            assert total_memory is not None
            world_group = get_parallel().world_group
            post_model_load_memory = get_available_gpu_memory(
                configurator.device,
                configurator.gpu_id,
                distributed=world_group.world_size > 1,
                cpu_group=world_group.cpu_group,
            )
            stage_load_bytes = calculate_stage_load_delta_bytes(
                pre_model_load_memory_gib=pre_model_load_memory,
                post_model_load_memory_gib=post_model_load_memory,
            )
            available_bytes = calculate_stage_budget_available_bytes(
                total_memory_bytes=total_memory,
                accounted_memory_bytes=stage_load_bytes,
                memory_fraction=stage_fraction,
                accounted_memory_label="stage_load_used",
            )
        else:
            available_bytes = budget.available_bytes
            logger.info(
                f"SGLang AR memory profile: gpu_mem_accounting=nvml_process "
                f"gpu_id={configurator.gpu_id} "
                f"total_gpu_memory_fraction={process_fraction:.3f} "
                f"mem_fraction_static={get_schedule().mem_fraction_static:.3f} "
                f"total={format_bytes_gib(budget.total_memory_bytes)} "
                f"process_used={format_bytes_gib(budget.process_memory_bytes)} "
                f"available_for_kv={format_bytes_gib(available_bytes)}"
            )
        return finalize_fraction_kv_available_bytes(configurator, available_bytes)

    failure: Exception | None = None
    try:
        rank_bytes = compute_rank_bytes()
    except Exception as exc:
        failure = exc
        rank_bytes = 0
    reduced_bytes = OmniKVCacheConfigurator.min_across_tp_ranks(rank_bytes)
    if reduced_bytes <= 0:
        raise failure or RuntimeError(
            "A tensor-parallel rank has no KV-cache headroom."
        )
    else:
        return reduced_bytes


class CFGCudaGraphRunner(DecodeCudaGraphRunner):
    """Replay DLLM blocks once CFG padding is entirely in the cached prefix."""

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        if any(request.is_dllm_prefill() for request in forward_batch.reqs):
            return False
        elif any(
            padding_length > prefix_length
            for padding_length, prefix_length in zip(
                forward_batch.dllm_left_pad_lens_cpu,
                forward_batch.extend_prefix_lens_cpu,
                strict=True,
            )
        ):
            return False
        else:
            pass
        return super().can_run_graph(forward_batch)

    def load_batch(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> None:
        backend = self.model_runner.attn_backend
        # note (Anmuliar): The padded replay view omits model-specific CPU metadata.
        backend.cfg_replay_batch = forward_batch
        try:
            super().load_batch(forward_batch, pp_proxy_tensors)
        finally:
            backend.cfg_replay_batch = None


class SGLModelRunner(ModelRunner):
    """Thin wrapper to bootstrap SGLang ModelRunner from backend args."""

    plain_decode_runner: SGLModelRunner | None = None

    def init_plain_decode_graphs(self) -> None:
        """Capture ordinary decode with shared weights and separate attention state."""
        if self.plain_decode_runner is not None:
            return
        else:
            plain_decode_runner = copy.copy(self)
            plain_decode_runner.spec_algorithm = SpeculativeAlgorithm.NONE
            plain_decode_runner.plain_decode_runner = None
            # note (ratish): the decode capture first releases the graphs of the runner
            # it holds, and the copy still holds the target's verify graphs.
            plain_decode_runner.decode_cuda_graph_runner = None
            attention_backends = build_attention_backends(
                model_runner=plain_decode_runner
            )
            plain_decode_runner.attn_backend = attention_backends.attn_backend
            plain_decode_runner.runner_ids.bind_and_verify_backends(
                [plain_decode_runner.attn_backend]
            )
            plain_decode_runner.eager_runner = EagerRunner(
                plain_decode_runner, run_warmup=False
            )
            plain_decode_runner.init_decode_cuda_graph()
            self.plain_decode_runner = plain_decode_runner
            self.graph_memory_usage = replace_graph_memory_usage(
                self.graph_memory_usage,
                {"decode": plain_decode_runner.graph_memory_usage["decode"]},
                phases=("decode",),
            )
            self.graph_time_usage = replace_graph_time_usage(
                self.graph_time_usage,
                {"decode": plain_decode_runner.graph_time_usage["decode"]},
                phases=("decode",),
            )

    def _forward_raw(  # noqa: leading-underscore  # native forward interface
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None,
    ) -> ModelRunnerOutput:
        if (
            self.plain_decode_runner is not None
            and forward_batch.forward_mode.is_decode()
            and forward_batch.spec_algorithm.is_none()
        ):
            forward_batch.attn_backend = self.plain_decode_runner.attn_backend
            with forward_context(
                ForwardContext(attn_backend=self.plain_decode_runner.attn_backend),
                forward_batch=forward_batch,
            ):
                return self.plain_decode_runner._forward_raw(  # noqa: leading-underscore  # native forward interface
                    forward_batch,
                    pp_proxy_tensors,
                )
        else:
            return super()._forward_raw(  # noqa: leading-underscore  # native forward interface
                forward_batch,
                pp_proxy_tensors,
            )

    def __init__(
        self,
        model_config: ModelConfig,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        model_arch_override: str | None = None,
        weight_prefix: str | None = None,
        total_gpu_memory_fraction: float | None = None,
        process_total_gpu_memory_fraction: float | None = None,
        kv_cache_bytes: int | None = None,
    ) -> None:
        self.weight_prefix = weight_prefix
        self.total_gpu_memory_fraction = total_gpu_memory_fraction
        self.process_total_gpu_memory_fraction = process_total_gpu_memory_fraction
        self.kv_cache_bytes = kv_cache_bytes
        self.model_arch_override = model_arch_override
        self.weight_share_config = None
        self.weight_share_record = None
        self.weight_ipc_leader_monitor = None
        self.extra_prefill_graph_attention_layers: list[RadixAttention] = []
        self.prefill_graph_runner_class: type[PrefillCudaGraphRunner] | None = None
        self.register_omni_model()
        # note (ratish): engine builders turn enable_torch_compile off after the capture flags
        # were seeded; seed them again.
        get_flags().capture.enable_torch_compile = get_exec().graph.enable_torch_compile
        if current_platform.is_cuda():
            keep_norm_kernel_choice()
        else:
            pass

        if model_config is not None:
            parallel = get_parallel()
            self.jit_warmup = start_jit_kernel_warmup(
                model_config=model_config,
                gpu_id=gpu_id,
                tp_size=parallel.tp_size,
                attn_tp_size=parallel.attn_tp_size,
                attn_dcp_size=parallel.attn_dcp_size,
                kv_cache_dtype_name=get_model().kv_cache_dtype,
            )
        else:
            self.jit_warmup = None

        try:
            super().__init__(
                model_config=model_config,
                mem_fraction_static=get_schedule().mem_fraction_static,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                server_args=server_args,
            )
        finally:
            if self.jit_warmup is not None:
                self.jit_warmup.join()
            else:
                pass

    def _extend_forward_kwargs(self, forward_batch, pp_proxy_tensors):
        """Expose Omni's private prefill sidecar after graph admission.

        Upstream owns mm_inputs and the official input_embeds batch
        field. Keeping both untouched during admission preserves their
        contracts; model kwargs are the supported late-bound transport used by
        both eager execution and breakable prefill graph capture/replay.
        """
        kwargs = super()._extend_forward_kwargs(forward_batch, pp_proxy_tensors)
        prefill_inputs = get_omni_prefill_inputs(forward_batch)
        if prefill_inputs is None:
            return kwargs
        else:
            pass

        if "input_embeds" in kwargs:
            raise RuntimeError(
                "Omni prefill sidecar conflicts with an upstream input_embeds "
                "forward kwarg"
            )
        else:
            pass

        if prefill_inputs.input_embeds.dtype != self.dtype:
            raise RuntimeError(
                "Omni prefill sidecar must be in model dtype "
                f"{self.dtype}, got {prefill_inputs.input_embeds.dtype}; the "
                "prefill graph slot copy would silently cast it"
            )
        else:
            pass
        kwargs["input_embeds"] = prefill_inputs.input_embeds
        kwargs["omni_prefill_rids"] = forward_batch.rids
        if prefill_inputs.input_embeds_are_projected is not None:
            kwargs["input_embeds_are_projected"] = (
                prefill_inputs.input_embeds_are_projected
            )
        else:
            pass
        return kwargs

    def _resolve_draft_load_format(self) -> str | None:
        """A weight-share follower builds its module tree with dummy weights.

        This is the runner's own load format, which upstream resolves in
        ModelRunner.__init__ and feeds to the loader, so the published
        load_format record is never touched.
        """
        from sglang_omni.utils import ipc_weights

        ws = ipc_weights.get_weight_share_config()
        if ws is not None and ws.role == "follower":
            return "dummy"
        else:
            pass
        return super()._resolve_draft_load_format()

    def load_model(self):
        """Load weights, honoring the same-GPU weight-share role, if any.

        Leader: normal checkpoint load, then publish CUDA-IPC handles for all
        parameters/buffers. Follower: wait for the leader's handle file, build
        the module tree with dummy weights (no checkpoint I/O), then alias
        every parameter/buffer onto the leader's storage. Tensors the
        architecture's share policy marks replica-private keep the follower's
        own storage. Both paths finish inside load_model, strictly before
        KV-pool profiling, warmup forwards, and CUDA graph capture.
        """
        from sglang_omni.utils import ipc_weights

        ws = ipc_weights.get_weight_share_config()
        self.weight_share_config = ws
        self.weight_share_record = None
        if ws is None:
            return super().load_model()
        else:
            pass

        # Note (Jiaxin Deng): TP/PP ranks are separate processes inheriting the
        # env var, and their shards share names/shapes/dtypes across ranks, so
        # the handle file would collide and followers would silently attach
        # another rank's shard. Refuse until the handle path is rank-qualified.
        if get_parallel().tp_size != 1 or get_parallel().pp_size != 1:
            raise ipc_weights.WeightShareError(
                "SGLANG_OMNI_WEIGHT_SHARE requires tp_size == pp_size == 1, got "
                f"tp={get_parallel().tp_size} pp={get_parallel().pp_size}"
            )
        else:
            pass

        architectures = (
            [self.model_arch_override]
            if self.model_arch_override is not None
            else self.model_config.hf_config.architectures
        )
        policy = ipc_weights.validate_weight_share_architecture(architectures)

        # Note (Jiaxin Deng): a follower frees its dummy weights before KV
        # profiling, so it must pin an explicit cap or it over-budgets KV.
        if ws.role == "follower" and self.server_args.max_total_tokens is None:
            raise ipc_weights.WeightShareError(
                "SGLANG_OMNI_WEIGHT_SHARE follower requires an explicit "
                "--max-total-tokens: post-alias memory profiling cannot derive "
                "a stable KV budget"
            )
        else:
            pass

        if ws.role == "leader":
            super().load_model()
            self.weight_share_record = ipc_weights.leader_export(
                self.model,
                ws.dir_path,
                model_path=str(self.server_args.model_path),
                model_revision=self.server_args.revision,
                run_id=ws.run_id,
                private_names=policy.private_tensor_names,
            )
            return
        else:
            pass

        # Note (Jiaxin Deng): wait for the leader BEFORE allocating dummy
        # weights so we never hold a full transient dummy copy while blocked.
        # The exact handle file name needs the constructed model's class, so
        # this pre-wait polls for any export in the directory; follower_attach
        # below still waits on (and validates) the engine's own file.
        ipc_weights.wait_for_any_export(ws.dir_path, timeout_s=ws.attach_timeout_s)
        super().load_model()
        self.weight_share_record, self.weight_ipc_leader_monitor = (
            ipc_weights.follower_attach(
                self.model,
                ws.dir_path,
                timeout_s=ws.attach_timeout_s,
                model_path=str(self.server_args.model_path),
                model_revision=self.server_args.revision,
                run_id=ws.run_id,
                private_names=policy.private_tensor_names,
            )
        )
        # Note (Jiaxin Deng): a model that folds several tensors into one buffer
        # must re-derive that view here, or replicas diverge on the kernel path.
        attached_hook = getattr(self.model, "on_weight_share_attached", None)
        if callable(attached_hook):
            attached_hook()
        else:
            pass
        # Note (Jiaxin Deng): return the dropped dummy-weight blocks to the
        # driver so KV-pool profiling and later replicas see the freed memory.
        torch.cuda.empty_cache()

    def _decode_cuda_graph_runner_cls(  # noqa: leading-underscore - SGLang hook
        self,
    ) -> type[DecodeCudaGraphRunner]:
        if self.server_args.dllm_algorithm == "LowConfidenceCFG":
            return CFGCudaGraphRunner
        else:
            return (
                super()._decode_cuda_graph_runner_cls()
            )  # noqa: leading-underscore - SGLang hook

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
        """Re-verify shared weights and finish post-capture KV sizing.

        Followers: catches any load-path step that re-created a parameter
        after attach (would silently serve dummy weights). Leader: catches a
        post-export .data rebind (would silently orphan the followers).

        SGLang optionally reserves the KV pool as virtual memory and
        backs its serving span only after CUDA graph capture. Omni has several
        deferred graph-capture call sites, so finalize here at the common
        capture boundary instead of relying on every stage to mirror the
        scheduler's post-capture hook.
        """
        jit_warmup = getattr(self, "jit_warmup", None)
        if jit_warmup is not None:
            jit_warmup.join()
        else:
            pass
        record = self.weight_share_record
        if record is not None:
            from sglang_omni.utils import ipc_weights

            ipc_weights.verify_attachment(self.model, record)
        else:
            pass
        install_prefill_runner_dispatch()

        result = super().init_cuda_graphs(capture_decode_cuda_graph)
        if self.token_to_kv_pool.post_capture_active:
            self.post_capture_resize_kv_pool()
        else:
            pass
        return result

    def post_capture_resize_kv_pool(self):
        """Back the KV pool post-capture without silently shrinking a byte budget.

        Upstream's post-capture sizing re-derives the pool from live free
        memory, which can only shrink the pool below the declared
        kv_cache_bytes when capture-time allocations ate into it. A byte
        budget is authoritative, so a shrink must fail loudly instead of
        serving with a silently clamped pool.
        """
        if self.kv_cache_bytes is None:
            return super().post_capture_resize_kv_pool()
        else:
            pass

        tokens_before = self.max_total_num_tokens
        result = super().post_capture_resize_kv_pool()
        if self.max_total_num_tokens < tokens_before:
            free_bytes = free_gpu_memory_bytes(self.device, self.gpu_id)
            raise RuntimeError(
                "Post-capture KV sizing cannot honor the declared byte budget: "
                f"kv_cache_bytes={format_bytes_gib(self.kv_cache_bytes)} sized "
                f"the pool at {tokens_before} tokens, but free memory minus the "
                f"post-capture headroom only backs {self.max_total_num_tokens} "
                f"tokens (free={format_bytes_gib(free_bytes)}, "
                f"gpu_id={self.gpu_id}). Lower engine.kv_cache_bytes, "
                "free memory on this GPU, or close a decode graph max_bs gap "
                "below max_running_requests that raises the reserved headroom."
            )
        else:
            pass
        return result

    def get_cuda_graph_layers(self, layer_model: nn.Module) -> AttentionAndMoeLayers:
        layers = super().get_cuda_graph_layers(layer_model)
        if (
            get_exec().graph.cuda_graph_config.prefill.backend
            != CudaGraphBackend.BREAKABLE
        ):
            return layers
        else:
            extra_layers = self.extra_prefill_graph_attention_layers
            if self.model_arch_override == "WhisperForConditionalGeneration":
                extra_layers = [
                    layer.encoder_attn.attn for layer in self.model.model.decoder.layers
                ] + extra_layers
            else:
                pass
            return AttentionAndMoeLayers(
                attention_layers=[*layers.attention_layers, *extra_layers],
                moe_layers=layers.moe_layers,
                moe_fusions=layers.moe_fusions,
                dsa_indexers=layers.dsa_indexers,
                mha_companion_layers=[
                    *layers.mha_companion_layers,
                    *[None] * len(extra_layers),
                ],
            )

    def prefill_cuda_graph_runner_cls(self) -> type[PrefillCudaGraphRunner] | None:
        is_breakable = (
            get_exec().graph.cuda_graph_config.prefill.backend
            == CudaGraphBackend.BREAKABLE
        )
        if is_breakable and self.prefill_graph_runner_class is not None:
            return self.prefill_graph_runner_class
        elif (
            is_breakable
            and self.model_arch_override == "WhisperForConditionalGeneration"
        ):
            from sglang_omni.model_runner.whisper_prefill_cuda_graph_runner import (
                WhisperPrefillCudaGraphRunner,
            )

            return WhisperPrefillCudaGraphRunner
        else:
            return None

    def weight_update_blocked_reason(self) -> str | None:
        ws = self.weight_share_config
        if ws is None:
            return getattr(self.model, "weight_update_blocked_reason", None)
        else:
            pass
        return (
            f"weight updates are disabled while same-GPU weight sharing is "
            f"active (role={ws.role}): replicas alias the leader's storage, "
            "so an in-place update would corrupt every replica; restart the "
            "whole replica group with new weights instead"
        )

    # Kept on the runner so ModelWorker has one call target and the weight-share
    # guard applies to every update path.
    def update_weights_from_disk(self, *args, **kwargs):
        reason = self.weight_update_blocked_reason()
        if reason is not None:
            return False, reason
        else:
            pass
        return self.weight_updater.update_weights_from_disk(*args, **kwargs)

    def update_weights_from_tensor(self, *args, **kwargs):
        reason = self.weight_update_blocked_reason()
        if reason is not None:
            return False, reason
        else:
            pass
        return self.weight_updater.update_weights_from_tensor(*args, **kwargs)

    def update_weights_from_distributed(
        self,
        names: list[str],
        dtypes: list[str],
        shapes: list[list[int]],
        group_name: str,
        load_format: str | None = None,
    ) -> tuple[bool, str]:
        reason = self.weight_update_blocked_reason()
        if reason is not None:
            return False, reason
        else:
            pass
        try:
            weights = self.weight_updater.receive_weights_from_distributed(
                names=names,
                dtypes=dtypes,
                shapes=shapes,
                group_name=group_name,
                load_format=load_format,
            )
        except Exception as error:
            message = f"Failed to receive weights: {error}"
            logger.error(message)
            return False, message
        return self.weight_updater.load_weights_from_distributed(weights)

    # Process-group lifecycle does not mutate weights, so it stays unguarded.
    def init_weights_update_group(self, *args, **kwargs):
        return self.weight_updater.init_weights_update_group(*args, **kwargs)

    def destroy_weights_update_group(self, *args, **kwargs):
        return self.weight_updater.destroy_weights_update_group(*args, **kwargs)

    def register_omni_model(self):
        # Register sglang_omni model classes directly in SGLang's model registry.
        import importlib

        from sglang.srt.models.registry import ModelRegistry

        sglang_omni_models = {
            "S2ProSGLangTextModel": "sglang_omni.models.fishaudio_s2_pro.sglang_model:S2ProSGLangTextModel",
            "Qwen3OmniTalker": "sglang_omni.models.qwen3_omni.components.talker:Qwen3OmniTalker",
            "Qwen3OmniThinkerForCausalLM": "sglang_omni.models.qwen3_omni.components.sglang_thinker:Qwen3OmniThinkerForCausalLM",
            "HiggsMultimodalQwen3ForConditionalGeneration": "sglang_omni.models.higgs_tts.model:HiggsTTSModel",
            "Qwen3TTSTalker": "sglang_omni.models.qwen3_tts.sglang_model:Qwen3TTSTalker",
            "MiniCPMOTalkerForCausalLM": "sglang_omni.models.minicpm_o.components.sglang_talker:MiniCPMOTalkerForCausalLM",
            "MiniCPMOTalkerDSparkDraftModel": "sglang_omni.models.minicpm_o.talker_dspark:MiniCPMOTalkerDSparkDraftModel",
            "MingTTSSGLangModel": "sglang_omni.models.ming_tts.sglang_model:MingTTSSGLangModel",
            "MossTTSDelaySGLangModel": "sglang_omni.models.moss_tts.sglang_model:MossTTSDelaySGLangModel",
            "MossTTSLocalSGLangModel": "sglang_omni.models.moss_tts_local.sglang_model:MossTTSLocalSGLangModel",
            "MossTranscribeDiarizeForConditionalGeneration": "sglang_omni.models.moss_transcribe_diarize.sglang_model:MossTranscribeDiarizeForConditionalGeneration",
            "VoxtralSGLangTTSModel": "sglang_omni.models.voxtral_tts.sglang_model:VoxtralSGLangTTSModel",
            "VoxCPMSGLangModel": "sglang_omni.models.voxcpm.sglang_model:VoxCPMSGLangModel",
            "VoxCPM2SGLangModel": "sglang_omni.models.voxcpm2.sglang_model:VoxCPM2SGLangModel",
            "Zonos2SGLangModel": "sglang_omni.models.zonos2.sglang_model:Zonos2SGLangModel",
            "LLaDA2MoeModelLM": "sglang_omni.models.llada2_uni.components.thinker:LLaDA2MoeModelLM",
            "WhisperForConditionalGeneration": "sglang_omni.models.whisper_asr.sglang_model:WhisperForConditionalGeneration",
            "WhisperDraftForCausalLM": "sglang_omni.models.whisper_asr.speculative:WhisperDraftForCausalLM",
            "Qwen3ASRForConditionalGeneration": "sglang_omni.models.qwen3_asr.sglang_model:Qwen3ASRForConditionalGeneration",
            "DuplexJevForConditionalGeneration": "sglang_omni.models.sophon_realtime.thinker:DuplexJevForConditionalGeneration",
            "DuplexJevHybridForConditionalGeneration": "sglang_omni.models.sophon_realtime.thinker:DuplexJevHybridForConditionalGeneration",
            "FunAsrNanoForConditionalGeneration": "sglang_omni.models.fun_asr.sglang_model:FunAsrNanoForConditionalGeneration",
            "ArkasrForConditionalGeneration": "sglang_omni.models.arkasr.sglang_model:ArkasrForConditionalGeneration",
            "CohereAsrV2ForConditionalGeneration": "sglang_omni.models.cohere_asr_v2.sglang_model:CohereAsrV2ForConditionalGeneration",
            "HYV3SpeechForCausalLM": "sglang_omni.models.hy_simulmt.sglang_model:HYV3SpeechForCausalLM",
            "NemotronTranscribeForConditionalGeneration": "sglang_omni.models.nemotron_transcribe.sglang_model:NemotronTranscribeForConditionalGeneration",
            "DotsTTSForConditionalGeneration": "sglang_omni.models.dots_tts.sglang_model:DotsTTSSGLangModel",
            "YuE2ForCausalLM": "sglang_omni.models.yue2.sglang_model:Yue2ARForCausalLM",
            "FunCosyVoice3SGLangModel": "sglang_omni.models.fun_cosyvoice3.sglang_model:FunCosyVoice3SGLangModel",
            "FunCosyVoice3DSparkDraftModel": "sglang_omni.models.fun_cosyvoice3.dspark_draft:FunCosyVoice3DSparkDraftModel",
            "GPTSoVITSTextToSemanticModel": "sglang_omni.models.gpt_sovits.sglang_model:GPTSoVITSTextToSemanticModel",
            "NemotronVoiceChatForCausalLM": "sglang_omni.models.nemotron_voicechat.thinker:NemotronVoiceChatForCausalLM",
            "NemotronVoiceChatTalker": "sglang_omni.models.nemotron_voicechat.talker:NemotronVoiceChatTalker",
            "PersonaPlexForCausalLM": "sglang_omni.models.personaplex.sglang_model:PersonaPlexForCausalLM",
            "MiniCPMO": "sglang_omni.models.minicpm_o.components.sglang_thinker:MiniCPMOThinkerForCausalLM",
            "LlamaForCausalLMEagle3": "sglang_omni.speculative.eagle3_draft:OmniLlamaForCausalLMEagle3",
            "ReducedVocabularyDFlashDraftModel": "sglang_omni.speculative.dflash_draft:ReducedVocabularyDFlashDraftModel",
            "ReducedVocabularyDSparkDraftModel": "sglang_omni.speculative.dspark_draft:ReducedVocabularyDSparkDraftModel",
        }
        for arch, path in sglang_omni_models.items():
            module_path, _, attr = path.partition(":")
            try:
                ModelRegistry.models[arch] = getattr(
                    importlib.import_module(module_path), attr
                )
            except ImportError as exc:
                # note (ratish): a model whose optional package is absent is skipped;
                # a failed import of the serving stack itself must stop the boot.
                if is_serving_stack_import_error(exc):
                    raise
                else:
                    logger.warning(f"sglang-omni: skipping model {arch} ({exc})")

        try:
            from sglang_omni.models.ming_omni.registration import (
                register_ming_hf_config,
                register_ming_model_registry,
            )

            register_ming_hf_config()
            register_ming_model_registry()
        except ImportError as exc:
            if is_serving_stack_import_error(exc):
                raise
            else:
                logger.warning(f"sglang-omni: skipping Ming-Omni registration ({exc})")

    def init_kv_cache_configurator(
        self, draft_parallel_layout: DraftParallelLayout | None = None
    ) -> None:
        """Swap in the Omni configurator so the colocated budget stays hooked.

        Upstream keeps _profile_available_bytes on the composed
        KVCacheConfigurator, not on the ModelRunner MRO. Rebuild upstream's instance as
        the Omni subclass, copying every declared field so upstream can add
        fields without silently dropping them here.
        """
        super().init_kv_cache_configurator(draft_parallel_layout)
        base = self.kv_cache_configurator
        self.kv_cache_configurator = OmniKVCacheConfigurator(
            **{
                field.name: getattr(base, field.name)
                for field in dataclasses.fields(base)
                if field.init
            },
            total_gpu_memory_fraction=self.total_gpu_memory_fraction,
            process_total_gpu_memory_fraction=self.process_total_gpu_memory_fraction,
            kv_cache_bytes=self.kv_cache_bytes,
            mem_fraction_static_explicit=os.environ.get(
                cpu_numa_memory.MEM_FRACTION_STATIC_SET_ENV
            )
            == "1",
        )
