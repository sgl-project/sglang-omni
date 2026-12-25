from __future__ import annotations

import os
from collections.abc import Mapping
from types import ModuleType
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.platforms.cpu import CpuDeviceMixin

from sglang_omni.platforms import cpu_numa, cpu_numa_topology, cpu_numa_worker
from sglang_omni.platforms.interface import (
    BackendPolicyModelConfig,
    BackendPolicyServerArgs,
    OmniPlatform,
)

if TYPE_CHECKING:
    from sglang_omni.pipeline.stage_workers import (
        StageLaunchConfig,
        StageWorkerProcessSpec,
    )
else:
    pass


class CPUOmniPlatform(CpuDeviceMixin, OmniPlatform):
    numa_plan: cpu_numa.NumaPlacementPlan | None = None

    def enable_code2wav_graph(self) -> bool:
        return False

    def supports_fp8_moe(self) -> bool:
        """Online fp8 experts run the Triton fused MoE kernel, which has no CPU build."""
        return False

    def apply_model_worker_backend_policy(
        self,
        server_args: BackendPolicyServerArgs,
        model_config: BackendPolicyModelConfig,
        model_arch_override: str | None,
    ) -> str | None:
        effective_quantization = super().apply_model_worker_backend_policy(
            server_args, model_config, model_arch_override
        )
        if model_arch_override == "WhisperForConditionalGeneration" and any(
            backend not in ("intel_amx", "torch_native")
            for backend in attention_backends_of(resolved_view(server_args))
        ):
            raise ValueError(
                "Whisper ASR on CPU supports intel_amx or torch_native for both "
                "prefill and decode attention. Remove unsupported attention "
                "backend overrides."
            )
        else:
            pass
        return effective_quantization

    def prepare_worker_process(self) -> None:
        cpu_numa_worker.apply_bound_affinity()

    def prepare_engine_runtime(self, sglang_bootstrap: ModuleType) -> None:
        cpu_numa_worker.install_binding_hook(sglang_bootstrap)

    def plan_process_placement(
        self, process_specs: list[StageWorkerProcessSpec]
    ) -> None:
        stage_nodes = {
            cpu_numa.logical_stage_name(
                stage_spec.stage_name
            ): cpu_numa_topology.parse_node_list(
                cpu_numa.STAGE_NODES_ENV,
                stage_spec.stage_name,
                stage_spec.env_defaults[cpu_numa.STAGE_NODES_ENV],
            )
            for spec in process_specs
            for stage_spec in spec.stage_specs
            if cpu_numa.STAGE_NODES_ENV in stage_spec.env_defaults
        }
        # Per-stage hints are planner metadata, not shared worker environment.
        for spec in process_specs:
            for stage_spec in spec.stage_specs:
                stage_spec.env_defaults.pop(cpu_numa.STAGE_NODES_ENV, None)
        self.numa_plan = cpu_numa.NumaPlacementPlan(
            reserve_unresolved_map_nodes=False,
            kv_process_names=frozenset(
                spec.process_name
                for spec in process_specs
                if any(stage_spec.holds_kv_cache for stage_spec in spec.stage_specs)
            ),
            process_cpu_affinities={
                spec.process_name: spec.cpu_affinity for spec in process_specs
            },
            stage_nodes=stage_nodes,
        )
        spec_envs = []
        for spec in process_specs:
            env = {}
            for stage_spec in spec.stage_specs:
                env.update(stage_spec.env_defaults)
            env = {**env, **os.environ}
            spec_envs.append((spec, env))
            self.numa_plan.reserve_mapped_nodes(
                env, [stage_spec.stage_name for stage_spec in spec.stage_specs]
            )
            self.numa_plan.claim_explicit_nodes(spec.process_name, env)

        # Tensor-parallel groups need several nodes at once, then KV workers take the free nodes so their engines do not share cores, whatever the start order.
        # The rest are placed now too: a process's node memory share depends on every process on its node.
        def placement_order(spec: StageWorkerProcessSpec) -> int:
            if any(stage_spec.tp_size > 1 for stage_spec in spec.stage_specs):
                return 0
            elif spec.process_name in self.numa_plan.kv_process_names:
                return 1
            else:
                return 2

        for spec, env in sorted(spec_envs, key=lambda item: placement_order(item[0])):
            self.get_process_placement_env(spec.process_name, spec.stage_specs, env=env)

    def get_process_thread_budget(self) -> int | None:
        return cpu_numa_topology.node_core_count()

    def get_process_reserved_threads(self, process_name: str) -> int | None:
        if self.numa_plan is None:
            return None
        else:
            return self.numa_plan.reserved_threads(process_name)

    def get_process_cpu_mask(self, env: Mapping[str, str]) -> set[int] | None:
        return cpu_numa_topology.bound_cpus(env)

    def get_process_placement_env(
        self,
        process_name: str,
        stage_specs: list[StageLaunchConfig],
        env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        if not stage_specs:
            return {}
        else:
            pass
        if self.numa_plan is None:
            self.numa_plan = cpu_numa.NumaPlacementPlan()
        else:
            pass
        return self.numa_plan.threads_bind_env(
            process_name=process_name,
            stage_names=[spec.stage_name for spec in stage_specs],
            tp_size=max(spec.tp_size for spec in stage_specs),
            tp_rank=stage_specs[0].tp_rank,
            env=env,
        )
