# SPDX-License-Identifier: Apache-2.0
"""CPU worker processes are spread across NUMA nodes; the binding unit is the process."""

from __future__ import annotations

import functools
import io
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, mock_open

import pytest
import sglang.srt.distributed.bootstrap as sglang_bootstrap
import torch
from typer.testing import CliRunner

from sglang_omni.cli import app, serve
from sglang_omni.config import PipelineConfig
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.patch import (
    ConfigPatch,
    ConfigPatchSet,
    ConfigSource,
    SourceKind,
)
from sglang_omni.config.placement import build_stage_placement_plan
from sglang_omni.config.schema import EngineStageConfig, StageConfig
from sglang_omni.config.topology import build_process_groups
from sglang_omni.model_runner import sglang_model_runner as runner
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSpeechPipelineConfig
from sglang_omni.models.voxtral_tts.config import VoxtralTTSPipelineConfig
from sglang_omni.pipeline import mp_runner, stage_workers
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, StageWorkerProcessSpec
from sglang_omni.platforms import (
    cpu_numa,
    cpu_numa_memory,
    cpu_numa_topology,
    cpu_numa_worker,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.utils import cpu as cpu_utils

_BIND = cpu_numa.THREADS_BIND_ENV
_MAP = cpu_numa.NUMA_MAP_ENV


@pytest.fixture(autouse=True)
def memory_status(monkeypatch: pytest.MonkeyPatch) -> Mock:
    status = mock_open(read_data="Mems_allowed_list:\t0-5\n")
    monkeypatch.setattr(cpu_numa_topology, "open", status, raising=False)
    return status


@pytest.fixture
def nodes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A fixed four-node topology, so tests do not depend on the host."""
    topology = ["0-9", "10-19", "20-29", "30-39"]
    isdir = os.path.isdir
    node_dirs = {f"/sys/devices/system/node/node{i}" for i in range(len(topology))}
    monkeypatch.setattr(os.path, "isdir", lambda path: path in node_dirs or isdir(path))
    monkeypatch.setattr(
        cpu_numa_topology, "numa_nodes", lambda: dict(enumerate(topology))
    )
    monkeypatch.setattr(
        cpu_numa_topology,
        "read_lscpu",
        lambda: [
            (cpu, cpu, 0, node)
            for node, ids in enumerate(topology)
            for cpu in cpu_utils.parse_cpu_list(ids)
        ],
    )
    return topology


def make_stage(name: str, tp_size: int = 1, tp_rank: int = 0):
    return SimpleNamespace(
        stage_name=name,
        tp_size=tp_size,
        tp_rank=tp_rank,
        gpu_id=0,
        allow_child_processes=False,
        holds_kv_cache=False,
    )


def bind_process(
    platform, process_name, stage_names, env, tp_size: int = 1, tp_rank: int = 0
):
    specs = [make_stage(n, tp_size, tp_rank) for n in stage_names]
    return platform.get_process_placement_env(process_name, specs, env=env)


def tp_rank_bindings(platform, env, tp_size: int = 2) -> list[str]:
    return [
        bind_process(platform, f"thinker_tp{r}", ["thinker"], env, tp_size, r)[_BIND]
        for r in range(tp_size)
    ]


def mock_allowed_cpus(monkeypatch, cpus) -> list[set[int]]:
    applied: list[set[int]] = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(cpus))
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda _pid, cpus: applied.append(set(cpus))
    )
    return applied


# --- automatic spreading ------------------------------------------------


def test_separate_processes_land_on_separate_nodes(nodes) -> None:
    """The whole point: two processes must not share a node, or they each
    budget a full node's memory against the same node.
    """
    platform = CPUOmniPlatform()

    masks = [
        bind_process(platform, f"proc{i}", [f"stage{i}"], env={})[_BIND]
        for i in range(len(nodes))
    ]

    assert masks == nodes
    assert len(set(masks)) == len(nodes)


def test_more_processes_than_nodes_wrap(nodes) -> None:
    """A pipeline wider than the host must still start; the extra processes
    share nodes again, which is the pre-existing behaviour, not a new failure.
    """
    platform = CPUOmniPlatform()

    masks = [
        bind_process(platform, f"proc{i}", [f"stage{i}"], env={})[_BIND]
        for i in range(len(nodes) + 2)
    ]

    assert masks[len(nodes) :] == nodes[:2]


def test_stages_sharing_a_process_share_its_node(nodes) -> None:
    """MOSS-TTS and Voxtral run all three stages in one process; the binding
    covers the process, so they cannot be split and must not be double-counted
    as separate placements.
    """
    platform = CPUOmniPlatform()

    first = bind_process(platform, "pipeline", ["pre", "engine", "vocoder"], env={})
    second = bind_process(platform, "other", ["extra"], env={})

    assert first[_BIND] == nodes[0]
    assert second[_BIND] == nodes[1]


def test_asking_twice_for_one_process_is_stable(nodes) -> None:
    platform = CPUOmniPlatform()

    first = bind_process(platform, "pipeline", ["a"], env={})
    second = bind_process(platform, "pipeline", ["a"], env={})

    assert first == second


# --- user-supplied map --------------------------------------------------


def test_a_user_map_places_the_named_stage(nodes) -> None:
    platform = CPUOmniPlatform()

    mask = bind_process(platform, "p", ["talker"], env={_MAP: "talker=2"})[_BIND]

    assert mask == nodes[2]


def test_unnamed_processes_still_spread_around_a_user_entry(nodes) -> None:
    """A partial map must not collapse the rest onto one node."""
    platform = CPUOmniPlatform()

    pinned = bind_process(platform, "b", ["talker"], env={_MAP: "talker=3"})[_BIND]
    auto = bind_process(platform, "a", ["thinker"], env={_MAP: "talker=3"})[_BIND]

    assert pinned == nodes[3]
    assert auto != pinned


def test_auto_placement_keeps_off_nodes_the_map_reserves(nodes) -> None:
    """A stage placed later on its mapped node must not find an auto worker there."""
    platform = CPUOmniPlatform()
    env = {_MAP: "talker=1"}

    auto = [
        bind_process(platform, f"p{i}", [f"s{i}"], env=env)[_BIND] for i in range(3)
    ]
    talker = bind_process(platform, "talker", ["talker"], env=env)[_BIND]

    assert nodes[1] not in auto
    assert talker == nodes[1]


@pytest.mark.parametrize(
    ("error", "match", "stages", "numa_map", "tp_size"),
    [
        (ValueError, "NUMA node", ["talker"], "talker={nodes}", 1),
        # One mask binds the whole process, so honouring both entries is
        # impossible; saying so beats binding to whichever stage came first.
        (
            cpu_numa.NumaPlacementConflict,
            "split one process",
            ["pre", "vocoder"],
            "pre=0,vocoder=2",
            1,
        ),
        (ValueError, "tp_size", ["thinker"], "thinker=0+1+2", 2),
    ],
    ids=["beyond_the_node_count", "split_one_process", "wrong_rank_count"],
)
def test_an_unusable_user_map_is_rejected(
    nodes, error, match, stages, numa_map, tp_size
) -> None:
    env = {_MAP: numa_map.format(nodes=len(nodes))}

    with pytest.raises(error, match=match):
        bind_process(CPUOmniPlatform(), "p", stages, env=env, tp_size=tp_size)


def test_agreeing_entries_in_one_process_are_fine(nodes) -> None:
    platform = CPUOmniPlatform()

    mask = bind_process(
        platform, "pipeline", ["pre", "vocoder"], env={_MAP: "pre=2,vocoder=2"}
    )

    assert mask[_BIND] == nodes[2]


@pytest.mark.parametrize("raw", ["thinker", "thinker=x", "thinker=-1", "=0"])
def test_a_malformed_map_is_rejected_with_its_own_text(raw: str) -> None:
    with pytest.raises(ValueError, match=_MAP):
        cpu_numa_topology.parse_numa_map(raw)


@pytest.mark.parametrize("raw", [None, "  "])
def test_an_empty_map_is_not_an_error(raw) -> None:
    assert cpu_numa_topology.parse_numa_map(raw) == {}


# --- deferrals ----------------------------------------------------------


def test_a_tp_group_takes_the_least_used_nodes(nodes) -> None:
    platform = CPUOmniPlatform()

    bind_process(platform, "pre", ["pre"], env={})
    bind_process(platform, "img", ["img"], env={})

    assert tp_rank_bindings(platform, {}) == [nodes[2], nodes[3]]


def test_a_user_map_lists_one_node_per_tp_rank(nodes) -> None:
    ranks = tp_rank_bindings(CPUOmniPlatform(), {_MAP: "thinker=1+3"})

    assert ranks == [nodes[1], nodes[3]]


def test_an_unreadable_topology_degrades_to_the_previous_behaviour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failing to read sysfs must not break startup — it leaves SGLang on the
    node-0 default that predates this hook.
    """
    monkeypatch.setattr(cpu_numa_topology, "numa_nodes", lambda: {})

    assert (
        CPUOmniPlatform().get_process_placement_env("p", [make_stage("s")], env={})
        == {}
    )


def test_a_process_with_no_stages_is_left_alone(nodes) -> None:
    assert CPUOmniPlatform().get_process_placement_env("p", [], env={}) == {}


# --- wiring -------------------------------------------------------------


def test_every_process_asks_the_platform_not_just_tp_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spawn-time hook used to short-circuit unless a stage had tp_size > 1.

    That suits accelerators, which place by device index and need no env below
    TP, but it left CPU — whose only placement channel *is* env — unable to say
    anything at all.
    """

    asked: list[tuple[str, list[str]]] = []

    class _Platform:
        def is_cpu(self):
            return True

        def get_stage_process_env(self, spec, env=None):
            raise AssertionError("the per-stage hook is for TP stages only")

        def get_process_placement_env(self, process_name, stage_specs, env=None):
            asked.append((process_name, [s.stage_name for s in stage_specs]))
            return {"MARKER": process_name}

    monkeypatch.setattr(stage_workers, "current_platform", _Platform())

    spec = SimpleNamespace(
        process_name="pipeline",
        stage_specs=[make_stage("pre"), make_stage("vocoder")],
    )

    assert stage_workers.get_worker_process_env(spec) == {"MARKER": "pipeline"}
    assert asked == [("pipeline", ["pre", "vocoder"])]


def test_a_tp_stage_still_must_own_its_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relaxing the gate must not relax the invariant behind it: a TP stage's
    device remap and NCCL settings assume it is the sole tenant.
    """

    monkeypatch.setattr(
        stage_workers,
        "current_platform",
        SimpleNamespace(
            is_cpu=lambda: True,
            get_stage_process_env=lambda spec, env=None: {},
            get_process_placement_env=lambda p, s, env=None: {},
        ),
    )

    spec = SimpleNamespace(
        process_name="pipeline",
        stage_specs=[make_stage("thinker", tp_size=2), make_stage("decode")],
    )

    with pytest.raises(AssertionError, match="must own their OS process"):
        stage_workers.get_worker_process_env(spec)


def test_accelerators_are_unaffected() -> None:
    """The new hook defaults to {} so CUDA and XPU behaviour cannot shift."""
    from sglang_omni.platforms.cuda import CUDAOmniPlatform
    from sglang_omni.platforms.xpu import XPUOmniPlatform

    for cls in (CUDAOmniPlatform, XPUOmniPlatform):
        platform = cls.__new__(cls)
        assert platform.get_process_placement_env("p", [make_stage("s")], env={}) == {}


def test_bound_cpus_reads_the_first_rank_range() -> None:
    assert cpu_numa_topology.bound_cpus({_BIND: "0-9"}) == set(range(10))
    assert len(cpu_numa_topology.bound_cpus({_BIND: "0-3,8|16-31"})) == 5
    # CPU engines always hand SGLang gpu_id 0, so only the first entry counts.
    assert cpu_numa_topology.bound_cpus({_BIND: "0-3|4-35"}) == {0, 1, 2, 3}
    assert cpu_numa_topology.bound_cpus({}) is None
    assert cpu_numa_topology.bound_cpus({_BIND: "all"}) is None


def make_spawn_spec(env_defaults, written_env=frozenset(), cpu_threads=None):
    stage = make_stage("pre")
    stage.env_defaults = env_defaults
    stage.written_env = written_env
    return StageWorkerProcessSpec(
        process_name="p", stage_specs=[stage], cpu_threads=cpu_threads
    )


def test_stage_numa_hints_are_consumed_before_shared_spawn_env(
    nodes, monkeypatch
) -> None:
    monkeypatch.setenv(_MAP, "tts_generation=2,vocoder=2")
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    first = make_spawn_spec({cpu_numa.STAGE_NODES_ENV: "0"}).stage_specs[0]
    first.stage_name = "tts_generation"
    second = make_stage("vocoder")
    second.env_defaults = {cpu_numa.STAGE_NODES_ENV: "1"}
    spec = StageWorkerProcessSpec("pipeline", [first, second])
    platform = CPUOmniPlatform()
    platform.plan_process_placement([spec])
    monkeypatch.setattr(stage_workers, "current_platform", platform)
    monkeypatch.setattr(stage_workers, "get_platform_spec", lambda _p: "cpu")

    assert cpu_numa.STAGE_NODES_ENV not in first.env_defaults
    assert cpu_numa.STAGE_NODES_ENV not in second.env_defaults
    assert platform.numa_plan.nodes_by_process_name["pipeline"] == [2]
    with stage_workers.patched_spawn_env(spec):
        assert os.environ[_BIND] == nodes[2]
        assert cpu_numa.STAGE_NODES_ENV not in os.environ


def spawned_omp_threads(monkeypatch, spec, bind="0-9", allowed=range(40)) -> str:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(stage_workers, "get_platform_spec", lambda _p: "cpu")
    monkeypatch.setenv(_BIND, bind)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(allowed))
    with stage_workers.patched_spawn_env(spec):
        return os.environ["OMP_NUM_THREADS"]


@pytest.mark.parametrize(
    ("defaults", "spec_kwargs", "bind", "allowed", "expected"),
    [
        # A host-sized default is capped to the bound node's 10 cores.
        ({"OMP_NUM_THREADS": "192"}, {}, "0-9", range(40), "10"),
        # A value the user wrote wins over the node cap.
        (
            {"OMP_NUM_THREADS": "192"},
            {"written_env": frozenset({"OMP_NUM_THREADS"})},
            "0-9",
            range(40),
            "192",
        ),
        # The CPU plan's fallback is capped to the node too.
        ({}, {"cpu_threads": 48}, "0-9", range(40), "10"),
        # A derived default is capped to the quota share.
        ({"OMP_NUM_THREADS": "28"}, {"cpu_threads": 4}, "0-9", range(40), "4"),
        # Only the bound CPUs the launcher allows count: 4-11 within 8-39.
        ({"OMP_NUM_THREADS": "192"}, {}, "4-11", range(8, 40), "4"),
        # A bind the launcher disallows falls back to the launcher's mask.
        ({"OMP_NUM_THREADS": "192"}, {}, "0-9", range(20, 26), "6"),
    ],
    ids=[
        "host_default_capped_to_node",
        "written_value_wins",
        "plan_fallback_capped_to_node",
        "capped_to_quota_share",
        "only_allowed_bound_cpus",
        "disallowed_bind_uses_launcher_mask",
    ],
)
def test_omp_threads_default_is_capped_to_the_cpus_a_worker_may_use(
    monkeypatch, defaults, spec_kwargs, bind, allowed, expected
) -> None:
    spec = make_spawn_spec(defaults, **spec_kwargs)

    assert spawned_omp_threads(monkeypatch, spec, bind, allowed) == expected


def test_node_cap_never_raises_an_affinity_capped_default(monkeypatch) -> None:
    spec = make_spawn_spec({"OMP_NUM_THREADS": "192"})
    spec.cpu_affinity = frozenset(range(4))

    assert spawned_omp_threads(monkeypatch, spec) == "4"


def test_a_bind_list_configured_on_the_stage_is_not_overwritten(
    monkeypatch, nodes
) -> None:
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    spec = make_spawn_spec({})

    assert _BIND not in stage_workers.get_worker_process_env(spec, {_BIND: "0-3"})


def test_a_stage_owning_child_processes_is_still_placed(monkeypatch, nodes) -> None:
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    spec = make_spawn_spec({})
    spec.stage_specs[0].allow_child_processes = True

    assert stage_workers.get_worker_process_env(spec) == {
        _BIND: nodes[0],
        cpu_numa_memory.NODE_SHARE_ENV: "1.000000",
        cpu_numa_memory.KV_WORKER_COUNT_ENV: "1",
    }


def test_map_entries_are_lscpu_node_ids_not_list_offsets(monkeypatch) -> None:
    monkeypatch.setattr(
        cpu_numa_topology, "numa_nodes", lambda: {0: "0-9", 2: "20-29", 5: "50-59"}
    )
    platform = CPUOmniPlatform()

    assert bind_process(platform, "p", ["talker"], {_MAP: "talker=5"})[_BIND] == "50-59"
    with pytest.raises(ValueError, match="NUMA node"):
        bind_process(platform, "q", ["thinker"], {_MAP: "thinker=1"})


def test_an_explicit_bind_list_counts_against_auto_placement(nodes) -> None:
    platform = CPUOmniPlatform()

    assert _BIND not in bind_process(platform, "pinned", ["a"], {_BIND: "0-9"})

    assert bind_process(platform, "auto", ["b"], {})[_BIND] == nodes[1]


def test_the_spawning_thread_runs_on_the_bound_node(monkeypatch) -> None:
    calls = mock_allowed_cpus(monkeypatch, range(40))
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    monkeypatch.setenv(_BIND, "4-6")

    with stage_workers.spawn_affinity(make_spawn_spec({})):
        pass

    assert calls == [{4, 5, 6}, set(range(40))]


def test_a_worker_without_sglang_is_still_moved_onto_its_node(monkeypatch) -> None:
    applied = mock_allowed_cpus(monkeypatch, range(40))
    monkeypatch.setattr(cpu_numa_worker, "get_cpu_ids_by_node", lambda: [])
    monkeypatch.delenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, raising=False)
    monkeypatch.setenv(_BIND, "4-6")

    cpu_numa_worker.apply_bound_affinity()

    assert applied == [{4, 5, 6}]


def test_affinity_is_left_alone_when_the_topology_cannot_be_cached(
    monkeypatch,
) -> None:
    def unreadable():
        raise RuntimeError("no lscpu")

    applied = mock_allowed_cpus(monkeypatch, range(40))
    monkeypatch.setattr(cpu_numa_worker, "get_cpu_ids_by_node", unreadable)
    monkeypatch.delenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, raising=False)
    monkeypatch.setenv(_BIND, "0-3")

    cpu_numa_worker.apply_bound_affinity()

    assert applied == []


def test_the_child_caches_the_topology_under_the_launchers_mask(monkeypatch) -> None:
    masks = mock_allowed_cpus(monkeypatch, {4, 5, 6})
    monkeypatch.setattr(
        cpu_numa_worker, "get_cpu_ids_by_node", lambda: masks.append({-1}) or []
    )
    monkeypatch.setattr(cpu_numa_topology, "numa_nodes", lambda: {})
    monkeypatch.setenv(_BIND, "4-6")
    monkeypatch.setenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, "0-39")

    cpu_numa_worker.apply_bound_affinity()

    assert masks == [set(range(40)), {-1}, {4, 5, 6}]
    assert cpu_numa_worker.LAUNCHER_CPUS_ENV not in os.environ


def test_a_node_count_mismatch_with_sglang_is_warned_about(
    monkeypatch, caplog, nodes
) -> None:
    mock_allowed_cpus(monkeypatch, range(40))
    monkeypatch.setattr(
        cpu_numa_worker, "get_cpu_ids_by_node", lambda: ["0-9", "10-19"]
    )
    monkeypatch.delenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, raising=False)
    monkeypatch.setenv(_BIND, "0-9")

    with caplog.at_level("WARNING"):
        cpu_numa_worker.apply_bound_affinity()

    assert "SGLang sees 2 NUMA nodes but 4 have allowed CPUs" in caplog.text


def test_an_unbound_worker_never_reads_the_launcher_affinity(monkeypatch) -> None:
    def unavailable(_pid):
        raise AttributeError("no sched_getaffinity on this OS")

    monkeypatch.setattr(
        stage_workers, "current_platform", SimpleNamespace(is_cpu=lambda: False)
    )
    monkeypatch.setattr(os, "sched_getaffinity", unavailable)

    with stage_workers.spawn_affinity(make_spawn_spec({})):
        pass


def test_the_child_sees_the_launchers_full_mask_during_spawn(monkeypatch) -> None:
    mock_allowed_cpus(monkeypatch, range(8))
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    monkeypatch.setenv(_BIND, "4-6")
    monkeypatch.delenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, raising=False)

    with stage_workers.spawn_affinity(make_spawn_spec({})):
        assert os.environ[cpu_numa_worker.LAUNCHER_CPUS_ENV] == "0,1,2,3,4,5,6,7"

    assert cpu_numa_worker.LAUNCHER_CPUS_ENV not in os.environ


def test_bound_affinity_never_leaves_the_launchers_allocation(monkeypatch) -> None:
    applied = mock_allowed_cpus(monkeypatch, {4, 5, 6, 7})
    monkeypatch.setattr(cpu_numa_worker, "get_cpu_ids_by_node", lambda: [])
    monkeypatch.setenv(_BIND, "6-9")
    monkeypatch.setenv(cpu_numa_worker.LAUNCHER_CPUS_ENV, "4-7")

    cpu_numa_worker.apply_bound_affinity()

    assert applied[-1] == {6, 7}


def test_replica_instances_use_the_logical_stage_map_entry(nodes) -> None:
    platform = CPUOmniPlatform()
    env = {_MAP: "talker=2,talker@r1=3"}

    replicas = [
        bind_process(platform, f"talker@r{i}", [f"talker@r{i}"], env)[_BIND]
        for i in range(2)
    ]

    assert replicas == [nodes[2], nodes[3]]


def test_binding_hook_widens_the_mask_to_the_bound_range(monkeypatch) -> None:
    applied = mock_allowed_cpus(monkeypatch, range(40))
    calls: list[str] = []
    monkeypatch.setattr(
        sglang_bootstrap,
        "_init_cpu_threads_env",
        lambda **kwargs: calls.append("pinned"),
    )
    monkeypatch.setattr(
        sglang_bootstrap,
        cpu_numa_worker.WIDEN_HOOK_MARKER,
        False,
        raising=False,
    )

    assert cpu_numa_worker.install_binding_hook(sglang_bootstrap)
    assert not cpu_numa_worker.install_binding_hook(sglang_bootstrap)
    sglang_bootstrap._init_cpu_threads_env(  # noqa: leading-underscore  # upstream name
        local_omp_cpuid="0-3", dist_init_method=None
    )

    assert calls == ["pinned"]
    assert applied == [{0, 1, 2, 3}]


def test_importing_the_platforms_leaves_sglang_bootstrap_to_engine_workers() -> None:
    probe = (
        "import sys, sglang_omni.platforms; "
        "print('sglang.srt.distributed.bootstrap' in sys.modules)"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip().splitlines()[-1] == "False"


def install_test_binding_hook(monkeypatch, pinned: list) -> None:
    monkeypatch.setattr(
        sglang_bootstrap,
        "_init_cpu_threads_env",
        lambda **kwargs: pinned.append(kwargs["local_omp_cpuid"]),
    )
    monkeypatch.setattr(
        sglang_bootstrap,
        cpu_numa_worker.WIDEN_HOOK_MARKER,
        False,
        raising=False,
    )
    cpu_numa_worker.install_binding_hook(sglang_bootstrap)


def test_binding_hook_pins_only_the_thread_budget(monkeypatch, nodes) -> None:
    pinned: list = []
    applied = mock_allowed_cpus(monkeypatch, range(40))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    install_test_binding_hook(monkeypatch, pinned)

    bind_threads = (
        sglang_bootstrap._init_cpu_threads_env
    )  # noqa: leading-underscore  # upstream name
    bind_threads(local_omp_cpuid="0-9")
    bind_threads(local_omp_cpuid=list(range(8)))
    # A bind spanning several nodes is kept whole rather than cut to the budget.
    bind_threads(local_omp_cpuid="0-19")
    monkeypatch.setenv("OMP_NUM_THREADS", "0")
    bind_threads(local_omp_cpuid="0-3")

    assert pinned == [
        "0,1,2,3",
        [0, 1, 2, 3],
        ",".join(map(str, range(20))),
        "0",
    ]
    assert applied == [set(range(10)), set(range(8)), set(range(20)), set(range(4))]


def test_binding_hook_never_pins_outside_the_allowed_cpus(monkeypatch) -> None:
    pinned: list = []
    mock_allowed_cpus(monkeypatch, {0, 1})
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    install_test_binding_hook(monkeypatch, pinned)

    bind_threads = (
        sglang_bootstrap._init_cpu_threads_env
    )  # noqa: leading-underscore  # upstream name
    bind_threads(local_omp_cpuid="0-3")
    assert pinned == ["0,1"]

    with pytest.raises(RuntimeError, match="outside the CPUs"):
        bind_threads(local_omp_cpuid="8-9")


def test_non_cpu_platforms_never_reach_the_cpu_hooks(monkeypatch) -> None:
    def _forbidden(*_args, **_kwargs):
        raise AssertionError("CPU-only hook called on an accelerator")

    monkeypatch.setattr(
        stage_workers,
        "current_platform",
        SimpleNamespace(
            is_cpu=lambda: False,
            get_stage_process_env=lambda spec, env=None: {"STAGE": "1"},
            get_process_placement_env=_forbidden,
            get_process_cpu_mask=_forbidden,
            prepare_worker_process=_forbidden,
        ),
    )
    monkeypatch.setattr(stage_workers, "get_platform_spec", lambda _p: "gpu")

    plain = SimpleNamespace(
        process_name="p", stage_specs=[make_stage("a")], cpu_threads=None
    )
    tp = SimpleNamespace(
        process_name="p", stage_specs=[make_stage("a", tp_size=2)], cpu_threads=None
    )
    assert stage_workers.get_worker_process_env(plain) == {}
    assert stage_workers.get_worker_process_env(tp) == {"STAGE": "1"}

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    spec = make_spawn_spec({"OMP_NUM_THREADS": "192"})
    with stage_workers.patched_spawn_env(spec):
        assert os.environ["OMP_NUM_THREADS"] == "192"


def test_node_core_count_is_the_smallest_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cpu_numa_topology, "numa_nodes", lambda: {0: "0-31,128-159", 1: "32-47"}
    )

    assert cpu_numa_topology.node_core_count() == 16


@pytest.mark.parametrize(
    ("cpu_quota", "node_budget", "expected"),
    [(384, 32, 32), (28, 64, 4)],
    ids=["node_budget_not_host_share", "cpu_quota_share"],
)
def test_cpu_thread_plan_is_bounded_by_the_node_budget_and_quota(
    monkeypatch, cpu_quota, node_budget, expected
) -> None:
    monkeypatch.setattr(mp_runner, "effective_cpu_count", lambda: cpu_quota)
    monkeypatch.setattr(
        mp_runner,
        "current_platform",
        SimpleNamespace(
            get_process_thread_budget=lambda: node_budget,
            get_process_reserved_threads=lambda _name: None,
            plan_process_placement=lambda _specs: None,
        ),
    )
    specs = [
        StageWorkerProcessSpec(f"p{i}", [StageLaunchConfig(f"s{i}")]) for i in range(7)
    ]

    mp_runner.apply_cpu_thread_plan([SimpleNamespace(process_specs=specs)])

    assert {spec.cpu_threads for spec in specs} == {expected}


@pytest.mark.parametrize(
    ("cpu_quota", "expected"),
    [(None, 32), (64, 32), (28, 14)],
    ids=["node_cores_not_host_share", "quota_covers_the_engines", "quota_share"],
)
def test_cpu_thread_plan_gives_an_engine_its_reserved_cores(
    monkeypatch, cpu_quota, expected
) -> None:
    monkeypatch.setattr(mp_runner, "effective_cpu_count", lambda: 128)
    monkeypatch.setattr(mp_runner, "cgroup_cpu_quota_count", lambda: cpu_quota)
    monkeypatch.setattr(
        mp_runner,
        "current_platform",
        SimpleNamespace(
            get_process_thread_budget=lambda: 32,
            get_process_reserved_threads=lambda name: (
                32 if name in ("p0", "p1") else None
            ),
            plan_process_placement=lambda _specs: None,
        ),
    )
    # Two engines beside five light workers, as in Qwen3-Omni; the quota is split between the engines only.
    specs = [
        StageWorkerProcessSpec(
            f"p{i}", [StageLaunchConfig(f"s{i}", holds_kv_cache=i < 2)]
        )
        for i in range(7)
    ]

    mp_runner.apply_cpu_thread_plan([SimpleNamespace(process_specs=specs)])

    # The host-wide share of 128 CPUs over 7 processes is 18.
    assert [spec.cpu_threads for spec in specs] == [expected] * 2 + [18] * 5


def test_planning_a_pipeline_forgets_earlier_placements(nodes) -> None:
    platform = CPUOmniPlatform()
    assert bind_process(platform, "old", ["old"], {})[_BIND] == nodes[0]

    platform.plan_process_placement([])

    assert bind_process(platform, "new", ["new"], {})[_BIND] == nodes[0]


@pytest.mark.parametrize(
    ("pinned_env", "other_workers", "auto_node"),
    [
        ({_BIND: "0-9"}, 1, 2),
        ({_MAP: "pinned=0"}, 1, 2),
        ({_MAP: "pinned=0", _BIND: "20-29"}, 0, 0),
    ],
    ids=["explicit_bind", "numa_map", "numa_map_beside_explicit_bind"],
)
def test_planning_reserves_the_nodes_a_later_worker_pins(
    monkeypatch, nodes, pinned_env, other_workers, auto_node
) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    platform = CPUOmniPlatform()
    pinned = make_spawn_spec(pinned_env)
    pinned.process_name = "pinned"
    pinned.stage_specs[0].stage_name = "pinned"

    platform.plan_process_placement(
        [make_spawn_spec({}) for _ in range(other_workers)] + [pinned]
    )

    assert bind_process(platform, "auto", ["a"], {})[_BIND] == nodes[auto_node]


def test_an_explicit_bind_on_smt_siblings_still_claims_its_node(monkeypatch) -> None:
    monkeypatch.setattr(os.path, "isdir", lambda path: path.endswith("node0"))
    lscpu = "\n".join(
        ["# CPU,Core,Socket,Node"]
        + [f"{cpu},{cpu},0,{cpu // 2}" for cpu in range(4)]
        + [f"{cpu + 4},{cpu},0,{cpu // 2}" for cpu in range(4)]
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: lscpu)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.delenv(_BIND, raising=False)
    platform = CPUOmniPlatform()
    pinned = make_spawn_spec({_BIND: "4,5"})
    pinned.process_name = "pinned"

    platform.plan_process_placement([pinned])

    assert bind_process(platform, "auto", ["a"], {})[_BIND] == "2,3"


@pytest.mark.parametrize(
    ("rows", "allowed", "expected"),
    [
        # Nodes come from the Node column, not from cache-block boundaries.
        (
            [(cpu, cpu, cpu // 4) for cpu in range(8)]
            + [(cpu + 8, cpu, cpu // 4) for cpu in range(8)],
            set(range(16)),
            {0: "0,1,2,3", 1: "4,5,6,7"},
        ),
        # A node stays visible when only its second SMT siblings are allowed.
        (
            [(cpu, cpu % 4, cpu % 4 // 2) for cpu in range(4)]
            + [(cpu + 4, cpu, cpu // 2) for cpu in range(4)],
            {0, 1, 6, 7},
            {0: "0,1", 1: "6,7"},
        ),
    ],
    ids=["node_column", "second_sibling_only"],
)
def test_numa_nodes_come_from_the_allowed_cpus_node_column(
    monkeypatch, rows, allowed, expected
) -> None:
    lscpu = "\n".join(
        ["# CPU,Core,Socket,Node"]
        + [f"{cpu},{core},0,{node}" for cpu, core, node in rows]
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: lscpu)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: allowed)

    assert cpu_numa_topology.numa_nodes() == expected


def test_planning_places_tp_groups_then_kv_workers_before_light_stages(
    monkeypatch, nodes
) -> None:
    """A KV worker listed after light stages must still get a free node, or two engines pin their OMP threads to the same cores."""
    monkeypatch.delenv(_BIND, raising=False)
    platform = CPUOmniPlatform()

    def process(name: str, tp_size: int = 1, tp_rank: int = 0, kv: bool = False):
        stage = make_stage(name.split("_")[0], tp_size, tp_rank)
        stage.env_defaults = {}
        stage.holds_kv_cache = kv
        return StageWorkerProcessSpec(process_name=name, stage_specs=[stage])

    singles = [process("pre"), process("img"), process("talker", kv=True)]
    ranks = [process(f"thinker_tp{r}", tp_size=2, tp_rank=r, kv=True) for r in range(2)]
    platform.plan_process_placement(singles + ranks)

    single_masks = [
        bind_process(platform, spec.process_name, [spec.stage_specs[0].stage_name], {})[
            _BIND
        ]
        for spec in singles
    ]

    assert tp_rank_bindings(platform, {}) == nodes[:2]
    assert single_masks == [nodes[3], nodes[0], nodes[2]]


def test_bound_nodes_cover_the_strict_bind_range(nodes) -> None:
    assert cpu_numa_topology.binding_range({_BIND: nodes[1]}) == [1]
    # The bind covers nodes 0 and 2; SGLang's membind range also takes node 1.
    assert cpu_numa_topology.binding_range({_BIND: "0-4,20-24"}) == [0, 1, 2]
    assert cpu_numa_topology.bound_nodes({_BIND: nodes[1]}) == list(range(6))
    assert cpu_numa_topology.bound_nodes({}) is None


@pytest.mark.parametrize("existing", [[0, 2], [0, 1, 2], []])
def test_bound_nodes_distinguishes_sparse_and_memory_only_nodes(
    monkeypatch: pytest.MonkeyPatch, existing: list[int]
) -> None:
    monkeypatch.setattr(
        cpu_numa_topology, "read_lscpu", lambda: [(0, 0, 0, 0), (20, 1, 0, 2)]
    )
    node_dirs = {f"/sys/devices/system/node/node{i}" for i in existing}
    monkeypatch.setattr(os.path, "isdir", node_dirs.__contains__)

    assert cpu_numa_topology.binding_range({_BIND: "0,20"}) == (existing or None)


def test_memory_cpuset_limits_memory_not_placement(nodes, memory_status) -> None:
    memory_status.side_effect = mock_open(read_data="Mems_allowed_list:\t1,3\n")
    platform = CPUOmniPlatform()
    assert cpu_numa_topology.bound_nodes({_BIND: "0,20"}) == [1, 3]
    bind_process(platform, "explicit", ["a"], {_BIND: "0,20"})
    auto = bind_process(platform, "auto", ["b"], {})
    assert auto[_BIND] == nodes[3]
    assert auto[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"
    shared = bind_process(platform, "shared", ["c"], {_MAP: "c=1"})
    assert shared[cpu_numa_memory.NODE_SHARE_ENV] == "0.333333"


def test_partial_memory_cpuset_counts_remote_peers(nodes, memory_status) -> None:
    memory_status.side_effect = mock_open(read_data="Mems_allowed_list:\t0,2\n")
    platform = CPUOmniPlatform()
    mixed = {_BIND: "0,10"}
    bind_process(platform, "mixed", ["a"], mixed)
    peer = bind_process(platform, "peer", ["b"], {_MAP: "b=2"})
    assert cpu_numa_topology.bound_nodes(mixed) == [0, 2]
    assert cpu_numa_topology.bound_nodes(peer) == [0, 2]
    assert peer[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"
    updated = bind_process(platform, "mixed", ["a"], mixed)
    assert updated[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"


def test_disjoint_cpu_bindings_share_allowed_memory(nodes, memory_status) -> None:
    memory_status.side_effect = mock_open(read_data="Mems_allowed_list:\t0,2\n")
    platform = CPUOmniPlatform()
    bind_process(platform, "a", ["a"], {_MAP: "a=0"})
    second = bind_process(platform, "b", ["b"], {_MAP: "b=2"})
    first = bind_process(platform, "a", ["a"], {_MAP: "a=0"})

    for env in (first, second):
        assert cpu_numa_topology.bound_nodes(env) == [0, 2]
        assert env[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"


def test_unresolved_kv_worker_counts_toward_node_share() -> None:
    plan = cpu_numa.NumaPlacementPlan(kv_process_names=frozenset({"a", "b"}))
    plan.nodes_by_process_name["a"] = [0]

    assert plan.memory_share_env("a")[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"


@pytest.mark.parametrize("remote", [{}, {_BIND: "10-19"}, {_MAP: "b=1"}])
def test_remote_cpus_share_local_memory(nodes, memory_status, remote) -> None:
    memory_status.side_effect = mock_open(read_data="Mems_allowed_list:\t0\n")
    platform = CPUOmniPlatform()
    bind_process(platform, "a", ["a"], {})
    second = {**remote, **bind_process(platform, "b", ["b"], remote)}
    first = bind_process(platform, "a", ["a"], {})
    assert first[_BIND] == nodes[0]
    assert second[_BIND] == nodes[1]
    for env in (first, second):
        assert cpu_numa_topology.bound_nodes(env) == [0]
        assert env[cpu_numa_memory.NODE_SHARE_ENV] == "0.500000"


@pytest.mark.parametrize(
    ("binding", "allowed", "threads"),
    [("10-19", "0", 4), ("0,10", "0,2", 2), ("0,20", "0,2", 2)],
)
def test_remote_worker_skips_only_native_membind(
    nodes, memory_status, monkeypatch, binding, allowed, threads
) -> None:
    memory_status.side_effect = mock_open(read_data=f"Mems_allowed_list:\t{allowed}\n")
    mock_allowed_cpus(monkeypatch, cpu_utils.parse_cpu_list(binding))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    set_threads = Mock()
    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    # Use an operator available even on test hosts without the CPU extension.
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "init_cpu_threads_env",
        torch.ops.aten.numel,
        raising=False,
    )
    initialized = Mock()

    def bootstrap_threads(*, local_omp_cpuid: str, dist_init_method: str) -> None:
        torch.ops.sgl_kernel.init_cpu_threads_env(local_omp_cpuid)
        initialized(dist_init_method)

    bootstrap = SimpleNamespace(_init_cpu_threads_env=bootstrap_threads)
    cpu_numa_worker.install_binding_hook(bootstrap)
    bootstrap._init_cpu_threads_env(  # noqa: leading-underscore  # upstream name
        local_omp_cpuid=binding, dist_init_method="test"
    )
    set_threads.assert_called_once_with(threads)
    initialized.assert_called_once_with("test")


def test_process_node_bytes_counts_only_the_bound_nodes(monkeypatch) -> None:
    numa_maps = (
        "00400000 default file=/bin/x mapped=2 N0=2 kernelpagesize_kB=4\n"
        "7f00 default anon=10 dirty=10 N0=4 N1=6 kernelpagesize_kB=4\n"
        "7f10 default anon=1 N1=1 kernelpagesize_kB=2048\n"
    )
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: io.StringIO(numa_maps))

    assert cpu_numa_memory.process_node_bytes([0]) == (2 + 4) * 4 * 1024
    assert cpu_numa_memory.process_node_bytes([1]) == (6 * 4 + 2048) * 1024


def test_node_share_counts_only_the_kv_workers_on_the_node(nodes, monkeypatch) -> None:
    """A light worker beside an engine must not shrink the engine's KV budget, which left too little for its weights."""
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    numa_map = {_MAP: "a=0,b=0,c=0"}
    platform = CPUOmniPlatform()
    specs = [make_spawn_spec(numa_map) for _ in range(3)]
    for spec, name in zip(specs, "abc"):
        spec.process_name = name
        spec.stage_specs[0].stage_name = name
    specs[0].stage_specs[0].holds_kv_cache = True
    specs[2].stage_specs[0].holds_kv_cache = True
    platform.plan_process_placement(specs)
    # The engines split the node's cores, and the light worker keeps the whole node.
    expected_cpus = {"a": "0,1,2,3,4", "b": nodes[0], "c": "5,6,7,8,9"}
    expected_threads = {"a": 5, "b": None, "c": 5}

    for spec in specs:
        env = platform.get_process_placement_env(
            spec.process_name, spec.stage_specs, env=numa_map
        )
        assert env[_BIND] == expected_cpus[spec.process_name]
        assert float(env[cpu_numa_memory.NODE_SHARE_ENV]) == pytest.approx(0.5)
        assert env[cpu_numa_memory.KV_WORKER_COUNT_ENV] == "2"
        assert (
            platform.get_process_reserved_threads(spec.process_name)
            == expected_threads[spec.process_name]
        )


def test_node_share_does_not_round_up_with_six_workers() -> None:
    planner = cpu_numa.NumaPlacementPlan()
    planner.nodes_by_process_name = {f"worker{i}": [0] for i in range(6)}
    planner.kv_process_names = set(planner.nodes_by_process_name)

    share = float(planner.memory_share_env("worker0")[cpu_numa_memory.NODE_SHARE_ENV])

    assert 0 < share * 6 <= 1


def test_a_stage_gpu_its_own_env_map_overrides_is_left_free(monkeypatch) -> None:
    """--talker_ar.gpu 1 beneath a stage env map talker_ar=0 must not keep node 1 from the thinker."""
    topology = {0: "0-15", 1: "16-31"}
    monkeypatch.setattr(cpu_numa_topology, "numa_nodes", lambda: dict(topology))
    monkeypatch.setattr(
        cpu_numa_topology,
        "read_lscpu",
        lambda: [
            (cpu, cpu, 0, node)
            for node, ids in topology.items()
            for cpu in cpu_utils.parse_cpu_list(ids)
        ],
    )
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    thinker = make_spawn_spec({})
    thinker.process_name = "thinker"
    thinker.stage_specs[0].stage_name = "thinker"
    thinker.stage_specs[0].holds_kv_cache = True
    talker = make_spawn_spec({cpu_numa.STAGE_NODES_ENV: "1", _MAP: "talker_ar=0"})
    talker.process_name = "talker_ar"
    talker.stage_specs[0].stage_name = "talker_ar"
    talker.stage_specs[0].holds_kv_cache = True
    platform = CPUOmniPlatform()

    platform.plan_process_placement([thinker, talker])

    assert platform.numa_plan.nodes_by_process_name == {
        "talker_ar": [0],
        "thinker": [1],
    }


@pytest.mark.parametrize("pinned_first", [False, True])
def test_global_map_overridden_by_stage_binding_does_not_reserve_node(
    nodes, monkeypatch, pinned_first
) -> None:
    """A global map must not reserve a node overridden by a stage's explicit bind."""
    monkeypatch.setattr(
        cpu_numa_topology, "numa_nodes", lambda: {0: nodes[0], 1: nodes[1]}
    )
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.setenv(_MAP, "pinned=0")
    pinned = make_spawn_spec({_BIND: nodes[1]})
    pinned.process_name = "pinned"
    pinned.stage_specs[0].stage_name = "pinned"
    pinned.stage_specs[0].holds_kv_cache = True
    auto = make_spawn_spec({})
    auto.process_name = "auto"
    auto.stage_specs[0].stage_name = "auto"
    auto.stage_specs[0].holds_kv_cache = True
    platform = CPUOmniPlatform()

    platform.plan_process_placement([pinned, auto] if pinned_first else [auto, pinned])

    assert platform.numa_plan.nodes_by_process_name == {"pinned": [1], "auto": [0]}


def test_only_kv_workers_sharing_a_node_are_warned_about(
    nodes, monkeypatch, caplog
) -> None:
    """Light workers are not pinned per core, so only a second engine on a node is worth a warning."""
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    numa_map = {_MAP: "a=0,b=0,c=0,d=0"}
    specs = [make_spawn_spec(numa_map) for _ in range(4)]
    for spec, name in zip(specs, "abcd"):
        spec.process_name = name
        spec.stage_specs[0].stage_name = name
    specs[0].stage_specs[0].holds_kv_cache = True
    specs[2].stage_specs[0].holds_kv_cache = True

    with caplog.at_level("WARNING"):
        CPUOmniPlatform().plan_process_placement(specs)

    warnings = [
        r.getMessage() for r in caplog.records if "shares NUMA" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert warnings[0].startswith("KV worker c shares NUMA node 0 with KV worker(s) a;")


def test_only_stages_the_user_gave_a_static_fraction_keep_sglang_sizing() -> None:
    """A builder default such as Whisper's mem_fraction_static=0.85 must not count as the user's choice."""

    class EngineStagesConfig(PipelineConfig):
        stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
            "thinker": EngineStageConfig,
            "talker": EngineStageConfig,
        }

    patches = ConfigPatchSet()
    for path, kind in (
        ("stages.thinker.engine.mem_fraction_static", SourceKind.YAML_FILE),
        ("stages.talker.engine.mem_fraction_static", SourceKind.CLI_FLAG),
    ):
        patches.add(
            ConfigPatch.create(
                path, 0.5, ConfigSource(kind, "user"), root=EngineStagesConfig
            )
        )
    writes = serve.cpu_stage_env_writes(
        stage_gpus={},
        mem_fraction_static_stages=serve.mem_fraction_static_stages(patches),
    )

    assert writes == {
        f"stages.{name}.env.{cpu_numa_memory.MEM_FRACTION_STATIC_SET_ENV}": "1"
        for name in ("thinker", "talker")
    }


def numa_budget_gib(
    monkeypatch: pytest.MonkeyPatch,
    *,
    node_free_gib: int,
    share: float,
    node_total_gib: int = 250,
    process_node_gib: int = 50,
    declared_fraction: float | None = None,
    peer_budget_gib: float | None = None,
    cgroup_gib: list[tuple[int, int]] | None = None,
    worker_count: int = 1,
    resident_gib: int = 50,
    reductions: list | None = None,
    bound: bool = True,
    peer_bound: bool = True,
    node_stats_gib: dict[int, tuple[int, int]] | None = None,
    inactive_file_gib: dict[int, int] | None = None,
    unreadable: str | None = None,
) -> float | None:
    gib = 1 << 30
    gib_in_kibibytes = gib // 1024
    stats = node_stats_gib or {3: (node_total_gib, node_free_gib)}
    inactive_file_gib = inactive_file_gib or {}
    monkeypatch.setattr(
        cpu_numa_topology, "bound_nodes", lambda: list(stats) if bound else None
    )

    def node_meminfo(node: int) -> dict[str, int]:
        total, free = stats[node]
        inactive = inactive_file_gib.get(node, 0)
        return {
            **({"MemTotal": total * gib_in_kibibytes} if unreadable != "total" else {}),
            **(
                {"MemFree": (free - inactive) * gib_in_kibibytes}
                if unreadable != "free"
                else {}
            ),
            "Inactive(file)": inactive * gib_in_kibibytes,
        }

    monkeypatch.setattr(cpu_numa_memory, "read_node_meminfo_kibibytes", node_meminfo)
    monkeypatch.setattr(
        cpu_numa_memory, "process_node_bytes", lambda _n: process_node_gib * gib
    )
    monkeypatch.setattr(
        cpu_numa_memory, "process_resident_bytes", lambda: resident_gib * gib
    )
    monkeypatch.setattr(cpu_numa_memory, "node_memory_share", lambda: share)
    monkeypatch.setattr(
        runner, "get_schedule", lambda: SimpleNamespace(mem_fraction_static=0.9)
    )
    cgroups = [(limit * gib, used * gib) for limit, used in cgroup_gib or []]
    monkeypatch.setattr(runner, "cgroup_memory_limits_and_usage", lambda: cgroups)
    monkeypatch.setenv(cpu_numa_memory.KV_WORKER_COUNT_ENV, str(worker_count))
    world_size = 1 if peer_budget_gib is None else 2
    monkeypatch.setattr(
        runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=world_size, cpu_group=None)
        ),
    )

    if peer_budget_gib is not None:
        agreed_on_binding = []

        def all_reduce_min(tensor, op, group) -> None:
            if not agreed_on_binding:
                agreed_on_binding.append(True)
                tensor.fill_(min(tensor.item(), int(peer_bound)))
                return
            else:
                pass
            if reductions is not None:
                reductions.append(tensor.item())
            else:
                pass
            tensor.fill_(min(tensor.item(), int(peer_budget_gib * gib)))

        monkeypatch.setattr(runner.torch.distributed, "all_reduce", all_reduce_min)
    configurator = SimpleNamespace(total_gpu_memory_fraction=declared_fraction)
    configurator.cgroup_budget_bytes = functools.partial(
        runner.OmniKVCacheConfigurator.cgroup_budget_bytes, configurator
    )
    configurator.min_across_tp_ranks = (
        runner.OmniKVCacheConfigurator.min_across_tp_ranks
    )
    configurator.shared_budget = functools.partial(
        runner.OmniKVCacheConfigurator.shared_budget, configurator
    )
    available = runner.OmniKVCacheConfigurator.profile_available_bytes_from_numa_nodes(
        configurator
    )
    return None if available is None else available / gib


@pytest.mark.parametrize(
    ("kwargs", "expected_gib"),
    [
        # 250 * 0.9 * 0.5 - 50 = 62.5; the free-memory cap 200 - 25 is looser.
        ({"node_free_gib": 200, "share": 0.5}, 62.5),
        # Budget 250 * 0.9 - 50 = 175, but only 100 - 25 of the node is free.
        ({"node_free_gib": 100, "share": 1.0}, 75),
        (
            {"node_free_gib": 100, "share": 0.5, "peer_budget_gib": 60},
            37.5,
        ),
        (
            {
                "node_total_gib": 100,
                "node_free_gib": 40,
                "process_node_gib": 10,
                "share": 0.5,
                "peer_budget_gib": 30,
            },
            15,
        ),
        # A declared stage fraction replaces the share: 250 * 0.4 - 50.
        ({"node_free_gib": 200, "share": 1.0, "declared_fraction": 0.4}, 50),
        # Declared fraction: no slack off a 100 GiB free node.
        ({"node_free_gib": 100, "share": 1.0, "declared_fraction": 0.4}, 50),
        (
            {"node_free_gib": 80, "share": 0.5, "declared_fraction": 0.4},
            40,
        ),
        # Container: (200 * 0.9 - 80 GiB loaded) split between 2 workers.
        (
            {
                "node_free_gib": 200,
                "share": 1.0,
                "cgroup_gib": [(200, 80)],
                "worker_count": 2,
            },
            50,
        ),
        # Declared fraction: 20 GiB container headroom split between 2 workers.
        (
            {
                "node_free_gib": 200,
                "share": 1.0,
                "declared_fraction": 0.4,
                "cgroup_gib": [(400, 380)],
                "worker_count": 2,
            },
            10,
        ),
        # Node-local usage is 50 GiB, but the container must charge all 75 GiB RSS.
        (
            {
                "node_free_gib": 200,
                "share": 1.0,
                "declared_fraction": 0.4,
                "cgroup_gib": [(200, 80)],
                "resident_gib": 75,
            },
            5,
        ),
        # The leaf has less raw headroom, but the parent leaves less at the 0.9 fraction:
        # leaf 220 * 0.9 - 150 = 48, parent 1000 * 0.9 - 880 = 20.
        (
            {
                "node_free_gib": 200,
                "share": 1.0,
                "cgroup_gib": [(220, 150), (1000, 880)],
            },
            20,
        ),
        # Tensor-parallel ranks size the pool by the smallest budget among them.
        ({"node_free_gib": 200, "share": 1.0, "peer_budget_gib": 80}, 80),
    ],
    ids=[
        "static_share",
        "free_cap",
        "shared_free_cap_tp",
        "shared_free_cap_review_example",
        "declared_fraction",
        "declared_fraction_no_slack",
        "declared_fraction_shared_free_cap",
        "cgroup_remaining_per_worker",
        "cgroup_declared_headroom",
        "cgroup_declared_full_rss",
        "cgroup_tightest_after_fraction",
        "tp_minimum",
    ],
)
def test_numa_budget(monkeypatch, kwargs, expected_gib) -> None:
    assert numa_budget_gib(monkeypatch, **kwargs) == pytest.approx(expected_gib)


def test_numa_budget_caps_each_possible_allocation_node(monkeypatch) -> None:
    # Either worker may allocate entirely on node 2, even if its CPUs are on node 0.
    budget = numa_budget_gib(
        monkeypatch,
        node_free_gib=0,
        node_stats_gib={0: (100, 90), 2: (100, 35)},
        process_node_gib=20,
        share=0.5,
    )
    assert budget == pytest.approx(12.5)


def test_numa_budget_counts_reclaimable_inactive_file_cache(monkeypatch) -> None:
    assert numa_budget_gib(
        monkeypatch, node_free_gib=100, inactive_file_gib={3: 20}, share=1.0
    ) == pytest.approx(75)


@pytest.mark.parametrize("unreadable", ["allowed", "total", "free"])
def test_numa_budget_fails_closed_when_node_memory_is_unreadable(
    monkeypatch, memory_status, unreadable
) -> None:
    if unreadable == "allowed":
        memory_status.side_effect = mock_open(read_data="")
    else:
        pass
    reductions: list = []

    with pytest.raises(RuntimeError, match="Cannot read"):
        numa_budget_gib(
            monkeypatch,
            node_free_gib=200,
            share=0.5,
            peer_budget_gib=80,
            reductions=reductions,
            unreadable=unreadable,
        )

    assert reductions == [0]


@pytest.mark.parametrize(
    ("declared_fraction", "expected_fraction"),
    [(None, "0.450"), (0.4, "0.400")],
)
def test_numa_budget_logs_share_and_fraction(
    monkeypatch, caplog, declared_fraction, expected_fraction
) -> None:
    with caplog.at_level("INFO", logger=runner.__name__):
        numa_budget_gib(
            monkeypatch,
            node_free_gib=200,
            share=0.5,
            declared_fraction=declared_fraction,
        )

    assert "node_memory_share=0.500" in caplog.text
    assert f"budget_fraction={expected_fraction}" in caplog.text


@pytest.mark.parametrize(
    "kwargs",
    [{"bound": False}, {"peer_bound": False}],
    ids=["own_rank_unbound", "peer_rank_unbound"],
)
def test_numa_budget_falls_back_on_every_rank_when_one_is_unbound(
    monkeypatch, kwargs
) -> None:
    reductions: list = []

    assert (
        numa_budget_gib(
            monkeypatch,
            node_free_gib=200,
            share=1.0,
            peer_budget_gib=80,
            reductions=reductions,
            **kwargs,
        )
        is None
    )
    assert reductions == []


@pytest.mark.parametrize(
    ("kwargs", "match", "joins_reduction"),
    [
        # It still joins the all_reduce its peers wait in.
        (
            {"node_free_gib": 20, "share": 1.0, "peer_budget_gib": 80},
            "NUMA nodes leave no KV-cache headroom",
            True,
        ),
        # A peer without headroom reduces to zero here.
        (
            {"node_free_gib": 200, "share": 1.0, "peer_budget_gib": 0},
            "tensor-parallel rank has no KV-cache headroom",
            True,
        ),
        ({"node_free_gib": 20, "share": 1.0}, "NUMA nodes leave no", False),
    ],
    ids=["own_rank_fails", "peer_rank_fails", "single_rank_fails"],
)
def test_numa_budget_failure_is_raised_after_the_ranks_agree(
    monkeypatch, kwargs, match, joins_reduction
) -> None:
    reductions: list = []

    with pytest.raises(RuntimeError, match=match):
        numa_budget_gib(monkeypatch, reductions=reductions, **kwargs)

    assert bool(reductions) == joins_reduction


@pytest.mark.parametrize(
    ("explicit", "declared", "cgroup_bytes", "numa_bytes", "expected"),
    [
        (False, None, None, 123, 123),
        (True, None, None, 123, 100),
        (True, None, 40, 123, 40),
        (True, None, 500, 123, 100),
        (True, 0.4, 40, 123, 123),
        (True, 0.4, 40, None, 40),
    ],
    ids=[
        "default_uses_numa_budget",
        "explicit_keeps_sglang_sizing",
        "explicit_lowered_by_container_limit",
        "explicit_never_raised_by_container_limit",
        "explicit_with_stage_fraction_uses_numa_budget",
        "unbound_process_with_stage_fraction_falls_back_to_native",
    ],
)
def test_explicit_static_fraction_keeps_sglang_sizing(
    monkeypatch, explicit, declared, cgroup_bytes, numa_bytes, expected
) -> None:
    monkeypatch.setattr(
        runner.KVCacheConfigurator, "_profile_available_bytes", lambda *_a: 100
    )
    configurator = SimpleNamespace(
        kv_cache_bytes=None,
        device="cpu",
        mambaish_config=None,
        total_gpu_memory_fraction=declared,
        mem_fraction_static_explicit=explicit,
        profile_available_bytes_from_numa_nodes=lambda: numa_bytes,
        cgroup_budget_bytes=lambda _process_memory: cgroup_bytes,
        shared_budget=lambda compute: compute(),
        _dflash_draft_kv_ring_bytes=lambda: 0,
    )
    if declared is not None:
        monkeypatch.setattr(runner, "get_process_gpu_memory_bytes", lambda _g: None)

    result = runner.OmniKVCacheConfigurator._profile_available_bytes(
        configurator, 0
    )  # noqa: leading-underscore  # inherited interface

    assert result == expected


@pytest.mark.parametrize(
    ("hybrid", "expected_gib"),
    [
        # The state pool takes half of the 40 GiB cap rather than of the 100 GiB SGLang saw.
        (True, 20 - 5),
        # Without a state pool the draft ring still comes out of the cap.
        (False, 40 - 5),
    ],
    ids=["hybrid_state_sized_under_the_cap", "draft_ring_inside_the_cap"],
)
def test_container_cap_bounds_the_pools_sglang_sizes_first(
    monkeypatch, hybrid, expected_gib
) -> None:
    gib = 1 << 30

    def native(configurator, _pre_model_load_memory) -> int:
        rest_gib = 100
        if configurator.mambaish_config is not None:
            rest_gib = configurator._handle_max_mamba_cache(
                rest_gib
            )  # noqa: leading-underscore  # upstream name
        else:
            pass
        return (
            int(rest_gib * gib) - configurator._dflash_draft_kv_ring_bytes()
        )  # noqa: leading-underscore

    monkeypatch.setattr(runner.KVCacheConfigurator, "_profile_available_bytes", native)
    monkeypatch.setattr(
        runner.KVCacheConfigurator,
        "_handle_max_mamba_cache",
        lambda _self, rest_gib: rest_gib / 2,
    )
    configurator = SimpleNamespace(
        kv_cache_bytes=None,
        device="cpu",
        mambaish_config=object() if hybrid else None,
        total_gpu_memory_fraction=None,
        mem_fraction_static_explicit=True,
        cgroup_budget_bytes=lambda _process_memory: 40 * gib,
        shared_budget=lambda compute: compute(),
        _dflash_draft_kv_ring_bytes=lambda: 5 * gib,
    )
    configurator._handle_max_mamba_cache = (
        functools.partial(  # noqa: leading-underscore
            runner.OmniKVCacheConfigurator._handle_max_mamba_cache,
            configurator,  # noqa: leading-underscore
        )
    )

    result = runner.OmniKVCacheConfigurator._profile_available_bytes(
        configurator, 0
    )  # noqa: leading-underscore  # inherited interface

    assert result == expected_gib * gib
    assert configurator.native_budget_cap_bytes is None


def test_unbound_stage_fraction_charges_resident_memory_to_the_container(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runner.KVCacheConfigurator, "_profile_available_bytes", lambda *_a: 100
    )
    monkeypatch.setattr(cpu_numa_memory, "process_resident_bytes", lambda: 20)
    charged = []

    def cgroup_budget_bytes(process_memory: int) -> int:
        charged.append(process_memory)
        return 50

    configurator = SimpleNamespace(
        kv_cache_bytes=None,
        device="cpu",
        mambaish_config=None,
        total_gpu_memory_fraction=0.4,
        mem_fraction_static_explicit=False,
        profile_available_bytes_from_numa_nodes=lambda: None,
        cgroup_budget_bytes=cgroup_budget_bytes,
        shared_budget=lambda compute: compute(),
        _dflash_draft_kv_ring_bytes=lambda: 0,
    )

    assert (
        runner.OmniKVCacheConfigurator._profile_available_bytes(configurator, 0)
        == 50  # noqa: leading-underscore  # inherited interface
    )
    assert charged == [20]


def test_explicit_static_fraction_cgroup_cap_is_shared_by_the_tp_ranks(
    monkeypatch,
) -> None:
    events = []

    def native(configurator, _pre_model_load_memory) -> int:
        events.append(("native", configurator.native_budget_cap_bytes))
        return 100

    monkeypatch.setattr(runner.KVCacheConfigurator, "_profile_available_bytes", native)
    monkeypatch.setattr(
        runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=2, cpu_group=None)
        ),
    )

    def all_reduce_min(tensor, op, group) -> None:
        events.append(("reduce", tensor.item()))
        tensor.fill_(min(tensor.item(), 30))

    monkeypatch.setattr(runner.torch.distributed, "all_reduce", all_reduce_min)
    configurator = SimpleNamespace(
        kv_cache_bytes=None,
        device="cpu",
        mambaish_config=None,
        total_gpu_memory_fraction=None,
        mem_fraction_static_explicit=True,
        cgroup_budget_bytes=lambda _process_memory: 40,
        min_across_tp_ranks=runner.OmniKVCacheConfigurator.min_across_tp_ranks,
        _dflash_draft_kv_ring_bytes=lambda: 0,
    )
    configurator.shared_budget = functools.partial(
        runner.OmniKVCacheConfigurator.shared_budget, configurator
    )

    result = runner.OmniKVCacheConfigurator._profile_available_bytes(
        configurator, 0
    )  # noqa: leading-underscore  # inherited interface

    assert result == 30
    # The cap is reduced before SGLang's own collectives, and SGLang sizes the hybrid state
    # pool under the cap the ranks agreed on, not this rank's 40.
    assert events == [("reduce", 40), ("native", 30), ("reduce", 30)]


def test_explicit_static_fraction_failing_rank_still_joins_the_reduction(
    monkeypatch,
) -> None:
    def native(*_args) -> int:
        raise AssertionError("peers would be in a different collective")

    monkeypatch.setattr(runner.KVCacheConfigurator, "_profile_available_bytes", native)
    monkeypatch.setattr(
        runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=2, cpu_group=None)
        ),
    )
    reductions = []
    monkeypatch.setattr(
        runner.torch.distributed,
        "all_reduce",
        lambda tensor, op, group: reductions.append(tensor.item()),
    )

    def no_headroom(_process_memory: int) -> int:
        raise RuntimeError("no headroom")

    configurator = SimpleNamespace(
        kv_cache_bytes=None,
        device="cpu",
        mambaish_config=None,
        total_gpu_memory_fraction=None,
        mem_fraction_static_explicit=True,
        cgroup_budget_bytes=no_headroom,
        min_across_tp_ranks=runner.OmniKVCacheConfigurator.min_across_tp_ranks,
    )
    configurator.shared_budget = functools.partial(
        runner.OmniKVCacheConfigurator.shared_budget, configurator
    )

    with pytest.raises(RuntimeError, match="no headroom"):
        runner.OmniKVCacheConfigurator._profile_available_bytes(
            configurator, 0
        )  # noqa: leading-underscore  # inherited interface

    assert reductions == [0]


def test_stage_gpus_become_numa_nodes_beneath_the_env_map(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    writes = serve.cpu_stage_env_writes(
        stage_gpus={"thinker": [0, 1], "talker_ar": 2, "code2wav": 3},
        mem_fraction_static_stages=set(),
    )
    specs = []
    for process_name, name, tp_size, tp_rank in (
        ("thinker_tp0", "thinker", 2, 0),
        ("thinker_tp1", "thinker", 2, 1),
        ("talker_ar", "talker_ar", 1, 0),
        ("code2wav", "code2wav", 1, 0),
    ):
        stage = make_stage(name, tp_size, tp_rank)
        stage.env_defaults = {
            cpu_numa.STAGE_NODES_ENV: writes[
                f"stages.{name}.env.{cpu_numa.STAGE_NODES_ENV}"
            ]
        }
        specs.append(
            StageWorkerProcessSpec(process_name=process_name, stage_specs=[stage])
        )
    platform = CPUOmniPlatform()
    platform.plan_process_placement(specs)

    assert platform.numa_plan.effective_numa_map({_MAP: "code2wav=5"}) == {
        "code2wav": (5,),
        "thinker": (0, 1),
        "talker_ar": (2,),
    }


def test_env_map_of_a_logical_stage_beats_the_stage_gpus_of_its_replicas(
    nodes, monkeypatch
) -> None:
    specs = []
    for name in ("talker@r0", "talker@r1"):
        stage = make_stage(name)
        stage.env_defaults = {cpu_numa.STAGE_NODES_ENV: "0"}
        specs.append(StageWorkerProcessSpec(process_name=name, stage_specs=[stage]))
    platform = CPUOmniPlatform()
    platform.plan_process_placement(specs)

    assert platform.numa_plan.effective_numa_map({_MAP: "talker=2"}) == {"talker": (2,)}


@pytest.mark.parametrize(
    ("env", "knob"),
    [({}, "--talker_ar.gpu"), ({_MAP: "talker_ar=7"}, _MAP)],
    ids=["stage_gpu_flag", "env_map"],
)
def test_a_missing_node_is_blamed_on_the_knob_that_asked_for_it(
    nodes, env, knob
) -> None:
    plan = cpu_numa.NumaPlacementPlan(stage_nodes={"talker_ar": (5,)})

    with pytest.raises(ValueError) as excinfo:
        plan.threads_bind_env(
            process_name="talker_ar", stage_names=["talker_ar"], env=env
        )

    assert str(excinfo.value).startswith(f"{knob} asks for node")


@pytest.mark.parametrize(
    "topology", [{0: "0-3", 1: "4-7"}, {}], ids=["all", "no_topology"]
)
def test_unbound_kv_workers_still_learn_how_many_share_the_container(
    monkeypatch, topology
) -> None:
    monkeypatch.setattr(cpu_numa, "read_numa_nodes", lambda _reason: topology)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: [])
    plan = cpu_numa.NumaPlacementPlan(kv_process_names=frozenset({"thinker", "talker"}))

    assert plan.threads_bind_env(
        process_name="thinker", stage_names=["thinker"], env={_BIND: "all"}
    ) == {cpu_numa_memory.KV_WORKER_COUNT_ENV: "2"}


@pytest.mark.parametrize("overlap", [False, True], ids=["spread", "shared_node"])
@pytest.mark.parametrize(("default_cpus", "default_node"), [("0-4", 0), ("20-24", 2)])
def test_all_engine_binding_is_counted_for_placement_and_budget(
    nodes, monkeypatch, overlap, default_cpus, default_node
) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: [default_cpus])
    platform = CPUOmniPlatform()
    default = make_spawn_spec({_BIND: "all"})
    default.process_name = "default"
    default.stage_specs[0].stage_name = "default"
    default.stage_specs[0].holds_kv_cache = True
    auto = make_spawn_spec({_MAP: f"auto={default_node}"} if overlap else {})
    auto.process_name = "auto"
    auto.stage_specs[0].stage_name = "auto"
    auto.stage_specs[0].holds_kv_cache = True

    platform.plan_process_placement([auto, default])
    default_env = platform.get_process_placement_env(
        "default", default.stage_specs, env={_BIND: "all"}
    )
    auto_env = platform.get_process_placement_env(
        "auto", auto.stage_specs, env=auto.stage_specs[0].env_defaults
    )
    actual_default_env = {_BIND: "all", **default_env}

    assert _BIND not in default_env
    assert cpu_numa_topology.bound_cpus(actual_default_env) is None
    assert cpu_numa_topology.binding_range(actual_default_env) == [default_node]
    assert cpu_numa_topology.bound_nodes(actual_default_env) == list(range(6))
    auto_node = (
        default_node if overlap else next(n for n in range(4) if n != default_node)
    )
    assert auto_env[_BIND] == nodes[auto_node]
    expected_share = 0.5
    assert float(default_env[cpu_numa_memory.NODE_SHARE_ENV]) == expected_share
    assert float(auto_env[cpu_numa_memory.NODE_SHARE_ENV]) == expected_share


def test_all_engine_accounts_for_existing_worker_affinity(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: ["0-9", "20-29"])
    monkeypatch.setattr(mp_runner, "effective_cpu_count", lambda: 40)
    monkeypatch.setattr(mp_runner, "cgroup_cpu_quota_count", lambda: None)
    affinity = frozenset(range(22, 27))
    monkeypatch.setattr(mp_runner, "gpu_local_affinity", lambda _ids: affinity)
    masks = mock_allowed_cpus(monkeypatch, range(40))
    platform = CPUOmniPlatform()
    monkeypatch.setattr(mp_runner, "current_platform", platform)
    monkeypatch.setattr(stage_workers, "current_platform", platform)
    monkeypatch.setattr(stage_workers, "get_platform_spec", lambda _p: "cpu")
    default = make_spawn_spec({_BIND: "all"})
    default.process_name = "default"
    default.stage_specs[0].holds_kv_cache = True
    peer = make_spawn_spec({_MAP: "peer=2"})
    peer.process_name = "peer"
    peer.stage_specs[0].stage_name = "peer"
    peer.stage_specs[0].holds_kv_cache = True

    mp_runner.apply_cpu_thread_plan([SimpleNamespace(process_specs=[default, peer])])

    assert platform.numa_plan.nodes_by_process_name["default"] == [2]
    with stage_workers.patched_spawn_env(default):
        assert cpu_numa_topology.bound_cpus(os.environ) is None
        assert cpu_numa_topology.binding_range() == [2]
        assert cpu_numa_topology.bound_nodes() == list(range(6))
        assert float(os.environ[cpu_numa_memory.NODE_SHARE_ENV]) == 0.5
        with stage_workers.spawn_affinity(default):
            pass
    assert masks[0] == set(affinity)


def test_all_binding_keeps_light_workers_unbound(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: ["0-4"])
    platform = CPUOmniPlatform()
    light = make_spawn_spec({_BIND: "all"})
    light.process_name = "light"
    platform.plan_process_placement([light])

    env = platform.get_process_placement_env(
        "light", light.stage_specs, env={_BIND: "all"}
    )

    assert cpu_numa_topology.bound_cpus({_BIND: "all", **env}) is None
    assert "light" not in platform.numa_plan.nodes_by_process_name


def test_all_tp_ranks_share_the_effective_node_budget(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: ["0-4", "10-19"])
    specs = []
    for rank in range(2):
        stage = make_stage("thinker", tp_size=2, tp_rank=rank)
        stage.env_defaults = {_BIND: "all"}
        stage.holds_kv_cache = True
        specs.append(StageWorkerProcessSpec(f"thinker_tp{rank}", [stage]))
    platform = CPUOmniPlatform()
    platform.plan_process_placement(specs)

    for spec in specs:
        env = platform.get_process_placement_env(
            spec.process_name, spec.stage_specs, env={_BIND: "all"}
        )
        assert cpu_numa_topology.binding_range({_BIND: "all", **env}) == [0]
        assert float(env[cpu_numa_memory.NODE_SHARE_ENV]) == 0.5


def test_all_tp_ranks_resolve_their_own_affinity(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.setattr(
        cpu_numa, "get_cpu_ids_by_node", lambda: ["0-9", "10-19", "20-29"]
    )
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(40)))
    specs = []
    for rank in range(2):
        stage = make_stage("thinker", tp_size=2, tp_rank=rank)
        stage.env_defaults = {_BIND: "all"}
        stage.holds_kv_cache = True
        affinity = frozenset(range(rank * 10, (rank + 2) * 10))
        specs.append(
            StageWorkerProcessSpec(f"thinker_tp{rank}", [stage], cpu_affinity=affinity)
        )
    platform = CPUOmniPlatform()
    platform.plan_process_placement(specs)

    for rank, spec in enumerate(specs):
        env = platform.get_process_placement_env(
            spec.process_name, spec.stage_specs, env={_BIND: "all"}
        )
        assert cpu_numa_topology.binding_range({_BIND: "all", **env}) == [rank]
        assert cpu_numa_topology.bound_nodes({_BIND: "all", **env}) == list(range(6))
        assert float(env[cpu_numa_memory.NODE_SHARE_ENV]) == 0.5


def test_all_engine_binding_counts_every_node_in_the_bind_range(
    nodes, monkeypatch
) -> None:
    monkeypatch.delenv(_BIND, raising=False)
    monkeypatch.delenv(_MAP, raising=False)
    monkeypatch.setattr(cpu_numa, "get_cpu_ids_by_node", lambda: ["0-4,20-24"])
    default = make_spawn_spec({_BIND: "all"})
    default.process_name = "default"
    default.stage_specs[0].holds_kv_cache = True
    auto = make_spawn_spec({_MAP: "auto=1"})
    auto.process_name = "auto"
    auto.stage_specs[0].stage_name = "auto"
    auto.stage_specs[0].holds_kv_cache = True
    platform = CPUOmniPlatform()
    platform.plan_process_placement([default, auto])

    default_env = platform.get_process_placement_env(
        "default", default.stage_specs, env={_BIND: "all"}
    )
    auto_env = platform.get_process_placement_env(
        "auto", auto.stage_specs, env={_MAP: "auto=1"}
    )

    assert cpu_numa_topology.binding_range({_BIND: "all", **default_env}) == [0, 1, 2]
    assert auto_env[_BIND] == nodes[1]
    assert float(default_env[cpu_numa_memory.NODE_SHARE_ENV]) == 0.5
    assert float(auto_env[cpu_numa_memory.NODE_SHARE_ENV]) == 0.5


def test_explicit_bind_gets_the_share_of_its_node(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_MAP, raising=False)
    env = {_BIND: "0-3"}
    plan = cpu_numa.NumaPlacementPlan()
    for name in ("a", "b"):
        memory_env = plan.threads_bind_env(
            process_name=name, stage_names=[name], env=env
        )

    assert float(memory_env[cpu_numa_memory.NODE_SHARE_ENV]) == pytest.approx(0.5)
    assert memory_env[cpu_numa_memory.KV_WORKER_COUNT_ENV] == "2"


def test_explicit_binds_share_the_nodes_between_their_cpus(nodes, monkeypatch) -> None:
    monkeypatch.delenv(_MAP, raising=False)
    plan = cpu_numa.NumaPlacementPlan()
    plan.threads_bind_env(
        process_name="wide", stage_names=["a"], env={_BIND: "0-3,25-28"}
    )
    narrow = plan.threads_bind_env(
        process_name="narrow", stage_names=["b"], env={_BIND: "10-13"}
    )

    # The wide bind also binds memory to node 1, which the narrow bind owns.
    assert float(narrow[cpu_numa_memory.NODE_SHARE_ENV]) == pytest.approx(0.5)


def test_bound_nodes_skips_cpus_the_topology_hides_and_orders_the_nodes(
    monkeypatch, nodes
) -> None:
    monkeypatch.setenv(_BIND, "0-9")
    monkeypatch.setattr(
        cpu_numa_topology,
        "read_lscpu",
        lambda: [(4, 0, 0, 2), (5, 0, 0, 2), (7, 0, 0, 1)],
    )

    assert cpu_numa_topology.binding_range() == [1, 2]

    monkeypatch.setenv(_BIND, "20-30")

    assert cpu_numa_topology.bound_nodes() is None


def test_cgroup_memory_lists_every_limited_ancestor(tmp_path) -> None:
    leaf = tmp_path / "a" / "b"
    leaf.mkdir(parents=True)
    for directory, limit, used in (
        (tmp_path, "max", "0"),
        (tmp_path / "a", "100", "30"),
        (leaf, "80", "50"),
    ):
        (directory / "memory.max").write_text(limit)
        (directory / "memory.current").write_text(used)
    (leaf / "memory.stat").write_text("anon 10\ninactive_file 20\nactive_file 5\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/a/b\n")

    assert cpu_utils.cgroup_memory_limits_and_usage(
        cgroup_root=tmp_path, proc_self_cgroup=proc
    ) == [(80, 30), (100, 30)]


def test_cgroup_v1_memory_is_read_from_the_memory_controller(tmp_path) -> None:
    memory = tmp_path / "memory"
    leaf = memory / "x"
    leaf.mkdir(parents=True)
    # The unlimited root reports a huge limit, which counts as no limit.
    (memory / "memory.limit_in_bytes").write_text(str(1 << 62))
    (memory / "memory.usage_in_bytes").write_text("0")
    (leaf / "memory.limit_in_bytes").write_text("100")
    (leaf / "memory.usage_in_bytes").write_text("60")
    (leaf / "memory.stat").write_text("total_inactive_file 20\ntotal_active_file 5\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("4:cpu,cpuacct:/x\n3:memory:/x\n")

    assert cpu_utils.cgroup_memory_limits_and_usage(
        cgroup_root=tmp_path, proc_self_cgroup=proc
    ) == [(100, 40)]


def test_cgroup_v1_memory_mounted_at_the_cgroup_root_is_read(tmp_path) -> None:
    leaf = tmp_path / "x"
    leaf.mkdir()
    (leaf / "memory.limit_in_bytes").write_text("100")
    (leaf / "memory.usage_in_bytes").write_text("60")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("3:memory:/x\n")

    assert cpu_utils.cgroup_memory_limits_and_usage(
        cgroup_root=tmp_path, proc_self_cgroup=proc
    ) == [(100, 60)]


@pytest.mark.parametrize(
    ("preset", "arguments", "stage_nodes"),
    [
        (
            VoxtralTTSPipelineConfig,
            ["--tts_generation.gpu", "1"],
            {"tts_generation": "1"},
        ),
        (
            Qwen3OmniSpeechPipelineConfig,
            [
                "--thinker.tp_size",
                "2",
                "--thinker.gpu",
                "[1, 2]",
                "--talker_ar.gpu",
                "3",
            ],
            {"thinker": "1+2", "talker_ar": "3"},
        ),
    ],
)
def test_cpu_cli_nodes_do_not_change_shared_gpu_topology(
    monkeypatch, preset, arguments, stage_nodes
) -> None:
    manager = ConfigManager(preset(model_path="test"))
    monkeypatch.setattr(
        ConfigManager, "from_model_path", lambda *args, **kwargs: manager
    )
    monkeypatch.setattr(serve, "current_platform", CPUOmniPlatform())
    launch = Mock()
    monkeypatch.setattr(serve, "launch_server", launch)
    result = CliRunner().invoke(app, ["serve", "--model-path", "test", *arguments])
    assert result.exit_code == 0, (result.output, result.exception)
    config = launch.call_args.args[0]
    groups = build_process_groups(config.stages, build_stage_placement_plan(config))
    for name, expected in stage_nodes.items():
        assert config.stage_named(name).env[cpu_numa.STAGE_NODES_ENV] == expected
    if preset is VoxtralTTSPipelineConfig:
        assert len(groups) == 1 and groups[0].gpu_id == 0
    else:
        assert config.stage_named("thinker").gpu == [0, 1]


@pytest.mark.parametrize("numa_map", [None, "thinker=0+1"], ids=["automatic", "mapped"])
def test_cpu_cli_tp_size_without_gpu_flag_uses_logical_gpu_ids(
    monkeypatch, nodes, numa_map
) -> None:
    manager = ConfigManager(Qwen3OmniSpeechPipelineConfig(model_path="test"))
    monkeypatch.setattr(
        ConfigManager, "from_model_path", lambda *args, **kwargs: manager
    )
    monkeypatch.setattr(serve, "current_platform", CPUOmniPlatform())
    if numa_map is None:
        monkeypatch.delenv(_MAP, raising=False)
    else:
        monkeypatch.setenv(_MAP, numa_map)
    launch = Mock()
    monkeypatch.setattr(serve, "launch_server", launch)

    result = CliRunner().invoke(
        app,
        ["serve", "--model-path", "test", "--thinker.tp_size", "2"],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    config = launch.call_args.args[0]
    thinker = config.stage_named("thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert cpu_numa.STAGE_NODES_ENV not in thinker.env
    planner = cpu_numa.NumaPlacementPlan()
    worker_env = {_MAP: numa_map} if numa_map is not None else {}
    for rank in range(2):
        planner.threads_bind_env(
            process_name=f"thinker_tp{rank}",
            stage_names=["thinker"],
            tp_size=thinker.tp_size,
            tp_rank=rank,
            env=worker_env,
        )
    thinker_nodes = {
        node for nodes in planner.nodes_by_process_name.values() for node in nodes
    }
    if numa_map is None:
        assert len(thinker_nodes) == 2
    else:
        assert thinker_nodes == {0, 1}
