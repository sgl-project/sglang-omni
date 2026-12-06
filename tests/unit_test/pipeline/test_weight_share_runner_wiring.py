# SPDX-License-Identifier: Apache-2.0
"""Runner spawn order (weight-share and start_after waves), env merge, teardown order."""

from __future__ import annotations

import asyncio
import os
from typing import ClassVar

import pytest

from sglang_omni.config import (
    EndpointsConfig,
    EngineArgs,
    PipelineConfig,
    PlacementConfig,
    ProcessConfig,
    StageConfig,
)
from sglang_omni.config.schema import EngineStageConfig
from sglang_omni.pipeline import mp_runner
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, StageWorkerProcessSpec
from sglang_omni.pipeline.weight_share import WeightShareError
from sglang_omni.utils.ipc_weights import ENV_WEIGHT_SHARE, ENV_WEIGHT_SHARE_COMPAT

pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="weight sharing plans only on POSIX hosts",
)


def noop_factory():  # pragma: no cover - never constructed here
    raise AssertionError("factory must not run")


class SharingPipelineConfig(PipelineConfig):
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "engine": EngineStageConfig,
    }


def make_config(tmp_path, *, weight_share: str = "on") -> PipelineConfig:
    engine = EngineArgs()
    engine.max_total_tokens = 30000
    return SharingPipelineConfig(
        model_path="model",
        entry_stage="engine",
        stages=[
            EngineStageConfig(
                name="engine",
                process="gen",
                factory_path=f"{__name__}.noop_factory",
                gpu=0,
                gpu_memory_fraction=0.45,
                terminal=True,
                engine=engine,
            )
        ],
        processes={"gen": ProcessConfig(num_replicas=2, replica_devices=[0, 0])},
        weight_share=weight_share,
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
    )


class FakeCoordinator:
    def __init__(self, events: list[str], *args, **kwargs) -> None:
        del args, kwargs
        self.events = events
        self.registered: dict[str, str] = {}
        self.shutdown_calls: list[list[str] | None] = []

    async def start(self) -> None:
        self.events.append("coordinator start")

    async def run_completion_loop(self) -> None:
        await asyncio.Event().wait()

    def register_stage(self, name: str, endpoint: str) -> None:
        self.registered[name] = endpoint

    async def shutdown_stages(self, stage_names=None) -> None:
        self.shutdown_calls.append(None if stage_names is None else list(stage_names))
        self.events.append(f"graceful shutdown {stage_names}")

    async def fail_pending_requests(self, error: BaseException) -> None:
        del error

    async def stop(self) -> None:
        self.events.append("coordinator stop")


class FakeProcess:
    def __init__(self) -> None:
        self.alive = False

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout=None) -> None:
        del timeout


class FakeGroup:
    process_count = 1

    def __init__(
        self,
        events: list[str],
        process_name: str,
        *,
        gpu_id: int = 0,
        ready_error: BaseException | None = None,
        stage_name: str | None = None,
    ) -> None:
        self.events = events
        self.group_name = process_name
        self.ready_error = ready_error
        self.processes: list[FakeProcess] = []
        self.spawn_env = None
        self.ready_timeout: float | None = None
        self.failure: str = ""
        self.dead = False
        if stage_name is None:
            stage_name = f"engine@r{process_name[-1]}"
        else:
            pass
        self.stage_control_endpoints = {stage_name: f"ipc://{process_name}"}
        self.process_specs = [
            StageWorkerProcessSpec(
                process_name=process_name,
                stage_specs=[
                    StageLaunchConfig(
                        stage_name=stage_name,
                        factory=f"{__name__}.noop_factory",
                        placement_gpu_id=gpu_id,
                        gpu_id=gpu_id,
                        recv_endpoint=f"ipc://{process_name}",
                    )
                ],
            )
        ]

    def spawn(self, ctx, process_env_overrides=None) -> None:
        del ctx
        self.spawn_env = process_env_overrides
        self.processes.append(FakeProcess())
        self.events.append(f"spawn {self.group_name}")

    async def wait_ready(self, timeout: float) -> None:
        self.ready_timeout = timeout
        self.events.append(f"ready {self.group_name}")
        if self.ready_error is not None:
            raise self.ready_error

    def failure_summary(self) -> str:
        return self.failure

    def any_dead(self) -> bool:
        return self.dead

    def dead_summary(self) -> str:
        return f"{self.group_name} exited"

    def process_start_attempts(self) -> set[str]:
        return {self.group_name} if self.processes else set()

    async def shutdown(self, before_signal=None) -> None:
        del before_signal
        self.events.append(f"shutdown {self.group_name}")

    def close_control_channels(self) -> None:
        self.events.append(f"channels closed {self.group_name}")


def patch(monkeypatch, events, groups) -> FakeCoordinator:
    coordinator = FakeCoordinator(events)
    monkeypatch.setattr(mp_runner, "Coordinator", lambda *a, **k: coordinator)
    monkeypatch.setattr(mp_runner, "build_stage_groups", lambda *a, **k: groups)
    return coordinator


@pytest.mark.asyncio
async def test_no_follower_spawns_before_every_leader_is_ready(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("ready gen@r0") < events.index("spawn gen@r1")


@pytest.mark.asyncio
async def test_each_wave_gets_the_whole_startup_budget(tmp_path, monkeypatch) -> None:
    """A slow leader load must not starve the follower attach behind it."""
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    await runner.start(timeout=37.0)
    await runner.stop()

    assert leader.ready_timeout == 37.0
    assert follower.ready_timeout == 37.0


@pytest.mark.asyncio
async def test_a_dead_leader_stops_the_run_before_any_follower_spawns(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    leader.dead = True
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    with pytest.raises(RuntimeError, match="died during startup"):
        await runner.start(timeout=5.0)

    assert "spawn gen@r1" not in events
    assert follower.spawn_env is None


@pytest.mark.asyncio
async def test_a_stage_spawns_only_after_its_start_after_stages_are_ready(
    tmp_path, monkeypatch
) -> None:
    """Co-located stages that size themselves from free GPU memory load in a fixed order."""
    events: list[str] = []
    reasoner = FakeGroup(events, "reasoner", stage_name="reasoner")
    generation = FakeGroup(events, "generation", stage_name="generation")
    orchestrator = FakeGroup(events, "orchestrator", stage_name="orchestrator")
    patch(monkeypatch, events, [reasoner, generation, orchestrator])
    config = PipelineConfig(
        model_path="model",
        entry_stage="orchestrator",
        stages=[
            StageConfig(
                name="orchestrator",
                process="orchestrator",
                factory_path=f"{__name__}.noop_factory",
                next=["reasoner", "generation"],
            ),
            StageConfig(
                name="reasoner",
                process="reasoner",
                factory_path=f"{__name__}.noop_factory",
                gpu=0,
                gpu_memory_fraction=0.35,
                start_after=["generation"],
                terminal=True,
            ),
            StageConfig(
                name="generation",
                process="generation",
                factory_path=f"{__name__}.noop_factory",
                gpu=0,
                gpu_memory_fraction=0.6,
                terminal=True,
            ),
        ],
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
    )
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    await runner.stop()

    # Stages without an order still start together.
    assert [event for event in events if event.startswith("spawn")] == [
        "spawn generation",
        "spawn orchestrator",
        "spawn reasoner",
    ]
    assert events.index("ready generation") < events.index("spawn reasoner")


class StillStartingGroup(FakeGroup):
    """Keeps starting after another group is ready, and that group then dies."""

    def __init__(
        self,
        events: list[str],
        process_name: str,
        ready_group: FakeGroup,
        reported_failure: bool = False,
    ) -> None:
        super().__init__(events, process_name)
        self.ready_group = ready_group
        self.reported_failure = reported_failure

    async def wait_ready(self, timeout: float) -> None:
        self.ready_timeout = timeout
        if self.reported_failure:
            self.ready_group.failure = f"{self.ready_group.group_name} failed"
        else:
            self.ready_group.dead = True
        await asyncio.Event().wait()


@pytest.mark.parametrize("weight_share", ["on", "off"])
@pytest.mark.parametrize("reported_failure", [False, True])
@pytest.mark.asyncio
async def test_a_ready_group_that_dies_fails_startup_while_another_still_starts(
    tmp_path, monkeypatch, weight_share: str, reported_failure: bool
) -> None:
    events: list[str] = []
    ready = FakeGroup(events, "gen@r0")
    starting = StillStartingGroup(events, "gen@r1", ready, reported_failure)
    patch(monkeypatch, events, [ready, starting])
    monkeypatch.setattr(mp_runner, "STARTUP_SUPERVISION_POLL_S", 0.01)
    runner = MultiProcessPipelineRunner(
        make_config(tmp_path, weight_share=weight_share)
    )

    expected_error = "gen@r0 failed" if reported_failure else "gen@r0 exited"
    with pytest.raises(RuntimeError, match=expected_error):
        await asyncio.wait_for(runner.start(timeout=5.0), 5)


@pytest.mark.asyncio
async def test_a_replica_alone_on_its_gpu_still_gets_spawned(
    tmp_path, monkeypatch
) -> None:
    """replica_devices=[0, 0, 1]: the unshared replica is routable, so it runs."""
    events: list[str] = []
    groups = [
        FakeGroup(events, f"gen@r{index}", gpu_id=0 if index < 2 else 1)
        for index in range(3)
    ]
    patch(monkeypatch, events, groups)
    config = make_config(tmp_path)
    config.processes["gen"] = ProcessConfig(num_replicas=3, replica_devices=[0, 0, 1])
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    await runner.stop()

    assert [event for event in events if event.startswith("spawn")] == [
        "spawn gen@r0",
        "spawn gen@r2",
        "spawn gen@r1",
    ]


@pytest.mark.asyncio
async def test_cancelling_startup_without_mps_still_reaps_the_children(
    tmp_path, monkeypatch
) -> None:
    """Cancellation is a BaseException; cleanup must not hang off MPS."""
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0", ready_error=asyncio.CancelledError())
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    with pytest.raises(asyncio.CancelledError):
        await runner.start(timeout=5.0)

    assert "channels closed gen@r0" in events
    assert "coordinator stop" in events


@pytest.mark.asyncio
async def test_roles_and_the_compat_flag_reach_the_spawn_environment(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    await runner.start(timeout=5.0)
    try:
        env = leader.spawn_env
        assert env is not None
        assert env["gen@r0"][ENV_WEIGHT_SHARE].startswith("leader:")
        assert env["gen@r1"][ENV_WEIGHT_SHARE].startswith("follower:")
        assert env["gen@r0"][ENV_WEIGHT_SHARE_COMPAT] == "1"
        assert env["gen@r1"][ENV_WEIGHT_SHARE_COMPAT] == "1"
        assert follower.spawn_env is env
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_mps_environment_survives_the_weight_share_merge(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    follower = FakeGroup(events, "gen@r1")
    patch(monkeypatch, events, [leader, follower])

    class FakeMps:
        has_leases = False

        async def start(self) -> None:
            events.append("MPS acquire")

        def env_for_process(self, process_name: str) -> dict[str, str]:
            return {"CUDA_MPS_PIPE_DIRECTORY": f"/tmp/pipe/{process_name}"}

        async def verify(self) -> None:
            events.append("MPS verify")

        async def probe_failures(self) -> dict[str, str]:
            return {}

        async def retire_process_clients(self, process_name: str) -> set:
            return set()

        async def close(self, *, process_start_attempts=None) -> None:
            del process_start_attempts
            events.append("MPS close")

    monkeypatch.setattr(mp_runner, "create_for_pipeline", lambda mode, specs: FakeMps())
    config = make_config(tmp_path)
    config.mps = "on"
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    try:
        env = leader.spawn_env
        assert env["gen@r0"]["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/pipe/gen@r0"
        assert env["gen@r0"][ENV_WEIGHT_SHARE].startswith("leader:")
        assert env["gen@r0"][ENV_WEIGHT_SHARE_COMPAT] == "1"
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_roles_are_planned_before_the_coordinator_binds(
    tmp_path, monkeypatch
) -> None:
    """An unshareable pipeline must fail before parent resources exist."""
    events: list[str] = []
    group = FakeGroup(events, "gen@r0")
    coordinator = patch(monkeypatch, events, [group])
    config = make_config(tmp_path)
    config.processes["gen"] = ProcessConfig(num_replicas=2, replica_devices=[0, 1])
    runner = MultiProcessPipelineRunner(config)

    with pytest.raises(WeightShareError):
        await runner.start(timeout=5.0)

    assert "coordinator start" not in events
    assert coordinator.shutdown_calls == []


@pytest.mark.asyncio
async def test_followers_shut_down_before_their_leader(tmp_path, monkeypatch) -> None:
    events: list[str] = []
    leader = FakeGroup(events, "gen@r0")
    follower = FakeGroup(events, "gen@r1")
    coordinator = patch(monkeypatch, events, [leader, follower])
    runner = MultiProcessPipelineRunner(make_config(tmp_path))

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("shutdown gen@r1") < events.index("shutdown gen@r0")
    assert coordinator.shutdown_calls == [["engine@r1"], ["engine@r0"]]


@pytest.mark.asyncio
async def test_sharing_off_keeps_one_spawn_wave_and_one_broadcast(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    first = FakeGroup(events, "gen@r0")
    second = FakeGroup(events, "gen@r1")
    coordinator = patch(monkeypatch, events, [first, second])
    runner = MultiProcessPipelineRunner(make_config(tmp_path, weight_share="off"))

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("spawn gen@r1") < events.index("ready gen@r0")
    assert first.spawn_env is None
    assert coordinator.shutdown_calls == [None]


def patch_real_groups(monkeypatch, events: list[str]) -> FakeCoordinator:
    coordinator = FakeCoordinator(events)
    real_build = mp_runner.build_stage_groups

    def build_fake_groups(*args, **kwargs):
        real_groups = real_build(*args, **kwargs)
        fake_groups: list[FakeGroup] = []
        for real_group in real_groups:
            fake = FakeGroup(events, real_group.group_name)
            fake.process_specs = real_group.process_specs
            fake.stage_control_endpoints = {
                spec.stage_name: f"ipc://{spec.stage_name}"
                for process_spec in real_group.process_specs
                for spec in process_spec.stage_specs
                if spec.owns_external_io
            }
            fake_groups.append(fake)
        return fake_groups

    monkeypatch.setattr(mp_runner, "Coordinator", lambda *a, **k: coordinator)
    monkeypatch.setattr(mp_runner, "build_stage_groups", build_fake_groups)
    return coordinator


class ColocatedThinkerPipelineConfig(PipelineConfig):
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig,
        "talker_engine": EngineStageConfig,
    }
    placement: PlacementConfig = PlacementConfig(
        require_memory_fraction_for_colocation=False
    )


@pytest.mark.asyncio
async def test_free_memory_kv_engine_completes_before_colocated_stages_spawn(
    tmp_path, monkeypatch
) -> None:
    """A free-memory KV engine starts before colocated GPU stages while CPU stages share its wave."""
    events: list[str] = []
    coordinator = patch_real_groups(monkeypatch, events)
    config = ColocatedThinkerPipelineConfig(
        model_path="model",
        entry_stage="preprocessing",
        weight_share="off",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            StageConfig(
                name="preprocessing",
                process="preprocessing",
                factory_path=f"{__name__}.noop_factory",
                next="audio_encoder",
            ),
            StageConfig(
                name="audio_encoder",
                process="audio_encoder",
                gpu=0,
                factory_path=f"{__name__}.noop_factory",
                next="thinker",
            ),
            EngineStageConfig(
                name="thinker",
                process="thinker",
                tp_size=2,
                gpu=[0, 1],
                factory_path=f"{__name__}.noop_factory",
                next="talker",
            ),
            StageConfig(
                name="talker",
                process="talker",
                gpu=1,
                factory_path=f"{__name__}.noop_factory",
                next="decode",
            ),
            StageConfig(
                name="decode",
                process="preprocessing",
                factory_path=f"{__name__}.noop_factory",
                terminal=True,
            ),
        ],
    )
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("spawn preprocessing") < events.index("ready thinker")
    assert events.index("ready thinker") < events.index("spawn audio_encoder")
    assert events.index("ready thinker") < events.index("spawn talker")
    assert coordinator.shutdown_calls == [None]


@pytest.mark.parametrize("talker_gpu", [0, 1], ids=["shared-gpu", "disjoint-gpus"])
@pytest.mark.asyncio
async def test_free_memory_engines_share_the_first_wave(
    tmp_path, monkeypatch, talker_gpu: int
) -> None:
    """Free-memory engines start together whether or not they share a GPU; colocated non-engine stages wait for all of them."""
    events: list[str] = []
    patch_real_groups(monkeypatch, events)
    thinker_gpus: int | list[int] = [0, 2] if talker_gpu == 0 else 0
    thinker_tp = 2 if isinstance(thinker_gpus, list) else 1
    config = ColocatedThinkerPipelineConfig(
        model_path="model",
        entry_stage="thinker",
        weight_share="off",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            EngineStageConfig(
                name="thinker",
                process="thinker",
                tp_size=thinker_tp,
                gpu=thinker_gpus,
                factory_path=f"{__name__}.noop_factory",
                next="talker_engine",
            ),
            EngineStageConfig(
                name="talker_engine",
                process="talker_engine",
                gpu=talker_gpu,
                factory_path=f"{__name__}.noop_factory",
                next="codec",
            ),
            StageConfig(
                name="codec",
                process="codec",
                gpu=talker_gpu,
                factory_path=f"{__name__}.noop_factory",
                terminal=True,
            ),
        ],
    )
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("spawn talker_engine") < events.index("ready thinker")
    assert events.index("ready thinker") < events.index("spawn codec")
    assert events.index("ready talker_engine") < events.index("spawn codec")


@pytest.mark.parametrize(
    ("gpu_memory_fraction", "kv_cache_bytes"),
    [(0.8, None), (None, 1 << 20)],
    ids=["fraction-budget", "byte-budget"],
)
@pytest.mark.asyncio
async def test_budgeted_engine_keeps_colocated_stages_in_one_wave(
    tmp_path,
    monkeypatch,
    gpu_memory_fraction: float | None,
    kv_cache_bytes: int | None,
) -> None:
    """An engine with a declared memory or KV byte budget does not delay colocated stages."""
    events: list[str] = []
    patch_real_groups(monkeypatch, events)
    monkeypatch.setattr(mp_runner, "validate_gpu_capacity", lambda plan: None)
    config = ColocatedThinkerPipelineConfig(
        model_path="model",
        entry_stage="thinker",
        weight_share="off",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            EngineStageConfig(
                name="thinker",
                process="thinker",
                gpu=0,
                gpu_memory_fraction=gpu_memory_fraction,
                engine=EngineArgs(kv_cache_bytes=kv_cache_bytes),
                factory_path=f"{__name__}.noop_factory",
                next="talker",
            ),
            StageConfig(
                name="talker",
                process="talker",
                gpu=0,
                factory_path=f"{__name__}.noop_factory",
                terminal=True,
            ),
        ],
    )
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=5.0)
    await runner.stop()

    assert events.index("spawn talker") < events.index("ready thinker")
