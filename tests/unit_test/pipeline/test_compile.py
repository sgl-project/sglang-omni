# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from sglang_omni.config.schema import EndpointsConfig, PipelineConfig, ProcessConfig
from sglang_omni.pipeline.mp_runner import (
    apply_cpu_thread_plan,
    build_stage_groups,
    resolve_same_process_targets,
    resolve_torch_profiler_ownership,
)
from sglang_omni.pipeline.runtime_config import prepare_pipeline_runtime
from sglang_omni.pipeline.stage_workers import (
    StageGroup,
    StageLaunchConfig,
    StageWorkerProcessSpec,
    patched_spawn_env,
)
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from tests.unit_test.fixtures.pipeline_fakes import FakeMpContext, fake_factory_path
from tests.unit_test.pipeline.helpers import stage


@pytest.fixture
def generic_thread_plan_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    platform = Mock(spec=OmniPlatform)
    platform.get_process_thread_budget.return_value = None
    platform.get_process_reserved_threads.return_value = None
    monkeypatch.setattr("sglang_omni.pipeline.mp_runner.current_platform", platform)


@pytest.mark.usefixtures("generic_thread_plan_platform")
@pytest.mark.parametrize(("process_count", "threads"), [(1, 72), (8, 18)])
def test_cpu_thread_plan_caps_threads_at_the_bound_cpus(
    monkeypatch: pytest.MonkeyPatch, process_count: int, threads: int
) -> None:
    near = frozenset(range(72))
    monkeypatch.setattr(
        "sglang_omni.pipeline.mp_runner.effective_cpu_count", Mock(return_value=144)
    )
    monkeypatch.setattr(
        "sglang_omni.pipeline.mp_runner.gpu_local_affinity", lambda _ids: near
    )
    specs = [
        StageWorkerProcessSpec(f"p{i}", [StageLaunchConfig(f"s{i}", gpu_id=0)])
        for i in range(process_count)
    ]

    apply_cpu_thread_plan([Mock(process_specs=specs)])

    assert {(spec.cpu_threads, spec.cpu_affinity) for spec in specs} == {
        (threads, near)
    }


@pytest.mark.usefixtures("generic_thread_plan_platform")
def test_cpu_thread_plan_binds_cpu_only_processes_near_the_pipeline_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    near = frozenset(range(72))
    asked = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.mp_runner.gpu_local_affinity",
        lambda ids: asked.append(list(ids)) or near,
    )
    cpu_only = StageWorkerProcessSpec("pre", [StageLaunchConfig("pre")])
    gpu = StageWorkerProcessSpec("thinker", [StageLaunchConfig("thinker", gpu_id=1)])
    no_gpu = StageWorkerProcessSpec("decode", [StageLaunchConfig("decode")])

    apply_cpu_thread_plan([Mock(process_specs=[cpu_only, gpu])])
    apply_cpu_thread_plan([Mock(process_specs=[no_gpu])])

    assert asked == [[1], [1]]
    assert (cpu_only.cpu_affinity, no_gpu.cpu_affinity) == (near, None)


@pytest.mark.parametrize(
    ("source", "expected"),
    [("derived", "72"), ("pipeline", "144"), ("stage", "144"), ("process", "144")],
)
def test_bound_process_caps_only_a_derived_thread_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, expected: str
) -> None:
    written = {"OMP_NUM_THREADS": "144"}

    class DerivingConfig(PipelineConfig):
        def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
            return {**written, **super().resolved_stage_env_defaults(stage_name)}

    config = DerivingConfig(
        model_path="model",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        env_defaults=written if source == "pipeline" else {},
        stages=[
            stage(
                "preprocessing",
                terminal=True,
                env=written if source == "stage" else {},
            )
        ],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        groups = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )
    finally:
        prep.runtime_dir.close()
    spec = groups[0].process_specs[0]
    spec.cpu_affinity = frozenset(range(72))
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        "sglang_omni.pipeline.stage_workers.current_platform", CUDAOmniPlatform()
    )

    with patched_spawn_env(spec, extra_env=written if source == "process" else None):
        assert os.environ["OMP_NUM_THREADS"] == expected


@pytest.mark.usefixtures("generic_thread_plan_platform")
def test_cpu_thread_plan_counts_final_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for replicas, process_count, threads in [(1, 4, 4), (2, 5, 3)]:
        capacity = Mock(return_value=16)
        monkeypatch.setattr(
            "sglang_omni.pipeline.mp_runner.effective_cpu_count", capacity
        )
        config = PipelineConfig(
            model_path="model",
            env_defaults={"OMP_NUM_THREADS": "12", "PIPELINE_TEST_ENV": "1"},
            endpoints=EndpointsConfig(base_path=str(tmp_path)),
            stages=[
                stage("preprocessing", process="preprocessing", next="thinker"),
                stage(
                    "thinker",
                    process="thinker",
                    next="talker",
                    env={"OMP_NUM_THREADS": "6"},
                ),
                stage("talker", process="talker", next="code2wav"),
                stage("code2wav", process="code2wav", terminal=True),
            ],
            processes={"thinker": ProcessConfig(num_replicas=replicas)},
        )
        prep = prepare_pipeline_runtime(config)
        try:
            groups = build_stage_groups(
                config,
                ctx=FakeMpContext(),
                stages_cfg=prep.stages_cfg,
                endpoints=prep.endpoints,
                placement_plan=prep.placement_plan,
                process_plan=prep.process_plan,
                replica_topology=prep.replica_topology,
            )
            apply_cpu_thread_plan(groups)
        finally:
            prep.runtime_dir.close()

        process_specs = [spec for group in groups for spec in group.process_specs]
        capacity.assert_called_once_with()
        assert len(process_specs) == process_count
        assert all(spec.cpu_threads == threads for spec in process_specs)
        for process_spec in process_specs:
            for stage_spec in process_spec.stage_specs:
                logical_name = prep.replica_topology.logical_name(stage_spec.stage_name)
                assert stage_spec.env_defaults == {
                    "OMP_NUM_THREADS": "6" if logical_name == "thinker" else "12",
                    "PIPELINE_TEST_ENV": "1",
                }


def test_pipeline_schema_keeps_topology_and_validation_contracts() -> None:
    """Preserves topology helpers and rejects invalid stage graphs early."""
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage("preprocess", next="thinker"),
            stage("thinker", next="decode", gpu=[0, 1], tp_size=2),
            stage("decode", terminal=True),
        ],
    )

    assert config.resolved_entry_stage == "preprocess"
    assert config.terminal_stages == ["decode"]
    assert config.gpu_placement == {"thinker": [0, 1]}

    with pytest.raises(ValueError, match="unknown stages"):
        PipelineConfig(model_path="model", stages=[stage("a", next="missing")])
    with pytest.raises(ValueError, match="wait_for but no merge_fn"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage("a", wait_for=["b"], terminal=True),
                stage("b", terminal=True),
            ],
        )
    with pytest.raises(ValueError, match="gpu has 1 entries"):
        PipelineConfig(
            model_path="model",
            stages=[stage("tp", gpu=[0], tp_size=2, terminal=True)],
        )
    with pytest.raises(ValueError, match="route_fn on a terminal stage"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage(
                    "decode",
                    terminal=True,
                    route_fn=fake_factory_path("identity_route"),
                )
            ],
        )
    with pytest.raises(ValueError, match="stages it does not stream to"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage("a", next="b", max_unconsumed_stream_chunks={"b": 4}),
                stage("b", terminal=True),
            ],
        )
    with pytest.raises(ValueError, match="max_unconsumed_stream_chunks with tp_size"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage(
                    "a",
                    gpu=[0, 1],
                    tp_size=2,
                    next="b",
                    stream_to=["b"],
                    max_unconsumed_stream_chunks={"b": 4},
                ),
                stage("b", terminal=True),
            ],
        )
    with pytest.raises(ValueError, match="stream_done_to_fn without stream_to"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage(
                    "thinker",
                    next="decode",
                    stream_done_to_fn=fake_factory_path("identity_stream_targets"),
                ),
                stage("decode", terminal=True),
            ],
        )
    with pytest.raises(ValueError, match="wait_for_fn but no wait_for"):
        PipelineConfig(
            model_path="model",
            stages=[
                stage(
                    "aggregate",
                    terminal=True,
                    wait_for_fn=fake_factory_path("identity_wait_sources"),
                )
            ],
        )


class KwargSeedingPipelineConfig(PipelineConfig):
    """Seeds an author constructor kwarg, so both channels appear in specs."""

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, Any]:
        if stage_name == "thinker":
            return {"extra": "factory"}
        return {}


def test_runner_specs_wire_routes_overrides_aggregation_and_streams(tmp_path) -> None:
    """Preserves config-to-runtime wiring for routes, overrides, fan-in, and streams."""
    config = KwargSeedingPipelineConfig(
        model_path="global-model",
        name="contract",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            stage("preprocess", next=["thinker", "aggregate"]),
            stage(
                "thinker",
                factory_path=fake_factory_path("make_scheduler_accepting_model_path"),
                factory={"extra": "rt"},
                gpu=0,
                next="aggregate",
                route_fn=fake_factory_path("identity_route"),
                stream_to=["talker"],
                stream_done_to_fn=fake_factory_path("identity_stream_targets"),
            ),
            stage(
                "aggregate",
                wait_for=["preprocess", "thinker"],
                wait_for_fn=fake_factory_path("identity_wait_sources"),
                merge_fn=fake_factory_path("merge_payloads"),
                terminal=True,
            ),
            stage("talker", gpu=0, terminal=True),
        ],
    )

    prep = prepare_pipeline_runtime(config)
    try:
        group = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )[0]
    finally:
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()
    specs = {spec.stage_name: spec for spec in group.specs}

    assert prep.entry_stage == "preprocess"
    assert specs["preprocess"].next_stages == ["thinker", "aggregate"]
    assert specs["thinker"].route_fn == fake_factory_path("identity_route")
    assert specs["thinker"].stream_done_to_fn == fake_factory_path(
        "identity_stream_targets"
    )
    assert specs["aggregate"].wait_for == ["preprocess", "thinker"]
    assert specs["aggregate"].wait_for_fn == fake_factory_path("identity_wait_sources")
    assert specs["aggregate"].merge_fn == fake_factory_path("merge_payloads")
    assert specs["talker"].is_stream_receiver
    assert specs["thinker"].gpu_stage_names == {"thinker", "talker"}
    assert specs["thinker"].stage_gpu_ids["thinker"] == (0,)
    assert specs["thinker"].stage_gpu_ids["talker"] == (0,)
    assert specs["preprocess"].same_process_targets == {"thinker", "aggregate"}
    assert specs["thinker"].same_process_targets == {"aggregate", "talker"}
    assert specs["thinker"].factory_arg_defaults["model_path"] == "global-model"
    assert specs["thinker"].factory_kwargs["extra"] == "factory"
    assert specs["thinker"].typed_kwargs["extra"] == "rt"


def test_runner_specs_defer_factory_signature_import_to_child(
    tmp_path,
    monkeypatch,
) -> None:
    import sglang_omni.config.runtime as runtime_config

    def fail_parent_factory_import(path: str):
        raise AssertionError(f"factory imported in parent process: {path}")

    monkeypatch.setattr(runtime_config, "import_string", fail_parent_factory_import)

    config = PipelineConfig(
        model_path="global-model",
        name="contract",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            stage(
                "thinker",
                factory_path=fake_factory_path("runtime_factory"),
                gpu=1,
                terminal=True,
            ),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        group = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )[0]
    finally:
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()

    spec = group.specs[0]
    assert spec.factory == fake_factory_path("runtime_factory")
    assert spec.factory_arg_defaults["model_path"] == "global-model"
    assert spec.factory_arg_defaults["gpu_id"] == 1
    assert spec.gpu_id == 1
    assert "model_path" not in spec.factory_kwargs
    assert "gpu_id" not in spec.factory_kwargs


def test_tp_specs_take_gpu_id_from_placement_only(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.pipeline.mp_runner.NcclPortAllocator.allocate",
        lambda _self: 29500,
    )
    monkeypatch.setattr(
        "sglang_omni.pipeline.runtime_config.visible_device_count",
        lambda: 5,
    )
    config = PipelineConfig(
        model_path="model",
        mps="off",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            stage(
                "thinker",
                gpu=[2, 4],
                tp_size=2,
                terminal=True,
            )
        ],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        groups = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )
    finally:
        prep.runtime_dir.close()

    specs = [spec for group in groups for spec in group.specs]
    assert [spec.gpu_id for spec in specs] == [2, 4]
    assert all("gpu_id" not in spec.typed_kwargs for spec in specs)
    assert all("gpu_id" not in spec.factory_kwargs for spec in specs)


def test_runner_specs_wire_same_process_targets_only_for_local_edges() -> None:
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage("a", next="b", process="p0"),
            stage("b", next="c", process="p0"),
            stage("c", terminal=True, process="p1"),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    groups = build_stage_groups(
        config,
        ctx=FakeMpContext(),
        stages_cfg=prep.stages_cfg,
        endpoints=prep.endpoints,
        placement_plan=prep.placement_plan,
        process_plan=prep.process_plan,
    )
    specs = {spec.stage_name: spec for group in groups for spec in group.specs}

    assert specs["a"].same_process_targets == {"b"}
    assert specs["b"].same_process_targets == set()


def test_runner_specs_wire_a_stream_limit_to_both_ends_of_its_edge() -> None:
    """The producer's spec carries only the limits that are set, and each limited target's spec names the producer it must report to."""
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage(
                "a",
                next="b",
                stream_to=["b", "c"],
                max_unconsumed_stream_chunks={"b": 8, "c": 0},
                process="p0",
            ),
            stage("b", next="c", process="p1"),
            stage("c", terminal=True, process="p1"),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    groups = build_stage_groups(
        config,
        ctx=FakeMpContext(),
        stages_cfg=prep.stages_cfg,
        endpoints=prep.endpoints,
        placement_plan=prep.placement_plan,
        process_plan=prep.process_plan,
    )
    specs = {spec.stage_name: spec for group in groups for spec in group.specs}

    assert specs["a"].max_unconsumed_stream_chunks == {"b": 8}
    assert specs["b"].stream_consumption_sources == {"a"}
    assert specs["c"].stream_consumption_sources == set()


@pytest.mark.parametrize("replicated_process", ["p0", "p1"])
def test_runner_drops_a_stream_limit_on_an_edge_with_a_replicated_stage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, replicated_process: str
) -> None:
    """A model's default limit must not fail a replicated launch, and a limit applied to one end only would hold the producer for good, so neither end is wired and the runner says so once."""
    config = PipelineConfig(
        model_path="model",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            stage(
                "a",
                next="b",
                stream_to=["b"],
                max_unconsumed_stream_chunks={"b": 8},
                process="p0",
            ),
            stage("b", terminal=True, process="p1"),
        ],
        processes={replicated_process: ProcessConfig(num_replicas=2)},
    )
    prep = prepare_pipeline_runtime(config)
    try:
        with caplog.at_level("WARNING", logger="sglang_omni.pipeline.mp_runner"):
            groups = build_stage_groups(
                config,
                ctx=FakeMpContext(),
                stages_cfg=prep.stages_cfg,
                endpoints=prep.endpoints,
                placement_plan=prep.placement_plan,
                process_plan=prep.process_plan,
                replica_topology=prep.replica_topology,
            )
    finally:
        prep.runtime_dir.close()
    specs = [spec for group in groups for spec in group.specs]

    assert len(specs) == 3
    assert all(spec.max_unconsumed_stream_chunks == {} for spec in specs)
    assert all(spec.stream_consumption_sources == set() for spec in specs)
    assert [
        record.message
        for record in caplog.records
        if "does not limit the stream chunks" in record.message
    ] == [
        "Stage 'a' does not limit the stream chunks it sends 'b': max_unconsumed_stream_chunks does not cover a replicated stage, so this edge runs as it does without a limit"
    ]


@pytest.mark.parametrize(
    ("vocoder_process", "expected_fractions"),
    [
        ("vocoder", [0.15, 0.82, 0.18]),
        ("pipeline", [0.15, 0.82, 1.0]),
    ],
    ids=["isolated-vocoder", "merged-vocoder"],
)
def test_runner_specs_expose_process_total_in_construction_order(
    vocoder_process: str,
    expected_fractions: list[float],
) -> None:
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage(
                "preprocess",
                next="engine",
                process="pipeline",
                gpu=0,
                gpu_memory_fraction=0.15,
            ),
            stage(
                "engine",
                next="vocoder",
                process="pipeline",
                gpu=0,
                gpu_memory_fraction=0.67,
            ),
            stage(
                "vocoder",
                terminal=True,
                process=vocoder_process,
                gpu=0,
                gpu_memory_fraction=0.18,
            ),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        groups = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )
    finally:
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()
    specs = {spec.stage_name: spec for group in groups for spec in group.specs}

    assert [
        specs[stage_name].factory_arg_defaults["process_total_gpu_memory_fraction"]
        for stage_name in ("preprocess", "engine", "vocoder")
    ] == pytest.approx(expected_fractions)


def test_runner_specs_wire_same_process_stream_targets() -> None:
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage("thinker", next="decode", stream_to=["decode", "monitor"]),
            stage("decode", terminal=True, can_accept_stream_before_payload=True),
            stage("monitor", terminal=True, can_accept_stream_before_payload=True),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    groups = build_stage_groups(
        config,
        ctx=FakeMpContext(),
        stages_cfg=prep.stages_cfg,
        endpoints=prep.endpoints,
        placement_plan=prep.placement_plan,
        process_plan=prep.process_plan,
    )
    specs = {spec.stage_name: spec for group in groups for spec in group.specs}

    assert specs["thinker"].same_process_targets == {"decode", "monitor"}


def test_runner_specs_wire_direct_cuda_ipc_payload_disable_flag() -> None:
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage(
                "mm_aggregate",
                next="thinker",
                disable_direct_cuda_ipc_payload=True,
            ),
            stage("thinker", terminal=True, gpu=0),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    groups = build_stage_groups(
        config,
        ctx=FakeMpContext(),
        stages_cfg=prep.stages_cfg,
        endpoints=prep.endpoints,
        placement_plan=prep.placement_plan,
        process_plan=prep.process_plan,
    )
    specs = {spec.stage_name: spec for group in groups for spec in group.specs}

    assert specs["mm_aggregate"].disable_direct_cuda_ipc_payload is True
    assert specs["thinker"].disable_direct_cuda_ipc_payload is False


def test_runner_specs_do_not_wire_same_process_targets_to_tp_stages() -> None:
    config = PipelineConfig(
        model_path="model",
        stages=[
            stage("preprocess", next="thinker"),
            stage("thinker", gpu=[0, 1], tp_size=2, terminal=True),
        ],
    )
    prep = prepare_pipeline_runtime(config)
    stage_cfg_by_name = {stage_cfg.name: stage_cfg for stage_cfg in prep.stages_cfg}
    preprocess = stage_cfg_by_name["preprocess"]
    thinker = stage_cfg_by_name["thinker"]

    assert (
        resolve_same_process_targets(
            preprocess,
            stage_cfg_by_name,
            prep.process_plan,
        )
        == set()
    )
    assert (
        resolve_same_process_targets(
            thinker,
            stage_cfg_by_name,
            prep.process_plan,
        )
        == set()
    )


def test_mp_runner_preserves_tp_rank_and_visible_device_contracts(
    tmp_path, monkeypatch
) -> None:
    """Preserves TP process specs and one-visible-device env mapping."""
    monkeypatch.setattr(
        "sglang_omni.pipeline.runtime_config.visible_device_count", lambda: 4
    )
    config = PipelineConfig(
        model_path="model",
        name="mp",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        env_defaults={"SGLANG_TEST_STAGE_ENV": "1"},
        stages=[
            stage(
                "thinker",
                factory_path=fake_factory_path("make_scheduler_accepting_gpu_id"),
                gpu=[1, 3],
                tp_size=2,
                terminal=True,
            )
        ],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        group = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )[0]
    finally:
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()
    leader, follower = group.specs
    env = CUDAOmniPlatform().get_stage_process_env(
        follower, env={"CUDA_VISIBLE_DEVICES": "4,5,6,7"}
    )

    assert leader.role == "leader"
    assert follower.role == "follower"
    assert leader.factory_kwargs["tp_rank"] == 0
    assert follower.factory_kwargs["tp_rank"] == 1
    assert leader.factory_kwargs["nccl_port"] == follower.factory_kwargs["nccl_port"]
    assert leader.env_defaults == {"SGLANG_TEST_STAGE_ENV": "1"}
    assert follower.env_defaults == {"SGLANG_TEST_STAGE_ENV": "1"}
    assert env["CUDA_VISIBLE_DEVICES"] == "7"


def test_mp_runner_keeps_cpu_stage_without_gpu_identity(tmp_path) -> None:
    config = PipelineConfig(
        model_path="model",
        name="mp",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[stage("preprocess", next="decode"), stage("decode", terminal=True)],
    )
    prep = prepare_pipeline_runtime(config)
    try:
        group = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )[0]
    finally:
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()

    assert group.specs[0].gpu_id is None
    assert "gpu_id" not in group.specs[0].comm_config


def test_stage_processes_inherit_the_launcher_root_log_level(tmp_path) -> None:
    config = PipelineConfig(
        model_path="global-model",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        stages=[
            stage("preprocess", next="talker"),
            stage("talker", gpu=0, terminal=True),
        ],
    )
    root = logging.getLogger()
    previous = root.level
    root.setLevel(logging.DEBUG)
    prep = prepare_pipeline_runtime(config)
    try:
        groups = build_stage_groups(
            config,
            ctx=FakeMpContext(),
            stages_cfg=prep.stages_cfg,
            endpoints=prep.endpoints,
            placement_plan=prep.placement_plan,
            process_plan=prep.process_plan,
        )
    finally:
        root.setLevel(previous)
        assert prep.runtime_dir is not None
        prep.runtime_dir.close()

    levels = {spec.log_level for group in groups for spec in group.process_specs}
    assert levels == {logging.DEBUG}


SCHEDULER_THREAD_PROFILER_ENV = "SGLANG_TORCH_PROFILER_SCHEDULER_THREAD"


def profiler_process_spec(
    process_name: str, owner_by_stage: dict[str, bool]
) -> StageWorkerProcessSpec:
    return StageWorkerProcessSpec(
        process_name=process_name,
        stage_specs=[
            StageLaunchConfig(stage_name=stage_name, torch_profiler_owner=is_owner)
            for stage_name, is_owner in owner_by_stage.items()
        ],
    )


def test_torch_profiler_owner_is_unique_per_process() -> None:
    process = profiler_process_spec("shared", {"a": True, "b": True})

    with pytest.raises(ValueError, match="multiple Torch profiler owners"):
        resolve_torch_profiler_ownership([StageGroup("test", [process])])


def test_torch_profiler_ownership_is_stamped_per_process() -> None:
    """Colocated siblings learn that their process has an owner, while an ownerless process keeps the direct path."""
    pipeline = profiler_process_spec(
        "pipeline", {"preprocessing": False, "tts_engine": True}
    )
    vocoder = profiler_process_spec("vocoder", {"vocoder": False})

    resolve_torch_profiler_ownership(
        [StageGroup("pipeline", [pipeline]), StageGroup("vocoder", [vocoder])]
    )

    stamped = {
        spec.stage_name: (
            spec.torch_profiler_owner,
            spec.torch_profiler_process_has_owner,
        )
        for spec in (*pipeline.stage_specs, *vocoder.stage_specs)
    }
    assert stamped == {
        "preprocessing": (False, True),
        "tts_engine": (True, True),
        "vocoder": (False, False),
    }


@pytest.mark.parametrize(
    ("launcher_value", "stage_value", "is_rejected"),
    [
        ("1", None, True),
        (None, "1", True),
        ("0", "1", False),
    ],
)
def test_scheduler_thread_flag_without_an_owner(
    monkeypatch: pytest.MonkeyPatch,
    launcher_value: str | None,
    stage_value: str | None,
    is_rejected: bool,
) -> None:
    """The flag also comes from stage env config, injected only at spawn; an explicit launcher off wins over it."""
    if launcher_value is None:
        monkeypatch.delenv(SCHEDULER_THREAD_PROFILER_ENV, raising=False)
    else:
        monkeypatch.setenv(SCHEDULER_THREAD_PROFILER_ENV, launcher_value)
    env_defaults = (
        {} if stage_value is None else {SCHEDULER_THREAD_PROFILER_ENV: stage_value}
    )
    group = StageGroup(
        "test",
        [
            StageWorkerProcessSpec(
                process_name="pipeline",
                stage_specs=[
                    StageLaunchConfig(stage_name="decode", env_defaults=env_defaults)
                ],
            )
        ],
    )

    if is_rejected:
        with pytest.raises(ValueError, match="requires at least one stage"):
            resolve_torch_profiler_ownership([group])
    else:
        resolve_torch_profiler_ownership([group])
