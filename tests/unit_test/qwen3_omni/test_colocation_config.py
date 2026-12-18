# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from sglang_omni.config import build_stage_placement_plan, resolve_stage_factory_args
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import EndpointsConfig, ProcessConfig
from sglang_omni.models.qwen3_omni.config import (
    TALKER_START_MIN_CHUNKS,
    Qwen3OmniSpeechColocatedPipelineConfig,
    Qwen3OmniSpeechPipelineConfig,
    Variants,
)
from sglang_omni.mps.runtime import MpsPipelineRuntime
from sglang_omni.pipeline.mp_runner import apply_cpu_thread_plan, build_stage_groups
from sglang_omni.pipeline.runtime_config import prepare_pipeline_runtime
from sglang_omni.pipeline.stage_workers import patched_spawn_env
from sglang_omni.utils import cpu
from tests.unit_test.fixtures.pipeline_fakes import FakeMpContext
from tests.unit_test.mps.test_mps_manager import FakeControlClient
from tests.unit_test.mps.test_mps_runtime import FakeDeviceInfo, gpu_uuid
from tests.unit_test.pipeline.helpers import build_compiled_process_topology

EXAMPLE_CONFIG_DIR = Path(__file__).resolve().parents[3] / "examples" / "configs"


def make_stage(config, name: str):
    return next(stage for stage in config.stages if stage.name == name)


def set_colocated_runtime(
    config: Qwen3OmniSpeechColocatedPipelineConfig,
    *,
    include_mem_fraction: bool = True,
    conflicting_mem_fraction: bool = False,
) -> None:
    fractions = {
        "image_encoder": 0.025,
        "audio_encoder": 0.025,
        "thinker": 0.75,
        "talker_ar": 0.12,
        "code2wav": 0.02,
    }
    for stage_name, fraction in fractions.items():
        make_stage(config, stage_name).gpu_memory_fraction = fraction
    if include_mem_fraction:
        make_stage(config, "thinker").engine.mem_fraction_static = (
            0.74 if conflicting_mem_fraction else 0.75
        )
        make_stage(config, "talker_ar").engine.mem_fraction_static = (
            0.11 if conflicting_mem_fraction else 0.12
        )


@pytest.mark.parametrize("colocated,replicas", [(False, 1), (False, 2), (True, 1)])
@pytest.mark.parametrize("cpu_quota", [32, 2])
@pytest.mark.parametrize("parent_threads", [None, "12"])
def test_qwen_worker_cpu_policy_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    colocated: bool,
    replicas: int,
    cpu_quota: int,
    parent_threads: str | None,
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda process_id: set(range(32)))
    monkeypatch.setattr(cpu, "cgroup_cpu_quota_count", lambda: cpu_quota)
    monkeypatch.setattr(
        "sglang_omni.pipeline.runtime_config.visible_device_count", lambda: 2
    )
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("SGLANG_OMNI_OMP_FROM_CPU_PLAN", raising=False)
    if parent_threads is not None:
        monkeypatch.setenv("OMP_NUM_THREADS", parent_threads)
    config = (
        Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
        if colocated
        else Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    )
    if colocated:
        set_colocated_runtime(config)
    config.processes["preprocessing"] = ProcessConfig(num_replicas=replicas)
    config.endpoints = EndpointsConfig(base_path=str(tmp_path))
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
        process_count = (6 if colocated else 7) + replicas - 1
        fallback_threads = max(1, cpu_quota // process_count)
        assert sum(group.process_count for group in groups) == process_count
        assert f"fallback_threads_per_process={fallback_threads}" in caplog.text
        assert (
            f"fallback_overcommitted={str(process_count > cpu_quota).lower()}"
            in caplog.text
        )
        for group in groups:
            for process_spec in group.process_specs:
                is_preprocessing = (
                    prep.replica_topology.logical_name(
                        process_spec.stage_specs[0].stage_name
                    )
                    == "preprocessing"
                )
                model_threads = (
                    8 if colocated else cpu_quota if is_preprocessing else None
                )
                expected_threads = parent_threads or str(
                    model_threads or fallback_threads
                )
                with patched_spawn_env(process_spec):
                    assert os.environ["OMP_NUM_THREADS"] == expected_threads
                    assert os.environ.get("SGLANG_OMNI_OMP_FROM_CPU_PLAN") == (
                        "1"
                        if parent_threads is None and model_threads is None
                        else None
                    )
                    assert (
                        f"process={process_spec.process_name} OMP_NUM_THREADS={expected_threads}"
                        in caplog.text
                    )
                assert os.environ.get("OMP_NUM_THREADS") == parent_threads
                assert "SGLANG_OMNI_OMP_FROM_CPU_PLAN" not in os.environ
    finally:
        prep.runtime_dir.close()


def test_colocated_topology_is_opt_in_and_uses_one_gpu() -> None:
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")

    assert Variants["speech-colocated"] is Qwen3OmniSpeechColocatedPipelineConfig
    talker_factory = make_stage(config, "talker_ar").factory
    assert talker_factory.enable_partial_start is True
    assert talker_factory.partial_start_min_chunks == TALKER_START_MIN_CHUNKS
    for stage_name in (
        "image_encoder",
        "audio_encoder",
        "thinker",
        "talker_ar",
        "code2wav",
    ):
        assert make_stage(config, stage_name).gpu == 0
    for stage_name in ("image_encoder", "audio_encoder", "thinker", "talker_ar"):
        assert make_stage(config, stage_name).process == stage_name
    assert make_stage(config, "code2wav").process == "talker_ar"


@pytest.mark.parametrize(
    ("config_name", "mps_mode"),
    [
        ("qwen3_omni_colocated_h100_bf16.yaml", "auto"),
        ("qwen3_omni_colocated_h100_fp8.yaml", "off"),
        ("qwen3_omni_colocated_h200.yaml", "off"),
        ("qwen3_omni_colocated_h20.yaml", "off"),
        ("qwen3_omni_colocated_gfx950_bf16.yaml", "off"),
    ],
)
def test_h100_colocated_configs_share_the_gpu_with_a_low_priority_thinker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    mps_mode: str,
) -> None:
    monkeypatch.setattr(
        "sglang_omni.pipeline.runtime_config.visible_device_count", lambda: 1
    )
    monkeypatch.delenv("CUDA_MPS_CLIENT_PRIORITY", raising=False)
    config = ConfigManager.from_file(str(EXAMPLE_CONFIG_DIR / config_name)).config
    config.endpoints = EndpointsConfig(base_path=str(tmp_path))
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
    finally:
        prep.runtime_dir.close()
    process_specs = {
        spec.process_name: spec for group in groups for spec in group.process_specs
    }
    with patched_spawn_env(process_specs["thinker"]):
        assert os.environ["CUDA_MPS_CLIENT_PRIORITY"] == "1"
    with patched_spawn_env(process_specs["talker_ar"]):
        assert "CUDA_MPS_CLIENT_PRIORITY" not in os.environ

    assert config.mps == mps_mode
    runtime = MpsPipelineRuntime.create(
        mode=config.mps,
        process_specs=process_specs.values(),
        device_info=FakeDeviceInfo(),
        client=FakeControlClient(),
        state_root=tmp_path / "mps",
    )
    if mps_mode == "off":
        assert runtime is None
    else:
        assert list(runtime.plans) == [gpu_uuid(0)]
        assert sorted(runtime.plans[gpu_uuid(0)].client_process_names) == [
            "audio_encoder",
            "image_encoder",
            "talker_ar",
            "thinker",
        ]


def test_factory_kwargs_follow_whether_code2wav_shares_the_talker_process() -> None:
    def sharing_flags(config: Qwen3OmniSpeechPipelineConfig) -> tuple[bool, bool]:
        talker_args = resolve_stage_factory_args(
            make_stage(config, "talker_ar"), config
        )
        code2wav_args = resolve_stage_factory_args(
            make_stage(config, "code2wav"), config
        )
        return (talker_args["code2wav_in_process"], code2wav_args["talker_in_process"])

    assert sharing_flags(Qwen3OmniSpeechPipelineConfig(model_path="dummy")) == (
        False,
        False,
    )
    colocated = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
    assert sharing_flags(colocated) == (True, True)
    make_stage(colocated, "code2wav").process = "code2wav"
    assert sharing_flags(colocated) == (False, False)


@pytest.mark.parametrize(
    ("overrides", "replicas", "expected"),
    [
        ({}, 1, (32, 32, None, None)),
        ({"talker_ar.factory.max_running_requests": 40}, 1, (40, 40, None, None)),
        (
            {
                "talker_ar.factory.max_running_requests": 40,
                "talker_ar.engine.max_running_requests": 24,
            },
            2,
            (40, 48, None, None),
        ),
        (
            {
                "thinker.engine.max_running_requests": 32,
                "thinker.engine.max_queued_requests": 32,
            },
            1,
            (32, 32, 64, None),
        ),
        (
            {
                "thinker.engine.max_running_requests": 32,
                "thinker.engine.max_queued_requests": 32,
                "code2wav.factory.codec_state_slots": 24,
            },
            1,
            (32, 32, 64, 24),
        ),
        (
            {
                "thinker.engine.max_running_requests": 32,
                "thinker.engine.max_queued_requests": 32,
                "code2wav.factory.codec_state_slots": 0,
            },
            1,
            (32, 32, 64, 0),
        ),
    ],
)
def test_code2wav_receives_admission_and_the_talker_slot_default(
    overrides: dict[str, int],
    replicas: int,
    expected: tuple[int, int, int | None, int | None],
) -> None:
    config = ConfigManager(
        Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    ).merge_config(overrides)
    config.processes["talker_ar"] = ProcessConfig(
        num_replicas=replicas, replica_devices=[1, 2] if replicas == 2 else None
    )

    talker = resolve_stage_factory_args(make_stage(config, "talker_ar"), config)
    code2wav = resolve_stage_factory_args(make_stage(config, "code2wav"), config)

    assert (
        talker["max_running_requests"],
        code2wav["default_codec_state_slots"],
        code2wav["coordinator_max_in_flight"],
        code2wav.get("codec_state_slots"),
    ) == expected
    assert (
        code2wav["total_gpu_memory_fraction"]
        == make_stage(config, "code2wav").gpu_memory_fraction
    )


def test_colocated_config_passes_with_explicit_budgets_without_ar_mem_fraction() -> (
    None
):
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
    set_colocated_runtime(config, include_mem_fraction=False)

    plan = build_stage_placement_plan(config)
    topology = build_compiled_process_topology(config)

    assert plan.gpus[0].total_gpu_memory_fraction == pytest.approx(0.94)
    assert [group.name for group in topology.groups] == [
        "preprocessing",
        "image_encoder",
        "audio_encoder",
        "thinker",
        "decode",
        "talker_ar",
    ]


def test_colocated_config_rejects_conflicting_ar_mem_fraction() -> None:
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
    set_colocated_runtime(config, conflicting_mem_fraction=True)

    with pytest.raises(ValueError, match="conflicting memory fractions"):
        build_stage_placement_plan(config)


def test_colocated_config_rejects_missing_stage_budgets() -> None:
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")

    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        build_stage_placement_plan(config)


def test_colocated_config_rejects_moving_gpu_stage_away() -> None:
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
    set_colocated_runtime(config)
    make_stage(config, "talker_ar").gpu = 1

    with pytest.raises(ValueError, match="share one GPU"):
        build_stage_placement_plan(config)


def test_default_speech_rejects_same_gpu_thinker_and_talker_colocation() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    make_stage(config, "talker_ar").gpu = 0
    make_stage(config, "code2wav").gpu = 0
    for stage_name in (
        "image_encoder",
        "audio_encoder",
        "thinker",
        "talker_ar",
        "code2wav",
    ):
        make_stage(config, stage_name).gpu_memory_fraction = 0.10

    with pytest.raises(ValueError, match="Qwen3OmniSpeechColocatedPipelineConfig"):
        build_stage_placement_plan(config)


def test_default_speech_allows_thinker_tp_placement() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    thinker = make_stage(config, "thinker")
    thinker.tp_size = 2
    thinker.gpu = [0, 1]

    plan = build_stage_placement_plan(config)

    assert plan.stages["thinker"].gpu_ids == (0, 1)


def test_colocated_config_rejects_thinker_tp() -> None:
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="dummy")
    set_colocated_runtime(config)
    thinker = make_stage(config, "thinker")
    thinker.tp_size = 2
    thinker.gpu = [0, 1]

    with pytest.raises(ValueError, match="thinker TP"):
        build_stage_placement_plan(config)
