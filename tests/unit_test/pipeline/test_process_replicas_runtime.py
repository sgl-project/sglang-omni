# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from sglang_omni.config import (
    EndpointsConfig,
    FactoryArgs,
    PipelineConfig,
    ProcessConfig,
    StageConfig,
)
from sglang_omni.config.schema import ReplicaBinding
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.pipeline.replicas import (
    LeastInFlightBindingPolicy,
    RoundRobinBindingPolicy,
)
from sglang_omni.proto.admin import ADMIN_CACHE_STATS, ADMIN_FLUSH_CACHE
from tests.unit_test.fixtures.pipeline_fakes import fake_factory_path


@pytest.mark.asyncio
@pytest.mark.parametrize("replica_binding", ["round_robin", "least_in_flight"])
async def test_replicated_multistage_process_dispatch_stream_and_shutdown(
    tmp_path: Path, replica_binding: ReplicaBinding
) -> None:
    config = PipelineConfig(
        model_path="model",
        entry_stage="producer",
        stages=[
            StageConfig(
                name="producer",
                process="pair",
                factory_path=fake_factory_path("make_replica_process_probe_scheduler"),
                factory=FactoryArgs(marker="producer", emit_stream=True),
                next="consumer",
                stream_to=["consumer"],
            ),
            StageConfig(
                name="consumer",
                process="pair",
                factory_path=fake_factory_path("make_replica_process_probe_scheduler"),
                factory=FactoryArgs(marker="consumer"),
                terminal=True,
                can_accept_stream_before_payload=True,
            ),
        ],
        processes={"pair": ProcessConfig(num_replicas=2)},
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
        replica_binding=replica_binding,
    )
    runner = MultiProcessPipelineRunner(config)

    await runner.start(timeout=30.0)
    processes = [process for group in runner.groups for process in group.processes]
    expected_policy = (
        LeastInFlightBindingPolicy
        if replica_binding == "least_in_flight"
        else RoundRobinBindingPolicy
    )
    try:
        assert isinstance(runner.coordinator.binding_policy, expected_policy)
        results = [
            await asyncio.wait_for(
                runner.coordinator.submit(f"req-{replica_id}", "hello"),
                timeout=10.0,
            )
            for replica_id in range(2)
        ]
        before = await runner.coordinator.admin(ADMIN_CACHE_STATS)
        flush_result = await runner.coordinator.admin(ADMIN_FLUSH_CACHE)
        after = await runner.coordinator.admin(ADMIN_CACHE_STATS)
    finally:
        await runner.stop()

    for replica_id, result in enumerate(results):
        expected_process = f"process-pair@r{replica_id}"
        assert result["producer_process"] == expected_process
        assert result["consumer_process"] == expected_process
        assert result["stream_process"] == expected_process
        assert result["producer_pid"] == result["consumer_pid"]
        assert result["stream_pid"] == result["consumer_pid"]
        assert result["same_payload_object"] is True

    assert results[0]["producer_pid"] != results[1]["producer_pid"]
    assert flush_result["success"] is True
    flushed_stages = {
        result["stage"]: result["data"] for result in flush_result["results"]
    }
    assert flushed_stages.keys() == {
        "producer@r0",
        "consumer@r0",
        "producer@r1",
        "consumer@r1",
    }
    for replica_id in range(2):
        stage_names = {f"producer@r{replica_id}", f"consumer@r{replica_id}"}
        owners = {flushed_stages[name]["process_cache_owner"] for name in stage_names}
        assert len(owners) == 1 and owners <= stage_names
        assert {
            name
            for name in stage_names
            if "busy_process_caches" in flushed_stages[name]
        } == owners
    assert before["success"] and after["success"]
    for snapshot, entries in ((before, 1), (after, 0)):
        stages = {result["stage"] for result in snapshot["results"]}
        assert stages == flushed_stages.keys()
        for result in snapshot["results"]:
            stage_name = result["stage"]
            marker, _ = stage_name.split("@")
            data = result["data"]
            [(cache_id, counters)] = data["stage_caches"].items()
            assert cache_id.startswith(f"{marker}:")
            assert counters["entries"] == entries
            assert data["prefix_cache"] is None
            owner = data["process_cache_owner"]
            assert owner == flushed_stages[stage_name]["process_cache_owner"]
            assert ("process_caches" in data) is (stage_name == owner)
    assert all(not process.is_alive() for process in processes)
    assert [process.exitcode for process in processes] == [0, 0]
    assert list(tmp_path.iterdir()) == []
