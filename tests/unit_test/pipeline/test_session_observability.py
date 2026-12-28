# SPDX-License-Identifier: Apache-2.0
"""Model-free session pipeline coverage for Full Duplex profiler wiring."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.profiler.duplex_metrics import build_duplex_session_metrics
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.profiler.profiler_control import ProfilerControlClient
from sglang_omni.profiler.views import load_events
from sglang_omni.proto import OmniRequest
from tests.unit_test.fixtures.session_pipeline import chunk, pipeline


@asynccontextmanager
async def profile_session(
    coordinator: Coordinator, tmp_path: Path
) -> AsyncGenerator[Path, None]:
    event_dir = tmp_path / "events"
    run_id = "session-observability-test"
    recorder = get_recorder()
    recorder.stop(wait=True)
    recorder.start(run_id, str(event_dir), "coordinator")
    control = ProfilerControlClient(
        {name: info.control_endpoint for name, info in coordinator.stages.items()}
    )
    try:
        await control.broadcast_start(
            run_id=run_id,
            trace_path_template=str(tmp_path / "trace"),
            event_dir=str(event_dir),
            enable_torch=False,
        )
        try:
            await asyncio.sleep(0.1)
            yield event_dir
        finally:
            await control.broadcast_stop(run_id=run_id)
    finally:
        await control.close()
        recorder.stop(wait=True)


@pytest.mark.asyncio
async def test_session_pipeline_emits_joinable_duplex_trace(tmp_path: Path) -> None:
    async with pipeline(tmp_path, stage_count=3) as (coordinator, _, _):
        async with profile_session(coordinator, tmp_path) as event_dir:
            session_identity = await coordinator.open_session(
                OmniRequest(None), stages=["source", "middle", "sink"]
            )
            outputs = coordinator.session_outputs(session_identity)
            await coordinator.append_session(session_identity, chunk(0, eos=True))
            output_kinds: list[str] = []
            while True:
                output = await asyncio.wait_for(anext(outputs), 5)
                output_kinds.append(output.kind)
                if output.kind == "input_done":
                    break
                else:
                    pass
            assert output_kinds == ["data", "input_done"]
            await outputs.aclose()

    events = load_events(event_dir)
    request_id = next(
        event["request_id"]
        for event in events
        if event["event_name"] == "session_unit_admitted"
    )
    unit_events = [event for event in events if event["request_id"] == request_id]
    event_names = {event["event_name"] for event in unit_events}
    assert {
        "session_unit_admitted",
        "stage_dispatch",
        "session_stage_started",
        "stage_complete",
        "session_output_emitted",
        "session_unit_finished",
    }.issubset(event_names)
    assert "session_stage_queued" not in event_names
    assert "session_stage_finished" not in event_names

    report = build_duplex_session_metrics(event_dir)
    unit = report["units"][0]
    stages = unit["stages"]
    assert unit["session_id"] == session_identity.id
    assert unit["input_seq"] == 0
    assert [stage["stage"] for stage in stages] == ["source", "middle", "sink"]
    assert all(
        stage["queued_timestamp_ns"] is not None
        and stage["started_timestamp_ns"] is not None
        and stage["finished_timestamp_ns"] is not None
        for stage in stages
    )
    assert all(
        stage["queue_ms"] is not None
        and stage["service_ms"] is not None
        and stage["queue_ms"] >= 0
        and stage["service_ms"] >= 0
        for stage in stages
    )
    assert all(
        (
            stage["handoff_from_previous_ms"] is None
            if index == 0
            else stage["handoff_from_previous_ms"] is not None
            and stage["handoff_from_previous_ms"] >= 0
        )
        for index, stage in enumerate(stages)
    )


@pytest.mark.asyncio
async def test_batched_append_preserves_each_inputs_outputs_and_stage_timing(
    tmp_path: Path,
) -> None:
    """A batched append attributed later inputs' outputs and stage timing to its first input."""
    async with pipeline(tmp_path, names=["reader"]) as (coordinator, _, _):
        async with profile_session(coordinator, tmp_path) as event_dir:
            identity = await coordinator.open_route(
                OmniRequest(None, {"emit_every": 2, "cadence": 2}),
                stages=["reader"],
                limits=None,
                session_id="batch",
                is_node=True,
                should_batch_appends=True,
            )
            session = coordinator.get_session(identity)
            for seq in range(3):
                coordinator.enqueue_session_input(
                    session, replace(chunk(seq), turn=1), input_kind="inter_stage_chunk"
                )
            outputs = coordinator.session_outputs(identity)
            data_inputs = []
            try:
                async with asyncio.timeout(5):
                    async for output in outputs:
                        if output.kind == "data":
                            data_inputs.append(output.input_seq)
                        elif output.kind == "input_done" and output.input_seq == 2:
                            break
            finally:
                await outputs.aclose()

    events = load_events(event_dir)
    admissions = {
        event["metadata"]["input_seq"]: event["request_id"]
        for event in events
        if event["event_name"] == "session_unit_admitted"
    }
    assert len(set(admissions.values())) == 3
    assert sorted(
        (
            event["metadata"]["input_seq"],
            event["request_id"],
            event["metadata"]["batch_request_id"],
        )
        for event in events
        if event["event_name"] == "session_unit_batched"
    ) == [(seq, admissions[seq], admissions[0]) for seq in (1, 2)]

    units = build_duplex_session_metrics(events)["units"]
    assert data_inputs == [1, 1]
    assert [unit["input_seq"] for unit in units] == [0, 1, 2]
    assert [len(unit["outputs"]) for unit in units] == [0, 2, 0]
    stages = [unit["stages"][0] for unit in units]
    assert all(stage["timing_status"] == "observed" for stage in stages)
    assert len({stage["dispatch_timestamp_ns"] for stage in stages}) == 1
    assert len({stage["finished_timestamp_ns"] for stage in stages}) == 1
    first, second, third = (stage["started_timestamp_ns"] for stage in stages)
    assert first < second < third
