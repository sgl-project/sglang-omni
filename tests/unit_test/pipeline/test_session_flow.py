# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from multiprocessing.queues import Queue
from typing import Literal

import pytest

from sglang_omni.pipeline.sessions import Session
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import (
    Cohort,
    SessionOperationKind,
    TimedChunk,
    find_session_operation,
)
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import chunk, event_log, pipeline

IN_FLIGHT_ACCEPT_TIMEOUT_S = 1
STAGE_REPLY_TIMEOUT_S = 5
CLOSE_START_WAIT_S = 0.05


def append_owners(events: Queue) -> list[str]:
    return [event[1] for event in event_log(events) if event[0] == "append"]


@pytest.mark.asyncio(loop_scope="session")
async def test_interleaved_cadences_input_during_output_eos_and_disconnect(linear_pair):
    coordinator, _, _ = linear_pair
    a = await coordinator.open_session(
        OmniRequest(None, {"cadence": 3, "delay": 0.05}), stages=["source", "sink"]
    )
    b = await coordinator.open_session(
        OmniRequest(None, {"emit_every": 2}), stages=["source", "sink"]
    )
    output_a = coordinator.session_outputs(a)
    output_b = coordinator.session_outputs(b)
    await coordinator.append_session(a, chunk(0))
    first = await asyncio.wait_for(anext(output_a), 5)
    assert first.payload == {"count": 1, "index": 0}
    await coordinator.append_session(a, chunk(1, eos=True))
    await coordinator.append_session(b, chunk(0))
    receipt = await asyncio.wait_for(anext(output_b), 5)
    assert receipt.kind == "input_done"
    await coordinator.append_session(b, chunk(1, eos=True))
    other = await asyncio.wait_for(anext(output_b), 5)
    assert other.payload == {"count": 2, "index": 0} and other.eos
    rest = [await asyncio.wait_for(anext(output_a), 5) for _ in range(7)]
    assert [item.seq for item in [first, *rest]] == list(range(8))
    assert [item.input_seq for item in rest] == [0, 0, 0, 1, 1, 1, 1]
    assert rest[-1].eos
    with pytest.raises(ValueError, match="EOS"):
        await coordinator.append_session(a, chunk(2))
    await output_a.aclose()
    await output_b.aclose()
    assert not coordinator.sessions
    assert not coordinator.requests


@pytest.mark.asyncio(loop_scope="session")
async def test_a_units_receipt_carries_the_lm_step_cost_of_its_request(linear_pair):
    coordinator, _, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None, {"step_ms": 21.5}), stages=["source", "sink"]
    )
    output = coordinator.session_outputs(session_identity)
    await coordinator.append_session(session_identity, chunk(0, eos=True))
    data = await asyncio.wait_for(anext(output), 5)
    assert data.kind == "data"
    receipt = await asyncio.wait_for(anext(output), 5)
    assert receipt.kind == "input_done" and receipt.payload == {"omni_lm_step_ms": 21.5}
    await output.aclose()


@pytest.mark.asyncio(loop_scope="session")
async def test_grid_appends_overlap_and_report_done_in_input_order(
    linear_pair, monkeypatch
) -> None:
    coordinator, _, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    release, second_finished = asyncio.Event(), asyncio.Event()
    finished: list[str] = []
    original = coordinator.finish_session_operation

    async def hold_first_append(
        session: Session, operation: SessionOperationKind, request_id: str
    ) -> object:
        result = await original(session, operation, request_id)
        if operation != "append":
            pass
        elif not finished:
            finished.append(request_id)
            await release.wait()
        else:
            second_finished.set()
        return result

    monkeypatch.setattr(coordinator, "finish_session_operation", hold_first_append)
    outputs = coordinator.session_outputs(session_identity)
    try:
        for seq in (0, 1):
            await coordinator.append_session(
                session_identity, chunk(seq), tick=Cohort(index=seq, size=1, due_ns=0)
            )
        await asyncio.wait_for(second_finished.wait(), STAGE_REPLY_TIMEOUT_S)
        release.set()
        done_seqs: list[int] = []
        while len(done_seqs) < 2:
            output = await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
            if output.kind == "input_done":
                done_seqs.append(output.input_seq)
            else:
                pass
        assert done_seqs == [0, 1]
    finally:
        release.set()
        await outputs.aclose()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_close_reaches_the_owners_after_the_grid_append_in_flight(
    linear_pair, monkeypatch
) -> None:
    coordinator, _, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    held, release = asyncio.Event(), asyncio.Event()
    order: list[str] = []
    original_finish = coordinator.finish_session_operation
    original_operation = coordinator.session_operation

    async def hold_append(
        session: Session, operation: SessionOperationKind, request_id: str
    ) -> object:
        result = await original_finish(session, operation, request_id)
        if operation == "append":
            held.set()
            await release.wait()
            order.append("append finished")
        else:
            pass
        return result

    async def record_close(
        session: Session, operation: SessionOperationKind, **kwargs: object
    ) -> None:
        if operation == "close":
            order.append("close sent")
        else:
            pass
        await original_operation(session, operation, **kwargs)

    monkeypatch.setattr(coordinator, "finish_session_operation", hold_append)
    monkeypatch.setattr(coordinator, "session_operation", record_close)
    try:
        await coordinator.append_session(
            session_identity, chunk(0), tick=Cohort(index=0, size=1, due_ns=0)
        )
        await asyncio.wait_for(held.wait(), STAGE_REPLY_TIMEOUT_S)
        closing = asyncio.create_task(coordinator.close_session(session_identity))
        await asyncio.sleep(CLOSE_START_WAIT_S)
        release.set()
        await asyncio.wait_for(closing, STAGE_REPLY_TIMEOUT_S)
    finally:
        release.set()
    assert order == ["append finished", "close sent", "close sent"]


@pytest.mark.asyncio
async def test_configured_singleton_list_route_with_three_stages(tmp_path):
    async with pipeline(tmp_path, stage_count=3, list_next=True) as (
        coordinator,
        events,
        processes,
    ):
        session_identity = await coordinator.open_session(
            OmniRequest(None), stages=["source", "middle", "sink"]
        )
        output = coordinator.session_outputs(session_identity)
        await coordinator.append_session(session_identity, chunk(0, eos=True))
        data = await asyncio.wait_for(anext(output), 5)
        assert data.kind == "data" and data.payload == {"count": 1, "index": 0}
        receipt = await asyncio.wait_for(anext(output), 5)
        assert receipt.kind == "input_done" and receipt.eos
        await output.aclose()


@pytest.mark.asyncio
async def test_replica_owner_survives_units_abort_and_scoped_shutdown(tmp_path):
    async with pipeline(tmp_path, replicated=True) as (coordinator, events, processes):
        first = await coordinator.open_session(
            OmniRequest(None), stages=["source", "sink"], session_id="first"
        )
        second = await coordinator.open_session(
            OmniRequest(None), stages=["source", "sink"], session_id="second"
        )
        first_output = coordinator.session_outputs(first)
        second_output = coordinator.session_outputs(second)

        async def unit(session_identity, output, seq):
            await coordinator.append_session(session_identity, chunk(seq))
            data = await asyncio.wait_for(anext(output), 5)
            receipt = await asyncio.wait_for(anext(output), 5)
            assert data.kind == "data" and receipt.kind == "input_done"
            assert receipt.input_seq == seq

        await unit(first, first_output, 0)
        await unit(second, second_output, 0)
        await unit(first, first_output, 1)
        await unit(second, second_output, 1)
        await coordinator.shutdown_stages(["sink@r0"])
        assert processes[0].is_alive() and processes[2].is_alive()
        await unit(second, second_output, 2)
        await first_output.aclose()
        await second_output.aclose()
        log = []
        while not events.empty():
            log.append(events.get(timeout=1))
        first_owners = {
            event[1] for event in log if event[0] == "append" and event[2] == "first"
        }
        second_owners = {
            event[1] for event in log if event[0] == "append" and event[2] == "second"
        }
        assert first_owners == {"source", "sink@r0"}
        assert second_owners == {"source", "sink@r1"}


@pytest.mark.asyncio(loop_scope="session")
async def test_accepted_input_snapshots_mutable_payload(linear_pair, monkeypatch):
    coordinator, _, _ = linear_pair
    submitted = []
    original = coordinator.control_plane.submit_to_stage

    async def submit(stage, endpoint, message):
        session_operation = find_session_operation(message.data.request.metadata)
        if session_operation is not None and session_operation.operation == "append":
            submitted.append(session_operation.chunk.payload)
        return await original(stage, endpoint, message)

    monkeypatch.setattr(coordinator.control_plane, "submit_to_stage", submit)
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    payload = {"values": [1]}
    try:
        await coordinator.append_session(
            session_identity, TimedChunk("audio", 0, 20, 0, payload, eos=True)
        )
        payload["values"].append(2)

        async def read_until_done():
            async for output in outputs:
                if output.kind == "input_done":
                    break

        await asyncio.wait_for(read_until_done(), 5)
        assert submitted and all(value == {"values": [1]} for value in submitted)
    finally:
        await outputs.aclose()
        await coordinator.close_session(session_identity)


@pytest.mark.asyncio(loop_scope="session")
async def test_next_input_is_accepted_while_one_unit_is_in_flight(
    linear_pair, monkeypatch
) -> None:
    coordinator, _, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    entered, release = asyncio.Event(), asyncio.Event()
    append_seqs: list[int] = []
    original = coordinator.submit_session_operation

    async def hold_first_append(
        session: Session,
        operation: Literal["open", "read", "append", "control", "close"],
        *,
        owner: str | None = None,
        chunk: TimedChunk | None = None,
        request_id: str | None = None,
        should_preempt: bool = False,
    ) -> str:
        if operation == "append" and chunk is not None:
            append_seqs.append(chunk.seq)
            if chunk.seq == 0:
                entered.set()
                await release.wait()
        return await original(
            session,
            operation,
            owner=owner,
            chunk=chunk,
            request_id=request_id,
            should_preempt=should_preempt,
        )

    monkeypatch.setattr(coordinator, "submit_session_operation", hold_first_append)
    outputs = coordinator.session_outputs(session_identity)
    try:
        assert await coordinator.append_session(session_identity, chunk(0)) == 0
        await asyncio.wait_for(entered.wait(), STAGE_REPLY_TIMEOUT_S)
        accepted_seq = await asyncio.wait_for(
            coordinator.append_session(session_identity, chunk(1)),
            IN_FLIGHT_ACCEPT_TIMEOUT_S,
        )
        assert accepted_seq == 1
        await asyncio.sleep(0)
        assert append_seqs == [0]
    finally:
        release.set()
        await outputs.aclose()


@pytest.mark.asyncio(loop_scope="session")
async def test_append_visits_owners_in_route_order(linear_triple) -> None:
    coordinator, events, _ = linear_triple
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "middle", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    await coordinator.append_session(session_identity, chunk(0, eos=True))
    output_chunk = await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
    assert output_chunk.kind == "data"
    await outputs.aclose()
    assert append_owners(events) == ["source", "middle", "sink"]


@pytest.mark.asyncio(loop_scope="session")
async def test_mismatched_route_fails_before_leaving_the_session_route(
    linear_triple,
) -> None:
    coordinator, events, _ = linear_triple
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    await coordinator.append_session(session_identity, chunk(0, eos=True))
    with pytest.raises(RuntimeError, match="session route"):
        await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
    assert append_owners(events) == ["source"]


@pytest.mark.asyncio(loop_scope="session")
async def test_later_operations_do_not_carry_the_opening_inputs(
    linear_pair, monkeypatch
) -> None:
    coordinator, _, _ = linear_pair
    submitted: list[
        tuple[Literal["open", "append", "close"], object | None, object | None]
    ] = []
    original = coordinator.control_plane.submit_to_stage

    async def submit(stage, endpoint, message):
        session_operation = find_session_operation(message.data.request.metadata)
        if session_operation is not None and session_operation.operation != "open":
            submitted.append(
                (
                    session_operation.operation,
                    message.data.request.inputs,
                    message.data.data["raw_inputs"],
                )
            )
        return await original(stage, endpoint, message)

    monkeypatch.setattr(coordinator.control_plane, "submit_to_stage", submit)
    request = OmniRequest(inputs={"media": b"secret-audio"})
    session_identity = await coordinator.open_session(
        request, stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    try:
        await coordinator.append_session(session_identity, chunk(0, eos=True))
        await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
    finally:
        await outputs.aclose()
    operation_names = {name for name, _, _ in submitted}
    assert operation_names >= {"append", "close"}
    assert all(
        request_inputs is None and raw_inputs is None
        for _, request_inputs, raw_inputs in submitted
    )


def control_owners(events: Queue) -> list[tuple[str, str]]:
    return [
        (event[1], event[3]) for event in event_log(events) if event[0] == "control"
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_control_reaches_every_stage_of_the_route_or_the_named_stages(
    linear_pair,
) -> None:
    coordinator, events, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    interrupt = control_chunk("interrupt")
    try:
        await coordinator.control_session(session_identity, interrupt)
        await coordinator.control_session(
            session_identity, control_chunk("truncate"), stages=["sink"]
        )
        with pytest.raises(ValueError, match="not all on the session route"):
            await coordinator.control_session(
                session_identity, interrupt, stages=["middle"]
            )
        await coordinator.append_session(session_identity, chunk(0, eos=True))
        await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
    finally:
        await outputs.aclose()
    assert control_owners(events) == [
        ("source", "interrupt"),
        ("sink", "interrupt"),
        ("sink", "truncate"),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_control_stops_at_the_owners_a_close_overtakes(
    linear_pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A control still going round the owners when the session closed reached an owner that had already closed, which failed the session with "unknown session open index"."""
    coordinator, events, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None), stages=["source", "sink"]
    )
    session = coordinator.sessions[session_identity.id]
    session_operation = coordinator.session_operation

    async def close_after_the_first_owner(
        session: Session,
        operation: SessionOperationKind,
        *,
        owner: str | None = None,
        chunk: TimedChunk | None = None,
        request_id: str | None = None,
        should_preempt: bool = False,
        preempted_request_ids: tuple[str, ...] = (),
    ) -> None:
        await session_operation(
            session,
            operation,
            owner=owner,
            chunk=chunk,
            request_id=request_id,
            should_preempt=should_preempt,
            preempted_request_ids=preempted_request_ids,
        )
        if operation == "control" and owner == session.stages[0]:
            await coordinator.close_session(session.session_identity)
        else:
            pass

    monkeypatch.setattr(coordinator, "session_operation", close_after_the_first_owner)

    with pytest.raises(RuntimeError, match="session is closing"):
        await coordinator.control_session(
            session_identity, control_chunk("turn.done"), is_ordered=False
        )
    assert session.error is None
    assert control_owners(events) == [("source", "turn.done")]


@pytest.mark.asyncio
async def test_an_open_session_read_holds_no_generation_slot(tmp_path):
    async with pipeline(tmp_path) as (coordinator, _, _):
        coordinator.max_in_flight = 1
        session_identity = await coordinator.open_session(OmniRequest(None))
        outputs = coordinator.session_outputs(session_identity)
        try:
            await coordinator.append_session(session_identity, chunk(0))
            received = [
                await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
                for _ in range(2)
            ]
            assert [item.kind for item in received] == ["data", "input_done"]
        finally:
            await outputs.aclose()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_unordered_control_passes_the_appends_before_it(linear_pair) -> None:
    coordinator, events, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None, {"delay": 0.05}), stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    try:
        await coordinator.append_session(session_identity, chunk(0))
        await coordinator.append_session(session_identity, chunk(1))
        await coordinator.control_session(
            session_identity, control_chunk("configure"), is_ordered=False
        )
        received = [
            await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
            for _ in range(4)
        ]
        assert [item.input_seq for item in received if item.kind == "input_done"] == [
            0,
            1,
        ]
    finally:
        await outputs.aclose()
    order = [
        (event[1], event[3])
        for event in event_log(events)
        if event[0] in ("append", "control")
    ]
    for stage in ("source", "sink"):
        items = [item for owner, item in order if owner == stage]
        assert items.index("configure") < items.index(1)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_control_follows_the_appends_accepted_before_it(linear_pair) -> None:
    coordinator, events, _ = linear_pair
    session_identity = await coordinator.open_session(
        OmniRequest(None, {"delay": 0.05}), stages=["source", "sink"]
    )
    outputs = coordinator.session_outputs(session_identity)
    try:
        await coordinator.append_session(session_identity, chunk(0))
        await coordinator.append_session(session_identity, chunk(1))
        await coordinator.control_session(session_identity, control_chunk("configure"))
        await coordinator.append_session(session_identity, chunk(2))
        received = [
            await asyncio.wait_for(anext(outputs), STAGE_REPLY_TIMEOUT_S)
            for _ in range(6)
        ]
        assert [item.input_seq for item in received if item.kind == "input_done"] == [
            0,
            1,
            2,
        ]
    finally:
        await outputs.aclose()
    order = [
        (event[1], event[3])
        for event in event_log(events)
        if event[0] in ("append", "control")
    ]
    for stage in ("source", "sink"):
        assert [item for owner, item in order if owner == stage] == [
            0,
            1,
            "configure",
            2,
        ]
