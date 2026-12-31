# SPDX-License-Identifier: Apache-2.0
"""Coordinator concurrency, stale-epoch filtering, verification, probes, tool parser."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence

import pytest

from sglang_omni.agent.backend import AgentStreamSink, OutputEvent, OutputEventKind
from sglang_omni.agent.coordinator import AsyncAgentCoordinator, root_view_id
from sglang_omni.agent.event import EventKind
from sglang_omni.agent.mock_backend import (
    MockActionStep,
    MockAgentBackend,
    MockGateStep,
    MockTextStep,
    MockTurnPlan,
)
from sglang_omni.agent.tool_parser import (
    IncrementalToolCallParser,
    TextSegment,
    ToolCallSegment,
)
from sglang_omni.agent.transaction import ActionStatus, RiskLevel
from sglang_omni.agent.validation import ToolSchemaCatalog


def drain_queue(queue: asyncio.Queue[OutputEvent]) -> list[OutputEvent]:
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


class StubbornAfterCancelBehavior:
    """Simulates a backend that swallows task cancellation and still emits old-epoch output."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None:
        await sink.emit_text("drafting plan", epoch)
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            pass
        await sink.emit_text("GHOST_TEXT", epoch)
        await sink.emit_action(
            "click", '{"x": 1, "y": 2}', "ghost_act", "ghost_call", epoch
        )


def risky_submit_classifier(
    tool_name: str, arguments: Mapping[str, object]
) -> RiskLevel:
    return RiskLevel.HIGH if tool_name == "submit_order" else RiskLevel.LOW


@pytest.mark.asyncio
async def test_uncancellable_old_epoch_backend_output_is_dropped_after_stop():
    behavior = StubbornAfterCancelBehavior()
    backend = MockAgentBackend(behavior=behavior)
    coordinator = AsyncAgentCoordinator(backend)
    await coordinator.create_session("s1")
    queue = coordinator.subscribe_output("s1")

    await coordinator.submit_user_input("s1", "open app", replaces_task=False)
    await asyncio.wait_for(behavior.started.wait(), timeout=5.0)
    await coordinator.interrupt("s1", EventKind.USER_STOP)
    behavior.release.set()
    for _ in range(5):
        await asyncio.sleep(0)

    emitted = drain_queue(queue)
    kinds = [event.kind for event in emitted]
    assert OutputEventKind.INTERRUPTED in kinds
    assert OutputEventKind.ACTION_COMMITTED not in kinds
    assert all(
        not (event.kind == OutputEventKind.TEXT_DELTA and event.text == "GHOST_TEXT")
        for event in emitted
    )
    assert coordinator.transactions.get("ghost_act") is None
    assert coordinator.arbiter.active_task_count("s1") == 0
    assert 1 in backend.tombstoned.values()

    await coordinator.close_session("s1")


@pytest.mark.asyncio
async def test_tool_lifecycle_commit_ack_verify_and_root_context_append():
    schemas = {
        "observe": {
            "type": "object",
            "properties": {"max_nodes": {"type": "integer"}},
            "additionalProperties": False,
        },
        "element_action": {
            "type": "object",
            "required": ["observation_id"],
            "properties": {"observation_id": {"type": "string"}},
        },
    }
    catalog = ToolSchemaCatalog(schemas)
    plans = [
        MockTurnPlan(
            steps=[
                MockActionStep(
                    tool_name="observe",
                    arguments_json='{"max_nodes": 30}',
                    action_id="act_obs",
                    call_id="c_obs",
                )
            ]
        ),
        MockTurnPlan(steps=[MockTextStep(text="Pressed.")]),
    ]
    backend = MockAgentBackend(plans)
    coordinator = AsyncAgentCoordinator(backend, schema_validator=catalog.error_for)
    await coordinator.create_session("s1")
    queue = coordinator.subscribe_output("s1")

    stream1 = await coordinator.submit_user_input("s1", "look at screen")
    await coordinator.wait_stream(stream1)
    first_events = drain_queue(queue)
    kinds1 = [event.kind for event in first_events]
    assert OutputEventKind.ACTION_COMMITTED in kinds1
    assert kinds1.index(OutputEventKind.ACTION_COMMITTED) < kinds1.index(
        OutputEventKind.TURN_COMPLETED
    )
    assert (
        coordinator.transactions.get_by_call_id("c_obs").status
        == ActionStatus.EXECUTING
    )

    txn = await coordinator.receive_tool_result(
        "s1", "c_obs", "Tool output\n# AX4 BEGIN \nitems"
    )
    assert txn.status == ActionStatus.ACK
    verified = await coordinator.record_verification("s1", txn.action_id, passed=True)
    assert verified.status == ActionStatus.VERIFIED
    root_obs = backend.observations[root_view_id("s1")]
    assert any("# AX4 BEGIN" in text for _, _, text in root_obs)

    stream2 = await coordinator.submit_user_input("s1", "continue", replaces_task=False)
    await coordinator.wait_stream(stream2)
    second_events = drain_queue(queue)
    assert any(
        event.kind == OutputEventKind.TEXT_DELTA and event.text == "Pressed."
        for event in second_events
    )
    branch_views = [
        view_id
        for view_id, parent in backend.views.items()
        if parent == root_view_id("s1")
    ]
    assert len(branch_views) == 2

    bad_plan = MockTurnPlan(
        steps=[
            MockActionStep(
                tool_name="element_action",
                arguments_json='{"wrong": true}',
                action_id="bad_act",
                call_id="c_bad",
            )
        ]
    )
    backend.enqueue_plan(bad_plan)
    queue_bad = coordinator.subscribe_output("s1")
    stream3 = await coordinator.submit_user_input("s1", "bad args", replaces_task=False)
    await coordinator.wait_stream(stream3)
    bad_events = drain_queue(queue_bad)
    assert all(event.kind != OutputEventKind.ACTION_COMMITTED for event in bad_events)
    assert coordinator.transactions.get("bad_act").status == ActionStatus.ABORTED
    await coordinator.close_session("s1")


@pytest.mark.asyncio
async def test_high_risk_action_waits_for_confirmation_before_emitting_to_executor():
    plans = [
        MockTurnPlan(
            steps=[
                MockActionStep(
                    tool_name="submit_order",
                    arguments_json='{"sku": "A1"}',
                    action_id="ord1",
                    call_id="c_ord",
                )
            ]
        )
    ]
    backend = MockAgentBackend(plans)
    coordinator = AsyncAgentCoordinator(
        backend, risk_classifier=risky_submit_classifier
    )
    await coordinator.create_session("s1")
    queue = coordinator.subscribe_output("s1")

    stream_id = await coordinator.submit_user_input("s1", "buy it")
    await coordinator.wait_stream(stream_id)
    before_confirm = drain_queue(queue)
    assert any(
        event.kind == OutputEventKind.ACTION_CONFIRMATION_NEEDED
        for event in before_confirm
    )
    assert all(
        event.kind != OutputEventKind.ACTION_COMMITTED for event in before_confirm
    )
    assert coordinator.transactions.get("ord1").status == ActionStatus.NEED_CONFIRMATION

    decision = await coordinator.confirm_action("s1", "ord1")
    assert decision.accepted
    after_confirm = drain_queue(queue)
    committed = [
        event
        for event in after_confirm
        if event.kind == OutputEventKind.ACTION_COMMITTED
    ]
    assert len(committed) == 1 and committed[0].call_id == "c_ord"
    assert json.loads(committed[0].arguments_json) == {"sku": "A1"}
    await coordinator.close_session("s1")


@pytest.mark.asyncio
async def test_probe_view_normalizes_candidate_probabilities():
    backend = MockAgentBackend()
    backend.probe_weights = {"YES": 3.0, "NO": 1.0}
    coordinator = AsyncAgentCoordinator(backend)
    await coordinator.create_session("s1")
    probs = await coordinator.probe_view(
        root_view_id("s1"), "Ready to act?", ["YES", "NO"]
    )
    assert probs["YES"] == pytest.approx(0.75)
    assert probs["NO"] == pytest.approx(0.25)
    assert backend.probe_calls == [(root_view_id("s1"), "Ready to act?", ("YES", "NO"))]
    await coordinator.close_session("s1")


def test_incremental_tool_parser_holds_partial_tags_and_rejects_unclosed_drafts():
    parser = IncrementalToolCallParser()
    fragments = [
        "Let me ",
        "<tool",
        '_call>{"na',
        'me": "observe", "arguments": {"max_nodes": 5}}',
        "</tool_call>Done.",
    ]
    segments = []
    for fragment in fragments:
        segments.extend(parser.feed(fragment))
    text_out = "".join(seg.text for seg in segments if isinstance(seg, TextSegment))
    calls = [seg for seg in segments if isinstance(seg, ToolCallSegment)]
    assert text_out == "Let me Done."
    assert len(calls) == 1 and calls[0].name == "observe"
    assert json.loads(calls[0].arguments_json) == {"max_nodes": 5}
    assert parser.invalid_drafts == []

    bad = IncrementalToolCallParser()
    bad_out = bad.feed(
        '<tool_call>{"name": "observe", "arguments": [1, 2]}</tool_call>'
    )
    assert not any(isinstance(seg, ToolCallSegment) for seg in bad_out)
    assert len(bad.invalid_drafts) == 1

    unclosed = IncrementalToolCallParser()
    unclosed.feed('Okay <tool_call>{"name": "observe", "arg')
    finished = unclosed.finish()
    assert all(isinstance(seg, TextSegment) and seg.text == "Okay " for seg in finished)
    assert len(unclosed.invalid_drafts) == 1
