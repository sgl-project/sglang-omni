# SPDX-License-Identifier: Apache-2.0
"""Event bus priority ordering and session reducer/item folding invariants."""

from __future__ import annotations

import time

import pytest

from sglang_omni.agent.event import EventBus, EventKind, Priority, make_event
from sglang_omni.agent.session import ItemKind, ItemRecord, SessionStore, TakeoverOwner


def build_event(
    session_id: str,
    kind: EventKind,
    priority: Priority,
    payload: dict[str, object] | None = None,
):
    return make_event(
        session_id=session_id,
        kind=kind,
        priority=priority,
        epoch=1,
        state_version=1,
        timestamp_ns=time.time_ns(),
        payload=payload,
    )


@pytest.mark.asyncio
async def test_event_bus_delivers_p0_before_p2_and_keeps_immutable_log_order():
    bus = EventBus()
    kinds = [
        (EventKind.PLAN_PROPOSED, Priority.P2, "p2_first"),
        (EventKind.PLAN_PROPOSED, Priority.P2, "p2_second"),
        (EventKind.SCREEN_DELTA, Priority.P1, "p1"),
        (EventKind.USER_STOP, Priority.P0, "stop"),
    ]
    for kind, priority, tag in kinds:
        await bus.publish(build_event("s1", kind, priority, {"tag": tag}))

    delivered = [await bus.next_event("s1") for _ in range(4)]
    assert [event.payload["tag"] for event in delivered] == [
        "stop",
        "p1",
        "p2_first",
        "p2_second",
    ]
    assert [event.sequence_number for event in delivered] == [4, 3, 1, 2]
    assert [event.payload["tag"] for event in bus.event_log("s1")] == [
        "p2_first",
        "p2_second",
        "p1",
        "stop",
    ]


@pytest.mark.asyncio
async def test_session_reducer_epoch_rules_and_takeover_ownership():
    store = SessionStore()
    await store.create_session("s1")

    state, changed, _ = await store.apply_event(
        build_event(
            "s1", EventKind.PLAN_PROPOSED, Priority.P2, {"plan": "open stickies"}
        )
    )
    assert not changed and state.candidate_plan == "open stickies"
    epoch_before = state.current_epoch

    state, changed, _ = await store.apply_event(
        build_event(
            "s1",
            EventKind.SCREEN_DELTA,
            Priority.P1,
            {"observation_id": "obs1", "screen_hash": "h1"},
        )
    )
    assert (
        not changed
        and state.current_epoch == epoch_before
        and state.observation_id == "obs1"
    )

    state, changed, _ = await store.apply_event(
        build_event("s1", EventKind.MOUSE_USER_TAKEOVER, Priority.P0)
    )
    assert changed and state.current_epoch == epoch_before + 1
    assert state.takeover_owner == TakeoverOwner.HUMAN
    assert state.candidate_plan == ""

    epoch_after_takeover = state.current_epoch
    state, changed, _ = await store.apply_event(
        build_event("s1", EventKind.USER_TEXT, Priority.P1, {"text": "帮我整理桌面"})
    )
    assert not changed and state.current_epoch == epoch_after_takeover

    state, changed, _ = await store.apply_event(
        build_event(
            "s1",
            EventKind.USER_TEXT,
            Priority.P1,
            {"text": "换个任务", "replaces_task": True},
        )
    )
    assert (
        changed
        and state.current_epoch == epoch_after_takeover + 1
        and state.user_goal == "换个任务"
    )


@pytest.mark.asyncio
async def test_item_previous_item_id_insertion_places_folded_snapshot_in_original_slot():
    store = SessionStore()
    await store.create_session("s1")
    for item_id, kind, text in (
        ("fc_1", ItemKind.FUNCTION_CALL, "observe"),
        ("out_1", ItemKind.FUNCTION_CALL_OUTPUT, "full snapshot 1"),
        ("fc_2", ItemKind.FUNCTION_CALL, "element_action"),
        ("out_2", ItemKind.FUNCTION_CALL_OUTPUT, "full snapshot 2"),
    ):
        await store.put_item(
            "s1", ItemRecord(item_id=item_id, item_type=kind, text=text)
        )

    await store.remove_item("s1", "out_1")
    await store.put_item(
        "s1",
        ItemRecord(
            item_id="out_1f", item_type=ItemKind.FUNCTION_CALL_OUTPUT, text="[folded]"
        ),
        previous_item_id="fc_1",
    )
    await store.put_item(
        "s1",
        ItemRecord(
            item_id="out_3",
            item_type=ItemKind.FUNCTION_CALL_OUTPUT,
            text="full snapshot 3",
        ),
    )

    snapshot = await store.get_snapshot("s1")
    assert [record.item_id for record in snapshot.items] == [
        "fc_1",
        "out_1f",
        "fc_2",
        "out_2",
        "out_3",
    ]

    await store.put_item(
        "s1",
        ItemRecord(
            item_id="out_1f", item_type=ItemKind.FUNCTION_CALL_OUTPUT, text="[refolded]"
        ),
    )
    snapshot = await store.get_snapshot("s1")
    assert [record.item_id for record in snapshot.items] == [
        "fc_1",
        "out_1f",
        "fc_2",
        "out_2",
        "out_3",
    ]
    assert snapshot.items[1].text == "[refolded]"
