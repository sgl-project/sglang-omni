# SPDX-License-Identifier: Apache-2.0
"""CAS commit gate, confirmation, idempotency, and post-dispatch interrupt tests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import pytest

from sglang_omni.agent.event import EventKind, Priority, make_event
from sglang_omni.agent.session import ItemKind, ItemRecord, SessionStore
from sglang_omni.agent.transaction import (
    ActionStatus,
    ActionTransaction,
    ActionTransactionManager,
    Interruptibility,
    RiskLevel,
)
from sglang_omni.agent.validation import ToolSchemaCatalog


def pass_schema(tool_name: str, arguments: Mapping[str, object]) -> str | None:
    return None


def base_transaction(action_id: str, tool_name: str = "observe") -> ActionTransaction:
    return ActionTransaction(
        action_id=action_id,
        session_id="s1",
        call_id=f"call_{action_id}",
        epoch=1,
        plan_version=0,
        tool_name=tool_name,
        arguments={"max_nodes": 20},
        idempotency_key=f"idem_{action_id}",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_name",
    [
        "stale_epoch",
        "stale_plan_version",
        "stale_state_version",
        "stale_observation",
        "expired",
    ],
)
async def test_commit_cas_rejects_stale_versions_and_expired_drafts(case_name: str):
    store = SessionStore()
    await store.create_session("s1")
    base = base_transaction(f"a_{case_name}")
    if case_name == "stale_epoch":
        txn = replace(base, epoch=0)
    elif case_name == "stale_plan_version":
        txn = replace(base, plan_version=99)
    elif case_name == "stale_state_version":
        txn = replace(base, state_version=999)
    elif case_name == "stale_observation":
        await store.apply_event(
            make_event(
                "s1",
                EventKind.SCREEN_DELTA,
                Priority.P1,
                1,
                1,
                1,
                payload={"observation_id": "obs_new"},
            )
        )
        txn = replace(base, observation_id="stale_obs")
    else:
        txn = replace(base, expires_at_ns=100)

    manager = ActionTransactionManager()
    await manager.propose(txn)
    now_ns = 200 if case_name == "expired" else 10
    decision = await manager.commit(txn.action_id, store, now_ns, pass_schema)
    assert not decision.accepted and decision.status == ActionStatus.TOMBSTONE
    assert decision.reason == case_name


@pytest.mark.asyncio
async def test_high_risk_confirmation_cannot_be_bypassed_or_replayed_after_epoch_change():
    store = SessionStore()
    await store.create_session("s1")
    manager = ActionTransactionManager()
    risky = replace(
        base_transaction("pay1", "submit_payment"), risk_level=RiskLevel.HIGH
    )
    await manager.propose(risky)

    first = await manager.commit("pay1", store, 10, pass_schema)
    assert not first.accepted and first.status == ActionStatus.NEED_CONFIRMATION

    await store.apply_event(make_event("s1", EventKind.USER_STOP, Priority.P0, 1, 1, 1))
    stale_confirm = await manager.confirm("pay1", current_epoch=2)
    assert not stale_confirm.accepted and stale_confirm.status == ActionStatus.TOMBSTONE

    current = await store.get_snapshot("s1")
    risky2 = replace(
        risky,
        action_id="pay2",
        call_id="call_pay2",
        idempotency_key="idem_pay2",
        epoch=current.current_epoch,
        plan_version=current.plan_version,
    )
    await manager.propose(risky2)
    pending = await manager.commit("pay2", store, 20, pass_schema)
    assert pending.status == ActionStatus.NEED_CONFIRMATION

    confirmed = await manager.confirm("pay2", current_epoch=2)
    assert confirmed.accepted
    dispatched = await manager.commit_and_dispatch("pay2", store, 21, pass_schema)
    assert dispatched.accepted and dispatched.status == ActionStatus.EXECUTING


@pytest.mark.asyncio
async def test_idempotency_key_prevents_double_execution_across_distinct_action_ids():
    store = SessionStore()
    await store.create_session("s1")
    manager = ActionTransactionManager()
    await manager.propose(
        replace(base_transaction("first"), idempotency_key="same_click")
    )
    await manager.propose(
        replace(base_transaction("second"), idempotency_key="same_click")
    )

    d1 = await manager.commit_and_dispatch("first", store, 10, pass_schema)
    d2 = await manager.commit_and_dispatch("second", store, 11, pass_schema)
    assert d1.accepted
    assert not d2.accepted and d2.status == ActionStatus.TOMBSTONE
    assert "duplicate_idempotency_key" in d2.reason


@pytest.mark.asyncio
async def test_interrupt_after_dispatch_marks_irreversible_unknown_and_never_auto_success():
    store = SessionStore()
    await store.create_session("s1")
    manager = ActionTransactionManager()
    await manager.propose(replace(base_transaction("click1"), tool_name="click"))
    await manager.propose(
        replace(
            base_transaction("move1"),
            interruptibility=Interruptibility.INTERRUPTIBLE,
            tool_name="move",
        )
    )
    await manager.commit_and_dispatch("click1", store, 10, pass_schema)
    await manager.commit_and_dispatch("move1", store, 10, pass_schema)

    changed = await manager.handle_epoch_change("s1", new_epoch=2)
    by_id = {txn.action_id: txn.status for txn in changed}
    assert by_id["click1"] == ActionStatus.UNKNOWN
    assert by_id["move1"] == ActionStatus.ABORTED

    late_click = await manager.record_tool_result("call_click1", "clicked")
    assert late_click.status == ActionStatus.ACK
    reconciled = await manager.record_verification(
        "click1", passed=False, detail="screen unchanged"
    )
    assert reconciled.status == ActionStatus.RECOVERY

    cancelled_move = await manager.record_tool_result("call_move1", "moved late")
    assert cancelled_move.status == ActionStatus.ABORTED


@pytest.mark.asyncio
async def test_schema_catalog_blocks_bad_tool_arguments_before_commit():
    catalog = ToolSchemaCatalog(
        {
            "element_action": {
                "type": "object",
                "required": ["observation_id", "element_id", "action"],
                "additionalProperties": False,
                "properties": {
                    "observation_id": {"type": "string"},
                    "element_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["press", "focus"]},
                },
            }
        }
    )
    assert (
        catalog.error_for(
            "element_action",
            {"observation_id": "o1", "element_id": "e1", "action": "press"},
        )
        is None
    )
    assert catalog.error_for("element_action", {"observation_id": "o1"}) is not None
    assert (
        catalog.error_for(
            "element_action",
            {"observation_id": "o1", "element_id": "e1", "action": "nuke"},
        )
        is not None
    )
    assert (
        catalog.error_for(
            "element_action",
            {"observation_id": "o1", "element_id": 7, "action": "press"},
        )
        is not None
    )
    assert (
        catalog.error_for(
            "element_action",
            {"observation_id": "o1", "element_id": "e1", "action": "press", "extra": 1},
        )
        is not None
    )
    assert catalog.error_for("nonexistent_tool", {}) is not None

    store = SessionStore()
    await store.create_session("s1")
    manager = ActionTransactionManager()
    await manager.propose(
        replace(base_transaction("bad1", "element_action"), arguments={"bad": 1})
    )
    decision = await manager.commit("bad1", store, 10, catalog.error_for)
    assert not decision.accepted and decision.status == ActionStatus.ABORTED
