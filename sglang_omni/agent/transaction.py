# SPDX-License-Identifier: Apache-2.0
"""Action drafts, CAS commit gate, confirmation, idempotency, and recovery states."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Protocol

from sglang_omni.agent.session import SessionState, SessionStore


class ActionStatus(str, Enum):
    CANDIDATE = "candidate"
    NEED_CONFIRMATION = "need_confirmation"
    CONFIRMED = "confirmed"
    COMMITTED = "committed"
    EXECUTING = "executing"
    ACK = "ack"
    NACK = "nack"
    UNKNOWN = "unknown"
    VERIFIED = "verified"
    RECOVERY = "recovery"
    ABORTED = "aborted"
    TOMBSTONE = "tombstone"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Interruptibility(str, Enum):
    INTERRUPTIBLE = "interruptible"
    IRREVERSIBLE = "irreversible"


class ToolSchemaValidator(Protocol):
    def __call__(
        self, tool_name: str, arguments: Mapping[str, object]
    ) -> str | None: ...


class PreconditionChecker(Protocol):
    def __call__(
        self, preconditions: ActionPreconditions, session: SessionState
    ) -> str | None: ...


@dataclass(frozen=True, kw_only=True)
class ActionPreconditions:
    visible_app: str | None = None
    screen_hash: str | None = None
    observation_id: str | None = None


@dataclass(frozen=True, kw_only=True)
class ActionTransaction:
    """A proposed or committed action with explicit version and safety lineage."""

    action_id: str
    session_id: str
    call_id: str
    epoch: int
    plan_version: int
    tool_name: str
    arguments: Mapping[str, object]
    idempotency_key: str
    state_version: int | None = None
    observation_id: str | None = None
    preconditions: ActionPreconditions = field(default_factory=ActionPreconditions)
    risk_level: RiskLevel = RiskLevel.LOW
    interruptibility: Interruptibility = Interruptibility.IRREVERSIBLE
    expires_at_ns: int | None = None
    status: ActionStatus = ActionStatus.CANDIDATE
    reason: str = ""
    tool_result: str | None = None


@dataclass(frozen=True, kw_only=True)
class CommitDecision:
    accepted: bool
    status: ActionStatus
    reason: str
    action_id: str


def check_preconditions_default(
    preconditions: ActionPreconditions, session: SessionState
) -> str | None:
    if preconditions.visible_app is not None and session.visible_app is not None:
        if preconditions.visible_app != session.visible_app:
            return f"visible_app is {session.visible_app}, expected {preconditions.visible_app}"
        else:
            pass
    else:
        pass
    if preconditions.screen_hash is not None and session.screen_hash is not None:
        if preconditions.screen_hash != session.screen_hash:
            return "screen_hash changed since draft"
        else:
            pass
    else:
        pass
    return None


class ActionTransactionManager:
    """Serializes commits and interrupts so epoch checks cannot race dispatch."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.transactions: dict[str, ActionTransaction] = {}
        self.action_by_call_id: dict[str, str] = {}
        self.idempotency_index: dict[str, str] = {}

    async def propose(self, transaction: ActionTransaction) -> ActionTransaction:
        async with self.lock:
            existing = self.transactions.get(transaction.action_id)
            if existing is not None and existing.status != ActionStatus.CANDIDATE:
                raise ValueError(
                    f"Cannot replace non-candidate action {transaction.action_id} in {existing.status}"
                )
            else:
                pass
            stored = replace(transaction, status=ActionStatus.CANDIDATE, reason="")
            self.transactions[stored.action_id] = stored
            self.action_by_call_id[stored.call_id] = stored.action_id
            return replace(stored)

    async def commit(
        self,
        action_id: str,
        session_store: SessionStore,
        now_ns: int,
        schema_validator: ToolSchemaValidator,
        precondition_checker: PreconditionChecker = check_preconditions_default,
    ) -> CommitDecision:
        async with self.lock:
            return self.commit_locked(
                action_id, session_store, now_ns, schema_validator, precondition_checker
            )

    async def commit_and_dispatch(
        self,
        action_id: str,
        session_store: SessionStore,
        now_ns: int,
        schema_validator: ToolSchemaValidator,
        precondition_checker: PreconditionChecker = check_preconditions_default,
    ) -> CommitDecision:
        """Commit and transition to EXECUTING inside one lock so interrupts cannot interleave."""

        async with self.lock:
            decision = self.commit_locked(
                action_id, session_store, now_ns, schema_validator, precondition_checker
            )
            if decision.accepted:
                committed = self.require_transaction(action_id)
                executing = replace(
                    committed, status=ActionStatus.EXECUTING, reason="dispatched"
                )
                self.transactions[action_id] = executing
                return CommitDecision(
                    accepted=True,
                    status=ActionStatus.EXECUTING,
                    reason="dispatched",
                    action_id=action_id,
                )
            else:
                return decision

    def commit_locked(
        self,
        action_id: str,
        session_store: SessionStore,
        now_ns: int,
        schema_validator: ToolSchemaValidator,
        precondition_checker: PreconditionChecker,
    ) -> CommitDecision:
        """Run the version and safety gate; caller holds self.lock."""

        txn = self.require_transaction(action_id)
        session = session_store.read_live(txn.session_id)

        if txn.status == ActionStatus.NEED_CONFIRMATION:
            return self.decision_for(txn, False, "confirmation_required")
        elif txn.status not in (ActionStatus.CANDIDATE, ActionStatus.CONFIRMED):
            return self.decision_for(txn, False, f"status_{txn.status.value}")
        else:
            pass

        if txn.epoch != session.current_epoch:
            return self.tombstone_locked(txn, "stale_epoch")
        else:
            pass
        if txn.plan_version != session.plan_version:
            return self.tombstone_locked(txn, "stale_plan_version")
        else:
            pass
        if txn.state_version is not None and txn.state_version != session.state_version:
            return self.tombstone_locked(txn, "stale_state_version")
        else:
            pass
        if (
            txn.observation_id is not None
            and txn.observation_id != session.observation_id
        ):
            return self.tombstone_locked(txn, "stale_observation")
        else:
            pass
        if txn.expires_at_ns is not None and now_ns >= txn.expires_at_ns:
            return self.tombstone_locked(txn, "expired")
        else:
            pass

        if txn.risk_level == RiskLevel.HIGH and txn.status != ActionStatus.CONFIRMED:
            self.transactions[action_id] = replace(
                txn, status=ActionStatus.NEED_CONFIRMATION, reason="risk_high"
            )
            return CommitDecision(
                accepted=False,
                status=ActionStatus.NEED_CONFIRMATION,
                reason="confirmation_required",
                action_id=action_id,
            )
        else:
            pass

        schema_error = schema_validator(txn.tool_name, txn.arguments)
        if schema_error is not None:
            self.transactions[action_id] = replace(
                txn,
                status=ActionStatus.ABORTED,
                reason=f"schema_invalid: {schema_error}",
            )
            return CommitDecision(
                accepted=False,
                status=ActionStatus.ABORTED,
                reason=f"schema_invalid: {schema_error}",
                action_id=action_id,
            )
        else:
            pass

        precondition_error = precondition_checker(txn.preconditions, session)
        if precondition_error is not None:
            self.transactions[action_id] = replace(txn, reason=precondition_error)
            return CommitDecision(
                accepted=False,
                status=ActionStatus.CANDIDATE,
                reason=f"precondition_failed: {precondition_error}",
                action_id=action_id,
            )
        else:
            pass

        claimed_by = self.idempotency_index.get(txn.idempotency_key)
        if claimed_by is not None:
            return self.tombstone_locked(txn, f"duplicate_idempotency_key:{claimed_by}")
        else:
            pass

        committed = replace(
            txn,
            status=ActionStatus.COMMITTED,
            state_version=session.state_version,
            reason="committed",
        )
        self.transactions[action_id] = committed
        self.idempotency_index[committed.idempotency_key] = action_id
        return CommitDecision(
            accepted=True,
            status=ActionStatus.COMMITTED,
            reason="committed",
            action_id=action_id,
        )

    async def confirm(self, action_id: str, current_epoch: int) -> CommitDecision:
        async with self.lock:
            txn = self.require_transaction(action_id)
            if txn.status != ActionStatus.NEED_CONFIRMATION:
                return self.decision_for(
                    txn, False, f"cannot_confirm_from_{txn.status.value}"
                )
            elif txn.epoch != current_epoch:
                return self.tombstone_locked(txn, "stale_epoch_confirmation")
            else:
                confirmed = replace(
                    txn, status=ActionStatus.CONFIRMED, reason="user_confirmed"
                )
                self.transactions[action_id] = confirmed
                return CommitDecision(
                    accepted=True,
                    status=ActionStatus.CONFIRMED,
                    reason="user_confirmed",
                    action_id=action_id,
                )

    async def mark_executing(self, action_id: str) -> ActionTransaction:
        async with self.lock:
            txn = self.require_transaction(action_id)
            if txn.status not in (ActionStatus.COMMITTED, ActionStatus.CONFIRMED):
                raise RuntimeError(
                    f"Cannot dispatch action {action_id} in status {txn.status.value}"
                )
            else:
                executing = replace(
                    txn, status=ActionStatus.EXECUTING, reason="dispatched"
                )
                self.transactions[action_id] = executing
                return replace(executing)

    async def handle_epoch_change(
        self, session_id: str, new_epoch: int
    ) -> list[ActionTransaction]:
        """Invalidate drafts and report how in-flight tools react to the interrupt."""

        async with self.lock:
            changed: list[ActionTransaction] = []
            for txn in list(self.transactions.values()):
                if txn.session_id != session_id or txn.epoch >= new_epoch:
                    continue
                else:
                    pass
                updated: ActionTransaction | None = None
                if txn.status in (
                    ActionStatus.CANDIDATE,
                    ActionStatus.NEED_CONFIRMATION,
                    ActionStatus.CONFIRMED,
                    ActionStatus.COMMITTED,
                ):
                    updated = replace(
                        txn,
                        status=ActionStatus.TOMBSTONE,
                        reason=f"epoch_invalidated:{new_epoch}",
                    )
                elif txn.status == ActionStatus.EXECUTING:
                    if txn.interruptibility == Interruptibility.INTERRUPTIBLE:
                        updated = replace(
                            txn,
                            status=ActionStatus.ABORTED,
                            reason="interruptible_cancel",
                        )
                    else:
                        updated = replace(
                            txn,
                            status=ActionStatus.UNKNOWN,
                            reason="dispatched_unacked",
                        )
                else:
                    pass
                if updated is not None:
                    self.transactions[txn.action_id] = updated
                    changed.append(replace(updated))
                else:
                    pass
            return changed

    async def record_tool_result(
        self, call_id: str, output: str, is_error: bool = False
    ) -> ActionTransaction:
        async with self.lock:
            action_id = self.action_by_call_id.get(call_id)
            if action_id is None:
                raise KeyError(f"Unknown tool call_id {call_id}")
            else:
                pass
            txn = self.require_transaction(action_id)
            if txn.status in (
                ActionStatus.TOMBSTONE,
                ActionStatus.VERIFIED,
                ActionStatus.ABORTED,
            ):
                updated = replace(txn, tool_result=output)
            elif is_error:
                updated = replace(
                    txn,
                    status=ActionStatus.NACK,
                    tool_result=output,
                    reason="tool_nack",
                )
            else:
                updated = replace(
                    txn, status=ActionStatus.ACK, tool_result=output, reason="tool_ack"
                )
            self.transactions[action_id] = updated
            return replace(updated)

    async def record_verification(
        self, action_id: str, passed: bool, detail: str = ""
    ) -> ActionTransaction:
        async with self.lock:
            txn = self.require_transaction(action_id)
            if txn.status not in (ActionStatus.ACK, ActionStatus.UNKNOWN):
                raise RuntimeError(
                    f"Cannot verify action {action_id} in status {txn.status.value}"
                )
            else:
                target = ActionStatus.VERIFIED if passed else ActionStatus.RECOVERY
                updated = replace(txn, status=target, reason=detail or target.value)
                self.transactions[action_id] = updated
                return replace(updated)

    def get(self, action_id: str) -> ActionTransaction | None:
        txn = self.transactions.get(action_id)
        return replace(txn) if txn is not None else None

    def get_by_call_id(self, call_id: str) -> ActionTransaction | None:
        action_id = self.action_by_call_id.get(call_id)
        return self.get(action_id) if action_id is not None else None

    def list_for_session(self, session_id: str) -> list[ActionTransaction]:
        return [
            replace(txn)
            for txn in self.transactions.values()
            if txn.session_id == session_id
        ]

    def require_transaction(self, action_id: str) -> ActionTransaction:
        txn = self.transactions.get(action_id)
        if txn is None:
            raise KeyError(f"Unknown action {action_id}")
        else:
            return txn

    @staticmethod
    def decision_for(
        txn: ActionTransaction, accepted: bool, reason: str
    ) -> CommitDecision:
        return CommitDecision(
            accepted=accepted, status=txn.status, reason=reason, action_id=txn.action_id
        )

    @staticmethod
    def tombstone_decision(txn: ActionTransaction, reason: str) -> CommitDecision:
        return CommitDecision(
            accepted=False,
            status=ActionStatus.TOMBSTONE,
            reason=reason,
            action_id=txn.action_id,
        )

    def tombstone_locked(self, txn: ActionTransaction, reason: str) -> CommitDecision:
        tombstoned = replace(txn, status=ActionStatus.TOMBSTONE, reason=reason)
        self.transactions[txn.action_id] = tombstoned
        return CommitDecision(
            accepted=False,
            status=ActionStatus.TOMBSTONE,
            reason=reason,
            action_id=txn.action_id,
        )
