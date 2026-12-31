# SPDX-License-Identifier: Apache-2.0
"""Branch stream sink applying epoch guards and CAS commit before emitting."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from typing import Protocol

from sglang_omni.agent.backend import AgentStreamSink, OutputEvent, OutputEventKind
from sglang_omni.agent.session import SessionStore
from sglang_omni.agent.transaction import (
    ActionStatus,
    ActionTransaction,
    ActionTransactionManager,
    RiskLevel,
    ToolSchemaValidator,
)

logger = logging.getLogger(__name__)


class RiskClassifier(Protocol):
    def __call__(
        self, tool_name: str, arguments: Mapping[str, object]
    ) -> RiskLevel: ...


def default_schema_validator(
    tool_name: str, arguments: Mapping[str, object]
) -> str | None:
    return None


def default_risk_classifier(
    tool_name: str, arguments: Mapping[str, object]
) -> RiskLevel:
    return RiskLevel.LOW


def root_view_id(session_id: str) -> str:
    return f"{session_id}:root"


def branch_view_id(session_id: str, stream_id: str) -> str:
    return f"{session_id}:branch:{stream_id}"


class StreamSinkHost(Protocol):
    sessions: SessionStore
    transactions: ActionTransactionManager
    risk_classifier: RiskClassifier

    def validator_for(self, session_id: str) -> ToolSchemaValidator: ...

    def broadcast(self, output: OutputEvent) -> None: ...


class BranchStreamSink(AgentStreamSink):
    """Routes one branch's model stream through epoch checks and commit gates."""

    def __init__(
        self, coordinator: StreamSinkHost, session_id: str, view_id: str
    ) -> None:
        self.coordinator = coordinator
        self.session_id = session_id
        self.view_id = view_id

    async def emit_text(self, text_delta: str, epoch: int) -> None:
        state = await self.coordinator.sessions.get_snapshot(self.session_id)
        if state.current_epoch == epoch:
            self.coordinator.broadcast(
                OutputEvent(
                    session_id=self.session_id,
                    kind=OutputEventKind.TEXT_DELTA,
                    epoch=epoch,
                    text=text_delta,
                )
            )
        else:
            logger.debug(
                f"Dropping stale text delta at epoch {epoch} for {self.session_id}"
            )

    async def emit_action(
        self,
        tool_name: str,
        arguments_json: str,
        action_id: str,
        call_id: str,
        epoch: int,
    ) -> None:
        state = await self.coordinator.sessions.get_snapshot(self.session_id)
        if state.current_epoch != epoch:
            logger.debug(f"Dropping stale action draft {action_id} at epoch {epoch}")
            return
        else:
            pass

        try:
            decoded = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            logger.info(f"Rejecting non-JSON action draft {action_id}: {exc}")
            return
        if not isinstance(decoded, dict):
            logger.info(f"Rejecting non-object action draft {action_id}")
            return
        else:
            pass
        arguments_map: dict[str, object] = {
            str(name): value for name, value in decoded.items()
        }
        risk = self.coordinator.risk_classifier(tool_name, arguments_map)
        transaction = ActionTransaction(
            action_id=action_id,
            session_id=self.session_id,
            call_id=call_id,
            epoch=state.current_epoch,
            plan_version=state.plan_version,
            tool_name=tool_name,
            arguments=arguments_map,
            idempotency_key=f"{self.session_id}:{call_id}",
            observation_id=state.observation_id,
            risk_level=risk,
        )
        await self.coordinator.transactions.propose(transaction)
        decision = await self.coordinator.transactions.commit_and_dispatch(
            action_id,
            self.coordinator.sessions,
            time.monotonic_ns(),
            self.coordinator.validator_for(self.session_id),
        )
        # No await between atomic dispatch and broadcast keeps the side effect bound to epoch.
        if decision.accepted:
            self.coordinator.broadcast(
                OutputEvent(
                    session_id=self.session_id,
                    kind=OutputEventKind.ACTION_COMMITTED,
                    epoch=state.current_epoch,
                    action_id=action_id,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_json=arguments_json,
                    status=decision.status.value,
                )
            )
        elif decision.status == ActionStatus.NEED_CONFIRMATION:
            self.coordinator.broadcast(
                OutputEvent(
                    session_id=self.session_id,
                    kind=OutputEventKind.ACTION_CONFIRMATION_NEEDED,
                    epoch=state.current_epoch,
                    action_id=action_id,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_json=arguments_json,
                    status=decision.status.value,
                )
            )
        else:
            logger.info(f"Action {action_id} not dispatched: {decision.reason}")
