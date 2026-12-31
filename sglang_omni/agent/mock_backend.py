# SPDX-License-Identifier: Apache-2.0
"""Scripted and coroutine-driven MockAgentBackend for CPU tests and smoke bring-up."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from sglang_omni.agent.backend import AgentBackend, AgentStreamSink


@dataclass(frozen=True, kw_only=True)
class MockTextStep:
    text: str


@dataclass(frozen=True, kw_only=True)
class MockActionStep:
    tool_name: str
    arguments_json: str
    action_id: str = ""
    call_id: str = ""


@dataclass(frozen=True, kw_only=True)
class MockGateStep:
    """Blocks the turn coroutine on an external event without sleeping."""

    gate: asyncio.Event


MockStep = MockTextStep | MockActionStep | MockGateStep


@dataclass(frozen=True, kw_only=True)
class MockTurnPlan:
    steps: list[MockStep] = field(default_factory=list)


class TurnBehavior(Protocol):
    async def __call__(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None: ...


class MockAgentBackend(AgentBackend):
    """Implements AgentBackend with deterministic scripted streams and view tracking."""

    def __init__(
        self,
        plans: Sequence[MockTurnPlan] | None = None,
        behavior: TurnBehavior | None = None,
    ) -> None:
        self.plans: deque[MockTurnPlan] = deque(plans or [])
        self.behavior = behavior
        self.probe_weights: dict[str, float] = {}
        self.probe_calls: list[tuple[str, str, tuple[str, ...]]] = []
        self.views: dict[str, str | None] = {}
        self.observations: dict[str, list[tuple[str, str, str]]] = {}
        self.tombstoned: dict[str, int] = {}
        self.cancelled: list[tuple[str, int]] = []
        self.flushed: list[tuple[str, int]] = []
        self.closed_sessions: list[str] = []
        self.generated_inputs: list[tuple[str, str, int]] = []
        self.action_counter = 0

    def enqueue_plan(self, plan: MockTurnPlan) -> None:
        self.plans.append(plan)

    async def create_session(self, session_id: str) -> None:
        return None

    async def create_view(self, view_id: str, parent_view_id: str | None) -> None:
        self.views[view_id] = parent_view_id
        self.observations.setdefault(view_id, [])

    async def append_observation(
        self, view_id: str, observation_id: str, frame_id: str, text: str
    ) -> None:
        self.observations.setdefault(view_id, []).append(
            (observation_id, frame_id, text)
        )

    async def generate(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None:
        self.generated_inputs.append((view_id, input_text, epoch))
        if self.behavior is not None:
            await self.behavior(view_id, input_text, epoch, sink)
        else:
            plan = self.plans.popleft() if self.plans else MockTurnPlan()
            for step in plan.steps:
                if isinstance(step, MockTextStep):
                    await sink.emit_text(step.text, epoch)
                elif isinstance(step, MockActionStep):
                    self.action_counter += 1
                    action_id = step.action_id or f"action_mock_{self.action_counter}"
                    call_id = step.call_id or f"call_mock_{self.action_counter}"
                    await sink.emit_action(
                        step.tool_name, step.arguments_json, action_id, call_id, epoch
                    )
                elif isinstance(step, MockGateStep):
                    await step.gate.wait()
                else:
                    pass

    async def probe(
        self, view_id: str, prompt_text: str, candidates: Sequence[str]
    ) -> dict[str, float]:
        self.probe_calls.append((view_id, prompt_text, tuple(candidates)))
        if not candidates:
            return {}
        else:
            pass
        weights = [
            max(0.0, self.probe_weights.get(candidate, 1.0)) for candidate in candidates
        ]
        total = sum(weights)
        if total <= 0.0:
            uniform = 1.0 / len(candidates)
            return {candidate: uniform for candidate in candidates}
        else:
            return {
                candidate: weight / total
                for candidate, weight in zip(candidates, weights, strict=True)
            }

    async def cancel_stream(self, stream_id: str, epoch: int) -> None:
        self.cancelled.append((stream_id, epoch))

    async def tombstone_view(self, view_id: str, epoch: int) -> None:
        self.tombstoned[view_id] = epoch

    async def flush_committed_block(self, view_id: str, state_version: int) -> None:
        self.flushed.append((view_id, state_version))

    async def close_session(self, session_id: str) -> None:
        self.closed_sessions.append(session_id)
