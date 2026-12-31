# SPDX-License-Identifier: Apache-2.0
"""Concurrent agent modes and their default scheduling classes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from sglang_omni.agent.event import Priority


class Mode(str, Enum):
    LISTEN = "listen"
    OBSERVE = "observe"
    THINK = "think"
    PLAN = "plan"
    SPEAK = "speak"
    ACT = "act"
    VERIFY = "verify"
    RECOVER = "recover"
    CONFIRM = "confirm"


@dataclass(frozen=True, kw_only=True)
class ModeSpec:
    mode: Mode
    priority: Priority
    budget_ms: int
    preemptible: bool


DEFAULT_MODE_SPECS: dict[Mode, ModeSpec] = {
    Mode.LISTEN: ModeSpec(
        mode=Mode.LISTEN, priority=Priority.P1, budget_ms=50, preemptible=False
    ),
    Mode.OBSERVE: ModeSpec(
        mode=Mode.OBSERVE, priority=Priority.P1, budget_ms=200, preemptible=True
    ),
    Mode.THINK: ModeSpec(
        mode=Mode.THINK, priority=Priority.P1, budget_ms=3000, preemptible=True
    ),
    Mode.PLAN: ModeSpec(
        mode=Mode.PLAN, priority=Priority.P1, budget_ms=1500, preemptible=True
    ),
    Mode.SPEAK: ModeSpec(
        mode=Mode.SPEAK, priority=Priority.P1, budget_ms=500, preemptible=True
    ),
    Mode.ACT: ModeSpec(
        mode=Mode.ACT, priority=Priority.P1, budget_ms=800, preemptible=True
    ),
    Mode.VERIFY: ModeSpec(
        mode=Mode.VERIFY, priority=Priority.P1, budget_ms=600, preemptible=True
    ),
    Mode.RECOVER: ModeSpec(
        mode=Mode.RECOVER, priority=Priority.P1, budget_ms=1500, preemptible=True
    ),
    Mode.CONFIRM: ModeSpec(
        mode=Mode.CONFIRM, priority=Priority.P2, budget_ms=2000, preemptible=True
    ),
}
