"""Session totals for speculative visual requests. Never retain input, screenshots or replies."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Usage:
    prompt: int | None = None
    completion: int | None = None
    final: bool = False

    def observe(self, data: dict) -> None:
        """Streaming counts are cumulative. A new chunk replaces the previous snapshot."""
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return
        valid = 0
        for name, key in (
            ("prompt", "prompt_tokens"),
            ("completion", "completion_tokens"),
        ):
            value = usage.get(key)
            if type(value) is int and value >= 0:
                setattr(self, name, value)
                valid += 1
        choices = data.get("choices")
        self.final = (
            valid == 2
            and isinstance(choices, list)
            and (
                not choices
                or any(isinstance(c, dict) and c.get("finish_reason") for c in choices)
            )
        )

    def add_to(self, totals: Counter) -> None:
        if self.prompt is None and self.completion is None:
            totals["missing"] += 1
        elif self.final and self.prompt is not None and self.completion is not None:
            totals["complete"] += 1
            totals["prompt_tokens"] += self.prompt
            totals["completion_tokens"] += self.completion
        else:
            totals["partial"] += 1
            totals["partial_prompt_tokens"] += self.prompt or 0
            totals["partial_completion_tokens"] += self.completion or 0


@dataclass
class Speculation:
    """One scheduled executor. A stream can end before or after the routing decision."""

    totals: Counter
    outcome: str = ""
    pending: Counter = field(default_factory=Counter)

    def task_done(self, task: asyncio.Task) -> None:
        # A cancelled executor can have already finished reading its model reply.
        if task.cancelled():
            self.totals["tasks_cancelled"] += 1

    def decide(self, outcome: str) -> None:
        if self.outcome:
            return
        self.outcome = outcome
        self.totals[outcome] += 1
        self.totals.update({f"{outcome}_{k}": v for k, v in self.pending.items()})

    def finish(self, usage: Usage, result: str) -> None:
        delta = Counter(requests=1)
        delta[result] += 1
        usage.add_to(delta)
        if self.outcome:
            self.totals.update({f"{self.outcome}_{k}": v for k, v in delta.items()})
        else:
            self.pending.update(delta)
