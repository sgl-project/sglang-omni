"""Compare common-task JSONL files against a separate baseline for each model family."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# With SPECULATE the gateway cancels a step it started while routing once the words are ignored or replace the task.
CANCELLING_EVENTS = frozenset({"ignored", "stopped", "task", "done"})
CANCEL_WINDOW_MS = 100


class Gateway(BaseModel):
    hash: str = Field(min_length=1)


class Call(BaseModel):
    kind: str
    model: str = Field(min_length=1)
    error: str | None = None
    status: int | None = None
    at_ms: float | None = None
    total_ms: float | None = None


class Event(BaseModel):
    at_ms: float
    type: str


class Run(BaseModel):
    """Only the fields used from the benchmark's JSONL schema."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    version: Literal[1] = Field(alias="schema")
    variant: str
    gateway: Gateway
    env: dict[str, str]
    parallel: int = Field(gt=0)
    task: str = Field(min_length=1)
    task_hash: str = Field(min_length=1)
    time_limit_s: float = Field(gt=0)
    ok: bool
    total_ms: float | None = Field(ge=0)
    error: str | None
    confirmations_unexpected: int = Field(ge=0)
    confirmation_missing: bool | None
    calls: list[Call]
    events: list[Event]

    def cancelled_by_gateway(self, call: Call) -> bool:
        """Whether the gateway cancelled the call because it ignored or replaced the request, or the run ended."""
        if (
            call.error != "CancelledError"
            or call.status is not None
            or call.at_ms is None
            or call.total_ms is None
            or self.total_ms is None
        ):
            return False
        else:
            ended_ms = call.at_ms + call.total_ms
        return ended_ms >= self.total_ms - CANCEL_WINDOW_MS or any(
            event.type in CANCELLING_EVENTS
            and abs(event.at_ms - ended_ms) <= CANCEL_WINDOW_MS
            for event in self.events
        )


class Results:
    def __init__(self, path: Path) -> None:
        self.rows: list[Run] = []
        self.passed: Counter[str] = Counter()
        self.tasks: Counter[tuple[str, str, float]] = Counter()
        self.models: set[str] = set()
        self.cancelled = 0
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    row = Run.model_validate_json(line)
                except ValidationError as error:
                    field = error.errors(include_input=False)[0]["loc"]
                    raise ValueError(
                        f"{path}:{number}: invalid benchmark row {field}"
                    ) from None
                if row.total_ms is None:
                    raise ValueError(f"{path}:{number}: unmeasured run for {row.task}")
                elif any(call.status in (401, 402, 403, 429) for call in row.calls):
                    raise ValueError(
                        f"{path}:{number}: model access or rate limit error"
                    )
                elif any((call.status or 0) >= 400 for call in row.calls):
                    raise ValueError(f"{path}:{number}: model request failed")
                else:
                    failed = [call for call in row.calls if call.error]
                    cancelled = [
                        call for call in failed if row.cancelled_by_gateway(call)
                    ]
                if any(call.error != "CancelledError" for call in failed):
                    raise ValueError(f"{path}:{number}: model request failed")
                elif len(cancelled) < len(failed):
                    raise ValueError(
                        f"{path}:{number}: model request cancelled with no ignored, replaced or finished request"
                    )
                else:
                    self.rows.append(row)
                    self.cancelled += len(cancelled)
                self.tasks[row.task, row.task_hash, row.time_limit_s] += 1
                self.passed[row.task] += int(row.ok)
                self.models.update(
                    call.model for call in row.calls if call.kind == "step"
                )
        if not self.rows:
            raise ValueError(f"{path}: empty file")
        else:
            self.first = self.rows[0]
        if any(
            row.variant != self.first.variant
            or row.gateway != self.first.gateway
            or row.parallel != self.first.parallel
            or row.env != self.first.env
            for row in self.rows
        ):
            raise ValueError(
                f"{path}: mixed variants, gateway code, parallelism or settings"
            )
        elif len(self.tasks) != len(self.passed):
            raise ValueError(f"{path}: mixed task versions or time limits")
        elif not self.models:
            raise ValueError(f"{path}: no screenshot model calls")
        elif len(self.models) > 1:
            raise ValueError(f"{path}: multiple screenshot models")
        else:
            self.counts = Counter(row.task for row in self.rows)

    def summary(self) -> tuple[int, ...]:
        return (
            self.passed.total(),
            sum(row.error == "timeout" for row in self.rows),
            sum(bool(row.error) and row.error != "timeout" for row in self.rows),
            sum(row.confirmations_unexpected > 0 for row in self.rows),
            sum(row.ok and row.confirmation_missing is True for row in self.rows),
        )


def compare(pairs: list[tuple[str, Results, Results]]) -> str:
    """Keep the same tasks and repeat counts across both revisions and all models."""
    if len({name.casefold() for name, _, _ in pairs}) != len(pairs) or len(pairs) < 2:
        raise ValueError("provide at least two different model family labels")
    else:
        _, baseline, candidate = pairs[0]
    if baseline.first.gateway == candidate.first.gateway:
        raise ValueError("baseline and candidate contain the same gateway code")
    else:
        seen: set[str] = set()
    for name, before, after in pairs:
        for results, reference in ((before, baseline), (after, candidate)):
            if results.tasks != baseline.tasks:
                raise ValueError(
                    f"{name}: tasks, hashes, time limits or repeat counts differ"
                )
            elif results.first.gateway != reference.first.gateway:
                raise ValueError(
                    f"{name}: gateway code differs across models on the same side"
                )
            elif results.first.parallel != baseline.first.parallel:
                raise ValueError(f"{name}: parallelism differs")
            else:
                pass
        models = before.models | after.models
        if before.first.env != after.first.env:
            raise ValueError(f"{name}: settings differ between revisions")
        elif len(models) > 1:
            raise ValueError(f"{name}: screenshot model changed between revisions")
        elif models & seen:
            raise ValueError(
                f"{name}: the same screenshot model appears in another pair"
            )
        else:
            seen.update(models)

    lines = [
        f"Gateway {baseline.first.gateway.hash} → {candidate.first.gateway.hash}. "
        f"{len(baseline.counts)} tasks, {len(baseline.rows)} runs per model per revision.",
        "",
        "Screenshot models used in this comparison are "
        + ", ".join(
            f"{name} ({next(iter(before.models))})" for name, before, _ in pairs
        ),
        "",
        "| Model | Passed | Timeouts | Other errors | Unexpected confirmation | Passed without expected confirmation |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, before, after in pairs:
        cells = [
            f"{old} → {new}"
            for old, new in zip(before.summary(), after.summary(), strict=True)
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Model requests the gateway cancelled after ignoring or replacing the words: "
            + ", ".join(
                f"{name} {before.cancelled} → {after.cancelled}"
                for name, before, after in pairs
            )
            + ".",
            "",
            "### Passes by task family",
            "",
            "| Family | " + " | ".join(name for name, _, _ in pairs) + " |",
            "|---|" + "---:|" * len(pairs),
        ]
    )
    for family in sorted({task.partition(".")[0] for task in baseline.counts}):
        tasks = [task for task in baseline.counts if task.partition(".")[0] == family]
        total = sum(baseline.counts[task] for task in tasks)
        cells = []
        for _, before, after in pairs:
            old = sum(before.passed[task] for task in tasks)
            new = sum(after.passed[task] for task in tasks)
            cells.append(f"{old}/{total} → {new}/{total}")
        lines.append(f"| {family} | " + " | ".join(cells) + " |")

    changes = []
    for task, count in sorted(baseline.counts.items()):
        outcomes = [
            (before.passed[task], after.passed[task]) for _, before, after in pairs
        ]
        gains = any(new > old for old, new in outcomes)
        losses = any(new < old for old, new in outcomes)
        if gains and losses:
            direction = "Mixed"
        elif losses:
            direction = "Down"
        elif gains:
            direction = "Up"
        else:
            continue
        values = " | ".join(f"{old}/{count} → {new}/{count}" for old, new in outcomes)
        changes.append(f"| {task} | {values} | {direction} |")
    lines.extend(["", "### Tasks with changed pass counts", ""])
    if changes:
        lines.extend(
            [
                "| Task | "
                + " | ".join(name for name, _, _ in pairs)
                + " | Direction |",
                "|---|" + "---:|" * len(pairs) + "---|",
                *changes,
            ]
        )
    else:
        lines.append("No task changed its pass count.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        required=True,
        metavar=("FAMILY", "BASE_JSONL", "HEAD_JSONL"),
        help="repeat for each model family, with one variant per file",
    )
    arguments = parser.parse_args()
    try:
        print(
            compare(
                [
                    (name, Results(Path(base)), Results(Path(head)))
                    for name, base, head in arguments.pair
                ]
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
else:
    pass
