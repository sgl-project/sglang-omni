"""Compare variants measured by run.py: success by family and tag, paired times on the tasks that both pass, and the tasks that flipped."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

Row = dict
# Per variant and task id, the rows of its runs.
Runs = dict[str, dict[str, list[Row]]]


def actions_per_minute(row: Row) -> float | None:
    """While acting: from the first action of each request to its last, so neither the first look nor the final one counts."""
    spent_ms = sum(row["gaps_ms"])
    return 60000 * len(row["gaps_ms"]) / spent_ms if spent_ms else None


METRICS = {
    "first action, s": (lambda row: seconds(row["first_action_ms"]), "lower"),
    "actions per minute while acting": (actions_per_minute, "higher"),
    "total, s": (lambda row: seconds(row["total_ms"]), "lower"),
}


def seconds(value: float | None) -> float | None:
    return None if value is None else value / 1000


def quantile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    place = share * (len(ordered) - 1)
    low = int(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (place - low)


def table(head: list[str], lines: list[list[str]]) -> None:
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for line in lines:
        print("| " + " | ".join(line) + " |")
    print()


def share(rows: list[Row]) -> str:
    passed = sum(row["ok"] for row in rows)
    return f"{passed}/{len(rows)} ({100 * passed / len(rows):.0f}%)" if rows else "none"


def passes(rows: list[Row]) -> bool:
    """A task counts as passed when more than half of its runs pass."""
    return sum(row["ok"] for row in rows) * 2 > len(rows)


def show_success(runs: Runs) -> None:
    print("## Success\n")
    sides = [
        [row for rows in tasks.values() for row in rows] for tasks in runs.values()
    ]

    def shares(groups: Callable[[Row], list[str]]) -> list[list[str]]:
        """One line for each group that a row can be in."""
        names = sorted({name for rows in sides for row in rows for name in groups(row)})
        return [
            [
                name,
                *(
                    share([row for row in rows if name in groups(row)])
                    for rows in sides
                ),
            ]
            for name in names
        ]

    by_family = shares(lambda row: [row["task"].split(".")[0]])
    table(["family", *runs], by_family + shares(lambda row: ["**all**"]))
    table(["tag", *runs], shares(lambda row: row["tags"]))

    def count(test) -> list[str]:
        return [str(sum(bool(test(row)) for row in rows)) for rows in sides]

    table(
        ["runs with", *runs],
        [
            ["a timeout", *count(lambda row: row["error"] == "timeout")],
            [
                "another error",
                *count(lambda row: row["error"] and row["error"] != "timeout"),
            ],
            [
                "an unexpected confirmation",
                *count(lambda row: row["confirmations_unexpected"]),
            ],
            [
                "success without the expected confirmation",
                *count(lambda row: row["ok"] and row["confirmation_missing"]),
            ],
        ],
    )


def show_times(runs: Runs, sides: list[str]) -> None:
    """One value per task, the median of its passing runs, over the tasks that every side passes at least once."""
    print(f"## Time, {' and '.join(sides)}\n")
    passed = [
        name
        for name in runs[sides[0]]
        if all(any(row["ok"] for row in runs[side].get(name, [])) for side in sides)
    ]
    is_pair = len(sides) == 2
    lines = []
    for metric, (read, better) in METRICS.items():
        tasks = []
        for name in passed:
            values = [
                [
                    value
                    for row in runs[side][name]
                    if row["ok"] and (value := read(row)) is not None
                ]
                for side in sides
            ]
            if all(values):
                tasks.append([statistics.median(side) for side in values])
        line = [f"{metric} ({better} is better)", str(len(tasks))]
        line += [
            f"{quantile(side, part):.2f}" for part in (0.5, 0.9) for side in zip(*tasks)
        ] or ["-"] * 2 * len(sides)
        if is_pair and tasks:
            changes = [new - old for old, new in tasks]
            sign = 1 if better == "higher" else -1
            wins = sum(change * sign > 0 for change in changes)
            line += [f"{statistics.median(changes):+.2f}", f"{wins}/{len(tasks)}"]
        elif is_pair:
            line += ["-", "-"]
        lines.append(line)
    head = [
        f"over the {len(passed)} tasks passed",
        "tasks",
        *(f"{part} {side}" for part in ("p50", "p90") for side in sides),
    ]
    table(head + (["median change", f"better in {sides[1]}"] if is_pair else []), lines)


def show_voice_times(runs: Runs) -> None:
    """Each observed event counts once, including events in failed voice runs."""
    lines = []
    for variant, tasks in runs.items():
        rows = [
            row
            for name, attempts in tasks.items()
            if name.startswith("voice.")
            for row in attempts
        ]
        if not rows:
            continue
        for event, field in (
            ("ASR call", "asr_ms"),
            ("interruption to stop", "interrupt_to_stop_ms"),
        ):
            samples = [row[field] for row in rows if row.get(field)]
            times_ms = [ms for run in samples for ms in run]
            coverage = f"{len(samples)}/{len(rows)}"
            line = [variant, event, coverage, str(len(times_ms))]
            if times_ms:
                line += [f"{quantile(times_ms, q):.1f}" for q in (0.5, 0.9)]
            else:
                line += ["-", "-"]
            lines.append(line)
    if lines:
        print("## Voice events, including failed runs\n")
        table(
            ["variant", "event", "runs with samples", "samples", "p50, ms", "p90, ms"],
            lines,
        )


def show_flips(runs: Runs, base: str, other: str) -> None:
    print(f"## Tasks that flipped, {other} against {base}\n")
    lines = []
    for name in runs[base]:
        old, new = runs[base][name], runs[other].get(name, [])
        if not new or passes(old) == passes(new):
            continue
        worse = new if passes(old) else old
        failed = next(row for row in worse if not row["ok"])
        lines.append(
            [
                "now fails" if passes(old) else "now passes",
                name,
                share(old),
                share(new),
                (failed["error"] or failed["note"]).replace("|", "/")[:120],
            ]
        )
    if lines:
        table(["", "task", base, other, "the failure"], sorted(lines))
    else:
        print("None.\n")


def warnings(runs: Runs, base: str, other: str) -> list[str]:
    """What makes the two variants less comparable than the tables suggest."""
    found = []

    def values(side: str, read) -> set:
        return {read(row) for rows in runs[side].values() for row in rows}

    for side in (base, other):
        if len(values(side, lambda row: row["gateway"]["hash"])) > 1:
            found.append(f"{side} mixes runs of different gateway code")
        if len(values(side, lambda row: json.dumps(row["env"], sort_keys=True))) > 1:
            found.append(f"{side} mixes runs with different settings")
    if values(base, lambda row: row["parallel"]) != values(
        other, lambda row: row["parallel"]
    ):
        found.append("the runs were not equally parallel, so their times differ anyway")

    def limits(side: str) -> set:
        return values(side, lambda row: (row["task"], row["time_limit_s"]))

    if {name for name, _ in limits(base) ^ limits(other)} & (
        runs[base].keys() & runs[other].keys()
    ):
        found.append("the runs had different time limits")

    def measured(side: str) -> set:
        return values(
            side,
            lambda row: (
                row["gateway"]["hash"],
                json.dumps(row["env"], sort_keys=True),
            ),
        )

    if measured(base) == measured(other):
        found.append("both variants are the same gateway code with the same settings")
    changed = [
        name
        for name in runs[base].keys() & runs[other].keys()
        if len({row["task_hash"] for side in (base, other) for row in runs[side][name]})
        > 1
    ]
    if changed:
        found.append(f"the files of these tasks changed: {', '.join(sorted(changed))}")
    if uneven := [
        name
        for name in runs[base].keys() & runs[other].keys()
        if len(runs[base][name]) != len(runs[other][name])
    ]:
        found.append(
            f"not equally many runs, which shifts the success: {', '.join(sorted(uneven))}"
        )
    if missing := runs[base].keys() ^ runs[other].keys():
        found.append(f"only one variant ran: {', '.join(sorted(missing))}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="JSON lines of run.py")
    parser.add_argument("--base", help="variant to compare with; default the first")
    args = parser.parse_args()
    runs: Runs = defaultdict(lambda: defaultdict(list))
    for path in args.files:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            runs[row["variant"]][row["task"]].append(row)
    base = args.base or next(iter(runs), None)
    if base not in runs:
        parser.error(f"no such variant: {base}; there are {', '.join(runs) or 'none'}")
    others = [name for name in runs if name != base]
    runs = {name: runs[name] for name in (base, *others)}
    show_success(runs)
    if not others:
        show_times(runs, [base])
    for other in others:
        for warning in warnings(runs, base, other):
            print(f"Warning: {warning}.\n")
        show_times(runs, [base, other])
        show_flips(runs, base, other)
    show_voice_times(runs)
    return 0


if __name__ == "__main__":
    # A Windows console may not be able to print Chinese notes otherwise.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
