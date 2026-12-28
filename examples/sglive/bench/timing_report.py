"""Prints where the time of the requests went, from the timing.jsonl that --session-log-dir writes.

Usage: python -m bench.timing_report FOLDER_OR_FILE [SLOWEST]. It reads local files only and needs no package.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

Row = dict[str, object]
Span = tuple[float, float, str]
# These hold other spans, so they get no share of their own.
OUTER = ("task_end", "step", "stopped", "stop_blocked", "stop_received")
STOPS = ("stop_received", "stop_blocked", "stopped")


def read(path: Path) -> list[Row]:
    files = (
        [path / "timing.old.jsonl", path / "timing.jsonl"] if path.is_dir() else [path]
    )
    rows = []
    for file in files:
        for line in file.read_text("ascii").splitlines() if file.exists() else ():
            try:
                rows.append(json.loads(line))
            except ValueError:
                # The last line of a gateway that was killed can be cut.
                pass
    return rows


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * share)]


def exclusive(spans: list[Span], begin: float, end: float) -> dict[str, float]:
    """Milliseconds per name that add up to the whole. Where spans overlap, the shortest one counts, as it is the innermost."""
    spent: dict[str, float] = defaultdict(float)
    edges = {begin, end, *(edge for span in spans for edge in span[:2])}
    edges = sorted(edge for edge in edges if begin <= edge <= end)
    for left, right in zip(edges, edges[1:]):
        covering = [span for span in spans if span[0] <= left and right <= span[1]]
        name = min(
            covering, key=lambda span: span[1] - span[0], default=(0, 0, "other")
        )
        spent[name[2]] += (right - left) * 1000
    return spent


def by_task(rows: list[Row]) -> dict[int, dict[str, float]]:
    """The time per name of each request that did at least one step."""
    grouped: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        if "task" in row:
            grouped[row["task"]].append(row)
        else:
            pass
    spent = {}
    for task, marks in grouped.items():
        ends = [row for row in marks if row["name"] == "task_end"]
        if not ends or not any(row["name"] == "step" for row in marks):
            continue
        else:
            end = ends[-1]["t"]
        spans = [
            (row["t"] - row["ms"] / 1000, row["t"], row["name"])
            for row in marks
            if "ms" in row and row["name"] not in OUTER
        ]
        spent[task] = exclusive(spans, end - ends[-1]["ms"] / 1000, end)
    return spent


def steps(rows: list[Row]) -> list[float]:
    """The time from the start of each step to the next one, or to the end of the request."""
    starts: dict[int, float] = {}
    lengths = []
    for row in rows:
        if row["name"] in ("step", "task_end") and "task" in row:
            since = starts.pop(row["task"], None)
            if since is not None:
                lengths.append((row["t"] - since) * 1000)
            else:
                pass
            if row["name"] == "step":
                starts[row["task"]] = row["t"]
            else:
                pass
        else:
            pass
    return lengths


def report(rows: list[Row], slowest: int = 5) -> str:
    durations: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if "ms" in row:
            durations[row["name"]].append(row["ms"])
        else:
            pass
    durations["step"] = steps(rows)
    # A reply has one mark for each stretch of waiting between its actions.
    replies: dict[tuple[object, object], float] = defaultdict(float)
    for row in rows:
        if row["name"] == "model":
            replies[row.get("task"), row.get("step")] += row["ms"]
        else:
            pass
    durations["model"] = list(replies.values())
    tasks = by_task(rows)
    total = sum(sum(spent.values()) for spent in tasks.values())
    shares: dict[str, float] = defaultdict(float)
    for spent in tasks.values():
        for name, ms in spent.items():
            shares[name] += ms
    lines = [f"{len(tasks)} requests with steps, {total / 1000:.1f} s in all", ""]
    lines.append(f"{'name':<14}{'count':>7}{'p50 ms':>10}{'p90 ms':>10}{'share':>8}")
    names = [name for name in durations if durations[name] and name not in STOPS]
    names += [name for name in shares if name not in durations]
    for name in sorted(names, key=lambda name: -shares.get(name, 0)):
        values = durations.get(name, [])
        numbers = (
            f"{percentile(values, 0.5):>10.0f}{percentile(values, 0.9):>10.0f}"
            if values
            else " " * 20
        )
        share = f"{shares[name] / total:>8.1%}" if name in shares and total else ""
        lines.append(f"{name:<14}{len(values):>7}{numbers}{share}")
    lines += ["", "Slowest requests:"]
    ranked = sorted(tasks.items(), key=lambda item: -sum(item[1].values()))
    for task, spent in ranked[:slowest]:
        parts = sorted(spent.items(), key=lambda part: -part[1])[:5]
        count = sum(row["name"] == "step" and row.get("task") == task for row in rows)
        lines.append(
            f"  {task}: {sum(spent.values()) / 1000:.1f} s, {count} steps: "
            + ", ".join(f"{name} {ms / 1000:.1f} s" for name, ms in parts)
        )
    stops = [name for name in STOPS if durations.get(name)]
    if stops:
        lines += ["", "Stops, from the click or the end of the word:"]
        for name in stops:
            values = durations[name]
            lines.append(
                f"  {name:<14}{len(values):>5}{percentile(values, 0.5):>10.0f}{percentile(values, 0.9):>10.0f}"
            )
    else:
        pass
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(read(Path(sys.argv[1])), *map(int, sys.argv[2:3])))
