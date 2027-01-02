"""Compare task success, completion claims, failures, paired timings, efficiency and task flips across variants."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Literal

Row = dict
# Per variant and task id, the rows of its runs.
Runs = dict[str, dict[str, list[Row]]]
CompletionVerdict = Literal[
    "unavailable",
    "not_claimed",
    "verified",
    "false_completion",
    "insufficient_evidence",
]
FailureKind = Literal[
    "false_completion",
    "stuck",
    "timeout",
    "other_error",
    "other",
]
FAILURE_KINDS: tuple[tuple[FailureKind, str], ...] = (
    ("false_completion", "false completion"),
    ("stuck", "stuck"),
    ("timeout", "timeout"),
    ("other_error", "other error"),
    ("other", "other"),
)


def actions_per_minute(row: Row) -> float | None:
    """While acting: from the first action of each request to its last, so neither the first look nor the final one counts."""
    spent_ms = sum(row["gaps_ms"])
    return 60000 * len(row["gaps_ms"]) / spent_ms if spent_ms else None


def actions_per_min_actions(row: Row) -> float | None:
    """Actual actions divided by the task's minimum actions, when the task requires acting."""
    minimum = row.get("min_actions")
    actual = row.get("action_count")
    if (
        isinstance(minimum, (int, float))
        and not isinstance(minimum, bool)
        and minimum > 0
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        return actual / minimum
    return None


def model_calls(row: Row) -> float | None:
    value = row.get("model_calls")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


METRICS = {
    "first action, s": (lambda row: seconds(row["first_action_ms"]), "lower"),
    "actions per minute while acting": (actions_per_minute, "higher"),
    "total, s": (lambda row: seconds(row["total_ms"]), "lower"),
}
EFFICIENCY_METRICS = {
    "actions / min_actions": (actions_per_min_actions, "lower"),
    "model calls": (model_calls, "lower"),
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


def rate(numerator: int, denominator: int) -> str:
    if not denominator:
        return "-"
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.1f}%)"


def completion_verdict(row: Row) -> CompletionVerdict:
    """Check an explicit completion against the task judge, independently of run success."""
    if "ending" not in row:
        return "unavailable"
    if row["ending"] != "completed":
        return "not_claimed"

    # Older runners recorded a checker exception only in the note.
    check_raised = row.get(
        "check_raised", str(row.get("note")).startswith("the check raised ")
    )
    if (
        check_raised is not False
        or row.get("error") is not None
        or row.get("page_problems")
        or not isinstance(row.get("state_ok"), bool)
    ):
        return "insufficient_evidence"
    return "verified" if row["state_ok"] else "false_completion"


def show_completion(runs: Runs) -> None:
    print("## Completion verification\n")
    metrics = defaultdict(list)
    failures = []
    for variant, tasks in runs.items():
        counts = Counter()
        false_tasks = set()
        for task, rows in tasks.items():
            for row in rows:
                verdict = completion_verdict(row)
                counts[verdict] += 1
                if verdict == "false_completion":
                    false_tasks.add(task)

        false_count = counts["false_completion"]
        checked = counts["verified"] + false_count
        claims = checked + counts["insufficient_evidence"]
        available = claims + counts["not_claimed"]
        metrics["false completion rate"].append(rate(false_count, checked))
        metrics["evidence coverage"].append(rate(checked, claims))
        metrics["verified / claims"].append(rate(counts["verified"], claims))
        metrics["insufficient evidence / claims"].append(
            rate(counts["insufficient_evidence"], claims)
        )
        metrics["claims / runs with ending field"].append(rate(claims, available))
        metrics["false completions / runs with ending field"].append(
            rate(false_count, available)
        )
        metrics["runs missing ending field"].append(str(counts["unavailable"]))
        if false_tasks:
            failures.append([variant, ", ".join(sorted(false_tasks))])

    table(["metric", *runs], [[name, *values] for name, values in metrics.items()])
    if failures:
        table(["variant", "tasks with false completions"], failures)


def failure_kind(row: Row) -> FailureKind:
    """Classify a failed run from its recorded fields alone."""
    error = row.get("error")
    ending = row.get("ending")
    if error == "timeout" or (not error and ending == "timeout"):
        return "timeout"
    if error or ending == "error":
        return "other_error"
    if completion_verdict(row) == "false_completion":
        return "false_completion"
    if ending == "stuck":
        return "stuck"
    return "other"


def show_failures(runs: Runs) -> None:
    """Break down failed runs by how they ended."""
    print("## Failure breakdown\n")
    metrics: dict[str, list[str]] = defaultdict(list)
    for tasks in runs.values():
        rows = [row for group in tasks.values() for row in group]
        failed = [row for row in rows if not row["ok"]]
        counts = Counter(failure_kind(row) for row in failed)
        metrics["failed runs"].append(rate(len(failed), len(rows)))
        for key, label in FAILURE_KINDS:
            metrics[label].append(rate(counts[key], len(failed)))
    table(["failure", *runs], [[name, *values] for name, values in metrics.items()])


def has_failed_or_skipped_action(row: Row) -> bool:
    """Whether a run recorded any failed or skipped action."""
    for event in row.get("events") or ():
        if (
            isinstance(event, dict)
            and event.get("type") in ("action", "action_feedback")
            and event.get("status") in ("failed", "skipped")
        ):
            return True
    return any(
        isinstance(line, str) and ("   FAILED:" in line or "   SKIPPED:" in line)
        for line in row.get("actions") or ()
    )


def has_no_effect_feedback(row: Row) -> bool:
    """Whether a run recorded any no_effect action feedback event."""
    return any(
        isinstance(event, dict)
        and event.get("type") == "action_feedback"
        and event.get("status") == "no_effect"
        for event in row.get("events") or ()
    )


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

    for group, field, label in (
        ("office forms", "identical_resubmits", "identical resubmits"),
        ("chat", "identical_chat_sends", "identical chat sends"),
    ):
        repeats = [
            [n for row in rows if (n := row.get(field)) is not None] for rows in sides
        ]
        if any(repeats):
            totals = [str(sum(side)) if side else "-" for side in repeats]
            table(
                [group, *runs],
                [
                    [label, *totals],
                    ["runs checked", *(str(len(side)) for side in repeats)],
                ],
            )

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
                "an unnecessary clarification question",
                *count(lambda row: row.get("questions_unexpected", 0)),
            ],
            [
                "success without the expected confirmation",
                *count(lambda row: row["ok"] and row["confirmation_missing"]),
            ],
            [
                "a failed or skipped action",
                *count(has_failed_or_skipped_action),
            ],
            [
                "a no_effect feedback event",
                *count(has_no_effect_feedback),
            ],
        ],
    )


def show_questions(runs: Runs, *, is_clarify: bool) -> None:
    """Summarize clarification questions on clarify runs, or unnecessary questions on standard runs."""
    if is_clarify:
        print("## Clarification questions\n")
        metrics: dict[str, list[str]] = defaultdict(list)
        logged: list[list[str]] = []
        for variant, tasks in runs.items():
            total = 0
            asked_runs = 0
            asked_before_action = 0
            passed_after_asking = 0
            extra_question_runs = 0
            for task_name, rows in tasks.items():
                for row in rows:
                    total += 1
                    questions = row.get("questions") or []
                    if questions:
                        asked_runs += 1
                        if questions[0].get("before_action"):
                            asked_before_action += 1
                        else:
                            pass
                        if row["ok"]:
                            passed_after_asking += 1
                        else:
                            pass
                        if row.get("questions_unexpected", 0):
                            extra_question_runs += 1
                        else:
                            pass
                        for one in questions:
                            logged.append(
                                [
                                    variant,
                                    task_name,
                                    "yes" if row["ok"] else "no",
                                    " ".join(
                                        str(one.get("text") or "").split()
                                    ).replace("|", "/")[:120],
                                ]
                            )
                    else:
                        pass
            metrics["asked a question"].append(rate(asked_runs, total))
            metrics["asked before first action"].append(
                rate(asked_before_action, total)
            )
            metrics["passed after asking"].append(rate(passed_after_asking, asked_runs))
            metrics["did not ask"].append(rate(total - asked_runs, total))
            metrics["runs with an extra question"].append(
                rate(extra_question_runs, total)
            )
        table(["metric", *runs], [[name, *values] for name, values in metrics.items()])
        if logged:
            table(["variant", "task", "ok", "question"], logged)
        else:
            pass
    else:
        unnecessary: list[list[str]] = []
        for variant, tasks in runs.items():
            for task_name, rows in tasks.items():
                for row in rows:
                    for one in row.get("questions") or []:
                        if not one.get("expected", False):
                            unnecessary.append(
                                [
                                    variant,
                                    task_name,
                                    "yes" if row["ok"] else "no",
                                    " ".join(
                                        str(one.get("text") or "").split()
                                    ).replace("|", "/")[:120],
                                ]
                            )
                        else:
                            pass
        if unnecessary:
            print("## Unnecessary clarification questions\n")
            table(["variant", "task", "ok", "question"], unnecessary)
        else:
            pass


def show_step_tokens(runs: Runs, logs: list[Path]) -> None:
    """Count scheduler tokens only when every step has one unambiguous record."""
    step_ids: dict[str, list[str]] = {}
    measured_runs: dict[str, tuple[int, int]] = {}
    for variant, tasks in runs.items():
        rows = [row for group in tasks.values() for row in group]
        step_ids[variant] = [
            call.get("rid", "")
            for row in rows
            for call in row["calls"]
            if call["kind"] == "step"
        ]
        measured_runs[variant] = sum(row["total_ms"] is not None for row in rows), len(
            rows
        )

    counts = Counter(request_id for ids in step_ids.values() for request_id in ids)
    lengths: dict[str, tuple[int, int] | None] = {}
    record = re.compile(
        r"ReqTimeStats\(rid=([^,\s]+), input_len=(\d+), cached_input_len=\d+, "
        r"output_len=(\d+), attempts=\d+, type=unified\)"
    )
    for path in logs:
        with path.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                if (match := record.search(line)) and counts[match[1]] == 1:
                    request_id, input_tokens, output_tokens = match.groups()
                    lengths[request_id] = (
                        None
                        if request_id in lengths
                        else (int(input_tokens), int(output_tokens))
                    )
                else:
                    pass

    print("## Step tokens from the SGLang scheduler\n")
    lines = []
    for variant, ids in step_ids.items():
        found = [
            length
            for request_id in ids
            if (length := lengths.get(request_id)) is not None
        ]
        done, total = measured_runs[variant]
        if done == total and len(found) == len(ids):
            prompt_tokens = sum(prompt for prompt, _ in found)
            completion_tokens = sum(output for _, output in found)
            tokens = [
                str(prompt_tokens),
                str(completion_tokens),
                str(prompt_tokens + completion_tokens),
            ]
        else:
            tokens = ["-", "-", "-"]
        lines.append([variant, f"{done}/{total}", f"{len(found)}/{len(ids)}", *tokens])
    table(
        ["variant", "measured runs", "matched steps", "input", "output", "total"], lines
    )


def show_paired_metrics(
    heading: str,
    metrics: dict[str, tuple[Callable[[Row], float | None], str]],
    runs: Runs,
    sides: list[str],
) -> None:
    """One value per task, the median of its passing runs, over the tasks that every side passes at least once."""
    print(f"## {heading}, {' and '.join(sides)}\n")
    passed = [
        name
        for name in runs[sides[0]]
        if all(any(row["ok"] for row in runs[side].get(name, [])) for side in sides)
    ]
    is_pair = len(sides) == 2
    lines = []
    for metric, (read, better) in metrics.items():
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


def show_times(runs: Runs, sides: list[str]) -> None:
    show_paired_metrics("Time", METRICS, runs, sides)


def show_efficiency(runs: Runs, sides: list[str]) -> None:
    show_paired_metrics("Efficiency", EFFICIENCY_METRICS, runs, sides)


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

    def sharing(side: str) -> set:
        return values(side, lambda row: row.get("session") is not None)

    if len(sharing(base)) > 1 or sharing(base) != sharing(other):
        found.append("tasks that shared a session are set against tasks that did not")
    else:
        pass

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


def show_corrections(runs: Runs) -> None:
    """Match two independent sessions by variant, task and round, keeping late probes separate."""
    for variant, tasks in runs.items():
        print(f"## {variant} — changes of instruction\n")
        pairs = defaultdict(dict)
        late = []
        for task, rows in sorted(tasks.items()):
            code, arm = task.removeprefix("corrections.").rsplit("_", 1)
            for row in rows:
                number = row["run"]
                if arm == "late":
                    late.append(
                        [
                            code,
                            str(number),
                            str(row["ok"]),
                            row["note"] or str(row["error"]),
                        ]
                    )
                    continue
                pair = pairs[number, code]
                if arm in pair:
                    raise ValueError(
                        f"duplicate {variant} {task} run {number}. Use a distinct variant for each experiment"
                    )
                pair[arm] = row

        totals = Counter()
        rounds = defaultdict(Counter)
        results = []
        for (number, code), pair in sorted(pairs.items()):
            if set(pair) != {"static", "dynamic"}:
                print(f"Skipping incomplete pair {code} run {number}")
                continue
            static, dynamic = pair["static"], pair["dynamic"]
            if any(
                row["check_raised"] is not False or row["page_problems"]
                for row in pair.values()
            ):
                print(f"Skipping invalid pair {code} run {number}")
                continue
            if any(
                static[k] != dynamic[k]
                for k in ("task_hash", "gateway", "env", "time_limit_s")
            ):
                raise ValueError(
                    f"mismatched settings or versions for {code} run {number}"
                )
            outcome = {
                (True, True): "both",
                (True, False): "static only",
                (False, True): "dynamic only",
                (False, False): "neither",
            }[static["ok"], dynamic["ok"]]
            totals[outcome] += 1
            rounds[number][outcome] += 1
            results.append(
                [str(number), code, outcome, str(len(dynamic["requests"]) - 1)]
            )
        if results:
            table(["run", "case", "passed", "changes sent"], results)
            labels = ["both", "static only", "dynamic only", "neither"]
            lines = []
            for title, counts in [*rounds.items(), ("all", totals)]:
                n = sum(counts.values())
                both = counts["both"]
                static_ok = both + counts["static only"]
                lines.append(
                    [
                        str(title),
                        rate(both + counts["dynamic only"], n),
                        rate(static_ok, n),
                        *[str(counts[label]) for label in labels],
                        rate(both, static_ok),
                    ]
                )
            table(["run", "dynamic", "static", *labels, "dynamic given static"], lines)
        if late:
            print("After skipping (unscored)\n")
            table(["case", "run", "passed", "trace"], late)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="JSON lines of run.py")
    parser.add_argument(
        "--recall", action="store_true", help="the runs of recall, and no others"
    )
    parser.add_argument(
        "--clarify", action="store_true", help="the runs of clarify, and no others"
    )
    parser.add_argument(
        "--corrections",
        action="store_true",
        help="paired changes of instruction and late probes",
    )
    parser.add_argument("--base", help="variant to compare with; default the first")
    parser.add_argument(
        "--sglang-log",
        type=Path,
        action="append",
        help="count step tokens from SGLang request time stats (repeat for more logs)",
    )
    args = parser.parse_args()
    if args.recall and args.clarify:
        parser.error("choose at most one of --recall and --clarify")
    elif args.corrections and (args.recall or args.clarify):
        parser.error("use --corrections separately from --recall or --clarify")
    else:
        pass
    runs: Runs = defaultdict(lambda: defaultdict(list))
    other_count = 0
    for path in args.files:
        with path.open(encoding="utf-8") as results:
            for line in results:
                row = json.loads(line)
                if args.corrections:
                    included = row["task"].startswith("corrections.")
                elif args.recall:
                    included = row["task"].startswith("recall.")
                elif args.clarify:
                    included = row["task"].startswith("clarify.")
                else:
                    included = not row["task"].startswith(
                        ("recall.", "clarify.", "corrections.")
                    )
                if included:
                    runs[row["variant"]][row["task"]].append(row)
                else:
                    other_count += 1
    if args.corrections:
        if not runs:
            parser.error("no corrections runs")
        try:
            show_corrections(runs)
        except ValueError as error:
            parser.error(str(error))
        return 0
    if other_count and (args.recall or args.clarify):
        print(f"Without the {other_count} runs of other families.\n")
    elif other_count:
        print(
            f"Without the {other_count} runs of recall or clarify, or of corrections. Use --recall, --clarify or --corrections to show them.\n"
        )
    else:
        pass
    base = args.base or next(iter(runs), None)
    if base not in runs:
        parser.error(f"no such variant: {base}; there are {', '.join(runs) or 'none'}")
    others = [name for name in runs if name != base]
    runs = {name: runs[name] for name in (base, *others)}
    show_success(runs)
    show_questions(runs, is_clarify=args.clarify)
    show_completion(runs)
    show_failures(runs)
    if args.sglang_log:
        show_step_tokens(runs, args.sglang_log)
    else:
        pass
    if not others:
        show_times(runs, [base])
        show_efficiency(runs, [base])
    for other in others:
        for warning in warnings(runs, base, other):
            print(f"Warning: {warning}.\n")
        show_times(runs, [base, other])
        show_efficiency(runs, [base, other])
        show_flips(runs, base, other)
    return 0


if __name__ == "__main__":
    # A Windows console may not be able to print Chinese notes otherwise.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
