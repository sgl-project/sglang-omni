# SPDX-License-Identifier: Apache-2.0
"""Command line: python -m scripts.memory_update --help"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from scripts.docs_review.models import ModelSettings
from scripts.docs_review.transport import ChatSender, HttpChatSender, ReviewerError
from scripts.memory_update.check import check_changes
from scripts.memory_update.collect import CollectError, collect
from scripts.memory_update.memory_file import (
    Memory,
    MemoryFormatError,
    parse_memory,
    slug,
)
from scripts.memory_update.models import CheckedChange
from scripts.memory_update.practice import judge_practice
from scripts.memory_update.propose import PROMPT_PATH, propose, render_input
from scripts.memory_update.publish import PublishError, check_ready, publish
from scripts.memory_update.trace import (
    RunInfo,
    append_trace,
    apply_change,
    sha256,
    trace_lines,
)
from scripts.memory_update.validate import (
    Validation,
    ValidationFailed,
    make_cases,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]
# Runs overlap on purpose: a convention may need several weeks to come up twice.
LEARNING_DAYS = 30
# The latest days are kept for the validation and never learned from.
VALIDATION_DAYS = 10
APPLIED_ADD = ("applied", "add")
MEMORY_PATH = ROOT / "scripts" / "docs_review" / "memory.md"


VALIDATION_ARGUMENTS = ("validation-repository", "validation-output", "budget-file")


def read_validation(arguments: argparse.Namespace) -> Validation | None:
    if arguments.validation_repository is None:
        return None
    return Validation(
        repository=arguments.validation_repository.resolve(),
        remote=arguments.validation_remote,
        output=arguments.validation_output.resolve(),
        model_file=arguments.model_file.resolve(),
        budget_file=arguments.budget_file.resolve(),
    )


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.memory_update")
    parser.add_argument(
        "--since", type=date.fromisoformat, help="default: 40 days before --until"
    )
    parser.add_argument(
        "--until",
        type=date.fromisoformat,
        default=date.today(),
        help="the 10 days up to this date are only for validation",
    )
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--repository", default="sgl-project/sglang-omni")
    parser.add_argument("--memory-path", type=Path, default=MEMORY_PATH)
    parser.add_argument("--trace-path", type=Path, required=True)
    parser.add_argument("--include-pr", type=int, action="append", default=[])
    parser.add_argument("--publish", action="store_true", help="open a pull request")
    parser.add_argument("--push-remote", default="origin")
    for name in VALIDATION_ARGUMENTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--validation-remote", default="origin")
    parser.add_argument("--exclude-file", type=Path, help="JSON list of PR numbers")
    parser.add_argument("--ablation-file", type=Path, help="JSON list of rule ids")
    arguments = parser.parse_args(argv)
    arguments.learn_until = arguments.until - timedelta(days=VALIDATION_DAYS)
    if arguments.since is None:
        arguments.since = arguments.learn_until - timedelta(days=LEARNING_DAYS)
    if arguments.trace_path.resolve().is_relative_to(ROOT):
        parser.error("--trace-path must be outside this public repository")
    given = [
        getattr(arguments, name.replace("-", "_")) for name in VALIDATION_ARGUMENTS
    ]
    if any(given) and not all(given):
        parser.error(f"give all of --{', --'.join(VALIDATION_ARGUMENTS)}")
    if arguments.publish and not all(given):
        parser.error("--publish needs the validation arguments")
    if (
        arguments.validation_output is not None
        and arguments.validation_output.resolve().is_relative_to(ROOT)
    ):
        parser.error("--validation-output must be outside this public repository")
    if arguments.publish and arguments.memory_path.resolve() != MEMORY_PATH:
        parser.error("--publish only works with the memory.md of this checkout")
    if arguments.since > arguments.learn_until:
        parser.error("--since must be more than 10 days before --until")
    return arguments


def read_list(path: Path | None, item_type: type) -> list:
    if path is None:
        return []
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(type(v) is item_type for v in values):
        raise ValueError(f"{path} must be a JSON list of {item_type.__name__}")
    return values


def apply_all(
    memory: Memory, checked: tuple[CheckedChange, ...], until: str
) -> tuple[Memory, list[dict]]:
    fields: list[dict] = []
    for item in checked:
        memory, change = apply_change(memory, item)
        fields = [*fields, change]
    return (memory.covered_until(until) if has_applied(fields) else memory), fields


def has_applied(changes: list[dict]) -> bool:
    return any(change["status"] == "applied" for change in changes)


def block(changes: list[dict]) -> list[dict]:
    """The rules were validated together, so a clear loss blocks all of them."""
    return [
        {**c, "status": "blocked"} if c["status"] == "applied" else c for c in changes
    ]


def recent_cases(
    arguments: argparse.Namespace, validation: Validation, excluded: set[int]
) -> list[dict]:
    """The approved pull requests merged after the learning period."""
    recent = collect(
        arguments.repository,
        arguments.learn_until + timedelta(days=1),
        arguments.until,
        [],
        excluded | set(arguments.include_pr),
    )
    return make_cases(validation, ROOT, arguments.repository, recent.pull_requests)


def drop_rules(
    checked: tuple[CheckedChange, ...], practice: list[dict]
) -> tuple[CheckedChange, ...]:
    dropped = {p["rule_id"]: p["not_followed"] for p in practice if p["dropped"]}

    def decide(item: CheckedChange) -> CheckedChange:
        rule_id = slug(item.change.title or "")
        applies = item.rejected_because is None and item.change.action == "add"
        if not applies or rule_id not in dropped:
            return item
        numbers = ", ".join(f"#{number}" for number in dropped[rule_id])
        reason = f"merged without following it, and no maintainer asked: {numbers}"
        return item.model_copy(update={"rejected_because": reason})

    return tuple(decide(item) for item in checked)


def validate_changes(
    arguments: argparse.Namespace,
    validation: Validation,
    sender: ChatSender,
    model: ModelSettings,
    memory: Memory,
    checked: tuple[CheckedChange, ...],
    excluded: set[int],
) -> tuple[str, list[dict], dict | None]:
    """Repeat after a rule is dropped, so the published memory is the one that was validated."""
    before = arguments.memory_path.read_text(encoding="utf-8")
    until = str(arguments.learn_until)
    updated, changes = apply_all(memory, checked, until)
    cases = (
        recent_cases(arguments, validation, excluded) if has_applied(changes) else []
    )
    rounds: list[dict] = []
    while has_applied(changes):
        after = updated.render()
        result = validate(validation, ROOT, before, after, model, cases)
        if not result["passed"]:
            rounds = [*rounds, result]
            changes = block(changes)
            break
        ids = {
            c["rule_id"] for c in changes if (c["status"], c["action"]) == APPLIED_ADD
        }
        added = tuple(rule for rule in updated.rules if rule.rule_id in ids)
        practice = judge_practice(
            sender, validation, added, result["new_findings"], cases
        )
        rounds = [*rounds, {**result, "practice": practice}]
        if not any(p["dropped"] for p in practice):
            break
        checked = drop_rules(checked, practice)
        updated, changes = apply_all(memory, checked, until)
    final = {**rounds[-1], "earlier_rounds": rounds[:-1]} if rounds else None
    return (updated.render() if has_applied(changes) else before), changes, final


def update(arguments: argparse.Namespace, sender: ChatSender, model: ModelSettings):
    started = datetime.now(UTC)
    before = arguments.memory_path.read_text(encoding="utf-8")
    memory = parse_memory(before)
    excluded = set(read_list(arguments.exclude_file, int))
    ablated = frozenset(read_list(arguments.ablation_file, str))
    collected = collect(
        arguments.repository,
        arguments.since,
        arguments.learn_until,
        arguments.include_pr,
        excluded,
    )
    pull_requests = collected.pull_requests
    if not pull_requests:
        raise CollectError("no maintainer commented on documentation in this period")
    proposals = propose(sender, render_input(memory, pull_requests, ablated))
    checked = check_changes(proposals.changes, memory, pull_requests, ablated)
    run = RunInfo(
        run_id=started.strftime("%Y%m%dT%H%M%SZ"),
        started_at=started.isoformat(timespec="seconds"),
        model=model.model_name,
        reasoning_effort=model.reasoning_effort,
        prompt_sha256=sha256(PROMPT_PATH.read_text(encoding="utf-8")),
        prs_merged_from=str(arguments.since),
        prs_merged_until=str(arguments.learn_until),
    )
    validation = read_validation(arguments)
    if validation is None:
        updated, changes = apply_all(memory, checked, str(arguments.learn_until))
        after = updated.render() if has_applied(changes) else before
        result = None
    else:
        try:
            after, changes, result = validate_changes(
                arguments, validation, sender, model, memory, checked, excluded
            )
        except (CollectError, ReviewerError, ValidationFailed, OSError) as error:
            _, proposed = apply_all(memory, checked, str(arguments.learn_until))
            failed = {"passed": False, "error": str(error)}
            lines = trace_lines(run, collected, block(proposed), before, before, failed)
            append_trace(arguments.trace_path, lines)
            raise
    lines = trace_lines(run, collected, changes, before, after, result)
    append_trace(arguments.trace_path, lines)
    if after != before:
        arguments.memory_path.write_text(after, encoding="utf-8")
    return lines


def publish_changes(arguments: argparse.Namespace, lines: list[dict]) -> str | None:
    if lines[0]["applied"] == 0:
        return None
    return publish(
        ROOT,
        arguments.memory_path,
        arguments.repository,
        arguments.push_remote,
        lines,
    )


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        text = arguments.model_file.read_text(encoding="utf-8")
        model = ModelSettings.model_validate_json(text)
        if arguments.publish:
            check_ready(ROOT, arguments.repository, arguments.push_remote)
        lines = update(arguments, HttpChatSender(model), model)
        url = publish_changes(arguments, lines) if arguments.publish else None
    except (
        CollectError,
        MemoryFormatError,
        PublishError,
        ReviewerError,
        ValidationError,
        ValidationFailed,
        OSError,
        ValueError,
    ) as error:
        print(f"memory update failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**lines[0], "pull_request_url": url}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
