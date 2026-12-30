# SPDX-License-Identifier: Apache-2.0
"""Command line: python -m scripts.memory_update --help"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from scripts.docs_review.models import ModelSettings
from scripts.docs_review.transport import ChatSender, HttpChatSender, ReviewerError
from scripts.memory_update.check import check_changes
from scripts.memory_update.collect import Collected, CollectError, collect
from scripts.memory_update.memory_file import (
    Memory,
    MemoryFormatError,
    parse_memory,
    slug,
)
from scripts.memory_update.models import (
    ChangeRecord,
    CheckedChange,
    ReviewCase,
    RulePractice,
    UpdateTrace,
    ValidationResult,
)
from scripts.memory_update.practice import judge_practice, merged_cases, sample
from scripts.memory_update.propose import PROMPT_PATH, propose, render_input
from scripts.memory_update.publish import PublishError, check_ready, publish
from scripts.memory_update.trace import (
    RunInfo,
    append_trace,
    apply_change,
    make_trace,
    sha256,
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
# Each costs 6 reviews. A rule is dropped when 3 merged pull requests do not follow it.
PRACTICE_PULL_REQUESTS = 20
PULL_REQUEST_NUMBERS = TypeAdapter(set[int])
RULE_IDS = TypeAdapter(frozenset[str])
APPLIED_ADD = ("applied", "add")
MEMORY_PATH = ROOT / "scripts" / "docs_review" / "memory.md"
VALIDATION_ARGUMENTS = ("validation-repository", "validation-output", "budget-file")


def read_validation(arguments: argparse.Namespace) -> Validation | None:
    if arguments.validation_repository is None:
        return None
    else:
        pass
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
    parser.add_argument(
        "--publish-repository",
        help="where the update is opened, default: --repository",
    )
    parser.add_argument("--memory-path", type=Path, default=MEMORY_PATH)
    parser.add_argument("--trace-path", type=Path, required=True)
    parser.add_argument("--include-pr", type=int, action="append", default=[])
    parser.add_argument("--publish", action="store_true", help="open a pull request")
    parser.add_argument("--push-remote", default="origin")
    for name in VALIDATION_ARGUMENTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--validation-remote", default="origin")
    parser.add_argument(
        "--practice-pull-requests",
        type=int,
        default=PRACTICE_PULL_REQUESTS,
        help="how many recent pull requests without comments to check for the new rules",
    )
    parser.add_argument("--exclude-file", type=Path, help="JSON list of PR numbers")
    parser.add_argument("--ablation-file", type=Path, help="JSON list of rule ids")
    arguments = parser.parse_args(argv)
    arguments.learn_until = arguments.until - timedelta(days=VALIDATION_DAYS)
    if arguments.since is None:
        arguments.since = arguments.learn_until - timedelta(days=LEARNING_DAYS)
    else:
        pass
    arguments.publish_repository = arguments.publish_repository or arguments.repository
    if arguments.practice_pull_requests < 0:
        parser.error("--practice-pull-requests must not be negative")
    else:
        pass
    if arguments.trace_path.resolve().is_relative_to(ROOT):
        parser.error("--trace-path must be outside this public repository")
    else:
        pass
    given = [
        getattr(arguments, name.replace("-", "_")) for name in VALIDATION_ARGUMENTS
    ]
    if any(given) and not all(given):
        parser.error(f"give all of --{', --'.join(VALIDATION_ARGUMENTS)}")
    else:
        pass
    if arguments.publish and not all(given):
        parser.error("--publish needs the validation arguments")
    else:
        pass
    if (
        arguments.validation_output is not None
        and arguments.validation_output.resolve().is_relative_to(ROOT)
    ):
        parser.error("--validation-output must be outside this public repository")
    else:
        pass
    if arguments.publish and arguments.memory_path.resolve() != MEMORY_PATH:
        parser.error("--publish only works with the memory.md of this checkout")
    else:
        pass
    if arguments.since > arguments.learn_until:
        parser.error("--since must be more than 10 days before --until")
    else:
        pass
    return arguments


def read_json_list(path: Path | None) -> str:
    return "[]" if path is None else path.read_text(encoding="utf-8")


def apply_all(
    memory: Memory, checked: tuple[CheckedChange, ...], until: str
) -> tuple[Memory, list[ChangeRecord]]:
    fields: list[ChangeRecord] = []
    for checked_change in checked:
        memory, change = apply_change(memory, checked_change)
        fields = [*fields, change]
    return (memory.covered_until(until) if has_applied(fields) else memory), fields


def has_applied(changes: list[ChangeRecord]) -> bool:
    return any(change["status"] == "applied" for change in changes)


def block(changes: list[ChangeRecord]) -> list[ChangeRecord]:
    """The rules were validated together, so a clear loss blocks all of them."""
    return [
        {**change, "status": "blocked"} if change["status"] == "applied" else change
        for change in changes
    ]


def collect_recent(arguments: argparse.Namespace, excluded: set[int]) -> Collected:
    """The approved pull requests merged after the learning period."""
    return collect(
        arguments.repository,
        arguments.learn_until + timedelta(days=1),
        arguments.until,
        [],
        excluded | set(arguments.include_pr),
    )


def recent_cases(
    arguments: argparse.Namespace, validation: Validation, recent: Collected
) -> list[ReviewCase]:
    """The commented review rounds, and a sample of the merged pull requests that have none.

    The sample shows whether people follow a new rule. Without any comment to find there is no validation.
    """
    repository = arguments.repository
    commented = make_cases(validation, ROOT, repository, recent.pull_requests)
    if not commented:
        return []
    else:
        pass
    numbers = {case["pull_request_number"] for case in commented}
    others = tuple(
        pull_request
        for pull_request in (*recent.pull_requests, *recent.without_comments)
        if pull_request.number not in numbers
    )
    chosen = sample(others, arguments.practice_pull_requests)
    return [*commented, *merged_cases(validation, repository, chosen)]


def drop_rules(
    checked: tuple[CheckedChange, ...], practice: list[RulePractice]
) -> tuple[CheckedChange, ...]:
    dropped = {
        judged["rule_id"]: judged["not_followed"]
        for judged in practice
        if judged["dropped"]
    }

    def decide(checked_change: CheckedChange) -> CheckedChange:
        rule_id = slug(checked_change.change.title or "")
        applies = (
            checked_change.rejected_because is None
            and checked_change.change.action == "add"
        )
        if not applies or rule_id not in dropped:
            return checked_change
        else:
            pass
        numbers = ", ".join(f"#{number}" for number in dropped[rule_id])
        reason = f"merged without following it, and no maintainer asked: {numbers}"
        return checked_change.model_copy(update={"rejected_because": reason})

    return tuple(map(decide, checked))


def validate_changes(
    arguments: argparse.Namespace,
    validation: Validation,
    sender: ChatSender,
    model: ModelSettings,
    memory: Memory,
    checked: tuple[CheckedChange, ...],
    excluded: set[int],
) -> tuple[str, list[ChangeRecord], ValidationResult | None]:
    """Repeat after a rule is dropped, so the published memory is the one that was validated."""
    before = arguments.memory_path.read_text(encoding="utf-8")
    until = str(arguments.learn_until)
    updated, changes = apply_all(memory, checked, until)
    if not has_applied(changes):
        return before, changes, None
    else:
        pass
    recent = collect_recent(arguments, excluded)
    cases = recent_cases(arguments, validation, recent)
    rounds: list[ValidationResult] = []
    while has_applied(changes):
        after = updated.render()
        result = validate(validation, ROOT, before, after, model, cases)
        if not result["passed"]:
            rounds = [*rounds, result]
            changes = block(changes)
            break
        else:
            pass
        ids = {
            change["rule_id"]
            for change in changes
            if (change["status"], change["action"]) == APPLIED_ADD
        }
        added = tuple(rule for rule in updated.rules if rule.rule_id in ids)
        practice, new_findings = judge_practice(
            sender, validation, added, result["new_findings"], recent.pull_requests
        )
        rounds = [
            *rounds,
            {**result, "new_findings": new_findings, "practice": practice},
        ]
        if not any(judged["dropped"] for judged in practice):
            break
        else:
            pass
        remaining = drop_rules(checked, practice)
        if remaining == checked:
            raise ValidationFailed("a dropped rule is not among the proposals")
        else:
            pass
        checked = remaining
        updated, changes = apply_all(memory, checked, until)
    final: ValidationResult | None = (
        {**rounds[-1], "earlier_rounds": rounds[:-1]} if rounds else None
    )
    return (updated.render() if has_applied(changes) else before), changes, final


def update(
    arguments: argparse.Namespace, sender: ChatSender, model: ModelSettings
) -> UpdateTrace:
    started = datetime.now(UTC)
    before = arguments.memory_path.read_text(encoding="utf-8")
    memory = parse_memory(before)
    excluded = PULL_REQUEST_NUMBERS.validate_json(
        read_json_list(arguments.exclude_file), strict=True
    )
    ablated = RULE_IDS.validate_json(
        read_json_list(arguments.ablation_file), strict=True
    )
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
    else:
        pass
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
            failed: ValidationResult = {"passed": False, "error": str(error)}
            trace = make_trace(run, collected, block(proposed), before, before, failed)
            append_trace(arguments.trace_path, trace)
            raise
    trace = make_trace(run, collected, changes, before, after, result)
    append_trace(arguments.trace_path, trace)
    if after != before:
        arguments.memory_path.write_text(after, encoding="utf-8")
    else:
        pass
    return trace


def publish_changes(arguments: argparse.Namespace, trace: UpdateTrace) -> str | None:
    if trace.run["applied"] == 0:
        return None
    else:
        pass
    return publish(
        ROOT,
        arguments.memory_path,
        arguments.publish_repository,
        arguments.repository,
        arguments.push_remote,
        trace,
    )


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        text = arguments.model_file.read_text(encoding="utf-8")
        model = ModelSettings.model_validate_json(text)
        if arguments.publish:
            check_ready(ROOT, arguments.publish_repository, arguments.push_remote)
        else:
            pass
        trace = update(arguments, HttpChatSender(model), model)
        url = publish_changes(arguments, trace) if arguments.publish else None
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
    print(json.dumps({**trace.run, "pull_request_url": url}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
