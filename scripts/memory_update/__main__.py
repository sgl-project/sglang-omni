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
from scripts.memory_update.collect import CollectError, fetch, find_merged
from scripts.memory_update.memory_file import Memory, MemoryFormatError, parse_memory
from scripts.memory_update.models import CheckedChange, PullRequest
from scripts.memory_update.propose import PROMPT_PATH, propose, render_input
from scripts.memory_update.publish import PublishError, check_ready, publish
from scripts.memory_update.trace import (
    RunInfo,
    append_trace,
    apply_change,
    sha256,
    trace_lines,
)

ROOT = Path(__file__).resolve().parents[2]
# Runs overlap on purpose: a convention may need several weeks to reach 3 pull requests.
DEFAULT_DAYS = 30
MEMORY_PATH = ROOT / "scripts" / "docs_review" / "memory.md"


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.memory_update")
    parser.add_argument(
        "--since", type=date.fromisoformat, help="default: 30 days before --until"
    )
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--repository", default="sgl-project/sglang-omni")
    parser.add_argument("--memory-path", type=Path, default=MEMORY_PATH)
    parser.add_argument("--trace-path", type=Path, required=True)
    parser.add_argument("--include-pr", type=int, action="append", default=[])
    parser.add_argument("--publish", action="store_true", help="open a pull request")
    parser.add_argument("--push-remote", default="origin")
    parser.add_argument("--exclude-file", type=Path, help="JSON list of PR numbers")
    parser.add_argument("--ablation-file", type=Path, help="JSON list of rule ids")
    arguments = parser.parse_args(argv)
    if arguments.since is None:
        arguments.since = arguments.until - timedelta(days=DEFAULT_DAYS)
    if arguments.trace_path.resolve().is_relative_to(ROOT):
        parser.error("--trace-path must be outside this public repository")
    if arguments.publish and arguments.memory_path.resolve() != MEMORY_PATH:
        parser.error("--publish only works with the memory.md of this checkout")
    if arguments.since > arguments.until:
        parser.error("--since is after --until")
    return arguments


def read_list(path: Path | None, item_type: type) -> list:
    if path is None:
        return []
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(type(v) is item_type for v in values):
        raise ValueError(f"{path} must be a JSON list of {item_type.__name__}")
    return values


def collect(
    arguments: argparse.Namespace, excluded: set[int]
) -> tuple[tuple[PullRequest, ...], tuple[int, ...]]:
    found = find_merged(
        arguments.repository, str(arguments.since), str(arguments.until)
    )
    numbers = sorted({*found, *arguments.include_pr})
    kept = [number for number in numbers if number not in excluded]
    pull_requests = tuple(fetch(arguments.repository, number) for number in kept)
    return pull_requests, tuple(n for n in numbers if n in excluded)


def apply_all(
    memory: Memory, checked: tuple[CheckedChange, ...], until: str
) -> tuple[Memory, list[dict]]:
    fields: list[dict] = []
    for item in checked:
        memory, change = apply_change(memory, item)
        fields = [*fields, change]
    changed = any(change["status"] == "applied" for change in fields)
    return (memory.covered_until(until) if changed else memory), fields


def update(arguments: argparse.Namespace, sender: ChatSender, model: ModelSettings):
    started = datetime.now(UTC)
    before = arguments.memory_path.read_text(encoding="utf-8")
    memory = parse_memory(before)
    excluded = set(read_list(arguments.exclude_file, int))
    ablated = frozenset(read_list(arguments.ablation_file, str))
    pull_requests, skipped = collect(arguments, excluded)
    if not pull_requests:
        raise CollectError("no pull requests to learn from in this period")
    proposals = propose(sender, render_input(memory, pull_requests))
    checked = check_changes(proposals.changes, memory, pull_requests, ablated)
    updated, changes = apply_all(memory, checked, str(arguments.until))
    applied = any(change["status"] == "applied" for change in changes)
    after = updated.render() if applied else before
    run = RunInfo(
        run_id=started.strftime("%Y%m%dT%H%M%SZ"),
        started_at=started.isoformat(timespec="seconds"),
        model=model.model_name,
        reasoning_effort=model.reasoning_effort,
        prompt_sha256=sha256(PROMPT_PATH.read_text(encoding="utf-8")),
        prs_merged_from=str(arguments.since),
        prs_merged_until=str(arguments.until),
    )
    lines = trace_lines(run, pull_requests, skipped, changes, before, after)
    append_trace(arguments.trace_path, lines)
    if applied:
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
            check_ready(ROOT, arguments.repository)
        lines = update(arguments, HttpChatSender(model), model)
        url = publish_changes(arguments, lines) if arguments.publish else None
    except (
        CollectError,
        MemoryFormatError,
        PublishError,
        ReviewerError,
        ValidationError,
        OSError,
        ValueError,
    ) as error:
        print(f"memory update failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**lines[0], "pull_request_url": url}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
