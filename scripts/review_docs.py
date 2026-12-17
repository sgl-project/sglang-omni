# SPDX-License-Identifier: Apache-2.0
"""Run a local advisory documentation review.

Run from the repository root:

    python -m scripts.review_docs review --repository . --base-commit BASE --head-commit HEAD

The command reads git history, runs a bounded read-only tool loop on the
head commit, and writes the review input plus a report. The ``replay``
command runs a list of historical cases the same way and scores the
findings against the defects a human review found; ``mine`` drafts those
cases from the review history of merged pull requests, and ``compare``
sets the figures of several replay runs side by side. It does not
approve, merge, or close a pull request, and it does not run scripts
from the pull request.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from scripts.docs_review.audit import CONTRIBUTOR_CHECKLIST
from scripts.docs_review.evaluate import (
    EvaluationSample,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.mine import (
    GhClient,
    clean_case,
    discover_pull_requests,
    draft_cases,
    fetch_record,
    merge_cases,
    write_cases,
)
from scripts.docs_review.models import (
    BudgetConfig,
    CheckRecord,
    ModelSettings,
    ReviewRequest,
)
from scripts.docs_review.replay import compare_runs, load_cases, load_run, run_replay
from scripts.docs_review.reporting import render_markdown
from scripts.docs_review.review import SystemClock, run_review


def main(argv: list[str] | None = None) -> int:
    try:
        return run_command(argv)
    except (RuntimeError, ValueError, OSError, ValidationError) as error:
        print(str(error), file=sys.stderr)
        return 1


def run_command(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(description="Advisory local documentation review.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    review_parser = subcommands.add_parser("review")
    add_review_arguments(review_parser)
    evaluate_parser = subcommands.add_parser("evaluate")
    evaluate_parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="JSON samples with a stable defect_id for each labeled or predicted defect.",
    )
    evaluate_parser.add_argument("--precision-minimum", required=True, type=float)
    evaluate_parser.add_argument("--recall-minimum", required=True, type=float)
    evaluate_parser.add_argument("--output-directory", required=True, type=Path)
    replay_parser = subcommands.add_parser("replay")
    add_replay_arguments(replay_parser)
    mine_parser = subcommands.add_parser("mine")
    add_mine_arguments(mine_parser)
    compare_parser = subcommands.add_parser("compare")
    compare_parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=Path,
        help="Output directory of a replay run; repeat for each run.",
    )
    compare_parser.add_argument("--output", required=True, type=Path)
    parsed = parser.parse_args(argv)
    if parsed.command == "review":
        return run_review_command(parsed)
    elif parsed.command == "replay":
        return run_replay_command(parsed)
    elif parsed.command == "mine":
        return run_mine_command(parsed)
    elif parsed.command == "compare":
        return run_compare_command(parsed)
    else:
        return run_evaluate_command(parsed)


def add_review_arguments(review_parser: argparse.ArgumentParser) -> None:
    review_parser.add_argument("--repository", required=True, type=Path)
    review_parser.add_argument("--base-commit", required=True)
    review_parser.add_argument("--head-commit", required=True)
    review_parser.add_argument("--pull-request-number", required=True, type=int)
    review_parser.add_argument("--pull-request-text-file", type=Path)
    review_parser.add_argument("--pull-request-title", default="")
    review_parser.add_argument("--checks-file", type=Path)
    review_parser.add_argument("--budget-file", type=Path)
    review_parser.add_argument("--model-file", type=Path)
    review_parser.add_argument("--ledger", required=True, type=Path)
    review_parser.add_argument("--output-directory", required=True, type=Path)
    review_parser.add_argument("--follow-up", action="store_true")
    review_parser.add_argument("--retry-count", type=int, default=0)


def add_replay_arguments(replay_parser: argparse.ArgumentParser) -> None:
    replay_parser.add_argument("--repository", required=True, type=Path)
    replay_parser.add_argument(
        "--cases",
        required=True,
        type=Path,
        help="JSON list of replay cases pinned to reviewed revisions.",
    )
    replay_parser.add_argument("--budget-file", type=Path)
    replay_parser.add_argument("--model-file", type=Path)
    replay_parser.add_argument("--ledger", required=True, type=Path)
    replay_parser.add_argument("--output-directory", required=True, type=Path)
    replay_parser.add_argument("--precision-minimum", required=True, type=float)
    replay_parser.add_argument("--recall-minimum", required=True, type=float)
    replay_parser.add_argument(
        "--remote",
        default="origin",
        help="Remote to fetch refs/pull/<number>/head from when a revision is missing.",
    )


def run_review_command(parsed: argparse.Namespace) -> int:
    request = ReviewRequest(
        repository=parsed.repository,
        base_commit_sha=parsed.base_commit,
        head_commit_sha=parsed.head_commit,
        pull_request_number=parsed.pull_request_number,
        pull_request_text=read_optional_text(parsed.pull_request_text_file),
        pull_request_title=parsed.pull_request_title,
        checks=read_checks(parsed.checks_file),
        model_settings=read_model(parsed.model_file),
        budget=read_budget(parsed.budget_file),
        ledger_path=parsed.ledger,
        follow_up_authorized=parsed.follow_up,
        retry_count=parsed.retry_count,
    )
    result = run_review(request, None, SystemClock())
    output_directory: Path = parsed.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "review_input.md").write_text(
        result.review_input, encoding="utf-8"
    )
    (output_directory / "report.json").write_text(
        result.report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "report.md").write_text(
        render_markdown(result.report), encoding="utf-8"
    )
    print(output_directory / "report.md")
    return 0


def add_mine_arguments(mine_parser: argparse.ArgumentParser) -> None:
    mine_parser.add_argument(
        "--repo", default="sgl-project/sglang-omni", help="GitHub owner/name."
    )
    mine_parser.add_argument(
        "--repository",
        required=True,
        type=Path,
        help="Local clone used to fetch reviewed commits and find merge bases.",
    )
    mine_parser.add_argument("--remote", default="origin")
    mine_parser.add_argument(
        "--pull-request",
        action="append",
        type=int,
        default=[],
        help="Pull request to mine; repeat for several.",
    )
    mine_parser.add_argument(
        "--discover-merged-since",
        default="",
        help="Also add every pull request merged since this date (YYYY-MM-DD) "
        "whose documentation drew review comments.",
    )
    mine_parser.add_argument(
        "--clean",
        action="store_true",
        help="For a named pull request without documentation review comments, "
        "add a clean case at its merged head with no labeled defect.",
    )
    mine_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Case file to create or extend; adjudications already in it are kept.",
    )
    mine_parser.add_argument(
        "--split-date",
        default="2026-11-25T00:00:00Z",
        help="Pull requests merged before this time are the calibration split.",
    )
    mine_parser.add_argument(
        "--ignore-rule",
        action="append",
        default=None,
        help="Rule whose findings are not scored; default CONTRIBUTOR_CHECKLIST.",
    )


def run_mine_command(parsed: argparse.Namespace) -> int:
    client = GhClient()
    numbers = list(parsed.pull_request)
    if parsed.discover_merged_since:
        since = datetime.fromisoformat(parsed.discover_merged_since).replace(
            tzinfo=timezone.utc
        )
        numbers.extend(discover_pull_requests(client, parsed.repo, since))
    else:
        pass
    numbers = sorted(set(numbers))
    if not numbers:
        raise ValueError("name a --pull-request or ask to --discover-merged-since")
    else:
        pass
    split_date = datetime.fromisoformat(parsed.split_date.replace("Z", "+00:00"))
    ignored = parsed.ignore_rule or [CONTRIBUTOR_CHECKLIST]
    existing = (
        load_cases(parsed.output, allow_unadjudicated=True)
        if parsed.output.exists()
        else []
    )
    drafts = []
    for number in numbers:
        record = fetch_record(client, parsed.repo, number)
        warn = lambda message: print(message, file=sys.stderr)  # noqa: E731
        if parsed.clean and not record.review_comments:
            clean = clean_case(
                record, parsed.repository, parsed.remote, split_date, ignored, warn
            )
            drafts.extend([clean] if clean else [])
        else:
            drafts.extend(
                draft_cases(
                    record,
                    parsed.repository,
                    parsed.remote,
                    split_date,
                    ignored,
                    warn=warn,
                )
            )
    cases = merge_cases(existing, drafts)
    write_cases(parsed.output, cases)
    pending = sum(len(case.unadjudicated) for case in cases)
    print(
        f"{len(cases)} cases from {len({c.pull_request_number for c in cases})} "
        f"pull requests written to {parsed.output}; {pending} comments to adjudicate"
    )
    return 0


def run_compare_command(parsed: argparse.Namespace) -> int:
    runs = [load_run(directory) for directory in parsed.run]
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    parsed.output.write_text(compare_runs(runs), encoding="utf-8")
    print(parsed.output)
    return 0


def run_replay_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases)
    thresholds = EvaluationThresholds(
        precision_minimum=parsed.precision_minimum,
        recall_minimum=parsed.recall_minimum,
    )
    run_replay(
        cases,
        repository=parsed.repository,
        ledger_path=parsed.ledger,
        output_directory=parsed.output_directory,
        thresholds=thresholds,
        model_settings=read_model(parsed.model_file),
        budget=read_budget(parsed.budget_file),
        reviewer=None,
        clock=SystemClock(),
        remote=parsed.remote,
    )
    print(parsed.output_directory / "replay.md")
    return 0


def run_evaluate_command(parsed: argparse.Namespace) -> int:
    raw: object = json.loads(parsed.dataset.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("dataset must be a JSON list")
    else:
        samples = [EvaluationSample.model_validate(entry) for entry in raw]
    thresholds = EvaluationThresholds(
        precision_minimum=parsed.precision_minimum,
        recall_minimum=parsed.recall_minimum,
    )
    report = evaluate_samples(samples, thresholds)
    output_directory: Path = parsed.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "evaluation.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(output_directory / "evaluation.json")
    return 0


def read_optional_text(path: Path | None) -> str:
    if path is None:
        return ""
    else:
        return path.read_text(encoding="utf-8")


def read_checks(path: Path | None) -> list[CheckRecord]:
    if path is None:
        return []
    else:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("checks file must be a JSON list")
        else:
            return [CheckRecord.model_validate(entry) for entry in raw]


def read_budget(path: Path | None) -> BudgetConfig | None:
    if path is None:
        return None
    else:
        return BudgetConfig.model_validate_json(path.read_text(encoding="utf-8"))


def read_model(path: Path | None) -> ModelSettings | None:
    if path is None:
        return None
    else:
        return ModelSettings.model_validate_json(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
