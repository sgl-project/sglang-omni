# SPDX-License-Identifier: Apache-2.0
"""Run a local advisory documentation review.

Run from the repository root:

    python -m scripts.review_docs review --repository . --base-commit BASE --head-commit HEAD

The command reads git history, runs a bounded read-only tool loop on the
head commit, and writes the review input plus a report. The replay
command runs a list of historical cases the same way and scores the
findings against the defects a human review found; mine drafts those
cases from the review history of merged pull requests, and compare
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

from scripts.docs_review.adjudicate import (
    AgreementRow,
    FindingRow,
    Judgement,
    LabelRow,
    apply_findings,
    apply_labels,
    draft_labels,
    export_findings,
    judge_agreement,
    read_rows,
    write_rows,
)
from scripts.docs_review.audit import CONTRIBUTOR_CHECKLIST
from scripts.docs_review.audit_labels import load_audit_labels
from scripts.docs_review.evaluate import (
    EvaluationSample,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.experiments import (
    ExperimentManifest,
    compare_arms,
    manifest_from_run,
    render_comparison,
)
from scripts.docs_review.gate import (
    DEFAULT_GATE_VIEW,
    DEFAULT_NOISE_MULTIPLIER,
    EXPERIMENTAL_NOTICE,
    GATE_VIEWS,
    GateConfig,
    evaluate_gate,
    load_gate_config,
    load_scored_run,
    load_view_run,
    render_gate,
)
from scripts.docs_review.matching import EVIDENCE_V2, LINES_V1, resolve_match_decisions
from scripts.docs_review.mine import (
    GhClient,
    clean_case,
    discover_clean_pull_requests,
    discover_pull_requests,
    draft_cases,
    fetch_record,
    merge_cases,
    pull_request_head,
    write_cases,
)
from scripts.docs_review.models import (
    BudgetConfig,
    CheckRecord,
    ModelSettings,
    ReviewRequest,
)
from scripts.docs_review.replay import (
    SPLITS,
    compare_runs,
    dataset_version,
    freeze_dataset,
    label_kinds_by_case,
    label_replacements_by_case,
    load_cases,
    load_run,
    rescore_run,
    run_replay,
)
from scripts.docs_review.reporting import render_markdown
from scripts.docs_review.review import SystemClock, run_review
from scripts.docs_review.sources import (
    audit_rerun_for_case,
    load_source_records,
    recover_run_sources,
)
from scripts.docs_review.transport import HttpChatSender
from scripts.docs_review.views import (
    MODEL_ONLY_QUESTIONS,
    load_duplicate_groups,
    render_views,
    score_views,
)
from scripts.docs_review.visibility import find_visibility_issues

# Apart from 1 (an error) and 2 (bad arguments), so automation can tell them apart.
NEEDS_HUMAN_EXIT_CODE = 3
# The fields of a question a person fills in; a question file with any of them set holds answers.
ANSWER_FIELDS = ("decision", "decided_by", "note")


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
    freeze_parser = subcommands.add_parser("freeze")
    freeze_parser.add_argument("--cases", required=True, type=Path)
    freeze_parser.add_argument(
        "--version", required=True, help="Dataset version name, such as v1."
    )
    freeze_parser.add_argument(
        "--annotation-protocol",
        help="Version of the labeling criteria the labels follow.",
    )
    freeze_parser.add_argument(
        "--scoring-protocol", help="Version of the matching and scoring rules."
    )
    freeze_parser.add_argument(
        "--previous-revision",
        help="Git revision where the version being replaced can still be checked out.",
    )
    export_parser = subcommands.add_parser("export-xlsx")
    export_parser.add_argument("--cases", required=True, type=Path)
    export_parser.add_argument("--output", required=True, type=Path)
    export_parser.add_argument(
        "--excluded", type=Path, help="JSON list of excluded cases with their reasons."
    )
    export_parser.add_argument(
        "--history",
        type=Path,
        action="append",
        default=[],
        help="JSON-lines adjudication record to include; repeat for more.",
    )
    agreement_parser = subcommands.add_parser("judge-agreement")
    agreement_parser.add_argument(
        "--worksheet",
        required=True,
        type=Path,
        help="JSON list of finding_id, human_decision, judge_verdict, independent.",
    )
    agreement_parser.add_argument("--output", required=True, type=Path)
    rescore_parser = subcommands.add_parser("rescore")
    rescore_parser.add_argument("--cases", required=True, type=Path)
    rescore_parser.add_argument(
        "--run", required=True, type=Path, help="Output directory of a replay run."
    )
    rescore_parser.add_argument(
        "--latency-from",
        type=Path,
        help="An earlier run whose latencies to keep for cases the rescored run "
        "served from cache.",
    )
    rescore_parser.add_argument("--output-directory", required=True, type=Path)
    add_scoring_argument(rescore_parser)
    rescore_parser.set_defaults(scoring=None)
    rescore_parser.add_argument(
        "--allow-unverified-inputs",
        action="store_true",
        help="Also score reports from before runs recorded their input, whose commits "
        "match but whose visible text cannot be checked; coverage.json lists them.",
    )
    rescore_parser.add_argument(
        "--match-decisions",
        type=Path,
        action="append",
        default=[],
        help="A filled-in undecided.json of this or another run; repeat for more. "
        "rescore never writes over an undecided.json in its --output-directory "
        "that is given here or holds an answer, so give another "
        "--output-directory than the one holding the file.",
    )
    rescore_parser.add_argument("--precision-minimum", type=float, default=0.5)
    rescore_parser.add_argument("--recall-minimum", type=float, default=0.5)
    sources_parser = subcommands.add_parser(
        "sources",
        help="Recover which part of the reviewer produced each finding of a saved run.",
    )
    sources_parser.add_argument("--cases", required=True, type=Path)
    sources_parser.add_argument(
        "--run", required=True, type=Path, help="Output directory of a replay run."
    )
    sources_parser.add_argument("--output", required=True, type=Path)
    sources_parser.add_argument(
        "--verify-audit",
        action="store_true",
        help="Re-run this checkout's audit offline on each case and compare it with "
        "the report; needs --repository.",
    )
    sources_parser.add_argument("--repository", type=Path)
    sources_parser.add_argument(
        "--input-hash-version",
        choices=("review-input-v1", "review-input-v2"),
        help="Use review-input-v1 for settings before max_tool_result_bytes. Default: review-input-v2.",
    )
    sources_parser.add_argument(
        "--model-file",
        type=Path,
        help="The run's model settings, to also check the review input hash.",
    )
    views_parser = subcommands.add_parser(
        "views",
        help="Score a saved run as legacy, model_only and audit_only.",
    )
    views_parser.add_argument("--cases", required=True, type=Path)
    views_parser.add_argument("--run", required=True, type=Path)
    views_parser.add_argument("--output-directory", required=True, type=Path)
    views_parser.add_argument(
        "--sources",
        type=Path,
        help="finding_sources.json from the sources command; without it the sources "
        "are recovered by the marker while scoring.",
    )
    views_parser.add_argument(
        "--duplicates",
        type=Path,
        help="JSON list of duplicate groups; only confirmed groups merge findings.",
    )
    views_parser.add_argument(
        "--scoring",
        choices=(EVIDENCE_V2, LINES_V1),
        default=None,
        help="How findings are matched to labels. Without it, the run's own "
        "protocol: baseline.json's scoring_protocol, or for an older run its "
        "matching field; a run that records neither needs --scoring.",
    )
    views_parser.add_argument("--allow-unverified-inputs", action="store_true")
    views_parser.add_argument(
        "--audit-labels",
        type=Path,
        help="audit_labels.json; audit_only metrics are computed only when every "
        "sampled case and rule has a final label.",
    )
    views_parser.add_argument(
        "--allow-partial-audit",
        action="store_true",
        help="Compute audit_only on the final labels only, marked partial.",
    )
    views_parser.add_argument(
        "--match-decisions",
        type=Path,
        action="append",
        default=[],
        help="A filled-in model_only_undecided.json, which views writes beside "
        "views.json while a finding waits for a person in model_only, and which "
        "holds every question rescore asks on those cases, or an undecided.json; "
        "repeat for more. views never writes over or removes a question file in "
        "its --output-directory that is given here or holds an answer, so give "
        "another --output-directory than the one holding the file.",
    )
    views_parser.add_argument("--precision-minimum", type=float, default=0.5)
    views_parser.add_argument("--recall-minimum", type=float, default=0.5)
    manifest_parser = subcommands.add_parser(
        "experiment-manifest",
        help="Record what an ablation arm ran with, read from its run and git.",
    )
    manifest_parser.add_argument("--cases", required=True, type=Path)
    manifest_parser.add_argument("--run", required=True, type=Path)
    manifest_parser.add_argument("--experiment-id", required=True)
    manifest_parser.add_argument("--arm", required=True)
    manifest_parser.add_argument(
        "--view",
        default="model_only",
        choices=["model_only", "legacy"],
        help="The view the arms are compared in; audit_only is scored with views "
        "--audit-labels, never in an ablation.",
    )
    add_scoring_argument(manifest_parser)
    manifest_parser.add_argument(
        "--repository",
        type=Path,
        help="Checkout holding the reviewer commit, to hash skill, memory and tools apart.",
    )
    manifest_parser.add_argument(
        "--declared-change",
        action="append",
        default=[],
        help="A manifest field this arm means to change; repeat for more.",
    )
    manifest_parser.add_argument("--output", required=True, type=Path)
    ablation_parser = subcommands.add_parser(
        "ablation", help="Compare two arms on the cases both completed."
    )
    ablation_parser.add_argument("--cases", required=True, type=Path)
    ablation_parser.add_argument("--baseline-run", required=True, type=Path)
    ablation_parser.add_argument("--candidate-run", required=True, type=Path)
    ablation_parser.add_argument("--baseline-manifest", required=True, type=Path)
    ablation_parser.add_argument("--candidate-manifest", required=True, type=Path)
    ablation_parser.add_argument(
        "--split", default="held_out", choices=["held_out", "calibration", "total"]
    )
    ablation_parser.add_argument("--baseline-sources", type=Path)
    ablation_parser.add_argument("--candidate-sources", type=Path)
    ablation_parser.add_argument(
        "--match-decisions", type=Path, action="append", default=[]
    )
    ablation_parser.add_argument(
        "--duplicates",
        type=Path,
        help="JSON list of duplicate groups, as for views, applied to both arms; only "
        "confirmed groups merge findings.",
    )
    ablation_parser.add_argument("--allow-unverified-inputs", action="store_true")
    ablation_parser.add_argument("--output-directory", required=True, type=Path)
    visibility_parser = subcommands.add_parser("check-visibility")
    visibility_parser.add_argument("--cases", required=True, type=Path)
    visibility_parser.add_argument("--repository", required=True, type=Path)
    visibility_parser.add_argument(
        "--target-branch",
        default="origin/main",
        help="Branch the pull requests merge into, read as of each case's cutoff.",
    )
    visibility_parser.add_argument("--output", required=True, type=Path)
    split_parser = subcommands.add_parser("split")
    split_parser.add_argument("--cases", required=True, type=Path)
    split_parser.add_argument(
        "--calibration",
        nargs="*",
        type=int,
        default=[],
        help="Pull requests whose cases go to the calibration (dev) split.",
    )
    split_parser.add_argument(
        "--held-out",
        nargs="*",
        type=int,
        default=[],
        help="Pull requests whose cases go to the held-out split.",
    )
    labels_parser = subcommands.add_parser("draft-labels")
    labels_parser.add_argument("--cases", required=True, type=Path)
    labels_parser.add_argument("--repository", required=True, type=Path)
    labels_parser.add_argument("--remote", default="origin")
    labels_parser.add_argument(
        "--model-file", type=Path, help="Propose labels with this model."
    )
    labels_parser.add_argument("--output", required=True, type=Path)
    apply_labels_parser = subcommands.add_parser("apply-labels")
    apply_labels_parser.add_argument("--cases", required=True, type=Path)
    apply_labels_parser.add_argument("--worksheet", required=True, type=Path)
    findings_parser = subcommands.add_parser("findings")
    findings_parser.add_argument("--cases", required=True, type=Path)
    findings_parser.add_argument(
        "--run", required=True, type=Path, help="Output directory of a replay run."
    )
    findings_parser.add_argument("--output", required=True, type=Path)
    apply_findings_parser = subcommands.add_parser("apply-findings")
    apply_findings_parser.add_argument("--cases", required=True, type=Path)
    apply_findings_parser.add_argument("--worksheet", required=True, type=Path)
    apply_findings_parser.add_argument(
        "--source",
        required=True,
        help="Where the findings came from, for the labels' source field "
        "(a run link or replay.md path).",
    )
    compare_parser = subcommands.add_parser("compare")
    compare_parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=Path,
        help="Output directory of a replay run; repeat for each run.",
    )
    compare_parser.add_argument("--output", required=True, type=Path)
    add_gate_arguments(subcommands.add_parser("gate", description=EXPERIMENTAL_NOTICE))
    parsed = parser.parse_args(argv)
    if parsed.command == "review":
        return run_review_command(parsed)
    elif parsed.command == "replay":
        return run_replay_command(parsed)
    elif parsed.command == "mine":
        return run_mine_command(parsed)
    elif parsed.command == "compare":
        return run_compare_command(parsed)
    elif parsed.command == "gate":
        return run_gate_command(parsed)
    elif parsed.command == "freeze":
        manifest = freeze_dataset(
            parsed.cases,
            parsed.version,
            SystemClock().now(),
            annotation_protocol=parsed.annotation_protocol,
            scoring_protocol=parsed.scoring_protocol,
            previous_revision=parsed.previous_revision,
        )
        print(
            f"{manifest['version']}: {manifest['case_count']} cases from "
            f"{manifest['pull_request_count']} pull requests, "
            f"{str(manifest['cases_sha256'])[:12]}"
        )
        return 0
    elif parsed.command == "rescore":
        return run_rescore_command(parsed)
    elif parsed.command == "sources":
        return run_sources_command(parsed)
    elif parsed.command == "views":
        return run_views_command(parsed)
    elif parsed.command == "experiment-manifest":
        return run_manifest_command(parsed)
    elif parsed.command == "ablation":
        return run_ablation_command(parsed)
    elif parsed.command == "check-visibility":
        issues = find_visibility_issues(
            load_cases(parsed.cases), parsed.repository, parsed.target_branch
        )
        write_rows(parsed.output, issues)
        label_count = len({(issue.sample_id, issue.defect_id) for issue in issues})
        print(f"{label_count} labels to check written to {parsed.output}")
        return NEEDS_HUMAN_EXIT_CODE if issues else 0
    elif parsed.command == "export-xlsx":
        from scripts.docs_review.export import export_workbook

        count = export_workbook(
            parsed.cases, parsed.output, parsed.excluded, parsed.history
        )
        print(f"{count} cases written to {parsed.output}")
        return 0
    elif parsed.command == "judge-agreement":
        rows = read_rows(parsed.worksheet, AgreementRow)
        result = judge_agreement(rows)  # type: ignore[arg-type]
        parsed.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        independent = result["independent_human_judge"]
        assert isinstance(independent, dict)
        print(
            f"independent human-judge agreement on {independent['compared']} findings: "
            f"{independent['agreement']}"
        )
        return 0
    elif parsed.command == "split":
        return run_split_command(parsed)
    elif parsed.command == "draft-labels":
        return run_draft_labels_command(parsed)
    elif parsed.command == "apply-labels":
        return run_apply_labels_command(parsed)
    elif parsed.command == "findings":
        return run_findings_command(parsed)
    elif parsed.command == "apply-findings":
        return run_apply_findings_command(parsed)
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
    replay_parser.add_argument(
        "--budget-file",
        type=Path,
        help="Spending limits. The pull request and daily limits apply within each "
        "case's own ledger, so every case gets the same allowance; nothing caps the "
        "whole run.",
    )
    replay_parser.add_argument("--model-file", type=Path)
    replay_parser.add_argument(
        "--judge-model-file",
        type=Path,
        help="Judge each unmatched finding with this model and report judged "
        "figures next to the strict ones.",
    )
    replay_parser.add_argument(
        "--allow-same-judge-model",
        action="store_true",
        help="Let the reviewer's own model judge its findings; the report says so.",
    )
    replay_parser.add_argument(
        "--ledger",
        required=True,
        type=Path,
        help="Directory for one ledger per case; reuse it to serve unchanged "
        "reviews from cache.",
    )
    add_scoring_argument(replay_parser)
    replay_parser.add_argument(
        "--require-rule",
        action="store_true",
        help="With lines-v1, match a finding to a label only when it cites the "
        "labeled rule or an accepted alternative, not just the same file and lines.",
    )
    replay_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Cases reviewed in parallel.",
    )
    replay_parser.add_argument("--output-directory", required=True, type=Path)
    replay_parser.add_argument("--precision-minimum", required=True, type=float)
    replay_parser.add_argument("--recall-minimum", required=True, type=float)
    replay_parser.add_argument(
        "--remote",
        default="origin",
        help="Remote to fetch refs/pull/<number>/head from when a revision is missing.",
    )


def add_scoring_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scoring",
        choices=(EVIDENCE_V2, LINES_V1),
        default=EVIDENCE_V2,
        help="How findings are matched to labels. lines-v1 credits any finding on a "
        "label's lines and reproduces the figures published before evidence-v2.",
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
        "--discover-clean-merged-since",
        default="",
        help="Also add, as clean cases, every pull request merged since this date "
        "that changed documentation and drew no documentation review comment.",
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
    clean_numbers: list[int] = []
    if parsed.discover_clean_merged_since:
        since = datetime.fromisoformat(parsed.discover_clean_merged_since).replace(
            tzinfo=timezone.utc
        )
        clean_numbers = discover_clean_pull_requests(client, parsed.repo, since)
    else:
        pass
    numbers = sorted(set(numbers) | set(clean_numbers))
    if not numbers:
        raise ValueError(
            "name a --pull-request or ask to --discover-merged-since or "
            "--discover-clean-merged-since"
        )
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
        if (parsed.clean or number in clean_numbers) and not record.review_comments:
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


def add_gate_arguments(gate_parser: argparse.ArgumentParser) -> None:
    gate_parser.add_argument(
        "--baseline-run",
        action="append",
        required=True,
        type=Path,
        help="One run of the current version: its views output directory (model_only) "
        "or its rescored output directory (legacy); give at least two independent "
        "runs, which measure the noise.",
    )
    gate_parser.add_argument(
        "--candidate-run",
        action="append",
        required=True,
        type=Path,
        help="One run of the changed version, as --baseline-run; repeat for more.",
    )
    gate_parser.add_argument("--split", choices=SPLITS, default="held_out")
    gate_parser.add_argument(
        "--view",
        choices=GATE_VIEWS,
        default=DEFAULT_GATE_VIEW,
        help="model_only (default), the formal gate: read each run's views.json; "
        "legacy: read each run's rescored cases.json, to reproduce earlier gate "
        "reports.",
    )
    gate_parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=None,
        help="Standard deviations of run-to-run noise a change must exceed "
        f"(default {DEFAULT_NOISE_MULTIPLIER}); with --config, set noise_multiplier "
        "in the file instead.",
    )
    gate_parser.add_argument("--output-directory", required=True, type=Path)
    gate_parser.add_argument(
        "--config",
        type=Path,
        help="eval-gate-config/1 JSON; without it the gate runs as a dry run with no "
        "fixed thresholds.",
    )
    gate_parser.add_argument(
        "--cases",
        type=Path,
        help="The replay cases the runs were scored on. Paired coverage is measured "
        "against their cases in the split; without them it is not computable, and a "
        "configured minimum_paired_coverage is refused.",
    )


def run_gate_command(parsed: argparse.Namespace) -> int:
    """A dry run always exits 0; an enforced gate exits 0 on pass and 3 otherwise."""
    if parsed.config is not None and parsed.noise_multiplier is not None:
        raise ValueError(
            "--noise-multiplier cannot be combined with --config, which would "
            "ignore it; set noise_multiplier in the configuration file"
        )
    elif parsed.config is not None:
        # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
        config = load_gate_config(parsed.config.read_text(encoding="utf-8-sig"))
    else:
        config = GateConfig(
            noise_multiplier=(
                parsed.noise_multiplier
                if parsed.noise_multiplier is not None
                else DEFAULT_NOISE_MULTIPLIER
            )
        )
    load = load_view_run if parsed.view == "model_only" else load_scored_run
    report = evaluate_gate(
        config,
        [load(directory) for directory in parsed.baseline_run],
        [load(directory) for directory in parsed.candidate_run],
        parsed.split,
        dataset=load_cases(parsed.cases) if parsed.cases is not None else None,
    )
    output_directory: Path = parsed.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "gate.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "gate.md").write_text(render_gate(report), encoding="utf-8")
    print(f"{report.verdict} ({report.mode}): {output_directory / 'gate.md'}")
    if not report.binding or report.verdict == "pass":
        return 0
    else:
        return NEEDS_HUMAN_EXIT_CODE


def run_replay_command(parsed: argparse.Namespace) -> int:
    # Before anything is written: replay writes undecided.json as rescore does.
    check_question_file(
        parsed.output_directory / "undecided.json",
        [],
        "replay",
        "write over it",
        remedy="give another --output-directory",
    )
    if parsed.require_rule and parsed.scoring != LINES_V1:
        raise ValueError("--require-rule belongs to --scoring lines-v1")
    else:
        pass
    cases = load_cases(parsed.cases)
    thresholds = EvaluationThresholds(
        precision_minimum=parsed.precision_minimum,
        recall_minimum=parsed.recall_minimum,
    )
    model_settings = read_model(parsed.model_file)
    judge_settings = read_model(parsed.judge_model_file)
    if (
        model_settings is not None
        and judge_settings is not None
        and model_settings.model_name == judge_settings.model_name
        and not parsed.allow_same_judge_model
    ):
        raise ValueError(
            f"the judge is the reviewer's own model ({judge_settings.model_name}); "
            "use another one, or pass --allow-same-judge-model"
        )
    else:
        pass
    run_replay(
        cases,
        repository=parsed.repository,
        ledger_path=parsed.ledger,
        output_directory=parsed.output_directory,
        thresholds=thresholds,
        model_settings=model_settings,
        budget=read_budget(parsed.budget_file),
        reviewer=None,
        clock=SystemClock(),
        remote=parsed.remote,
        judge=judge_model(parsed.judge_model_file),
        workers=parsed.workers,
        require_rule=parsed.require_rule,
        cases_path=parsed.cases,
        judge_model_name=judge_settings.model_name if judge_settings else None,
        scoring=parsed.scoring,
    )
    print(parsed.output_directory / "replay.md")
    return 0


def judge_model(path: Path | None) -> HttpChatSender | None:
    settings = read_model(path)
    return HttpChatSender(settings) if settings is not None else None


def run_rescore_command(parsed: argparse.Namespace) -> int:
    # Before anything is written: the same rule as views for the questions it writes.
    check_question_file(
        parsed.output_directory / "undecided.json",
        parsed.match_decisions,
        "rescore",
        "write over it",
    )
    cases = load_cases(parsed.cases)
    # A later file may replace a decision the current labels made stale; rescore records it.
    decisions, replaced = resolve_match_decisions(
        parsed.match_decisions,
        label_kinds_by_case(cases),
        label_replacements_by_case(cases),
    )
    rescore_run(
        cases,
        parsed.run,
        parsed.output_directory,
        EvaluationThresholds(
            precision_minimum=parsed.precision_minimum,
            recall_minimum=parsed.recall_minimum,
        ),
        latency_from=parsed.latency_from,
        cases_path=parsed.cases,
        scoring=parsed.scoring,
        decisions=decisions,
        allow_unverified_inputs=parsed.allow_unverified_inputs,
        replaced_decisions=replaced,
        decision_files=parsed.match_decisions,
    )
    coverage = json.loads(
        (parsed.output_directory / "coverage.json").read_text(encoding="utf-8")
    )
    print(
        f"{coverage['scored_case_count']} of {coverage['case_count']} cases rescored; "
        f"{len(coverage['without_output'])} have no output in the run, "
        f"{len(coverage['fresh_replay_required'])} need a fresh replay, "
        f"{len(coverage['unverified_inputs'])} have an input that cannot be verified"
    )
    if replaced:
        print(
            f"{len(replaced)} stale decisions were replaced by later ones; "
            "coverage.json lists them under replaced_decisions"
        )
    else:
        pass
    undecided: object = json.loads(
        (parsed.output_directory / "undecided.json").read_text(encoding="utf-8")
    )
    assert isinstance(undecided, list)
    print(f"{len(undecided)} findings need a person, in undecided.json")
    print(parsed.output_directory / "replay.md")
    return 0


def run_sources_command(parsed: argparse.Namespace) -> int:
    if parsed.input_hash_version and (not parsed.verify_audit or not parsed.model_file):
        raise ValueError("--input-hash-version needs --verify-audit and --model-file")
    if parsed.verify_audit and parsed.repository is None:
        raise ValueError("--verify-audit needs --repository")
    else:
        pass
    cases = {case.sample_id: case for case in load_cases(parsed.cases)}
    settings = read_model(parsed.model_file)
    records = recover_run_sources(
        parsed.run,
        list(cases),
        (
            (
                lambda sample_id: audit_rerun_for_case(
                    cases[sample_id],
                    parsed.repository,
                    settings,
                    input_hash_version=parsed.input_hash_version or "review-input-v2",
                )
            )
            if parsed.verify_audit
            else None
        ),
    )
    for record in records.cases:
        if record.audit_rerun == "matched" and record.input_hash_check == "matched":
            record.verified_case_input_sha256 = cases[record.sample_id].input_sha256
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    parsed.output.write_text(records.model_dump_json(indent=2) + "\n", encoding="utf-8")
    reruns: dict[str, int] = {}
    for case in records.cases:
        reruns[case.audit_rerun] = reruns.get(case.audit_rerun, 0) + 1
    print(f"{len(records.cases)} reports; findings by source {records.counts()}")
    print(f"audit re-run: {reruns}")
    print(parsed.output)
    return 0


def check_question_file(
    questions_path: Path,
    match_decisions: list[Path],
    command: str,
    overwrite: str,
    remedy: str = "give it with --match-decisions and another --output-directory",
) -> None:
    """Refuse to go on when writing the questions at questions_path could lose an answer.

    overwrite says what the command does to the file and remedy how to keep it, for the message.
    """
    output_directory = questions_path.parent
    missing = [path for path in match_decisions if not path.is_file()]
    if questions_path.exists():
        try:
            entries: object = json.loads(questions_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            # A file the command cannot read as questions may still hold answers someone typed.
            entries = None
    else:
        entries = []
    # A note or a name typed before the decision is a person's work as much as the decision.
    is_answered = not isinstance(entries, list) or any(
        not isinstance(entry, dict) or any(entry.get(name) for name in ANSWER_FIELDS)
        for entry in entries
    )
    if missing:
        raise ValueError(
            f"{missing[0]} is given with --match-decisions but is not a file; give "
            f"an answered {MODEL_ONLY_QUESTIONS} or undecided.json"
        )
    elif questions_path.exists() and any(
        questions_path.samefile(path) for path in match_decisions
    ):
        # Writing the questions again would wipe out the answers given in that very file.
        # A copy would leave the answers in the directory, which is refused next, so the file must move.
        raise ValueError(
            f"{questions_path} is given with --match-decisions, and {command} would "
            "write over it; move the answered file out of "
            f"{output_directory} first and give it from there, or give "
            "another --output-directory"
        )
    elif is_answered:
        raise ValueError(
            f"{questions_path} holds answers, or cannot be read as questions, and "
            f"{command} would {overwrite}; {remedy}, or move it out of "
            f"{output_directory} first"
        )
    else:
        pass


def run_views_command(parsed: argparse.Namespace) -> int:
    questions_path: Path = parsed.output_directory / MODEL_ONLY_QUESTIONS
    check_question_file(
        questions_path,
        parsed.match_decisions,
        "views",
        "write over it or remove it",
    )
    cases = load_cases(parsed.cases)
    # The same rule as rescore: a later file may replace a decision the labels made stale.
    decisions, replaced = resolve_match_decisions(
        parsed.match_decisions,
        label_kinds_by_case(cases),
        label_replacements_by_case(cases),
    )
    result = score_views(
        cases,
        parsed.run,
        EvaluationThresholds(
            precision_minimum=parsed.precision_minimum,
            recall_minimum=parsed.recall_minimum,
        ),
        parsed.scoring,
        source_records=(
            load_source_records(parsed.sources) if parsed.sources is not None else None
        ),
        decisions=decisions,
        duplicate_groups=load_duplicate_groups(parsed.duplicates),
        allow_unverified_inputs=parsed.allow_unverified_inputs,
        dataset=dataset_version(parsed.cases, cases),
        audit_labels=(
            load_audit_labels(parsed.audit_labels)
            if parsed.audit_labels is not None
            else None
        ),
        allow_partial_audit=parsed.allow_partial_audit,
    ).model_copy(update={"replaced_decisions": replaced})
    parsed.output_directory.mkdir(parents=True, exist_ok=True)
    (parsed.output_directory / "views.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (parsed.output_directory / "views.md").write_text(
        render_views(result), encoding="utf-8"
    )
    if result.model_only_questions:
        questions_path.write_text(
            json.dumps(
                [q.model_dump(mode="json") for q in result.model_only_questions],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"{len(result.model_only_questions)} findings on the cases model_only "
            f"scores need a person, in {MODEL_ONLY_QUESTIONS}"
        )
    else:
        # Questions left from an earlier scoring into this directory no longer apply.
        questions_path.unlink(missing_ok=True)
    print(parsed.output_directory / "views.md")
    return 0


def run_manifest_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases)
    manifest = manifest_from_run(
        parsed.run,
        cases,
        parsed.experiment_id,
        parsed.arm,
        parsed.scoring,
        parsed.view,
        dataset_version(parsed.cases, cases),
        parsed.repository,
        parsed.declared_change,
    )
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    parsed.output.write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{parsed.output}: fill in memory_version, memory_source_pull_requests and "
        "seed if they apply"
    )
    return 0


def run_ablation_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases)
    # As in rescore: a later file may replace a decision the current labels made stale.
    decisions, replaced = resolve_match_decisions(
        parsed.match_decisions,
        label_kinds_by_case(cases),
        label_replacements_by_case(cases),
    )
    comparison = compare_arms(
        cases,
        parsed.baseline_run,
        parsed.candidate_run,
        # utf-8-sig: the arm's owner edits a manifest by hand, maybe in Notepad.
        ExperimentManifest.model_validate_json(
            parsed.baseline_manifest.read_text(encoding="utf-8-sig")
        ),
        ExperimentManifest.model_validate_json(
            parsed.candidate_manifest.read_text(encoding="utf-8-sig")
        ),
        parsed.split,
        EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        baseline_sources=(
            load_source_records(parsed.baseline_sources)
            if parsed.baseline_sources is not None
            else None
        ),
        candidate_sources=(
            load_source_records(parsed.candidate_sources)
            if parsed.candidate_sources is not None
            else None
        ),
        decisions=decisions,
        allow_unverified_inputs=parsed.allow_unverified_inputs,
        replaced_decisions=replaced,
        duplicate_groups=load_duplicate_groups(parsed.duplicates),
    )
    parsed.output_directory.mkdir(parents=True, exist_ok=True)
    (parsed.output_directory / "comparison.json").write_text(
        comparison.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (parsed.output_directory / "comparison.md").write_text(
        render_comparison(comparison), encoding="utf-8"
    )
    print(parsed.output_directory / "comparison.md")
    return 0


def run_split_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases, allow_unadjudicated=True)
    both = set(parsed.calibration) & set(parsed.held_out)
    if both:
        raise ValueError(f"in both splits: {sorted(both)}")
    else:
        pass
    moved = 0
    for case in cases:
        if (
            case.pull_request_number in parsed.calibration
            and case.split != "calibration"
        ):
            case.split = "calibration"
            moved += 1
        elif case.pull_request_number in parsed.held_out and case.split != "held_out":
            case.split = "held_out"
            moved += 1
        else:
            pass
    write_cases(parsed.cases, cases)
    counts = {
        split: sum(1 for case in cases if case.split == split)
        for split in ("calibration", "held_out")
    }
    print(f"{moved} cases moved; {counts}")
    return 0


def run_draft_labels_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases, allow_unadjudicated=True)
    pending = {case.pull_request_number for case in cases if case.unadjudicated}
    final_heads = {
        number: pull_request_head(parsed.repository, parsed.remote, number)
        for number in sorted(pending)
    }
    rows = draft_labels(
        cases, parsed.repository, final_heads, judge_model(parsed.model_file)
    )
    write_rows(parsed.output, rows)
    print(f"{len(rows)} comments to label written to {parsed.output}")
    return 0


def run_apply_labels_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases, allow_unadjudicated=True)
    rows = read_rows(parsed.worksheet, LabelRow)
    applied = apply_labels(cases, [row for row in rows if isinstance(row, LabelRow)])
    write_cases(parsed.cases, cases)
    pending = sum(len(case.unadjudicated) for case in cases)
    print(f"{applied} labels applied; {pending} comments still unadjudicated")
    return 0


def run_findings_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases)
    judgements = read_judgements(parsed.run)
    rows = export_findings(parsed.run, cases, judgements)
    write_rows(parsed.output, rows)
    print(f"{len(rows)} unmatched findings written to {parsed.output}")
    return 0


def read_judgements(run_directory: Path) -> dict[str, dict[str, Judgement]]:
    raw: object = json.loads((run_directory / "cases.json").read_text(encoding="utf-8"))
    judgements: dict[str, dict[str, Judgement]] = {}
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and isinstance(entry.get("judgements"), dict):
                judgements[str(entry["sample_id"])] = {
                    str(key): Judgement.model_validate(value)
                    for key, value in entry["judgements"].items()
                }
            else:
                pass
    else:
        pass
    return judgements


def run_apply_findings_command(parsed: argparse.Namespace) -> int:
    cases = load_cases(parsed.cases)
    rows = read_rows(parsed.worksheet, FindingRow)
    calibration = apply_findings(
        cases, [row for row in rows if isinstance(row, FindingRow)], parsed.source
    )
    write_cases(parsed.cases, cases)
    print(calibration.summary())
    for sample_id, finding_id, verdict, decision in calibration.disagreements:
        print(
            f"  judge said {verdict}, person decided {decision}: {sample_id} {finding_id}"
        )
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
