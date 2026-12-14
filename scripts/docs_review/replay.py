# SPDX-License-Identifier: Apache-2.0
"""Replay historical pull requests through the reviewer and score the findings.

A replay case pins a pull request to the revision a human reviewed, the
materials that existed at the review cutoff, and the defects the human
review found. The reviewer sees only those materials. Its findings are
matched to the labeled defects by file, rule and line overlap, and the
result is scored with the evaluation module. The summary records the
model, its settings and the prompt and policy versions, so a run is a
named baseline that a later run can be compared with.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from scripts.docs_review.evaluate import (
    EvaluationDefect,
    EvaluationMaterial,
    EvaluationReport,
    EvaluationSample,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.models import (
    BudgetConfig,
    Clock,
    DocumentationReviewer,
    Finding,
    ModelSettings,
    Report,
    ReviewRequest,
)
from scripts.docs_review.reporting import render_markdown
from scripts.docs_review.review import run_review

MaterialKind = Literal["pull_request", "comment", "evidence"]


class ReplayMaterial(BaseModel):
    """Text the reviewer may see, with the time it became available."""

    kind: MaterialKind
    available_at: datetime
    body: str


class ReplayDefect(BaseModel):
    """A defect the human review found, anchored to lines of one file."""

    defect_id: str = Field(min_length=1, pattern=r"\S")
    rule_id: str
    file_path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    accepted_rule_ids: list[str] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def check_line_order(self) -> ReplayDefect:
        if self.line_end < self.line_start:
            raise ValueError("line_end must not precede line_start")
        else:
            return self

    def accepts(self, finding: Finding) -> bool:
        rule_ids = {self.rule_id, *self.accepted_rule_ids}
        return (
            finding.file_path == self.file_path
            and finding.rule_id in rule_ids
            and finding.line_start <= self.line_end
            and finding.line_end >= self.line_start
        )

    def labeled(self) -> EvaluationDefect:
        return EvaluationDefect(
            defect_id=self.defect_id, rule_id=self.rule_id, file_path=self.file_path
        )


class ReplayCase(BaseModel):
    """One historical pull request at the revision a human reviewed."""

    sample_id: str = Field(min_length=1, pattern=r"\S")
    pull_request_number: int = Field(ge=1)
    base_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    head_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    review_cutoff_time: datetime
    labeled_defects: list[ReplayDefect] = Field(default_factory=list)
    materials: list[ReplayMaterial] = Field(default_factory=list)
    ignored_rule_ids: list[str] = Field(default_factory=list)
    include_paths: list[str] = Field(default_factory=list)
    source: str = ""

    @model_validator(mode="after")
    def check_distinct_defects(self) -> ReplayCase:
        defect_ids = [defect.defect_id for defect in self.labeled_defects]
        if len(defect_ids) != len(set(defect_ids)):
            raise ValueError(f"{self.sample_id}: defect ids must be distinct")
        else:
            return self

    def visible_text(self, kind: MaterialKind) -> str:
        bodies = [
            material.body
            for material in self.materials
            if material.kind == kind
            and material.available_at <= self.review_cutoff_time
        ]
        return "\n\n".join(bodies)


@dataclass(kw_only=True)
class CaseResult:
    case: ReplayCase
    report: Report
    sample: EvaluationSample
    matched: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    extra: list[Finding] = field(default_factory=list)
    ignored: list[Finding] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.report.execution == "complete"


@dataclass(kw_only=True)
class ReplayRun:
    results: list[CaseResult]
    evaluation: EvaluationReport
    samples: list[EvaluationSample]


def load_cases(path: Path) -> list[ReplayCase]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("cases file must be a JSON list")
    else:
        cases = [ReplayCase.model_validate(entry) for entry in raw]
    sample_ids = [case.sample_id for case in cases]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample ids must be distinct")
    else:
        return cases


def commit_is_present(repository: Path, commit_sha: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", f"{commit_sha}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def fetch_pull_request(repository: Path, remote: str, pull_request_number: int) -> None:
    """Fetch the pull request head so a squash-merged revision is reachable."""
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "fetch",
            "--no-tags",
            remote,
            f"refs/pull/{pull_request_number}/head",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip())
    else:
        pass


def ensure_commits(repository: Path, case: ReplayCase, remote: str) -> None:
    commits = (case.base_commit_sha, case.head_commit_sha)
    if all(commit_is_present(repository, commit) for commit in commits):
        return
    else:
        fetch_pull_request(repository, remote, case.pull_request_number)
    missing = [
        commit for commit in commits if not commit_is_present(repository, commit)
    ]
    if missing:
        raise RuntimeError(
            f"{case.sample_id}: commits not found after fetching "
            f"refs/pull/{case.pull_request_number}/head from {remote}: "
            + ", ".join(missing)
        )
    else:
        pass


def match_findings(
    case: ReplayCase, findings: list[Finding]
) -> tuple[list[EvaluationDefect], list[str], list[str], list[Finding], list[Finding]]:
    """Map findings to labeled defects; unmatched findings become their own ids."""
    predicted: list[EvaluationDefect] = []
    matched: list[str] = []
    extra: list[Finding] = []
    ignored: list[Finding] = []
    unlabeled_count = 0
    for finding in findings:
        if finding.rule_id in case.ignored_rule_ids:
            ignored.append(finding)
            continue
        else:
            pass
        accepting = [
            defect for defect in case.labeled_defects if defect.accepts(finding)
        ]
        if accepting:
            defect = accepting[0]
            if defect.defect_id not in matched:
                matched.append(defect.defect_id)
                predicted.append(defect.labeled())
            else:
                pass
        else:
            unlabeled_count += 1
            extra.append(finding)
            predicted.append(
                EvaluationDefect(
                    defect_id=f"unlabeled-{unlabeled_count}",
                    rule_id=finding.rule_id,
                    file_path=finding.file_path,
                )
            )
    missed = [
        defect.defect_id
        for defect in case.labeled_defects
        if defect.defect_id not in matched
    ]
    return predicted, matched, missed, extra, ignored


def replay_case(
    case: ReplayCase,
    repository: Path,
    ledger_path: Path,
    model_settings: ModelSettings | None,
    budget: BudgetConfig | None,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
) -> CaseResult:
    request = ReviewRequest(
        repository=repository,
        base_commit_sha=case.base_commit_sha,
        head_commit_sha=case.head_commit_sha,
        pull_request_number=case.pull_request_number,
        pull_request_text=case.visible_text("pull_request"),
        comment_text=case.visible_text("comment"),
        evidence_text=case.visible_text("evidence"),
        model_settings=model_settings,
        budget=budget,
        ledger_path=ledger_path,
        # A replay is deliberate: a second revision of the same pull request
        # in one ledger is a follow-up round, not an unauthorized retry.
        follow_up_authorized=True,
        include_paths=list(case.include_paths),
    )
    report = run_review(request, reviewer, clock).report
    predicted, matched, missed, extra, ignored = match_findings(case, report.findings)
    sample = EvaluationSample(
        sample_id=case.sample_id,
        review_cutoff_time=case.review_cutoff_time,
        labeled_defects=[defect.labeled() for defect in case.labeled_defects],
        predicted_defects=predicted,
        materials=[
            EvaluationMaterial(available_at=material.available_at, body=material.body)
            for material in case.materials
        ],
    )
    return CaseResult(
        case=case,
        report=report,
        sample=sample,
        matched=matched,
        missed=missed,
        extra=extra,
        ignored=ignored,
    )


def run_replay(
    cases: list[ReplayCase],
    repository: Path,
    ledger_path: Path,
    output_directory: Path,
    thresholds: EvaluationThresholds,
    model_settings: ModelSettings | None,
    budget: BudgetConfig | None,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
    remote: str = "origin",
) -> ReplayRun:
    output_directory.mkdir(parents=True, exist_ok=True)
    results: list[CaseResult] = []
    for case in cases:
        ensure_commits(repository, case, remote)
        result = replay_case(
            case, repository, ledger_path, model_settings, budget, reviewer, clock
        )
        write_case_output(output_directory / case.sample_id, result)
        results.append(result)
    samples = [result.sample for result in results if result.complete]
    evaluation = evaluate_samples(samples, thresholds)
    (output_directory / "dataset.json").write_text(
        json.dumps([sample.model_dump(mode="json") for sample in samples], indent=2)
        + "\n",
        encoding="utf-8",
    )
    (output_directory / "evaluation.json").write_text(
        evaluation.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    baseline = describe_baseline(results, model_settings)
    (output_directory / "baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "replay.md").write_text(
        render_replay(results, evaluation, baseline), encoding="utf-8"
    )
    return ReplayRun(results=results, evaluation=evaluation, samples=samples)


def render_baseline(baseline: dict[str, object]) -> list[str]:
    if baseline["model_name"] is None:
        model = "No model configured; every replay is incomplete."
    else:
        model = (
            f"Model `{baseline['model_name']}` at `{baseline['endpoint_url']}`, "
            f"{baseline['max_output_tokens']} output tokens at most"
        )
        if baseline["reasoning_effort"] is not None:
            model += f", reasoning effort `{baseline['reasoning_effort']}`"
        model += "."
    versions = []
    for label, key in (("Prompt", "prompt_versions"), ("Policy", "policy_versions")):
        values = baseline[key]
        assert isinstance(values, list)
        rendered = ", ".join(f"`{value}`" for value in values) or "-"
        versions.append(f"{label}: {rendered}")
    return ["## Baseline", "", model, "", *versions]


def describe_baseline(
    results: list[CaseResult], model_settings: ModelSettings | None
) -> dict[str, object]:
    """Name what produced the figures, so two runs can be told apart.

    The API key is read from the environment and never recorded.
    """
    baseline: dict[str, object] = {
        "model_name": model_settings.model_name if model_settings else None,
        "endpoint_url": model_settings.endpoint_url if model_settings else None,
        "max_output_tokens": (
            model_settings.max_output_tokens if model_settings else None
        ),
        "reasoning_effort": (
            model_settings.reasoning_effort if model_settings else None
        ),
        "prompt_versions": sorted({r.report.prompt_version for r in results}),
        "policy_versions": sorted({r.report.policy_version for r in results}),
        "case_count": len(results),
    }
    return baseline


def write_case_output(directory: Path, result: CaseResult) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.json").write_text(
        result.report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (directory / "report.md").write_text(
        render_markdown(result.report), encoding="utf-8"
    )


def render_replay(
    results: list[CaseResult],
    evaluation: EvaluationReport,
    baseline: dict[str, object],
) -> str:
    lines = ["# Documentation review replay", ""]
    lines.extend(render_baseline(baseline))
    lines.append("")
    complete = [result for result in results if result.complete]
    incomplete = [result for result in results if not result.complete]
    lines.append(
        f"{len(complete)} of {len(results)} replays completed; "
        f"{len(incomplete)} incomplete and left out of the figures."
    )
    lines.append("")
    lines.append(
        f"Precision {evaluation.precision:.2f} "
        f"({evaluation.precision_low:.2f} to {evaluation.precision_high:.2f}), "
        f"recall {evaluation.recall:.2f} "
        f"({evaluation.recall_low:.2f} to {evaluation.recall_high:.2f}), "
        f"{evaluation.false_positives_per_pull_request:.2f} false positives per pull request "
        f"over {evaluation.labeled_defect_count} labeled defects."
    )
    lines.append("")
    lines.append(evaluation.limitation)
    lines.append("")
    lines.append(
        "| Sample | PR | Execution | Matched | Missed | Extra | Ignored | Cost (cents) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for result in results:
        lines.append(
            f"| {result.case.sample_id} | #{result.case.pull_request_number} "
            f"| {result.report.execution} | {', '.join(result.matched) or '-'} "
            f"| {', '.join(result.missed) or '-'} | {len(result.extra)} "
            f"| {len(result.ignored)} | {result.report.usage_cost_cents} |"
        )
    for result in results:
        if result.extra or not result.complete:
            lines.append("")
            lines.append(f"## {result.case.sample_id}")
            lines.append("")
            if not result.complete:
                lines.append(f"Incomplete: {result.report.incomplete_reason}")
                lines.append("")
            else:
                pass
            for finding in result.extra:
                lines.append(
                    f"- Extra {finding.rule_id} at {finding.file_path}:"
                    f"{finding.line_start}-{finding.line_end}: {finding.claim}"
                )
        else:
            pass
    lines.append("")
    return "\n".join(lines)
