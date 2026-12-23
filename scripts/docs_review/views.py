# SPDX-License-Identifier: Apache-2.0
"""Score one saved run from several points of view, each with its own scope and denominators.

- legacy: every finding of the report, as the published v1 to v1.2 figures
  counted them. It must equal rescore on the same labels and protocol.
- model_only: the findings of the model reviewer, on the technical labels.
- audit_only: the findings of the deterministic audit (audit.py), on labels
  of the audit's own rules. Without such labels it reports counts only and
  marks every metric not computable.
- e2e_technical: the whole reviewer on the technical labels. Audit findings
  are process checks and are out of this scope; findings of unknown source
  are scored and named in a coverage warning. This is not the whole
  system's figure: process compliance is not in it.

A view never fills a metric it cannot support: a precision without any
scored finding, a recall without any labeled defect, or any audit metric
without audit labels is reported as not computable, with the reason.

Duplicate groups say which findings report one underlying issue. Only a
group a person confirmed merges findings; a candidate group is listed and
merges nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scripts.docs_review.audit_labels import AuditLabelSet, AuditMetric, score_audit
from scripts.docs_review.evaluate import (
    EvaluationReport,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.matching import ReplacedDecision, ScoringProtocol, finding_key
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import (
    LINES_AND_RULE_MATCHING,
    SPLITS,
    CaseResult,
    ReplayCase,
    Split,
    score_report,
)
from scripts.docs_review.sources import (
    FindingSource,
    FindingSourceRecord,
    SourceRecords,
    sources_for_report,
)

ViewName = Literal["legacy", "model_only", "audit_only", "e2e_technical"]
VIEWS: tuple[ViewName, ...] = ("legacy", "model_only", "audit_only", "e2e_technical")
VIEWS_SCHEMA = "evaluation-views/1"
# Findings of these rules from the model are kept out of the technical views
# exactly as the case's ignored_rule_ids keeps them out of legacy, and are
# listed as pending scope: some may describe a documentation defect.
PROCESS_RULE_IDS = frozenset({"CONTRIBUTOR_CHECKLIST"})
NotComputable = Literal["not_computable"]


class DuplicateGroup(BaseModel):
    """Findings of one case that may report one underlying issue."""

    group_id: str
    sample_id: str
    head_commit_sha: str
    finding_ids: list[str] = Field(min_length=2)
    status: Literal["confirmed", "candidate", "rejected"] = "candidate"
    decided_by: str = ""
    note: str = ""


class Metric(BaseModel):
    value: float | NotComputable
    reason: str = ""


class ViewFigures(BaseModel):
    """One view on one split; every count says what it was counted over."""

    view: ViewName
    split: Split | Literal["total"]
    case_count: int
    complete_case_count: int
    completion_rate: Metric
    true_positive_count: int | None
    false_positive_count: int | None
    false_negative_count: int | None
    precision: Metric
    recall: Metric
    f1: Metric
    false_positives_per_case: Metric
    scored_finding_count: int
    out_of_scope_finding_count: int
    pending_scope_finding_count: int
    unknown_source_finding_count: int
    undecided_finding_count: int
    merged_duplicate_count: int
    finding_count_by_source: dict[str, int]
    warnings: list[str] = Field(default_factory=list)
    # audit_only with audit labels: the sampling, coverage and per-rule detail.
    audit_detail: dict[str, object] | None = None


@dataclass(kw_only=True)
class ViewCase:
    """How one case scores in one view."""

    sample_id: str
    split: Split
    complete: bool
    result: CaseResult | None
    out_of_scope: list[str] = field(default_factory=list)
    pending_scope: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    merged: dict[str, str] = field(default_factory=dict)
    by_source: dict[str, int] = field(default_factory=dict)
    head_commit_sha: str = ""
    fired_rules: set[str] = field(default_factory=set)


def metric(numerator: float, denominator: float, what: str) -> Metric:
    if denominator == 0:
        return Metric(value="not_computable", reason=f"no {what}")
    else:
        return Metric(value=round(numerator / denominator, 6))


def f1_of(precision: Metric, recall: Metric) -> Metric:
    if precision.value == "not_computable" or recall.value == "not_computable":
        return Metric(
            value="not_computable", reason="precision or recall is not computable"
        )
    elif precision.value + recall.value == 0:
        return Metric(value=0.0)
    else:
        p, r = precision.value, recall.value
        return Metric(value=round(2 * p * r / (p + r), 6))


def keep_in_view(
    view: ViewName, source: FindingSource, rule_id: str
) -> Literal["scored", "out_of_scope", "pending_scope", "excluded"]:
    """What a finding of this source and rule is in this view."""
    if view == "legacy":
        return "scored"
    elif view == "audit_only":
        return "scored" if source == "deterministic_audit" else "excluded"
    elif source == "deterministic_audit":
        return "out_of_scope"
    elif source == "unknown" and view == "model_only":
        return "excluded"
    elif rule_id in PROCESS_RULE_IDS:
        return "pending_scope"
    else:
        return "scored"


def merge_confirmed_duplicates(
    result: CaseResult, groups: list[DuplicateGroup], kept_ids: set[str]
) -> dict[str, str]:
    """Findings to drop because a confirmed group already counts them: id -> the id that stands for the group.

    A group member that was credited (caught, repeat or neutral) stands for
    the group; otherwise the first member in report order does, and the other
    false positives of the group are dropped.
    """
    outcome_by_id = {r.finding_id: r.outcome for r in result.match_records}
    order = [finding_key(f) for f in result.report.findings]
    dropped: dict[str, str] = {}
    for group in groups:
        if group.status != "confirmed":
            continue
        else:
            members = [i for i in order if i in group.finding_ids and i in kept_ids]
        if len(members) < 2:
            continue
        else:
            credited = [
                i
                for i in members
                if outcome_by_id.get(i) in ("caught", "repeat", "neutral")
            ]
        representative = credited[0] if credited else members[0]
        for member in members:
            if member != representative and outcome_by_id.get(member) in (
                "false_positive",
                "undecided",
            ):
                dropped[member] = representative
            else:
                pass
    return dropped


def score_view_case(
    view: ViewName,
    case: ReplayCase,
    report: Report,
    sources: list[FindingSourceRecord],
    scoring: ScoringProtocol,
    decisions: dict[str, str] | None,
    groups: list[DuplicateGroup],
    require_rule: bool = False,
) -> ViewCase:
    if len(sources) != len(report.findings):
        raise ValueError(f"{case.sample_id}: one source per finding is required")
    else:
        pass
    view_case = ViewCase(
        sample_id=case.sample_id,
        split=case.split,
        complete=report.execution == "complete",
        result=None,
        head_commit_sha=case.head_commit_sha,
    )
    kept: list[Finding] = []
    for finding, record in zip(report.findings, sources):
        view_case.by_source[record.finding_source] = (
            view_case.by_source.get(record.finding_source, 0) + 1
        )
        place = keep_in_view(view, record.finding_source, finding.rule_id)
        if record.finding_source == "unknown":
            view_case.unknown.append(record.finding_id)
        else:
            pass
        if place == "scored":
            kept.append(finding)
            view_case.fired_rules.add(finding.rule_id)
        elif place == "out_of_scope":
            view_case.out_of_scope.append(record.finding_id)
        elif place == "pending_scope":
            view_case.pending_scope.append(record.finding_id)
        else:
            pass
    if not view_case.complete:
        return view_case
    else:
        pass
    filtered = report.model_copy(update={"findings": kept})
    result = score_report(case, filtered, scoring, require_rule, decisions)
    # legacy reproduces the published figures, which merged nothing.
    dropped = (
        {}
        if view == "legacy"
        else merge_confirmed_duplicates(result, groups, {finding_key(f) for f in kept})
    )
    if dropped:
        merged_report = report.model_copy(
            update={"findings": [f for f in kept if finding_key(f) not in dropped]}
        )
        result = score_report(case, merged_report, scoring, require_rule, decisions)
    else:
        pass
    view_case.result = result
    view_case.merged = dropped
    return view_case


def as_metric(value: AuditMetric) -> Metric:
    return Metric(value=value.value, reason=value.reason)


def figures_of(
    view: ViewName,
    split: Split | Literal["total"],
    cases: list[ViewCase],
    thresholds: EvaluationThresholds,
    audit_labels: AuditLabelSet | None = None,
    allow_partial_audit: bool = False,
) -> ViewFigures:
    complete = [c for c in cases if c.complete and c.result is not None]
    by_source: dict[str, int] = {}
    for c in cases:
        for source, count in c.by_source.items():
            by_source[source] = by_source.get(source, 0) + count
    scored_findings = sum(
        len(c.result.report.findings) - len(c.result.ignored)
        for c in complete
        if c.result is not None
    )
    warnings: list[str] = []
    unknown_count = sum(len(c.unknown) for c in cases)
    if unknown_count and view == "e2e_technical":
        warnings.append(
            f"{unknown_count} findings of unknown source are scored in this view"
        )
    elif unknown_count and view in ("model_only", "audit_only"):
        warnings.append(
            f"{unknown_count} findings of unknown source are left out of this view"
        )
    else:
        pass
    common = dict(
        view=view,
        split=split,
        case_count=len(cases),
        complete_case_count=len(complete),
        completion_rate=metric(len(complete), len(cases), "cases"),
        scored_finding_count=scored_findings,
        out_of_scope_finding_count=sum(len(c.out_of_scope) for c in cases),
        pending_scope_finding_count=sum(len(c.pending_scope) for c in cases),
        unknown_source_finding_count=unknown_count,
        undecided_finding_count=sum(
            len(c.result.undecided) for c in complete if c.result is not None
        ),
        merged_duplicate_count=sum(len(c.merged) for c in cases),
        finding_count_by_source=by_source,
    )
    if view == "audit_only" and audit_labels is not None:
        in_split = {(c.sample_id, c.head_commit_sha) for c in cases}
        restricted = audit_labels.model_copy(
            update={"sample": [key for key in audit_labels.sample if key in in_split]}
        )
        fired = {
            (c.sample_id, c.head_commit_sha): c.fired_rules for c in cases if c.complete
        }
        score = score_audit(restricted, fired, allow_partial=allow_partial_audit)
        if score.partial:
            warnings.append(
                f"audit metrics cover {score.final_label_count} of "
                f"{score.expected_label_count} sampled case-rule labels"
            )
        else:
            pass
        warnings.append(f"audit labels sampled as: {score.sampling}")
        return ViewFigures(
            **common,
            true_positive_count=score.true_positive_count,
            false_positive_count=score.false_positive_count,
            false_negative_count=score.false_negative_count,
            precision=as_metric(score.precision),
            recall=as_metric(score.recall),
            f1=as_metric(score.f1),
            false_positives_per_case=Metric(
                value="not_computable",
                reason="audit labels are scored per sampled case and rule",
            ),
            warnings=warnings,
            audit_detail={
                "sampled_case_count": score.sampled_case_count,
                "final_label_count": score.final_label_count,
                "expected_label_count": score.expected_label_count,
                "true_negative_count": score.true_negative_count,
                "not_applicable_count": score.not_applicable_count,
                "fired_where_not_applicable": score.fired_where_not_applicable,
                "missing_labels": score.missing_labels,
            },
        )
    elif view == "audit_only":
        missing = Metric(
            value="not_computable",
            reason="no labels of the audit's rules: the technical labels do not judge pull request process",
        )
        return ViewFigures(
            **common,
            true_positive_count=None,
            false_positive_count=None,
            false_negative_count=None,
            precision=missing,
            recall=missing,
            f1=missing,
            false_positives_per_case=missing,
            warnings=warnings,
        )
    else:
        pass
    evaluation: EvaluationReport = evaluate_samples(
        [c.result.sample for c in complete if c.result is not None], thresholds
    )
    tp = evaluation.true_positive_count
    fp = evaluation.false_positive_count
    fn = evaluation.false_negative_count
    precision = metric(tp, tp + fp, "scored findings")
    recall = metric(tp, tp + fn, "labeled defects")
    return ViewFigures(
        **common,
        true_positive_count=tp,
        false_positive_count=fp,
        false_negative_count=fn,
        precision=precision,
        recall=recall,
        f1=f1_of(precision, recall),
        false_positives_per_case=metric(fp, len(complete), "complete cases"),
        warnings=warnings,
    )


class ViewsResult(BaseModel):
    schema_version: Literal["evaluation-views/1"] = VIEWS_SCHEMA
    run_id: str | None
    dataset: dict[str, object]
    scoring_protocol: ScoringProtocol
    match_decisions_count: int
    # Stale decisions a later decision file replaced, as rescore records them.
    replaced_decisions: list[ReplacedDecision] = Field(default_factory=list)
    source_records: dict[str, object]
    duplicate_groups: dict[str, int]
    figures: list[ViewFigures]
    cases: list[dict[str, object]]
    fresh_replay_required: dict[str, str]
    unverified_inputs: list[str]
    unverified_inputs_scored: bool
    without_output: list[str]


def load_duplicate_groups(path: Path | None) -> list[DuplicateGroup]:
    if path is None:
        return []
    else:
        # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
        raw: object = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of duplicate groups")
    else:
        groups = [DuplicateGroup.model_validate(item) for item in raw]
    for group in groups:
        if group.status == "confirmed" and not group.decided_by.strip():
            raise ValueError(
                f"{path}: group {group.group_id} is confirmed but names no decided_by"
            )
        else:
            pass
    return groups


def duplicate_candidates(
    case: ReplayCase, report: Report, sources: list[FindingSourceRecord]
) -> list[DuplicateGroup]:
    """Pairs of findings from different sources on overlapping lines of one file: for a person, never merged here."""
    candidates: list[DuplicateGroup] = []
    pairs = list(zip(report.findings, sources))
    for i, (first, first_source) in enumerate(pairs):
        for second, second_source in pairs[i + 1 :]:
            if (
                first_source.finding_source != second_source.finding_source
                and first.file_path == second.file_path
                and first.line_start <= second.line_end
                and second.line_start <= first.line_end
            ):
                ids = [first_source.finding_id, second_source.finding_id]
                candidates.append(
                    DuplicateGroup(
                        group_id=f"{case.sample_id}:{ids[0]}+{ids[1]}",
                        sample_id=case.sample_id,
                        head_commit_sha=case.head_commit_sha,
                        finding_ids=ids,
                        status="candidate",
                        note="different sources on overlapping lines of one file",
                    )
                )
            else:
                pass
    return candidates


def score_views(
    cases: list[ReplayCase],
    run_directory: Path,
    thresholds: EvaluationThresholds,
    scoring: ScoringProtocol,
    source_records: SourceRecords | None = None,
    decisions: dict[tuple[str, str], dict[str, str]] | None = None,
    duplicate_groups: list[DuplicateGroup] | None = None,
    allow_unverified_inputs: bool = False,
    dataset: dict[str, object] | None = None,
    require_rule: bool | None = None,
    audit_labels: AuditLabelSet | None = None,
    allow_partial_audit: bool = False,
) -> ViewsResult:
    """Every view of a saved run, on the same cases and the same reports.

    A case is used only under the conditions rescore_run applies: its report
    reviewed the same commits and, when the run recorded it, the same input.
    """
    groups = duplicate_groups or []
    summary: object = json.loads(
        (run_directory / "cases.json").read_text(encoding="utf-8")
    )
    baseline: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(summary, list) or not isinstance(baseline, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        entries = {str(entry["sample_id"]): entry for entry in summary}
    if require_rule is None:
        require_rule = baseline.get("matching") == LINES_AND_RULE_MATCHING
    else:
        pass
    unverified_inputs: list[str] = []
    per_view: dict[ViewName, list[ViewCase]] = {view: [] for view in VIEWS}
    case_rows: list[dict[str, object]] = []
    fresh_replay_required: dict[str, str] = {}
    without_output: list[str] = []
    for case in cases:
        report_path = run_directory / case.sample_id / "report.json"
        entry = entries.get(case.sample_id)
        if entry is None or not report_path.exists():
            without_output.append(case.sample_id)
            continue
        else:
            report = Report.model_validate_json(report_path.read_text(encoding="utf-8"))
        recorded_input = entry.get("input_sha256")
        if (report.base_commit_sha, report.head_commit_sha) != (
            case.base_commit_sha,
            case.head_commit_sha,
        ):
            fresh_replay_required[case.sample_id] = "the report reviewed other commits"
            continue
        elif recorded_input is not None and recorded_input != case.input_sha256:
            fresh_replay_required[case.sample_id] = (
                "the title or the text visible to the reviewer changed"
            )
            continue
        elif recorded_input is None:
            unverified_inputs.append(case.sample_id)
        else:
            pass
        if recorded_input is None and not allow_unverified_inputs:
            continue
        else:
            pass
        sources = sources_for_report(
            source_records, case.sample_id, report_path, report
        )
        case_decisions = (decisions or {}).get((case.sample_id, case.head_commit_sha))
        case_groups = [
            g
            for g in groups
            if (g.sample_id, g.head_commit_sha)
            == (case.sample_id, case.head_commit_sha)
        ]
        row: dict[str, object] = {
            "sample_id": case.sample_id,
            "split": case.split,
            "execution": report.execution,
            "findings": [
                {
                    "finding_id": record.finding_id,
                    "rule_id": record.rule_id,
                    "finding_source": record.finding_source,
                    "method": record.method,
                }
                for record in sources
            ],
            "duplicate_candidates": [
                g.finding_ids for g in duplicate_candidates(case, report, sources)
            ],
            "views": {},
        }
        for view in VIEWS:
            view_case = score_view_case(
                view,
                case,
                report,
                sources,
                scoring,
                case_decisions,
                case_groups,
                require_rule,
            )
            per_view[view].append(view_case)
            views_row = row["views"]
            assert isinstance(views_row, dict)
            views_row[view] = (
                {
                    "matched": list(view_case.result.matched),
                    "missed": list(view_case.result.missed),
                    "false_positive_ids": [
                        finding_key(f) for f in view_case.result.extra
                    ],
                    "out_of_scope": view_case.out_of_scope,
                    "pending_scope": view_case.pending_scope,
                    "merged_duplicates": view_case.merged,
                }
                if view_case.result is not None
                else {"incomplete": True}
            )
        case_rows.append(row)
    figures: list[ViewFigures] = []
    for view in VIEWS:
        for split in SPLITS:
            figures.append(
                figures_of(
                    view,
                    split,
                    [c for c in per_view[view] if c.split == split],
                    thresholds,
                    audit_labels,
                    allow_partial_audit,
                )
            )
        figures.append(
            figures_of(
                view,
                "total",
                per_view[view],
                thresholds,
                audit_labels,
                allow_partial_audit,
            )
        )
    check_same_denominators(figures)
    run_id = baseline.get("run_id")
    return ViewsResult(
        run_id=run_id if isinstance(run_id, str) else None,
        dataset=dataset or {},
        scoring_protocol=scoring,
        match_decisions_count=sum(len(v) for v in (decisions or {}).values()),
        source_records=(
            {
                "provided": True,
                "run_id": source_records.run_id,
                "counts": source_records.counts(),
            }
            if source_records is not None
            else {"provided": False, "method": "marker, recovered while scoring"}
        ),
        duplicate_groups={
            status: sum(1 for g in groups if g.status == status)
            for status in ("confirmed", "candidate", "rejected")
        },
        figures=figures,
        cases=case_rows,
        fresh_replay_required=fresh_replay_required,
        unverified_inputs=unverified_inputs,
        unverified_inputs_scored=allow_unverified_inputs,
        without_output=without_output,
    )


def check_same_denominators(figures: list[ViewFigures]) -> None:
    """Every view counts the same cases on each split; a view that drops cases would not be comparable."""
    by_split: dict[str, set[tuple[int, int]]] = {}
    for figure in figures:
        by_split.setdefault(figure.split, set()).add(
            (figure.case_count, figure.complete_case_count)
        )
    uneven = {
        split: sorted(counts) for split, counts in by_split.items() if len(counts) > 1
    }
    if uneven:
        raise ValueError(f"the views counted different cases: {uneven}")
    else:
        pass


def render_views(result: ViewsResult) -> str:
    def shown(m: Metric) -> str:
        return "n/c" if m.value == "not_computable" else f"{m.value:.2f}"

    lines = [
        "# Evaluation views",
        "",
        f"Scoring protocol `{result.scoring_protocol}`; "
        f"{result.match_decisions_count} match decisions; "
        f"dataset `{result.dataset.get('version', 'unrecorded')}`.",
    ]
    if result.replaced_decisions:
        lines.append(
            f"{len(result.replaced_decisions)} stale decisions were replaced by later "
            "ones; views.json lists them under replaced_decisions."
        )
    else:
        pass
    lines.extend(
        [
            "",
            "| view | split | complete/cases | TP | FP | FN | precision | recall | F1 | FP per case | out of scope | pending scope | unknown | merged |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for f in result.figures:
        counts = [
            "n/c" if value is None else str(value)
            for value in (
                f.true_positive_count,
                f.false_positive_count,
                f.false_negative_count,
            )
        ]
        lines.append(
            f"| {f.view} | {f.split} | {f.complete_case_count}/{f.case_count} | "
            + " | ".join(counts)
            + f" | {shown(f.precision)} | {shown(f.recall)} | {shown(f.f1)} | "
            f"{shown(f.false_positives_per_case)} | {f.out_of_scope_finding_count} | "
            f"{f.pending_scope_finding_count} | {f.unknown_source_finding_count} | "
            f"{f.merged_duplicate_count} |"
        )
    lines.append("")
    lines.append(
        "n/c: not computable; `views.json` gives the reason. legacy repeats the "
        "published scoring; model_only and e2e_technical use the technical labels; "
        "audit_only needs labels of the audit's rules. e2e_technical is not the "
        "whole system: process compliance is outside it."
    )
    warnings = sorted({w for f in result.figures for w in f.warnings})
    if warnings:
        lines.append("")
        lines.extend(f"- Warning: {w}" for w in warnings)
    else:
        pass
    lines.append("")
    return "\n".join(lines)
