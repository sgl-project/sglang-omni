# SPDX-License-Identifier: Apache-2.0
"""Which part of the reviewer produced each finding of a saved report.

A report lists the findings of the deterministic pull request audit
(audit.py) first and the model's after them, with no field that says
which is which. The source is recovered here and kept in a separate
record next to the run; the saved report.json is never rewritten.

Three methods, strongest first:

- native: the finding carries its own source field (a later reviewer may
  add one; this module reads it from the raw JSON, so the reviewer's
  models need not change first). It is never overridden: when only some
  findings of a report carry it, only the others are placed by the marker;
- audit_rerun: audit.py of the same policy version, run again offline on
  the case's input, reproduces the findings attributed to the audit field
  by field and the review input hash matches the report's;
- marker: the audit's findings form the leading run of findings marked
  change_relation "introduced" under an audit rule, and the model's
  findings are marked "undetermined".

A finding the method cannot place, for example one marked "introduced"
after a model finding, is unknown. Unknown is never folded into either
source.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scripts.docs_review.agent import render_review_input
from scripts.docs_review.audit import POLICY_VERSION, audit_changes
from scripts.docs_review.collect import collect_changes, review_input_sha256
from scripts.docs_review.matching import finding_key
from scripts.docs_review.models import Finding, ModelSettings, Report
from scripts.docs_review.replay import ReplayCase, build_request

FindingSource = Literal["model_reviewer", "deterministic_audit", "unknown"]
SourceMethod = Literal["native", "audit_rerun", "marker"]
# matched: the findings attributed to the audit are reproduced and the input
# hash proves the same input; prefix_matched: they are reproduced but the input
# hash could not be checked or differs (for example because the model settings
# model gained a field since the run), so the input is not proven to be the same.
AuditRerunStatus = Literal[
    "not_run", "matched", "prefix_matched", "differs", "not_comparable", "failed"
]
InputHashVersion = Literal["review-input-v1", "review-input-v2"]
InputHashCheck = Literal["matched", "differs", "not_checked"]
SOURCES_SCHEMA = "finding-sources/1"
# The rules audit.py reports under; a leading "introduced" finding under any
# other rule cannot be an audit finding.
AUDIT_RULE_IDS = frozenset({"CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE"})
AUDIT_MARKER = "introduced"
MODEL_MARKER = "undetermined"
# Names a native field may have; the first one present wins.
NATIVE_SOURCE_FIELDS = ("finding_source", "source")
NATIVE_SOURCE_VALUES: dict[str, FindingSource] = {
    "model_reviewer": "model_reviewer",
    "model": "model_reviewer",
    "deterministic_audit": "deterministic_audit",
    "audit": "deterministic_audit",
}


class FindingSourceRecord(BaseModel):
    """The source of one finding, how it was decided, and why when unknown."""

    index: int = Field(ge=0)
    finding_id: str
    rule_id: str
    finding_source: FindingSource
    method: SourceMethod | None = None
    reason: str = ""


class CaseSources(BaseModel):
    sample_id: str
    head_commit_sha: str
    report_sha256: str
    policy_version: str
    audit_rerun: AuditRerunStatus = "not_run"
    input_hash_check: InputHashCheck = "not_checked"
    audit_rerun_note: str = ""
    input_hash_version: InputHashVersion | None = None
    verified_case_input_sha256: str | None = None
    findings: list[FindingSourceRecord] = Field(default_factory=list)


class SourceRecords(BaseModel):
    """finding_sources.json: the recovered sources of one run, kept beside it."""

    schema_version: Literal["finding-sources/1"] = SOURCES_SCHEMA
    run_id: str | None = None
    reviewer_commit_sha: str | None = None
    # Evidence sources are a separate question and are not recovered: a
    # saved report does not say which tool call produced its evidence.
    evidence_sources_recorded: bool = False
    cases: list[CaseSources] = Field(default_factory=list)

    def by_case(self) -> dict[tuple[str, str], CaseSources]:
        index: dict[tuple[str, str], CaseSources] = {}
        for case in self.cases:
            key = (case.sample_id, case.head_commit_sha)
            if key in index:
                raise ValueError(
                    f"{case.sample_id}: listed twice in the source records"
                )
            else:
                index[key] = case
        return index

    def counts(self) -> dict[str, int]:
        return dict(
            Counter(f.finding_source for case in self.cases for f in case.findings)
        )


class AuditRerun(BaseModel):
    """What re-running the audit on a case gave: its findings, or why there are none to compare."""

    findings: list[Finding] | None = None
    input_hash_version: InputHashVersion | None = None
    input_hash_check: InputHashCheck = "not_checked"
    reason: str = ""


def report_sha256(report_path: Path) -> str:
    """A hash of the saved report's bytes, so a record cannot be applied to another report."""
    return hashlib.sha256(report_path.read_bytes()).hexdigest()


def native_source(raw_finding: dict[str, object]) -> FindingSource | None:
    for name in NATIVE_SOURCE_FIELDS:
        value = raw_finding.get(name)
        if isinstance(value, str):
            return NATIVE_SOURCE_VALUES.get(value, "unknown")
        else:
            pass
    return None


def native_sources(
    raw_report: dict[str, object], report_path: Path
) -> list[FindingSource | None]:
    """Each finding's own source field in the saved report, None for a finding without one."""
    raw_findings = raw_report.get("findings")
    if not isinstance(raw_findings, list):
        raise ValueError(f"{report_path}: the report has no findings list")
    else:
        return [
            native_source(item) if isinstance(item, dict) else None
            for item in raw_findings
        ]


def recover_by_marker(findings: list[Finding]) -> list[FindingSourceRecord]:
    """The leading audit-rule findings marked introduced are the audit's; the rest must be the model's."""
    return recover_sources(findings, [None] * len(findings))


def recover_sources(
    findings: list[Finding], natives: list[FindingSource | None]
) -> list[FindingSourceRecord]:
    """Each finding's own source field, kept as it is, and the marker for the findings without one.

    A native source other than the audit ends the audit's leading run, as a model finding does.
    """
    records: list[FindingSourceRecord] = []
    in_audit_prefix = True
    for index, (finding, native) in enumerate(zip(findings, natives, strict=True)):
        is_audit_shape = (
            finding.change_relation == AUDIT_MARKER
            and finding.rule_id in AUDIT_RULE_IDS
        )
        source: FindingSource
        method: SourceMethod | None = "marker"
        reason = ""
        if native is not None:
            in_audit_prefix = in_audit_prefix and native == "deterministic_audit"
            source = native
            method = None if native == "unknown" else "native"
            reason = "unrecognized native source" if native == "unknown" else ""
        elif in_audit_prefix and is_audit_shape:
            source = "deterministic_audit"
        elif finding.change_relation == MODEL_MARKER:
            in_audit_prefix = False
            source = "model_reviewer"
        else:
            in_audit_prefix = False
            source = "unknown"
            method = None
            reason = (
                f"change_relation {finding.change_relation!r} under "
                f"{finding.rule_id} fits neither the audit prefix nor a model finding"
            )
        records.append(
            FindingSourceRecord(
                index=index,
                finding_id=finding_key(finding),
                rule_id=finding.rule_id,
                finding_source=source,
                method=method,
                reason=reason,
            )
        )
    return records


def recover_case_sources(
    sample_id: str,
    report_path: Path,
    audit_rerun: Callable[[Report], AuditRerun] | None = None,
) -> CaseSources:
    """The source of every finding of one saved report.

    audit_rerun, when given, re-runs the audit and compares it with the findings
    attributed to the audit. If they differ, the marker is not trusted and every
    finding it placed becomes unknown; a native source stays. Only reproduced
    findings with a matching input hash upgrade the marker's method to audit_rerun.
    """
    raw: object = json.loads(report_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"{report_path}: not a report")
    else:
        report = Report.model_validate(raw)
    natives = native_sources(raw, report_path)
    case = CaseSources(
        sample_id=sample_id,
        head_commit_sha=report.head_commit_sha,
        report_sha256=report_sha256(report_path),
        policy_version=report.policy_version,
    )
    case.findings = recover_sources(report.findings, natives)
    if audit_rerun is None:
        return case
    else:
        try:
            rerun = audit_rerun(report)
        except (OSError, RuntimeError, ValueError) as error:
            case.audit_rerun = "failed"
            case.audit_rerun_note = f"{type(error).__name__}: {error}"
            return case
    case.input_hash_version = rerun.input_hash_version
    attributed = [
        finding
        for finding, record in zip(report.findings, case.findings, strict=True)
        if record.finding_source == "deterministic_audit"
    ]
    case.input_hash_check = rerun.input_hash_check
    case.audit_rerun_note = rerun.reason
    if rerun.findings is None:
        case.audit_rerun = "not_comparable"
    elif [f.model_dump() for f in rerun.findings] == [
        f.model_dump() for f in attributed
    ]:
        if rerun.input_hash_check == "matched":
            case.audit_rerun = "matched"
            for record in case.findings:
                if record.method == "marker":
                    record.method = "audit_rerun"
                else:
                    pass
        else:
            case.audit_rerun = "prefix_matched"
    else:
        case.audit_rerun = "differs"
        case.audit_rerun_note = (
            f"the re-run audit gave {len(rerun.findings)} findings; the report "
            f"attributes {len(attributed)} to the audit, or they differ field by field"
        )
        for record, native in zip(case.findings, natives, strict=True):
            if native is None:
                record.finding_source = "unknown"
                record.method = None
                record.reason = "the audit re-run does not reproduce the report"
            else:
                pass
    return case


def recover_run_sources(
    run_directory: Path,
    sample_ids: list[str],
    audit_rerun_for: Callable[[str], Callable[[Report], AuditRerun]] | None = None,
) -> SourceRecords:
    """Source records for every case of a run that has a saved report."""
    baseline: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(baseline, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        pass
    records = SourceRecords(
        run_id=(
            baseline.get("run_id") if isinstance(baseline.get("run_id"), str) else None
        ),
        reviewer_commit_sha=(
            baseline.get("reviewer_commit_sha")
            if isinstance(baseline.get("reviewer_commit_sha"), str)
            else None
        ),
    )
    for sample_id in sample_ids:
        report_path = run_directory / sample_id / "report.json"
        if not report_path.exists():
            continue
        else:
            pass
        rerun = audit_rerun_for(sample_id) if audit_rerun_for is not None else None
        records.cases.append(recover_case_sources(sample_id, report_path, rerun))
    return records


def load_source_records(path: Path) -> SourceRecords:
    return SourceRecords.model_validate_json(path.read_text(encoding="utf-8"))


def sources_for_report(
    records: SourceRecords | None,
    sample_id: str,
    report_path: Path,
    report: Report,
    natives: list[FindingSource | None],
) -> list[FindingSourceRecord]:
    """The source of each finding of this report: from the records when they match its bytes.

    Without records, each finding's own source field (natives) and the marker for the rest, as sources records them without an audit re-run, so a native field counts the same with or without records.
    """
    if records is None:
        return recover_sources(report.findings, natives)
    else:
        case = records.by_case().get((sample_id, report.head_commit_sha))
    if case is None:
        return [
            FindingSourceRecord(
                index=index,
                finding_id=finding_key(finding),
                rule_id=finding.rule_id,
                finding_source="unknown",
                reason="the source records have no entry for this case",
            )
            for index, finding in enumerate(report.findings)
        ]
    elif case.report_sha256 != report_sha256(report_path):
        raise ValueError(
            f"{sample_id}: the source records were made from another report "
            "(report_sha256 differs); recover the sources again"
        )
    elif [f.finding_id for f in case.findings] != [
        finding_key(f) for f in report.findings
    ]:
        raise ValueError(f"{sample_id}: the source records list other findings")
    else:
        return list(case.findings)


def audit_rerun_for_case(
    case: ReplayCase,
    repository: Path,
    model_settings: ModelSettings | None,
    *,
    input_hash_version: InputHashVersion = "review-input-v2",
) -> Callable[[Report], AuditRerun]:
    """Re-run this checkout's audit on the case's input, offline; a reason instead when the result would not say anything.

    The audit must be the same policy version as the report's. With the
    run's model settings, the review input hash is also recomputed, which
    proves the input is the one the report reviewed; without them only the
    audit findings are compared.
    """

    if input_hash_version not in ("review-input-v1", "review-input-v2"):
        raise ValueError(f"unknown input hash version {input_hash_version!r}")

    def rerun(report: Report) -> AuditRerun:
        if (case.base_commit_sha, case.head_commit_sha) != (
            report.base_commit_sha,
            report.head_commit_sha,
        ):
            return AuditRerun(reason="the case and report refer to different commits")
        if report.policy_version != POLICY_VERSION:
            return AuditRerun(
                reason=f"the report's audit policy {report.policy_version!r} is not "
                f"this checkout's {POLICY_VERSION}"
            )
        else:
            request = build_request(
                case, repository, Path("unused-ledger"), model_settings, None
            )
        try:
            changes = collect_changes(request)
        except (OSError, RuntimeError, ValueError) as error:
            return AuditRerun(
                reason=f"the case cannot be collected: {type(error).__name__}: {error}"
            )
        findings = audit_changes(changes, request.pull_request_text)
        if model_settings is not None:
            review_input = render_review_input(
                request.repository,
                request.base_commit_sha,
                request.head_commit_sha,
                request.pull_request_number,
                request.pull_request_title,
                request.pull_request_text,
            )
            # Use the saved identity only as hash data. All git operations use the local checkout.
            recomputed = review_input_sha256(
                replace(changes, repository_identity=report.repository_identity),
                request,
                review_input,
                report.prompt_version,
                POLICY_VERSION,
                legacy_model_settings=input_hash_version == "review-input-v1",
            )
            if (
                report.repository_identity
                and changes.merge_base_commit_sha == report.merge_base_commit_sha
                and recomputed == report.review_input_sha256
            ):
                return AuditRerun(
                    findings=findings,
                    input_hash_check="matched",
                    input_hash_version=input_hash_version,
                )
            else:
                return AuditRerun(
                    findings=findings,
                    input_hash_check="differs",
                    input_hash_version=input_hash_version,
                    reason="input not verified against the saved repository identity, "
                    "merge base, rendered diff and model settings; check the input hash version",
                )
        else:
            return AuditRerun(
                findings=findings,
                reason="no model settings given, so the input hash was not checked",
            )

    return rerun
