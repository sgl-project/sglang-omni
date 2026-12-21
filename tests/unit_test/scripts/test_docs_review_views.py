# SPDX-License-Identifier: Apache-2.0
"""Finding sources, on synthetic saved runs only."""

from __future__ import annotations

import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import (
    ReplayDefect,
)
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase
from scripts.docs_review.sources import (
    AuditRerun,
    recover_by_marker,
    recover_case_sources,
)

THRESHOLDS = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)
GUIDE = "docs/cookbook/guide.md"
BASE, HEAD = "a" * 40, "b" * 40
PORT_NOTE = "The launch command documents port 8000, but the server listens on 8080."
PORT_CLAIM = "The guide documents port 8000 while the server listens on port 8080."


def finding(
    rule_id: str,
    line: int,
    claim: str,
    relation: str = "undetermined",
    path: str = GUIDE,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=path,
        line_start=line,
        line_end=line,
        quote="quoted text",
        claim=claim,
        evidence_file_path=path,
        evidence_line_start=line,
        evidence_line_end=line,
        evidence_quote="quoted text",
        impact="Readers cannot follow the step.",
        suggested_fix="Fix it.",
        change_relation=relation,  # type: ignore[arg-type]
        certainty="supported",
    )


def audit_pe(line: int = 1) -> Finding:
    return finding(
        "PERFORMANCE_EVIDENCE",
        line,
        "The documentation claims a speedup without comparable evidence.",
        relation="introduced",
    )


def audit_cc() -> Finding:
    return finding(
        "CONTRIBUTOR_CHECKLIST", 1, "Checklist is missing.", relation="introduced"
    )


def model(rule_id: str, line: int, claim: str) -> Finding:
    return finding(rule_id, line, claim)


def port_label(kind: str = "defect") -> ReplayDefect:
    return ReplayDefect(
        defect_id="port",
        rule_id="DOCS_MATCH_CODE",
        file_path=GUIDE,
        line_start=5,
        line_end=5,
        kind=kind,  # type: ignore[arg-type]
        note=PORT_NOTE,
    )


def make_case(
    sample_id: str,
    labels: list[ReplayDefect] | None = None,
    split: str = "held_out",
) -> ReplayCase:
    return ReplayCase(
        sample_id=sample_id,
        pull_request_number=zlib.crc32(sample_id.encode()) % 10_000 + 1,
        base_commit_sha=BASE,
        head_commit_sha=HEAD,
        review_cutoff_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        split=split,  # type: ignore[arg-type]
        labeled_defects=labels if labels is not None else [port_label()],
        ignored_rule_ids=["CONTRIBUTOR_CHECKLIST"],
    )


def make_report(findings: list[Finding], complete: bool = True) -> Report:
    return Report(
        advisory=True,
        execution="complete" if complete else "incomplete",
        outcome=(
            ("findings" if findings else "no_findings") if complete else "incomplete"
        ),
        review_input_sha256="input",
        policy_version="2026-12-14.1",
        prompt_version="prompt",
        repository_identity="repo",
        base_commit_sha=BASE,
        head_commit_sha=HEAD,
        merge_base_commit_sha=BASE,
        reviewed_paths=[GUIDE],
        findings=findings,
        check_results=[],
        author_confirmation="",
        usage_cost_cents=0,
        incomplete_reason="" if complete else "the model failed",
    )


def write_run(
    root: Path,
    reports: list[tuple[ReplayCase, Report | dict[str, object]]],
) -> Path:
    """A saved run as replay writes it; a dict report is written as raw JSON."""
    root.mkdir(parents=True)
    (root / "baseline.json").write_text(
        json.dumps({"matching": "file and lines", "run_id": "synthetic-run"}),
        encoding="utf-8",
    )
    rows = []
    for case, report in reports:
        directory = root / case.sample_id
        directory.mkdir()
        if isinstance(report, Report):
            text = report.model_dump_json(indent=2)
            execution = report.execution
        else:
            text = json.dumps(report, indent=2)
            execution = str(report["execution"])
        (directory / "report.json").write_text(text, encoding="utf-8")
        rows.append(
            {
                "sample_id": case.sample_id,
                "execution": execution,
                "input_sha256": case.input_sha256,
                "latency_seconds": 1.0,
                "request_count": 1,
            }
        )
    (root / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    return root




def test_the_audit_prefix_and_the_model_findings_are_told_apart() -> None:
    findings = [
        audit_cc(),
        audit_pe(),
        model("PERFORMANCE_EVIDENCE", 9, "No benchmark backs the 2x claim."),
    ]

    records = recover_by_marker(findings)

    assert [r.finding_source for r in records] == [
        "deterministic_audit",
        "deterministic_audit",
        "model_reviewer",
    ]
    assert {r.method for r in records} == {"marker"}
    # The rule id alone could not have told the two PERFORMANCE_EVIDENCE apart.
    assert records[1].rule_id == records[2].rule_id


@pytest.mark.parametrize(
    "findings",
    [
        # An audit-shaped finding after a model finding is not in the prefix.
        [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
        # A leading introduced finding under a rule the audit never reports.
        [finding("DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="introduced")],
        # A marker neither part of the reviewer writes.
        [finding("DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="worsened")],
    ],
    ids=[
        "introduced after a model finding",
        "introduced under a model rule",
        "other marker",
    ],
)
def test_a_finding_the_marker_cannot_place_is_unknown(findings: list[Finding]) -> None:
    records = recover_by_marker(findings)

    assert records[-1].finding_source == "unknown"
    assert records[-1].method is None
    assert records[-1].reason


def test_a_native_source_field_wins_and_evidence_does_not_change_it(
    tmp_path: Path,
) -> None:
    raw = json.loads(
        make_report(
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
        ).model_dump_json()
    )
    raw["findings"][0]["finding_source"] = "deterministic_audit"
    # A model finding whose evidence came from the audit tool is still the model's.
    raw["findings"][1]["finding_source"] = "model_reviewer"
    raw["findings"][1]["evidence_refs"] = [{"kind": "deterministic_audit"}]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    case = recover_case_sources("s", path)

    assert [(f.finding_source, f.method) for f in case.findings] == [
        ("deterministic_audit", "native"),
        ("model_reviewer", "native"),
    ]


def test_an_unrecognized_native_source_is_unknown(tmp_path: Path) -> None:
    raw = json.loads(make_report([audit_pe()]).model_dump_json())
    raw["findings"][0]["source"] = "someone"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    [record] = recover_case_sources("s", path).findings

    assert record.finding_source == "unknown"


@pytest.mark.parametrize(
    "rerun, status, method, source",
    [
        (
            AuditRerun(findings=[audit_pe()], input_hash_check="matched"),
            "matched",
            "audit_rerun",
            "deterministic_audit",
        ),
        (
            AuditRerun(findings=[audit_pe()]),
            "prefix_matched",
            "marker",
            "deterministic_audit",
        ),
        (
            AuditRerun(findings=[], input_hash_check="matched"),
            "differs",
            None,
            "unknown",
        ),
        (
            AuditRerun(reason="policy differs"),
            "not_comparable",
            "marker",
            "deterministic_audit",
        ),
    ],
    ids=[
        "reproduced",
        "reproduced without a hash check",
        "not reproduced",
        "not comparable",
    ],
)
def test_the_audit_rerun_confirms_or_withdraws_the_marker(
    tmp_path: Path,
    rerun: AuditRerun,
    status: str,
    method: str | None,
    source: str,
) -> None:
    path = tmp_path / "report.json"
    path.write_text(
        make_report(
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
        ).model_dump_json(),
        encoding="utf-8",
    )

    case = recover_case_sources("s", path, lambda report: rerun)

    assert case.audit_rerun == status
    assert (case.findings[0].method, case.findings[0].finding_source) == (
        method,
        source,
    )
