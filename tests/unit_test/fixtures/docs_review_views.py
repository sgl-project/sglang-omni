# SPDX-License-Identifier: Apache-2.0
"""Shared runs, reports and cases for the docs review views tests."""

from __future__ import annotations

import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase
from scripts.docs_review.views import ViewFigures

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


def figure(result_figures: list[ViewFigures], view: str, split: str) -> ViewFigures:
    return next(f for f in result_figures if f.view == view and f.split == split)
