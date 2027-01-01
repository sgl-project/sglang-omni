# SPDX-License-Identifier: Apache-2.0
"""Shared runs and labels for the docs review rescore tests."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.docs_review.matching import ReplayDefect, finding_key
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase
from tests.unit_test.fixtures.docs_review_replay import GUIDE, make_finding

PORT_NOTE = "The launch command documents port 8000, but the server listens on 8080."


PORT_CLAIM = "The guide documents port 8000 while the server listens on port 8080."


FLAG_NOTE = "The --stage-arg flag does not exist in the command line parser."


FLAG_CLAIM = "No --stage-arg flag exists; the command line parser rejects it."


def claimed(line: int, claim: str) -> Finding:
    return make_finding("DOCS_MATCH_CODE", line, line, "quoted text").model_copy(
        update={"claim": claim}
    )


def labels(**kinds: str | None) -> list[ReplayDefect]:
    """The port label on line 5 and the flag label on line 12, each of the kind given; None leaves it out."""
    notes = {"port": (5, PORT_NOTE), "flag": (12, FLAG_NOTE)}
    return [
        ReplayDefect(
            defect_id=defect_id,
            rule_id="DOCS_MATCH_CODE",
            file_path=GUIDE,
            line_start=notes[defect_id][0],
            line_end=notes[defect_id][0],
            kind=kind,  # type: ignore[arg-type]
            note=notes[defect_id][1],
        )
        for defect_id, kind in kinds.items()
        if kind is not None
    ]


PORT_FINDING = claimed(5, PORT_CLAIM)


# The flag finding is off the flag label's lines, so no rule credits it: only a
# judge's verdict or a person's decision can.
FLAG_FINDING = claimed(20, FLAG_CLAIM)


FLAG_KEY = finding_key(FLAG_FINDING)


def complete_report(case: ReplayCase, findings: list[Finding]) -> Report:
    return Report(
        advisory=True,
        execution="complete",
        outcome="findings",
        review_input_sha256="input",
        policy_version="2026-12-14.1",
        prompt_version="prompt",
        repository_identity="repo",
        base_commit_sha=case.base_commit_sha,
        head_commit_sha=case.head_commit_sha,
        merge_base_commit_sha=case.base_commit_sha,
        reviewed_paths=[GUIDE],
        findings=findings,
        check_results=[],
        author_confirmation="",
        usage_cost_cents=0,
        incomplete_reason="",
    )


def synthetic_run(
    root: Path,
    case: ReplayCase,
    judgements: dict[str, dict[str, object]] | None = None,
    findings: list[Finding] | None = None,
) -> Path:
    """A saved run of one complete review of the port and flag findings, or of these findings, as replay writes it, with no repository or model."""
    report = complete_report(
        case, findings if findings is not None else [PORT_FINDING, FLAG_FINDING]
    )
    (root / case.sample_id).mkdir(parents=True)
    (root / case.sample_id / "report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (root / "baseline.json").write_text(
        json.dumps({"matching": "file and lines", "run_id": "synthetic"}),
        encoding="utf-8",
    )
    row = {
        "sample_id": case.sample_id,
        "execution": "complete",
        "input_sha256": case.input_sha256,
        "latency_seconds": 1.0,
        "request_count": 1,
        "judgements": judgements or {},
    }
    (root / "cases.json").write_text(json.dumps([row]), encoding="utf-8")
    return root


OTHER_NOTE = "The install section names the wrong wheel version for this release."


def flag_label(
    defect_id: str = "flag",
    kind: str = "defect",
    note: str = FLAG_NOTE,
    replaces: list[str] | None = None,
) -> ReplayDefect:
    return ReplayDefect(
        defect_id=defect_id,
        rule_id="DOCS_MATCH_CODE",
        file_path=GUIDE,
        line_start=12,
        line_end=12,
        kind=kind,  # type: ignore[arg-type]
        note=note,
        replaces=replaces or [],
    )


PORT_ONLY = labels(port="defect")
