# SPDX-License-Identifier: Apache-2.0
"""Shared replay runs and cases for the docs review gate tests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.mine import write_cases
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase, freeze_dataset, load_cases
from scripts.review_docs import main

CASE_COUNT = 20


VIEW_DATASET = {
    "version": "v1.2",
    "cases_sha256": "dataset-a",
    "labels_sha256": "labels-a",
}


# Who confirmed the thresholds, and the formal view, the cases, the split, the protocol, the decisions and the groups a binding verdict needs.
ENFORCE_CONFIRMED = {
    "mode": "enforce",
    "thresholds_confirmed_by": "maintainer",
    "thresholds_confirmed_on": "2027-01-01",
    "required_view": "model_only",
    "required_cases_sha256": VIEW_DATASET["cases_sha256"],
    "required_split": "held_out",
    "required_scoring_protocol": "evidence-v2",
    "required_match_decisions_sha256": "none",
    "required_duplicate_groups_sha256": "none",
}


GUIDE = "docs/cookbook/guide.md"


PERFORMANCE_LABEL = ReplayDefect(
    defect_id="perf",
    rule_id="PERFORMANCE_EVIDENCE",
    file_path=GUIDE,
    line_start=1,
    line_end=1,
    kind="defect",
    note="The 2x speedup has no comparable benchmark.",
)


PORT_LABEL = ReplayDefect(
    defect_id="port",
    rule_id="DOCS_MATCH_CODE",
    file_path=GUIDE,
    line_start=5,
    line_end=5,
    kind="defect",
    note="The launch command documents port 8000, but the server listens on 8080.",
)


def replay_cases(
    root: Path,
    count: int = CASE_COUNT,
    labels: list[ReplayDefect] | None = None,
) -> Path:
    """Frozen cases with a performance and a port defect each, or these labels, as a cases directory with its manifest."""
    cases = [
        ReplayCase(
            sample_id=f"case-{i:02d}",
            pull_request_number=200 + i,
            base_commit_sha="a" * 40,
            head_commit_sha="b" * 40,
            review_cutoff_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
            labeled_defects=(
                labels if labels is not None else [PERFORMANCE_LABEL, PORT_LABEL]
            ),
            ignored_rule_ids=["CONTRIBUTOR_CHECKLIST"],
        )
        for i in range(count)
    ]
    path = root / "replay_cases"
    write_cases(path, cases)
    freeze_dataset(path, "synthetic-1", datetime(2026, 12, 2, tzinfo=timezone.utc))
    return path


def review_finding(
    rule_id: str, line: int, claim: str, relation: str = "undetermined"
) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=GUIDE,
        line_start=line,
        line_end=line,
        quote="quoted text",
        claim=claim,
        evidence_file_path=GUIDE,
        evidence_line_start=line,
        evidence_line_end=line,
        evidence_quote="quoted text",
        impact="Readers cannot follow the step.",
        suggested_fix="Fix it.",
        change_relation=relation,  # type: ignore[arg-type]
        certainty="supported",
    )


def write_replay_run(
    root: Path,
    name: str,
    prompt: str,
    audit: set[int],
    model_performance: set[int],
    model_port: set[int],
    unattributed: set[int] | None = None,
    undecided: set[int] | None = None,
    false_positives: set[int] | None = None,
) -> Path:
    """A saved replay run: the audit's performance finding leads (marked introduced), the model's findings follow and name the run.

    An undecided finding sits on the port label's line but describes something else; a false positive sits on no label.
    """
    findings_by_case: dict[int, list[Finding]] = {}
    for i in range(len(load_cases(root / "replay_cases"))):
        findings_by_case[i] = [
            *(
                [
                    review_finding(
                        "PERFORMANCE_EVIDENCE",
                        1,
                        "The documentation claims a speedup without comparable evidence.",
                        relation="introduced",
                    )
                ]
                if i in audit
                else []
            ),
            *(
                [
                    review_finding(
                        "PERFORMANCE_EVIDENCE",
                        1,
                        f"No benchmark backs the 2x claim ({name}).",
                    )
                ]
                if i in model_performance
                else []
            ),
            *(
                [
                    review_finding(
                        "DOCS_MATCH_CODE",
                        5,
                        f"The guide says port 8000, the server uses 8080 ({name}).",
                    )
                ]
                if i in model_port
                else []
            ),
            *(
                [
                    review_finding(
                        "DOCS_MATCH_CODE",
                        9,
                        f"An unattributed finding ({name}).",
                        relation="worsened",
                    )
                ]
                if i in (unattributed or set())
                else []
            ),
            *(
                [
                    review_finding(
                        "DOCS_MATCH_CODE",
                        5,
                        f"This paragraph repeats the previous one word for word ({name}).",
                    )
                ]
                if i in (undecided or set())
                else []
            ),
            *(
                [
                    review_finding(
                        "OTHER",
                        40,
                        f"Unrelated wording about caching layers ({name}).",
                    )
                ]
                if i in (false_positives or set())
                else []
            ),
        ]
    return write_findings_run(root, name, prompt, findings_by_case)


def write_findings_run(
    root: Path,
    name: str,
    prompt: str,
    findings_by_case: dict[int, list[Finding]],
    judgements_by_case: dict[int, dict[str, dict[str, object]]] | None = None,
) -> Path:
    """A saved replay run over the cases in root/replay_cases; findings_by_case gives the findings of the case of each index, judgements_by_case the verdicts saved on it by finding id."""
    run = root / name
    rows = []
    for case in load_cases(root / "replay_cases"):
        index = int(case.sample_id.removeprefix("case-"))
        findings = findings_by_case.get(index, [])
        report = Report(
            advisory=True,
            execution="complete",
            outcome="findings" if findings else "no_findings",
            review_input_sha256="input",
            policy_version="2026-12-14.1",
            prompt_version=prompt,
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
        (run / case.sample_id).mkdir(parents=True)
        (run / case.sample_id / "report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        rows.append(
            {
                "sample_id": case.sample_id,
                "execution": "complete",
                "input_sha256": case.input_sha256,
                "latency_seconds": 1.0,
                "request_count": 1,
                **(
                    {"judgements": judgements_by_case[index]}
                    if index in (judgements_by_case or {})
                    else {}
                ),
            }
        )
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    (run / "baseline.json").write_text(
        json.dumps(
            {
                "matching": "file and lines",
                "scoring_protocol": "lines-v1",
                "run_id": name,
                "prompt_versions": [prompt],
                "policy_versions": ["2026-12-14.1"],
                "model_config_sha256": "model",
                "reviewer_commit_sha": "commit",
            }
        ),
        encoding="utf-8",
    )
    return run


def views_of(
    root: Path, name: str, output_name: str, *extra: str, scoring: str = "evidence-v2"
) -> Path:
    """views on one saved run, with evidence-v2 unless scoring says otherwise; returns its output directory."""
    output = root / output_name
    assert (
        main(
            [
                "views",
                "--cases",
                str(root / "replay_cases"),
                "--run",
                str(root / name),
                "--scoring",
                scoring,
                *extra,
                "--output-directory",
                str(output),
            ]
        )
        == 0
    )
    return output
