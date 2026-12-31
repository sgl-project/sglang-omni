# SPDX-License-Identifier: Apache-2.0
"""Shared manifests and arms for the docs review ablation tests."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.docs_review.experiments import ExperimentManifest, manifest_from_run
from scripts.docs_review.matching import EVIDENCE_V2
from scripts.docs_review.replay import ReplayCase, dataset_fingerprint
from tests.unit_test.fixtures.docs_review_views import (
    PORT_CLAIM,
    audit_pe,
    make_report,
    model,
    write_run,
)

DATASET = {"version": "v-test", "cases_sha256": "d" * 64}


def arm_run(
    root: Path,
    cases: list[ReplayCase],
    hits: set[str],
    false_positives: dict[str, int],
    failed: set[str] = frozenset(),  # type: ignore[assignment]
    extra_fields: dict[str, object] | None = None,
) -> Path:
    """A saved run where the cases in hits catch the port label and others add false positives."""
    reports = []
    for case in cases:
        findings = [audit_pe()]
        if case.sample_id in hits:
            findings.append(model("DOCS_MATCH_CODE", 5, PORT_CLAIM))
        else:
            pass
        findings.extend(
            model(
                "OTHER", 40 + n, f"Unrelated wording number {n} about caching layers."
            )
            for n in range(false_positives.get(case.sample_id, 0))
        )
        reports.append(
            (case, make_report(findings, complete=case.sample_id not in failed))
        )
    run = write_run(root, reports)
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    for row in rows:
        row.update(extra_fields or {})
        row["usage_cost_cents"] = 3
        if row["sample_id"] in failed:
            row["incomplete_reason"] = "the model failed"
        else:
            row["incomplete_reason"] = ""
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    (run / "baseline.json").write_text(
        json.dumps(
            {
                "matching": "file and lines",
                "run_id": root.name,
                "call_cost_cents": 1,
                "model_settings": {"model_name": "m", "max_tool_rounds": 20},
                "prompt_versions": ["p"],
                "policy_versions": ["2026-12-14.1"],
            }
        ),
        encoding="utf-8",
    )
    return run


def dataset_of(cases: list[ReplayCase]) -> dict[str, object]:
    """What experiment-manifest records for these cases: their real fingerprint."""
    return {**DATASET, "cases_sha256": dataset_fingerprint(cases)}


def manifest(
    run: Path, cases: list[ReplayCase], arm: str, **update: object
) -> ExperimentManifest:
    built = manifest_from_run(
        run, cases, "exp", arm, EVIDENCE_V2, "model_only", dataset_of(cases)
    )
    return built.model_copy(update=update)


def mark_unknown(run: Path, sample_id: str) -> None:
    """Give the last finding of this case's saved report a marker neither part of the reviewer writes."""
    path = run / sample_id / "report.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["findings"][-1]["change_relation"] = "worsened"
    path.write_text(json.dumps(raw), encoding="utf-8")
