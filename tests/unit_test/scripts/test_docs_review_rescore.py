# SPDX-License-Identifier: Apache-2.0
"""A saved review may be scored again only against the input it reviewed."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import LINES_V1
from scripts.docs_review.replay import (
    ReplayCase,
    ReplayMaterial,
    rescore_run,
    run_replay,
)
from tests.unit_test.scripts.test_docs_review_replay import (
    FixedClock,
    ScriptedReviewer,
    findings_json,
    guide_repository,
    make_case,
    make_finding,
    sample_budget,
)

THRESHOLDS = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)


def saved_run(tmp_path: Path) -> tuple[ReplayCase, Path]:
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head)
    hit = make_finding("DOCS_MATCH_CODE", 5, 7, "sgl-omni serve")
    run_replay(
        [case],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=tmp_path / "out",
        thresholds=THRESHOLDS,
        model_settings=None,
        budget=sample_budget(),
        reviewer=ScriptedReviewer([findings_json(hit)]),
        clock=FixedClock(),
        scoring=LINES_V1,
    )
    return case, tmp_path / "out"


def rescore(
    case: ReplayCase, run: Path, output: Path, allow_unverified_inputs: bool = False
) -> tuple[int, dict[str, object]]:
    """The number of cases scored and the coverage file."""
    rescored = rescore_run(
        [case],
        run,
        output,
        THRESHOLDS,
        scoring=LINES_V1,
        allow_unverified_inputs=allow_unverified_inputs,
    )
    coverage = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
    return len(rescored.results), coverage


def test_a_label_correction_is_scored_from_the_saved_report(tmp_path: Path) -> None:
    case, run = saved_run(tmp_path)
    corrected = case.model_copy(
        update={
            "labeled_defects": [],
            "tags": ["reviewed"],
            "split": "calibration",
            "ignored_rule_ids": [],
        }
    )

    scored_count, coverage = rescore(corrected, run, tmp_path / "rescored")

    assert corrected.input_sha256 == case.input_sha256
    assert scored_count == 1
    assert coverage["fresh_replay_required"] == {}
    assert coverage["unverified_inputs"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"title": "Another title"},
        {"include_paths": ["docs"]},
        {
            "materials": [
                ReplayMaterial(
                    kind="pull_request",
                    available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                    body="Another description.",
                )
            ]
        },
        {"review_cutoff_time": datetime(2026, 11, 1, tzinfo=timezone.utc)},
    ],
    ids=["title", "paths", "description", "cutoff that hides the description"],
)
def test_a_changed_input_needs_a_fresh_replay(
    tmp_path: Path, change: dict[str, object]
) -> None:
    case, run = saved_run(tmp_path)

    scored_count, coverage = rescore(
        case.model_copy(update=change), run, tmp_path / "rescored"
    )

    assert scored_count == 0
    assert coverage["fresh_replay_required"] == {
        "guide": "the title or the text visible to the reviewer changed"
    }


def test_a_report_without_a_recorded_input_is_never_assumed_to_match(
    tmp_path: Path,
) -> None:
    case, run = saved_run(tmp_path)
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    rows[0].pop("input_sha256")
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")

    refused_count, refused = rescore(case, run, tmp_path / "refused")
    allowed_count, allowed = rescore(
        case, run, tmp_path / "allowed", allow_unverified_inputs=True
    )

    assert (refused_count, allowed_count) == (0, 1)
    assert refused["unverified_inputs"] == allowed["unverified_inputs"] == ["guide"]
    assert allowed["unverified_inputs_scored"] is True
    # The missing hash is not filled in, so a rescore of the rescore is still unverified.
    scored = json.loads((tmp_path / "allowed/cases.json").read_text(encoding="utf-8"))
    assert scored[0]["input_sha256"] is None


def test_a_rescore_keeps_the_run_and_names_its_own_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "scripts.docs_review.replay.checkout_commit_sha", lambda: "r" * 40
    )
    case, run = saved_run(tmp_path)
    original = json.loads((run / "baseline.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(
        "scripts.docs_review.replay.checkout_commit_sha", lambda: "s" * 40
    )

    rescore(case, run, tmp_path / "rescored")

    rescored = json.loads(
        (tmp_path / "rescored/baseline.json").read_text(encoding="utf-8")
    )
    for name in (
        "run_id",
        "reviewer_commit_sha",
        "model_settings",
        "model_config_sha256",
        "prompt_versions",
        "policy_versions",
        "judge_model_name",
    ):
        assert rescored[name] == original[name]
    assert original["reviewer_commit_sha"] == "r" * 40
    assert rescored["scoring_commit_sha"] == "s" * 40
    assert rescored["scoring_protocol"] == LINES_V1


def test_a_repeated_sample_in_a_run_is_refused(tmp_path: Path) -> None:
    case, run = saved_run(tmp_path)
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    (run / "cases.json").write_text(json.dumps(rows * 2), encoding="utf-8")

    with pytest.raises(ValueError, match="repeats a sample id"):
        rescore(case, run, tmp_path / "rescored")
