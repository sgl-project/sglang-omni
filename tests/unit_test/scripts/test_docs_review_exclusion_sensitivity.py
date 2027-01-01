# SPDX-License-Identifier: Apache-2.0
"""How far the cases left out of a comparison could move it, reported beside the verdict."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.docs_review.experiments import compare_arms
from scripts.review_docs import main
from tests.unit_test.fixtures.docs_review_experiments import (
    arm_run,
    manifest,
    mark_unknown,
)
from tests.unit_test.fixtures.docs_review_gate import (
    PORT_LABEL,
    replay_cases,
    views_of,
    write_replay_run,
)
from tests.unit_test.fixtures.docs_review_views import THRESHOLDS, make_case


def gate_on(
    root: Path, b2_unknown: set[int], view: str = "model_only"
) -> dict[str, object]:
    """Ten cases with one defect each: the current version misses cases 0 and 1, the candidate catches them and misses case 9; b2_unknown are the cases where one current run has a finding of unknown source."""
    replay_cases(root, count=10, labels=[PORT_LABEL])
    everything = set(range(10))
    write_replay_run(root, "b1", "p-a", set(), set(), everything - {0, 1})
    write_replay_run(
        root, "b2", "p-a", set(), set(), everything - {0, 1}, unattributed=b2_unknown
    )
    write_replay_run(root, "c1", "p-b", set(), set(), everything - {9})
    scored = []
    for name in ("b1", "b2", "c1"):
        if view == "model_only":
            scored.append(views_of(root, name, f"{name}-views"))
        else:
            out = root / f"{name}-rescored"
            arguments = ["rescore", "--cases", str(root / "replay_cases")]
            arguments += ["--run", str(root / name), "--scoring", "evidence-v2"]
            assert main([*arguments, "--output-directory", str(out)]) == 0
            scored.append(out)
    arguments = ["gate", "--cases", str(root / "replay_cases"), "--view", view]
    for role, directory in zip(("baseline", "baseline", "candidate"), scored):
        arguments += [f"--{role}-run", str(directory)]
    assert main([*arguments, "--output-directory", str(root / "gate")]) == 0
    return json.loads((root / "gate" / "gate.json").read_text(encoding="utf-8"))


def test_the_gate_says_how_far_the_cases_left_out_could_move_the_change(
    tmp_path: Path,
) -> None:
    """A case one current run excluded left the pairing with no reason, and the candidate passed on the other nine with nothing in the report saying how many labeled defects the pairing had lost, so a pass the left-out case could undo looked like any other."""
    saved = gate_on(tmp_path, {9})

    assert saved["verdict"] == "pass"
    assert saved["caught_defects"]["change"] == 2.0  # type: ignore[index]
    assert saved["exclusion_sensitivity"] == {
        "split_labeled_defect_count": 10,
        "left_out_labeled_defect_count": 1,
        "caught_change_range": [1.0, 3.0],
    }
    assert (
        "The cases left out of the pairing hold 1 of the 10 labeled defects of the "
        "dataset's held_out split; counted, they could move the change in caught "
        "defects anywhere from +1 to +3."
    ) in saved[
        "notes"
    ]  # type: ignore[operator]


def test_with_nothing_left_out_the_range_is_the_change(tmp_path: Path) -> None:
    saved = gate_on(tmp_path, set())

    assert saved["exclusion_sensitivity"] == {
        "split_labeled_defect_count": 10,
        "left_out_labeled_defect_count": 0,
        "caught_change_range": [1.0, 1.0],
    }
    assert not any(
        "left out of the pairing hold" in note
        for note in saved["notes"]  # type: ignore[union-attr]
    )


def test_a_legacy_report_has_no_such_field(tmp_path: Path) -> None:
    """legacy reproduces earlier reports, so it gains nothing."""
    saved = gate_on(tmp_path, {9}, view="legacy")

    assert "exclusion_sensitivity" not in saved
    assert not any(
        "left out of the pairing hold" in note
        for note in saved["notes"]  # type: ignore[union-attr]
    )


def test_the_ablation_says_what_the_other_arm_caught_on_a_case_one_arm_excluded(
    tmp_path: Path,
) -> None:
    """A case left out of both arms because the view excluded it in one arm showed no trace of what the other arm had caught there, so a comparison it had moved toward the candidate looked unaffected."""
    cases = [make_case("a"), make_case("b")]
    base_run = arm_run(tmp_path / "base", cases, {"a", "b"}, {})
    cand_run = arm_run(tmp_path / "cand", cases, {"a"}, {"b": 1})
    mark_unknown(cand_run, "b")

    comparison = compare_arms(
        cases,
        base_run,
        cand_run,
        manifest(base_run, cases, "base"),
        manifest(cand_run, cases, "cand"),
        "held_out",
        THRESHOLDS,
    )

    assert (
        "Excluded by the view in the candidate arm only, so left out of both arms: "
        "b (baseline caught 1 of 1)"
    ) in comparison.notes
