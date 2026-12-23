# SPDX-License-Identifier: Apache-2.0
"""The evaluation gate: a change passes only when it beats run-to-run noise."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.docs_review.gate import (
    GateConfig,
    GateReport,
    ScoredRun,
    decide_gate,
    evaluate_gate,
    load_scored_run,
    render_gate,
)
from scripts.review_docs import NEEDS_HUMAN_EXIT_CODE, main

CASE_COUNT = 20


def write_run(
    directory: Path,
    caught: set[int],
    false_positives: dict[int, int] | None = None,
    incomplete: set[int] | None = None,
    prompt: str = "prompt-a",
    dataset: str = "dataset-a",
    version: str = "v1.2",
    pull_request_numbers: dict[int, int] | None = None,
    undecided: set[int] | None = None,
) -> Path:
    """One run over cases with one labeled defect each; caught lists the cases it got."""
    rows = [
        {
            "sample_id": f"case-{i:02d}",
            "pull_request_number": (pull_request_numbers or {}).get(i, 100 + i),
            "base_commit_sha": "a" * 40,
            "head_commit_sha": f"{i:040d}",
            "split": "held_out",
            "execution": "incomplete" if i in (incomplete or set()) else "complete",
            "labeled": [f"defect-{i}"],
            "matched": [f"defect-{i}"] if i in caught else [],
            "extra_count": (false_positives or {}).get(i, 0),
            "undecided_count": int(i in (undecided or set())),
            "matched_if_credited_count": int(i in caught or i in (undecided or set())),
            "extra_if_credited_count": (false_positives or {}).get(i, 0)
            - int(i in (undecided or set())),
            "findings_sha256": f"{directory.name}-{i}",
        }
        for i in range(CASE_COUNT)
    ]
    directory.mkdir()
    (directory / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    (directory / "baseline.json").write_text(
        json.dumps(
            {
                "prompt_versions": [prompt],
                "policy_versions": ["policy"],
                "model_config_sha256": "model",
                "reviewer_commit_sha": "commit",
                "matching": "file and lines",
                "dataset": {"version": version, "cases_sha256": dataset},
            }
        ),
        encoding="utf-8",
    )
    return directory


def baseline_pair(root: Path) -> list[ScoredRun]:
    """Two runs that each catch 5 defects and disagree on 4 cases: a run's standard deviation is the square root of 2."""
    return [
        load_scored_run(write_run(root / "a1", {0, 1, 2, 3, 4})),
        load_scored_run(write_run(root / "a2", {0, 1, 2, 5, 6})),
    ]


def decide(root: Path, candidate: Path) -> GateReport:
    return decide_gate(baseline_pair(root), [load_scored_run(candidate)], "held_out")


def test_a_gain_beyond_the_noise_passes(tmp_path: Path) -> None:
    report = decide(tmp_path, write_run(tmp_path / "b", set(range(10)), prompt="b"))

    assert report.verdict == "pass" and report.reasons == []
    assert report.caught_defects.change == 5
    # 1.645 * sqrt(2 / 2 + 2 / 1)
    assert report.caught_defects.noise == pytest.approx(2.849, abs=0.001)
    assert "**Pass.**" in render_gate(report)


def test_a_gain_within_the_noise_needs_a_person(tmp_path: Path) -> None:
    report = decide(tmp_path, write_run(tmp_path / "b", set(range(7)), prompt="b"))

    assert report.caught_defects.change == 2
    assert report.reasons == ["Recall did not rise by more than the noise."]


def test_a_recall_loss_is_named_as_one(tmp_path: Path) -> None:
    report = decide(tmp_path, write_run(tmp_path / "b", set(), prompt="b"))

    assert report.reasons == ["Recall fell by more than the noise."]


def test_more_false_positives_than_the_noise_block_a_recall_gain(
    tmp_path: Path,
) -> None:
    candidate = write_run(
        tmp_path / "b", set(range(10)), false_positives={0: 1, 1: 1}, prompt="b"
    )
    report = decide(tmp_path, candidate)

    # The current version had none in either run, so one false positive is the least noise assumed.
    assert report.false_positives.noise == 1.0
    assert report.reasons == ["False positives rose by more than the noise."]


def test_a_candidate_that_drops_cases_cannot_pass(tmp_path: Path) -> None:
    candidate = write_run(
        tmp_path / "b", set(range(10)), incomplete={18, 19}, prompt="b"
    )
    report = decide(tmp_path, candidate)

    assert report.paired_case_count == 18
    assert report.excluded_cases == ["case-18", "case-19"]
    assert report.verdict == "needs_human"
    assert "did not complete 2 cases" in report.reasons[0]


def test_changed_labels_after_the_freeze_need_a_person(tmp_path: Path) -> None:
    runs = [
        load_scored_run(
            write_run(tmp_path / name, caught, prompt=prompt, version="v1.2+modified")
        )
        for name, caught, prompt in (
            ("a1", {0, 1}, "a"),
            ("a2", {0, 2}, "a"),
            ("b", set(range(12)), "b"),
        )
    ]
    report = decide_gate(runs[:2], runs[2:], "held_out")

    assert report.reasons == ["The cases are not a frozen version (v1.2+modified)."]


def test_revisions_of_one_pull_request_move_together(tmp_path: Path) -> None:
    """Four cases that flip together are one large move, not four small ones."""
    same_pull_request = dict.fromkeys(range(4), 1)
    runs = [
        load_scored_run(
            write_run(
                tmp_path / name,
                caught,
                prompt=prompt,
                pull_request_numbers=same_pull_request,
            )
        )
        for name, caught, prompt in (
            ("a1", {0, 1, 2, 3}, "a"),
            ("a2", set(), "a"),
            ("b", set(range(6)), "b"),
        )
    ]
    report = decide_gate(runs[:2], runs[2:], "held_out")

    # 1.645 * sqrt(8 / 2 + 8 / 1); counted per case the variance would be 2, and a gain of 4 would pass.
    assert report.caught_defects.change == 4
    assert report.caught_defects.noise == pytest.approx(5.698, abs=0.001)
    assert report.verdict == "needs_human"


def test_repeats_narrow_the_noise(tmp_path: Path) -> None:
    report = decide(tmp_path, write_run(tmp_path / "b", set(range(10)), prompt="b"))
    gains = report.smallest_passing_gain_by_run_count

    assert gains[1] > gains[2] > gains[3] > gains[5]


def test_runs_that_cannot_be_compared_are_refused(tmp_path: Path) -> None:
    first, second = baseline_pair(tmp_path)
    candidate = load_scored_run(write_run(tmp_path / "b", {0}, prompt="b"))
    other_labels = load_scored_run(write_run(tmp_path / "c", {0}, dataset="other"))
    other_prompt = load_scored_run(write_run(tmp_path / "d", {0}, prompt="d"))

    with pytest.raises(ValueError, match="at least two runs"):
        decide_gate([first], [candidate], "held_out")
    with pytest.raises(ValueError, match="different cases or labels"):
        decide_gate([first, second], [other_labels], "held_out")
    with pytest.raises(ValueError, match="baseline runs are not repeats"):
        decide_gate([first, other_prompt], [candidate], "held_out")
    with pytest.raises(ValueError, match="not independent runs"):
        decide_gate([first, first], [candidate], "held_out")
    with pytest.raises(ValueError, match="no labeled defect"):
        decide_gate([first, second], [candidate], "calibration")


def test_a_run_that_pins_another_commit_is_refused(tmp_path: Path) -> None:
    runs = baseline_pair(tmp_path)
    directory = write_run(tmp_path / "b", {0}, prompt="b")
    rows = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    rows[3]["head_commit_sha"] = "f" * 40
    (directory / "cases.json").write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(ValueError, match="case-03.*different commits"):
        decide_gate(runs, [load_scored_run(directory)], "held_out")


def test_repeated_rows_and_old_run_files_are_refused(tmp_path: Path) -> None:
    directory = write_run(tmp_path / "a", {0})
    rows = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    (directory / "cases.json").write_text(
        json.dumps([*rows, rows[0]]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="repeated cases"):
        load_scored_run(directory)

    for row in rows:
        del row["findings_sha256"]
    (directory / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="rescore it"):
        load_scored_run(directory)


def test_the_command_tells_automation_the_verdict(tmp_path: Path) -> None:
    baseline_pair(tmp_path)
    write_run(tmp_path / "better", set(range(10)), prompt="b")
    write_run(tmp_path / "same", {0, 1, 2, 3, 7}, prompt="b")

    enforce = tmp_path / "enforce.json"
    enforce.write_text(
        json.dumps(
            {
                "mode": "enforce",
                "thresholds_confirmed_by": "the team",
                "thresholds_confirmed_on": "2027-01-01",
            }
        ),
        encoding="utf-8",
    )

    def gate(candidate: str, *config: str) -> int:
        return main(
            [
                "gate",
                "--baseline-run",
                str(tmp_path / "a1"),
                "--baseline-run",
                str(tmp_path / "a2"),
                "--candidate-run",
                str(tmp_path / candidate),
                "--output-directory",
                str(tmp_path / f"gate-{candidate}"),
                *config,
            ]
        )

    # A dry run, the default, never fails a job.
    assert gate("same") == 0
    assert gate("better", "--config", str(enforce)) == 0
    assert gate("same", "--config", str(enforce)) == NEEDS_HUMAN_EXIT_CODE
    saved = json.loads(
        (tmp_path / "gate-same" / "gate.json").read_text(encoding="utf-8")
    )
    assert saved["verdict"] == "needs_human"
    assert "**Needs a person.**" in (tmp_path / "gate-same" / "gate.md").read_text(
        encoding="utf-8"
    )


def gate_runs(
    root: Path, candidate_caught: set[int], **candidate: object
) -> tuple[list[ScoredRun], list[ScoredRun]]:
    baseline = baseline_pair(root)
    run = load_scored_run(write_run(root / "c", candidate_caught, prompt="b", **candidate))  # type: ignore[arg-type]
    return baseline, [run]


def test_enforcement_needs_confirmed_thresholds() -> None:
    with pytest.raises(ValueError, match="thresholds_confirmed_by"):
        GateConfig(mode="enforce")

    assert GateConfig().mode == "dry_run"
    assert GateConfig().minimum_recall_gain is None


def test_a_dry_run_is_advisory_and_says_so(tmp_path: Path) -> None:
    baseline, candidate = gate_runs(tmp_path, set(range(10)))

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    assert report.verdict == "pass"
    assert (report.mode, report.binding) == ("dry_run", False)
    assert any("advisory" in note for note in report.notes)
    assert "Dry run" in render_gate(report)
    assert report.schema_version == "eval-gate/1"


def test_too_few_paired_cases_is_incomplete_never_pass(tmp_path: Path) -> None:
    baseline, candidate = gate_runs(
        tmp_path, set(range(10)), incomplete={12, 13, 14, 15, 16, 17}
    )

    loose = evaluate_gate(GateConfig(), baseline, candidate, "held_out")
    strict = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.9), baseline, candidate, "held_out"
    )

    assert loose.paired_coverage == round(14 / 20, 6)
    assert strict.verdict == "incomplete"
    assert "14 of 20" in " ".join(strict.reasons)


def test_fixed_limits_apply_on_top_of_the_noise(tmp_path: Path) -> None:
    baseline, candidate = gate_runs(
        tmp_path, set(range(10)), false_positives={i: 1 for i in range(10)}
    )

    noise_only = evaluate_gate(GateConfig(), baseline, candidate, "held_out")
    capped = evaluate_gate(
        GateConfig(maximum_false_positive_rise_per_case=0.25, minimum_recall_gain=0.5),
        baseline,
        candidate,
        "held_out",
    )

    assert noise_only.verdict == "needs_human"
    assert capped.verdict == "needs_human"
    reasons = " ".join(capped.reasons)
    assert "more than the allowed 0.250" in reasons
    assert "less than the required 0.500" in reasons


@pytest.mark.parametrize(
    "config, message",
    [
        (GateConfig(required_scoring_protocol="evidence-v2"), "requires scoring"),
        (GateConfig(required_view="model_only"), "not supported yet"),
        (GateConfig(required_dataset_version="v1.3"), "requires dataset"),
        (GateConfig(required_cases_sha256="other"), "required cases"),
    ],
    ids=["protocol", "view", "dataset version", "cases and labels"],
)
def test_the_configuration_refuses_runs_it_cannot_compare(
    tmp_path: Path, config: GateConfig, message: str
) -> None:
    baseline, candidate = gate_runs(tmp_path, set(range(10)))

    with pytest.raises(ValueError, match=message):
        evaluate_gate(config, baseline, candidate, "held_out")


def test_runs_scored_with_different_protocols_are_refused(tmp_path: Path) -> None:
    baseline, candidate = gate_runs(tmp_path, set(range(10)))
    candidate[0].configuration.scoring_protocol = "lines-v1"

    with pytest.raises(ValueError, match="different protocols"):
        evaluate_gate(GateConfig(), baseline, candidate, "held_out")


def test_a_misspelled_gate_setting_is_refused() -> None:
    # Dropped silently, the threshold would never apply, also under enforce.
    with pytest.raises(ValidationError, match="minimum_recal_gain"):
        GateConfig.model_validate({"minimum_recal_gain": 0.05})


def test_the_gate_command_takes_the_noise_multiplier_from_one_place(
    tmp_path: Path,
) -> None:
    baseline_pair(tmp_path)
    write_run(tmp_path / "c", set(range(10)), prompt="b")
    config = tmp_path / "config.json"
    # Saved by Notepad or Excel on Windows: UTF-8 with a byte order mark.
    config.write_text(json.dumps({"noise_multiplier": 2.0}), encoding="utf-8-sig")
    typo = tmp_path / "typo.json"
    typo.write_text(json.dumps({"minimum_pair_coverage": 0.9}), encoding="utf-8")

    def gate(name: str, *extra: str) -> int:
        return main(
            [
                "gate",
                "--baseline-run",
                str(tmp_path / "a1"),
                "--baseline-run",
                str(tmp_path / "a2"),
                "--candidate-run",
                str(tmp_path / "c"),
                "--output-directory",
                str(tmp_path / name),
                *extra,
            ]
        )

    def multiplier(name: str) -> float:
        saved = json.loads((tmp_path / name / "gate.json").read_text(encoding="utf-8"))
        return float(saved["noise_multiplier"])

    assert gate("flag", "--noise-multiplier", "9") == 0
    assert multiplier("flag") == 9.0
    assert gate("file", "--config", str(config)) == 0
    assert multiplier("file") == 2.0
    # Both at once: the flag would be ignored, so the command refuses instead.
    assert gate("both", "--config", str(config), "--noise-multiplier", "9") == 1
    assert not (tmp_path / "both").exists()
    assert gate("typo", "--config", str(typo)) == 1
