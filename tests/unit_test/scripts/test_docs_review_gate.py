# SPDX-License-Identifier: Apache-2.0
"""The evaluation gate: a change passes only when it beats run-to-run noise."""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
import shutil
from datetime import datetime, timezone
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
    load_view_run,
    render_gate,
)
from scripts.docs_review.matching import ReplayDefect, finding_key
from scripts.docs_review.mine import write_cases
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import (
    ReplayCase,
    dataset_fingerprint,
    freeze_dataset,
    labels_fingerprint,
    load_cases,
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
    count: int = CASE_COUNT,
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
        for i in range(count)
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
    """A legacy pass said that nothing waited for a person, although legacy reads no stale verdict."""
    report = decide(tmp_path, write_run(tmp_path / "b", set(range(10)), prompt="b"))

    assert report.verdict == "pass" and report.reasons == []
    assert report.caught_defects.change == 5
    # 1.645 * sqrt(2 / 2 + 2 / 1)
    assert report.caught_defects.noise == pytest.approx(2.849, abs=0.001)
    assert (
        "**Pass.** No undecided match is left on the cases every run scored, and "
        "recall rose by more than the noise while false positives did not; legacy "
        "does not count the stale verdicts each run's coverage.json lists."
    ) in render_gate(report)
    # Only model_only, which counts the stale verdicts, says that nothing waits.
    formal = render_gate(report.model_copy(update={"evaluation_view": "model_only"}))
    assert (
        "**Pass.** Nothing on the cases every run scored waits for a person, and "
        "recall rose by more than the noise while false positives did not."
    ) in formal
    assert "coverage.json" not in formal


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


def test_the_table_of_passing_gains_follows_the_strict_noise(tmp_path: Path) -> None:
    """The gain a candidate needs with one, two, three or five runs of each version comes from the noise of the strict counts, which a verdict rests on, also while an undecided match would move the credited counts."""
    runs = [
        load_scored_run(
            write_run(
                tmp_path / "a1",
                {0, 1, 2, 3, 4},
                undecided={7},
                false_positives={7: 1},
            )
        ),
        load_scored_run(write_run(tmp_path / "a2", {0, 1, 2, 5, 6})),
        load_scored_run(write_run(tmp_path / "c", set(range(10)), prompt="b")),
    ]

    report = decide_gate(runs[:2], runs[2:], "held_out")

    # The runs disagree on four cases: a run's variance is 2 in the strict counts, 2.5 with the match credited.
    assert report.smallest_passing_gain_by_run_count == pytest.approx(
        {count: 1.645 * (2 / count + 2 / count) ** 0.5 for count in (1, 2, 3, 5)}
    )


@pytest.mark.parametrize(
    ("second", "candidate_variance"),
    [(set(range(10)), 0), (set(range(6)) | set(range(10, 14)), 4)],
    ids=["candidate runs that agree", "candidate runs that disagree on eight cases"],
)
def test_several_candidate_runs_bring_their_own_noise(
    tmp_path: Path, second: set[int], candidate_variance: int
) -> None:
    """With two or more candidate runs the noise takes the candidate's own run-to-run variance, in every scenario; only a single candidate run, which cannot show it, is taken to be as noisy as the current version."""
    candidate = [
        load_scored_run(write_run(tmp_path / "c1", set(range(10)), prompt="b")),
        load_scored_run(write_run(tmp_path / "c2", second, prompt="b")),
    ]

    report = decide_gate(baseline_pair(tmp_path), candidate, "held_out")

    # baseline_pair's runs vary by 2; the candidate's own variance is that of its two runs.
    noise = 1.645 * (2 / 2 + candidate_variance / 2) ** 0.5
    assert report.caught_defects.change == 5
    assert {
        name: scenario.caught_defects.noise
        for name, scenario in report.scenarios.items()
    } == pytest.approx(dict.fromkeys(SCENARIO_CREDITS, noise))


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
    cases = dataset_cases()
    fingerprint = dataset_fingerprint(cases)
    recorded = fingerprinted(cases)
    write_view_run(tmp_path / "a1", {0, 1, 2, 3, 4}, **recorded)
    write_view_run(tmp_path / "a2", {0, 1, 2, 5, 6}, **recorded)
    write_view_run(tmp_path / "better", set(range(10)), prompt="b", **recorded)
    write_view_run(tmp_path / "same", {0, 1, 2, 3, 7}, prompt="b", **recorded)
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]), encoding="utf-8"
    )

    # enforce binds only with every fixed threshold set and confirmed, and the formal view, the cases, the split, the protocol, the decisions and the groups pinned; the coverage minimum needs --cases.
    enforce = tmp_path / "enforce.json"
    enforce.write_text(
        json.dumps(
            {
                "mode": "enforce",
                "thresholds_confirmed_by": "the team",
                "thresholds_confirmed_on": "2027-01-01",
                "minimum_recall_gain": 0.1,
                "maximum_false_positive_rise_per_case": 0.1,
                "minimum_paired_coverage": 0.9,
                "required_view": "model_only",
                "required_cases_sha256": fingerprint,
                "required_split": "held_out",
                "required_scoring_protocol": "evidence-v2",
                "required_match_decisions_sha256": "none",
                "required_duplicate_groups_sha256": "none",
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
                "--cases",
                str(cases_file),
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


def dataset_cases(count: int = CASE_COUNT) -> list[ReplayCase]:
    """The replay cases behind write_run's rows: one held-out case per row."""
    return [
        ReplayCase(
            sample_id=f"case-{i:02d}",
            pull_request_number=100 + i,
            base_commit_sha="a" * 40,
            head_commit_sha=f"{i:040d}",
            review_cutoff_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        for i in range(count)
    ]


def gate_runs_on(
    root: Path,
    cases: list[ReplayCase],
    candidate_caught: set[int],
    listed: int = CASE_COUNT,
    recorded: str | None = None,
    **candidate: object,
) -> tuple[list[ScoredRun], list[ScoredRun]]:
    """gate_runs, scored on these cases; each run's cases.json lists only the first listed rows.

    recorded replaces the dataset fingerprint the runs record, for runs that recorded none.
    """
    fingerprint = dataset_fingerprint(cases) if recorded is None else recorded
    directories = [
        write_run(root / "a1", {0, 1, 2, 3, 4}, dataset=fingerprint),
        write_run(root / "a2", {0, 1, 2, 5, 6}, dataset=fingerprint),
        write_run(root / "c", candidate_caught, prompt="b", dataset=fingerprint, **candidate),  # type: ignore[arg-type]
    ]
    for directory in directories:
        rows = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
        (directory / "cases.json").write_text(
            json.dumps(rows[:listed]), encoding="utf-8"
        )
    runs = [load_scored_run(directory) for directory in directories]
    return runs[:2], runs[2:]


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
    cases = dataset_cases()
    baseline, candidate = gate_runs_on(
        tmp_path, cases, set(range(10)), incomplete={12, 13, 14, 15, 16, 17}
    )

    loose = evaluate_gate(GateConfig(), baseline, candidate, "held_out", cases)
    strict = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.9),
        baseline,
        candidate,
        "held_out",
        cases,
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
        (GateConfig(required_view="model_only"), "requires the model_only view"),
        (GateConfig(required_view="audit_only"), "not a gate view"),
        (GateConfig(required_dataset_version="v1.3"), "requires dataset"),
        (GateConfig(required_cases_sha256="other"), "required cases"),
        (GateConfig(required_split="calibration"), "requires the calibration split"),
    ],
    ids=[
        "protocol",
        "view",
        "audit view",
        "dataset version",
        "cases and labels",
        "split",
    ],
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
                "--view",
                "legacy",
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


def test_coverage_counts_the_datasets_cases_not_only_those_the_runs_list(
    tmp_path: Path,
) -> None:
    # A rescored run leaves cases it could not score out of cases.json: 10 of 20 here.
    cases = dataset_cases()
    baseline, candidate = gate_runs_on(tmp_path, cases, set(range(10)), listed=10)

    report = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.9), baseline, candidate, "held_out", cases
    )

    assert report.paired_case_count == 10
    assert report.dataset_split_case_count == 20
    assert report.paired_coverage == 0.5
    assert report.verdict == "incomplete"
    assert "10 of 20 cases of the dataset's held_out split" in " ".join(report.reasons)
    assert "Paired coverage: 10 of 20" in render_gate(report)


@pytest.mark.parametrize(
    "left_out", ["incomplete in every run", "absent from every run"]
)
def test_cases_every_run_leaves_out_cannot_raise_the_coverage(
    tmp_path: Path, left_out: str
) -> None:
    """Rows absent from every run's cases.json once gave coverage 1.0 and a pass, while the same rows marked incomplete gave 0.74 and incomplete."""
    count, kept = 81, 60
    cases = dataset_cases(count)
    incomplete = set(range(kept, count)) if left_out.startswith("incomplete") else None
    directories = [
        write_run(
            tmp_path / name,
            set(range(caught)),
            prompt=prompt,
            dataset=dataset_fingerprint(cases),
            incomplete=incomplete,
            count=count,
        )
        for name, caught, prompt in (("a1", 4, "a"), ("a2", 4, "a"), ("c", 20, "b"))
    ]
    for directory in directories:
        if incomplete is None:
            rows = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
            (directory / "cases.json").write_text(
                json.dumps(rows[:kept]), encoding="utf-8"
            )
        else:
            pass
    runs = [load_scored_run(directory) for directory in directories]

    report = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.95), runs[:2], runs[2:], "held_out", cases
    )

    assert (report.paired_case_count, report.dataset_split_case_count) == (60, 81)
    assert report.paired_coverage == 0.740741
    assert report.verdict == "incomplete"


def test_runs_without_a_dataset_fingerprint_cannot_verify_the_coverage(
    tmp_path: Path,
) -> None:
    """Runs that record no fingerprint of their cases had their coverage measured against whatever cases were given."""
    cases = dataset_cases()
    baseline, candidate = gate_runs_on(tmp_path, cases, set(range(10)), recorded="")

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out", cases)

    assert report.paired_coverage == "not_computable"
    assert any("record no fingerprint" in note for note in report.notes)
    assert "the runs record no fingerprint" in render_gate(report)
    with pytest.raises(ValueError, match="record the fingerprint"):
        evaluate_gate(
            GateConfig(minimum_paired_coverage=0.9),
            baseline,
            candidate,
            "held_out",
            cases,
        )


def test_without_the_dataset_coverage_is_not_computable_and_a_minimum_is_refused(
    tmp_path: Path,
) -> None:
    baseline, candidate = gate_runs(tmp_path, set(range(10)))

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    assert report.paired_coverage == "not_computable"
    assert report.dataset_split_case_count is None
    assert any("not computable" in note for note in report.notes)
    assert "not computable without the dataset" in render_gate(report)
    with pytest.raises(ValueError, match="--cases"):
        evaluate_gate(
            GateConfig(minimum_paired_coverage=0.9), baseline, candidate, "held_out"
        )


def test_coverage_needs_the_cases_the_runs_were_scored_on(tmp_path: Path) -> None:
    baseline, candidate = gate_runs(tmp_path, set(range(10)))

    with pytest.raises(ValueError, match="was scored on dataset dataset-a"):
        evaluate_gate(GateConfig(), baseline, candidate, "held_out", dataset_cases())


def test_runs_that_list_cases_the_dataset_lacks_are_refused(tmp_path: Path) -> None:
    # Runs that recorded no dataset fingerprint can only be checked case by case.
    cases = dataset_cases()
    baseline, candidate = gate_runs_on(tmp_path, cases, set(range(10)), recorded="")

    with pytest.raises(ValueError, match=r"do not have: \['case-19'\]"):
        evaluate_gate(
            GateConfig(), baseline, candidate, "held_out", dataset_cases(CASE_COUNT - 1)
        )


@pytest.mark.parametrize(
    ("baseline_records", "candidate_records", "minimum", "refusal"),
    [
        ("the cases", "the cases", 0.9, None),
        ("the cases", "nothing", None, "different cases or labels"),
        ("the cases", "nothing", 0.9, "c record none"),
        ("the cases", "other", None, "c was scored on dataset other"),
        ("other", "other", None, "a1 was scored on dataset other"),
    ],
)
def test_coverage_needs_every_run_to_record_the_fingerprint_of_the_cases_given(
    tmp_path: Path,
    baseline_records: str,
    candidate_records: str,
    minimum: float | None,
    refusal: str | None,
) -> None:
    """A fingerprint must be the same in every run and be that of --cases; being present is not enough."""
    cases = dataset_cases()
    fingerprints = {
        "the cases": dataset_fingerprint(cases),
        "nothing": "",
        "other": "other",
    }
    runs = [
        load_scored_run(
            write_run(
                tmp_path / name,
                caught,
                prompt=prompt,
                dataset=fingerprints[records],
            )
        )
        for name, caught, prompt, records in (
            ("a1", {0, 1, 2, 3, 4}, "a", baseline_records),
            ("a2", {0, 1, 2, 5, 6}, "a", baseline_records),
            ("c", set(range(10)), "b", candidate_records),
        )
    ]
    config = GateConfig(minimum_paired_coverage=minimum)

    if refusal is None:
        report = evaluate_gate(config, runs[:2], runs[2:], "held_out", cases)
        assert report.paired_coverage == 1.0
    else:
        with pytest.raises(ValueError, match=refusal):
            evaluate_gate(config, runs[:2], runs[2:], "held_out", cases)


def test_rows_at_another_commit_than_the_cases_given_are_refused(
    tmp_path: Path,
) -> None:
    """With the fingerprint of --cases recorded, every run listing a case at another head was still paired with the cases by sample id."""
    cases = dataset_cases()
    gate_runs_on(tmp_path, cases, set(range(10)))
    for name in ("a1", "a2", "c"):
        rows = json.loads((tmp_path / name / "cases.json").read_text(encoding="utf-8"))
        rows[3]["head_commit_sha"] = "f" * 40
        (tmp_path / name / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    runs = [load_scored_run(tmp_path / name) for name in ("a1", "a2", "c")]

    with pytest.raises(ValueError, match=r"a1 lists cases at another .*'case-03'"):
        evaluate_gate(GateConfig(), runs[:2], runs[2:], "held_out", cases)


def test_the_gate_command_measures_coverage_against_cases(tmp_path: Path) -> None:
    cases = dataset_cases()
    gate_runs_on(tmp_path, cases, set(range(10)), listed=10)
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]), encoding="utf-8"
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"minimum_paired_coverage": 0.9}), encoding="utf-8")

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
                "--config",
                str(config),
                "--view",
                "legacy",
                *extra,
            ]
        )

    # A configured minimum without the dataset is an input error, also in a dry run.
    assert gate("without") == 1
    assert not (tmp_path / "without").exists()
    assert gate("with", "--cases", str(cases_file)) == 0
    saved = json.loads((tmp_path / "with" / "gate.json").read_text(encoding="utf-8"))
    assert (saved["verdict"], saved["paired_coverage"]) == ("incomplete", 0.5)
    assert saved["dataset_split_case_count"] == 20


# The formal gate: model_only, strict and with every undecided match credited.

VIEW_DATASET = {
    "version": "v1.2",
    "cases_sha256": "dataset-a",
    "labels_sha256": "labels-a",
}
EXCLUSION = "unknown source: 1 findings could not be attributed"
WAITING = "still wait for a person"
AGAIN_WITH_VIEWS = (
    "answer the questions in each run's model_only_undecided.json and run views on "
    "every run again with the answers"
)
AGAIN_WITH_RESCORE = "decide them and rescore every run with the decisions"


def waiting_reason(baseline: int, candidate: int, again: str = AGAIN_WITH_VIEWS) -> str:
    """The reason the gate gives while findings on the paired cases wait for a person."""
    return (
        f"{baseline + candidate} findings on the cases every run scored still wait for "
        f"a person, {baseline} in the current version's runs and {candidate} in the "
        f"candidate's, so the gate neither passes nor fails the candidate; {again}."
    )


def write_view_run(
    directory: Path,
    caught: set[int],
    false_positives: dict[int, int] | None = None,
    incomplete: set[int] | None = None,
    excluded: set[int] | None = None,
    undecided: set[int] | None = None,
    absent: set[int] | None = None,
    prompt: str = "prompt-a",
    count: int = CASE_COUNT,
    **recorded: object,
) -> Path:
    """One run's views.json as views writes it, over write_run's cases; recorded replaces fields of its run_configuration.

    An undecided case has one false positive that would catch the case's defect if it were credited.
    """
    rows = []
    for i in range(count):
        extra = (false_positives or {}).get(i, 0)
        is_undecided = i in (undecided or set())
        assert extra >= is_undecided, "an undecided match is one of the false positives"
        if i in (absent or set()):
            continue
        elif i in (excluded or set()):
            scored: dict[str, object] = {
                "excluded": EXCLUSION,
                "unknown_source": [f"finding-{i}"],
            }
        elif i in (incomplete or set()):
            scored = {"incomplete": True}
        else:
            scored = {
                "matched": [f"defect-{i}"] if i in caught else [],
                "missed": [] if i in caught else [f"defect-{i}"],
                "false_positive_ids": [f"extra-{i}-{j}" for j in range(extra)],
                "undecided_ids": [f"extra-{i}-0"] if is_undecided else [],
                "matched_if_credited_count": int(i in caught or is_undecided),
                "extra_if_credited_count": extra - is_undecided,
                "findings_sha256": f"{directory.name}-{i}",
                "out_of_scope": [],
                "pending_scope": [],
                "merged_duplicates": {},
            }
        rows.append(
            {
                "sample_id": f"case-{i:02d}",
                "pull_request_number": 100 + i,
                "base_commit_sha": "a" * 40,
                "head_commit_sha": f"{i:040d}",
                "split": "held_out",
                "execution": (
                    "incomplete" if i in (incomplete or set()) else "complete"
                ),
                "labeled": [f"defect-{i}"],
                "views": {"model_only": scored},
            }
        )
    configuration = {
        "prompt_versions": [prompt],
        "policy_versions": ["policy"],
        "model_config_sha256": "model",
        "reviewer_commit_sha": "commit",
        "matching": "evidence-v2: file, lines and wording, one to one",
        "dataset": VIEW_DATASET,
        "scoring_protocol": "evidence-v2",
        "match_decisions_sha256": None,
        "duplicate_groups_sha256": None,
        **recorded,
    }
    directory.mkdir(parents=True)
    (directory / "views.json").write_text(
        json.dumps(
            {
                "schema_version": "evaluation-views/1",
                "run_configuration": configuration,
                "cases": rows,
            }
        ),
        encoding="utf-8",
    )
    return directory


def view_runs(
    root: Path,
    candidate_caught: set[int],
    shared: dict[str, object] | None = None,
    baseline: dict[str, object] | None = None,
    **candidate: object,
) -> tuple[list[ScoredRun], list[ScoredRun]]:
    """baseline_pair and one candidate, as views.json rows read by the formal gate; shared applies to every run."""
    directories = [
        write_view_run(root / "a1", {0, 1, 2, 3, 4}, **(shared or {}), **(baseline or {})),  # type: ignore[arg-type]
        write_view_run(root / "a2", {0, 1, 2, 5, 6}, **(shared or {}), **(baseline or {})),  # type: ignore[arg-type]
        write_view_run(root / "c", candidate_caught, **{"prompt": "b", **(shared or {}), **candidate}),  # type: ignore[arg-type]
    ]
    runs = [load_view_run(directory) for directory in directories]
    return runs[:2], runs[2:]


def fingerprinted(cases: list[ReplayCase]) -> dict[str, object]:
    """The dataset record of runs scored on these cases."""
    return {"dataset": {**VIEW_DATASET, "cases_sha256": dataset_fingerprint(cases)}}


def test_the_gate_command_reads_model_only_by_default(tmp_path: Path) -> None:
    """The gate command used to read only each run's cases.json, the legacy view, and refused to gate on model_only."""
    view_runs(tmp_path / "views", set(range(10)))
    (tmp_path / "rescored").mkdir()
    baseline_pair(tmp_path / "rescored")

    def gate(root: str, *extra: str) -> int:
        return main(
            [
                "gate",
                "--baseline-run",
                str(tmp_path / root / "a1"),
                "--baseline-run",
                str(tmp_path / root / "a2"),
                "--candidate-run",
                str(tmp_path / root / ("c" if root == "views" else "a2")),
                "--output-directory",
                str(tmp_path / f"gate-{root}"),
                *extra,
            ]
        )

    assert gate("views") == 0
    saved = json.loads((tmp_path / "gate-views" / "gate.json").read_text("utf-8"))
    assert (saved["evaluation_view"], saved["verdict"]) == ("model_only", "pass")
    assert saved["fingerprints"] == {
        "cases_sha256": "dataset-a",
        "labels_sha256": "labels-a",
        "match_decisions_sha256": None,
        "duplicate_groups_sha256": None,
    }
    # A rescored run is read only when legacy is asked for.
    assert gate("rescored") == 1
    assert not (tmp_path / "gate-rescored").exists()
    with pytest.raises(ValueError, match="no views.json"):
        load_view_run(tmp_path / "rescored" / "a1")


def test_identical_versions_never_pass_and_a_copied_run_is_refused(
    tmp_path: Path,
) -> None:
    baseline, candidate = view_runs(
        tmp_path / "repeat", {0, 1, 2, 3, 5}, prompt="prompt-a"
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    assert report.caught_defects.change == 0
    assert report.verdict == "needs_human"
    assert report.reasons == ["Recall did not rise by more than the noise."]
    assert not any(s.passed for s in report.scenarios.values())
    shutil.copytree(tmp_path / "repeat" / "a1", tmp_path / "copy")
    with pytest.raises(ValueError, match="not independent runs"):
        evaluate_gate(
            GateConfig(), baseline, [load_view_run(tmp_path / "copy")], "held_out"
        )


@pytest.mark.parametrize(
    ("candidate_caught", "false_positives", "verdict", "reasons"),
    [
        (
            set(range(7)),
            {},
            "needs_human",
            ["Recall did not rise by more than the noise."],
        ),
        (set(range(10)), {}, "pass", []),
        (
            set(range(10)),
            {i: 1 for i in range(10)},
            "needs_human",
            [
                "False positives rose by more than the noise.",
                "False positives per case rose by +0.500, more than the allowed 0.250.",
            ],
        ),
    ],
    ids=[
        "gain below the noise",
        "gain above the noise",
        "too many new false positives",
    ],
)
def test_model_only_gains_are_judged_against_the_noise_and_the_limits(
    tmp_path: Path,
    candidate_caught: set[int],
    false_positives: dict[int, int],
    verdict: str,
    reasons: list[str],
) -> None:
    baseline, candidate = view_runs(
        tmp_path, candidate_caught, false_positives=false_positives
    )

    report = evaluate_gate(
        GateConfig(maximum_false_positive_rise_per_case=0.25),
        baseline,
        candidate,
        "held_out",
    )

    assert (report.verdict, report.reasons) == (verdict, reasons)
    assert report.evaluation_view == "model_only"
    # Without undecided matches the two scenarios count the same, so they agree.
    strict, credited = (
        report.scenarios["strict"],
        report.scenarios["all_undecided_credited"],
    )
    assert strict == credited
    assert strict.passed == (verdict == "pass")
    assert (report.mode, report.binding) == ("dry_run", False)


@pytest.mark.parametrize(
    ("baseline_records", "candidate_records", "refusal"),
    [
        (
            {},
            {"dataset": {**VIEW_DATASET, "cases_sha256": "dataset-b"}},
            "different cases or labels",
        ),
        (
            {},
            {"dataset": {**VIEW_DATASET, "labels_sha256": "labels-b"}},
            "different labels",
        ),
        (
            {},
            {"dataset": {**VIEW_DATASET, "labels_sha256": None}},
            "some record no fingerprint of their labels",
        ),
        ({}, {"scoring_protocol": "lines-v1"}, "different protocols"),
        ({}, {"matching": "file and lines"}, "different matching rules"),
        (
            {"match_decisions_sha256": "decisions-a"},
            {"match_decisions_sha256": "decisions-b"},
            "different match decisions",
        ),
        ({"match_decisions_sha256": "decisions-a"}, {}, "given to some runs only"),
        (
            {"duplicate_groups_sha256": "groups-a"},
            {"duplicate_groups_sha256": "groups-b"},
            "different confirmed duplicate groups",
        ),
        ({}, {"duplicate_groups_sha256": "groups-a"}, "groups given to some runs only"),
    ],
    ids=[
        "dataset",
        "labels",
        "labels recorded by some runs only",
        "protocol",
        "matching rules",
        "match decisions",
        "match decisions given to some runs only",
        "duplicate groups",
        "duplicate groups given to some runs only",
    ],
)
def test_runs_that_differ_in_an_input_are_refused_before_any_verdict(
    tmp_path: Path,
    baseline_records: dict[str, object],
    candidate_records: dict[str, object],
    refusal: str,
) -> None:
    """The gate compared runs scored with different labels, decisions or duplicate groups as if they were repeats, because it checked only the dataset, the protocol and the matching rules."""
    baseline, candidate = view_runs(
        tmp_path, set(range(10)), baseline=baseline_records, **candidate_records
    )

    with pytest.raises(ValueError, match=refusal):
        evaluate_gate(GateConfig(), baseline, candidate, "held_out")


@pytest.mark.parametrize("unversioned", ["a1", "a2", "c", "every run"])
def test_the_frozen_version_check_does_not_depend_on_the_order_of_the_runs(
    tmp_path: Path, unversioned: str
) -> None:
    """Only the first baseline run's version was read: a run scored without the manifest beside the cases made the result go to a person when it came first and was ignored anywhere else."""
    runs = {
        name: load_view_run(
            write_view_run(
                tmp_path / name,
                caught,
                prompt=prompt,
                **(
                    {"dataset": {**VIEW_DATASET, "version": "unversioned"}}
                    if unversioned in (name, "every run")
                    else {}
                ),
            )
        )
        for name, caught, prompt in (
            ("a1", {0, 1, 2, 3, 4}, "prompt-a"),
            ("a2", {0, 1, 2, 5, 6}, "prompt-a"),
            ("c", set(range(10)), "b"),
        )
    }

    for first, second in (("a1", "a2"), ("a2", "a1")):
        if unversioned == "every run":
            report = decide_gate([runs[first], runs[second]], [runs["c"]], "held_out")
            assert (report.verdict, report.reasons) == (
                "needs_human",
                ["The cases are not a frozen version (unversioned)."],
            )
        else:
            with pytest.raises(
                ValueError,
                match=re.escape(
                    "the runs record different versions of the same cases: "
                    "['unversioned', 'v1.2']"
                ),
            ):
                decide_gate([runs[first], runs[second]], [runs["c"]], "held_out")


def test_runs_read_in_different_views_or_placing_a_case_differently_are_refused(
    tmp_path: Path,
) -> None:
    """A case listed in another pull request or split by one run was paired with the others by its sample id."""
    baseline, candidate = view_runs(tmp_path / "views", set(range(10)))
    legacy = dataclasses.replace(candidate[0], view="legacy")

    with pytest.raises(ValueError, match="different views"):
        decide_gate(baseline, [legacy], "held_out")
    for field, value in (("pull_request_number", 999), ("split", "calibration")):
        directory = tmp_path / field
        shutil.copytree(tmp_path / "views" / "c", directory)
        saved = json.loads((directory / "views.json").read_text(encoding="utf-8"))
        saved["cases"][3][field] = value
        (directory / "views.json").write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(ValueError, match="case-03.*another pull request or split"):
            decide_gate(baseline, [load_view_run(directory)], "held_out")


@pytest.mark.parametrize("how", ["absent", "incomplete", "excluded"])
@pytest.mark.parametrize("where", ["baseline", "candidate", "every run"])
def test_a_case_some_run_did_not_complete_leaves_the_pairing_and_stays_in_the_coverage(
    tmp_path: Path, where: str, how: str
) -> None:
    """A case is jointly valid only when every run scored it; absent, incomplete and excluded are the same to the gate."""
    cases = dataset_cases()
    missing = {how: {7}}
    baseline, candidate = view_runs(
        tmp_path,
        set(range(10)),
        shared=fingerprinted(cases),
        baseline=missing if where != "candidate" else None,
        **(missing if where != "baseline" else {}),  # type: ignore[arg-type]
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out", cases)
    strict = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.96), baseline, candidate, "held_out", cases
    )

    assert (report.paired_case_count, report.dataset_split_case_count) == (19, 20)
    assert report.paired_coverage == 0.95
    # A case absent from every run is listed by none, but it still counts in the coverage.
    listed = how != "absent" or where != "every run"
    assert report.excluded_cases == (["case-07"] if listed else [])
    lost = [r for r in report.reasons if "did not complete" in r]
    if where == "candidate":
        assert report.verdict == "needs_human"
        assert lost == [
            "The candidate did not complete 1 cases that the current version "
            "completes: case-07."
        ]
    else:
        assert (report.verdict, lost) == ("pass", [])
    assert strict.verdict == "incomplete"
    assert "Only 19 of 20 cases" in " ".join(strict.reasons)


@pytest.mark.parametrize("where", ["baseline", "candidate"])
def test_what_waits_on_a_case_some_run_did_not_complete_holds_no_verdict_back(
    tmp_path: Path, where: str
) -> None:
    """Only the cases every run scored are compared, so a finding that waits for a person on a case another run did not complete leaves the pairing with that case and keeps no verdict back."""
    cases = dataset_cases()
    waits = {"undecided": {7}, "false_positives": {7: 1}}
    gone = {"incomplete": {7}}
    baseline, candidate = view_runs(
        tmp_path,
        set(range(10)),
        shared=fingerprinted(cases),
        baseline=waits if where == "baseline" else gone,
        **(gone if where == "baseline" else waits),  # type: ignore[arg-type]
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out", cases)

    assert report.pending_adjudication == {"baseline": 0, "candidate": 0}
    assert report.paired_case_count == 19
    if where == "baseline":
        assert (report.verdict, report.reasons) == (
            "needs_human",
            [
                "The candidate did not complete 1 cases that the current version "
                "completes: case-07."
            ],
        )
    else:
        assert (report.verdict, report.reasons) == ("pass", [])


def test_a_case_the_view_excludes_in_the_candidate_only_counts_as_not_completed(
    tmp_path: Path,
) -> None:
    """A candidate must not gain from a case only its own run could not attribute: it is a case the candidate did not complete."""
    cases = dataset_cases()
    baseline, candidate = view_runs(
        tmp_path, set(range(10)), shared=fingerprinted(cases), excluded={0}
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out", cases)

    assert report.verdict == "needs_human"
    assert report.reasons == [
        "The candidate did not complete 1 cases that the current version completes: "
        "case-00."
    ]
    assert report.excluded_by_view == {"c": {"case-00": EXCLUSION}}
    assert any(
        note.startswith("The model_only view excludes 1 cases of c")
        and f"case-00 ({EXCLUSION})" in note
        for note in report.notes
    )
    assert (report.paired_case_count, report.dataset_split_case_count) == (19, 20)
    # Its defect leaves both sides: the baseline's catch of case-00 is not counted either.
    assert report.caught_defects.baseline_counts == [4, 4]


@pytest.mark.parametrize("how", ["incomplete", "excluded"])
def test_no_common_valid_case_is_refused(tmp_path: Path, how: str) -> None:
    baseline, candidate = view_runs(
        tmp_path, set(range(10)), **{how: set(range(CASE_COUNT))}  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match="no labeled defect in the held_out cases"):
        evaluate_gate(GateConfig(), baseline, candidate, "held_out")


@pytest.mark.parametrize("how", ["incomplete", "excluded"])
def test_no_common_valid_case_stops_with_an_error_under_a_coverage_minimum_too(
    tmp_path: Path, how: str
) -> None:
    """With no case every run scored there is nothing to measure: the gate stops with an error before a coverage minimum would make the result incomplete, so it gives no verdict, never a pass, whatever the configuration."""
    cases = dataset_cases()
    baseline, candidate = view_runs(
        tmp_path,
        set(range(10)),
        shared=fingerprinted(cases),
        **{how: set(range(CASE_COUNT))},  # type: ignore[arg-type]
    )

    for config in (
        GateConfig(minimum_paired_coverage=0.8),
        GateConfig(minimum_paired_coverage=0.8, minimum_recall_gain=0.0),
    ):
        with pytest.raises(ValueError, match="no labeled defect in the held_out cases"):
            evaluate_gate(config, baseline, candidate, "held_out", cases)


def test_a_fixed_limit_applies_with_every_undecided_match_credited_too(
    tmp_path: Path,
) -> None:
    """The fixed limits were applied to the strict counts only, so a gain that rested on the baseline's undecided matches passed."""
    # Both baseline runs leave two missed defects undecided; credited, the candidate's gain is 3 of 20, not 5.
    undecided = {"undecided": {7, 8}, "false_positives": {7: 1, 8: 1}}
    runs = [
        load_scored_run(write_run(tmp_path / "a1", {0, 1, 2, 3, 4}, **undecided)),  # type: ignore[arg-type]
        load_scored_run(write_run(tmp_path / "a2", {0, 1, 2, 5, 6}, **undecided)),  # type: ignore[arg-type]
        load_scored_run(write_run(tmp_path / "c", set(range(10)), prompt="b")),
    ]

    report = evaluate_gate(
        GateConfig(minimum_recall_gain=0.2), runs[:2], runs[2:], "held_out"
    )

    assert report.verdict == "needs_human"
    assert report.reasons == [waiting_reason(4, 0, AGAIN_WITH_RESCORE)]
    strict, credited = (
        report.scenarios["strict"],
        report.scenarios["all_undecided_credited"],
    )
    assert (strict.recall_gain, credited.recall_gain) == (0.25, 0.15)
    assert strict.passed and not credited.passed
    assert credited.limit_failures == [
        "Recall rose by +0.150, less than the required 0.200."
    ]


def test_a_strict_failure_that_credit_would_lift_is_left_to_a_person(
    tmp_path: Path,
) -> None:
    """A candidate whose undecided matches would carry it past the noise was reported as failing, with no word that a person's decisions could change that."""
    baseline, candidate = view_runs(
        tmp_path,
        set(range(7)),
        false_positives=dict.fromkeys(range(7, 10), 1),
        undecided={7, 8, 9},
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    assert not report.scenarios["strict"].passed
    assert report.scenarios["all_undecided_credited"].passed
    assert report.verdict == "needs_human"
    # The strict failure is not reported as the result while the candidate's matches wait.
    assert report.reasons == [waiting_reason(0, 3)]
    assert report.pending_adjudication == {"baseline": 0, "candidate": 3}
    assert "every undecided match credited | +5.0" in render_gate(report)


def test_cases_that_are_not_a_frozen_version_are_named_while_findings_wait(
    tmp_path: Path,
) -> None:
    """Cases that are not a frozen version keep a result from passing whatever a person decides, so that reason stands beside the findings that wait."""
    undecided = {"undecided": {7}, "false_positives": {7: 1}}
    runs = [
        load_scored_run(
            write_run(
                tmp_path / name,
                caught,
                prompt=prompt,
                version="v1.2+modified",
                **extra,  # type: ignore[arg-type]
            )
        )
        for name, caught, prompt, extra in (
            ("a1", {0, 1}, "a", undecided),
            ("a2", {0, 2}, "a", undecided),
            ("b", set(range(12)), "b", {}),
        )
    ]

    report = decide_gate(runs[:2], runs[2:], "held_out")

    assert (report.verdict, report.reasons) == (
        "needs_human",
        [
            waiting_reason(2, 0, AGAIN_WITH_RESCORE),
            "The cases are not a frozen version (v1.2+modified).",
        ],
    )


def test_a_coverage_below_the_minimum_is_incomplete_while_findings_wait(
    tmp_path: Path,
) -> None:
    """A coverage below the configured minimum makes the result incomplete whatever a person decides, so it does so while findings wait as well."""
    cases = dataset_cases()
    baseline, candidate = view_runs(
        tmp_path,
        set(range(10)),
        shared=fingerprinted(cases),
        absent={18, 19},
        undecided={9},
        false_positives={9: 1},
    )

    report = evaluate_gate(
        GateConfig(minimum_paired_coverage=0.95), baseline, candidate, "held_out", cases
    )

    assert (report.verdict, report.reasons) == (
        "incomplete",
        [
            waiting_reason(0, 1),
            "The candidate did not complete 2 cases that the current version "
            "completes: case-18, case-19.",
            "Only 18 of 20 cases of the dataset's held_out split were completed by "
            "every run (90%); the configuration asks for 95%.",
        ],
    )


def test_each_scenario_row_of_gate_md_shows_its_own_counts(tmp_path: Path) -> None:
    """gate.md names each scenario beside its own counts: the row that credits the current version's undecided matches holds the least favourable change for the candidate, the row that credits the candidate's the most favourable."""
    baseline, candidate = view_runs(
        tmp_path,
        set(range(8)),
        baseline={"undecided": {10, 11}, "false_positives": {10: 1, 11: 1}},
        undecided={8},
        false_positives={8: 1},
    )

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    # Caught: 5 strict and 7 credited per current run, 8 strict and 9 credited for the candidate.
    lines = render_gate(report).splitlines()
    for label, change in (
        ("strict", "+3.0"),
        ("every undecided match credited", "+2.0"),
        ("only the current version's undecided matches credited", "+1.0"),
        ("only the candidate's undecided matches credited", "+4.0"),
    ):
        assert any(line.startswith(f"| {label} | {change} (") for line in lines), label
    # Each side's own count of what waits, and no scenario offered as the verdict.
    text = render_gate(report)
    assert (
        "4 findings still wait for a person in the current version's runs and 1 in "
        "the candidate's"
    ) in text
    assert "to show what that bound gives; none of them is the verdict." in text


def test_a_fixed_limit_alone_keeps_every_scenario_from_passing(tmp_path: Path) -> None:
    """A scenario whose counts clear the noise but miss a fixed limit does not pass, in gate.json and gate.md as in the verdict."""
    baseline, candidate = view_runs(tmp_path, set(range(10)))

    report = evaluate_gate(
        GateConfig(minimum_recall_gain=0.3), baseline, candidate, "held_out"
    )

    limit = "Recall rose by +0.250, less than the required 0.300."
    assert (report.verdict, report.reasons) == ("needs_human", [limit])
    strict = report.scenarios["strict"]
    assert (strict.noise_failures, strict.limit_failures, strict.passed) == (
        [],
        [limit],
        False,
    )
    # With nothing waiting for a person every scenario counts, and fails, the same.
    assert all(scenario == strict for scenario in report.scenarios.values())
    assert f"| strict | +5.0 (2.8) | +0.0 (1.0) | +0.250 | +0.000 | {limit} |" in (
        render_gate(report)
    )


@pytest.mark.parametrize(
    ("current", "limits"),
    [("quiet", None), ("quiet", (0.25, 0.05)), ("noisy", None)],
    ids=["noise only", "with fixed limits", "noisy current version"],
)
def test_a_pass_never_rests_on_matches_nobody_decided(
    tmp_path: Path, current: str, limits: tuple[float, float] | None
) -> None:
    """The gate credited the current version's and the candidate's undecided matches alike, so it passed a gain that a person deciding those matches against the candidate would erase."""
    # Both current runs catch five defects and leave two missed defects undecided (the noisy pair disagrees on two more); the candidate catches three more than they do and leaves two undecided.
    count = 10 if current == "quiet" else 14
    first, second = ({7}, {8}) if current == "noisy" else (set(), set())
    config = (
        GateConfig()
        if limits is None
        else GateConfig(
            minimum_recall_gain=limits[0],
            maximum_false_positive_rise_per_case=limits[1],
        )
    )
    candidate_caught = set(range(len(first) + 8))
    candidate_undecided = {len(candidate_caught), len(candidate_caught) + 1}

    def gate(name: str, decided: bool) -> GateReport:
        """decided: a person decided the current version's undecided matches as the defects and the candidate's as no label."""
        current_undecided = set() if decided else {5, 6}
        runs = [
            load_view_run(
                write_view_run(
                    tmp_path / name / run,
                    set(range(5)) | own | ({5, 6} if decided else set()),
                    undecided=current_undecided,
                    false_positives=dict.fromkeys(current_undecided, 1),
                    count=count,
                )
            )
            for run, own in (("a1", first), ("a2", second))
        ]
        runs.append(
            load_view_run(
                write_view_run(
                    tmp_path / name / "c",
                    candidate_caught,
                    undecided=set() if decided else candidate_undecided,
                    false_positives=dict.fromkeys(candidate_undecided, 1),
                    prompt="b",
                    count=count,
                )
            )
        )
        return evaluate_gate(config, runs[:2], runs[2:], "held_out")

    undecided, decided = gate("undecided", decided=False), gate("decided", True)

    assert (undecided.verdict, undecided.reasons) == (
        "needs_human",
        [waiting_reason(4, 2)],
    )
    assert undecided.scenarios["strict"].passed
    assert undecided.scenarios["all_undecided_credited"].passed
    least = undecided.scenarios["only_baseline_credited"]
    assert (least.caught_defects.change, least.false_positives.change) == (1.0, 2.0)
    assert not least.passed
    # Decided that way, the runs fail outright, with the counts of the least favourable scenario.
    assert decided.verdict == "needs_human"
    assert decided.pending_adjudication == {"baseline": 0, "candidate": 0}
    assert not any(WAITING in reason for reason in decided.reasons)
    assert decided.scenarios["strict"] == least


# Whether a scenario credits the undecided matches of the current version, and of the candidate.
SCENARIO_CREDITS = {
    "strict": (False, False),
    "all_undecided_credited": (True, True),
    "only_baseline_credited": (True, False),
    "only_candidate_credited": (False, True),
}


def test_no_pass_or_failure_while_a_match_waits_for_a_person_on_every_small_case(
    tmp_path: Path,
) -> None:
    """Exhaustive over small runs, against counts worked out from the states: any undecided match on a paired case of any run leaves the result to a person, with the counts per side and no scenario's failure as a reason; with none, every scenario counts the same and the strict one is the verdict. The scenarios are reported either way."""
    # baseline_pair moves 4 cases between its runs: a run's variance is 2 in every scenario, a false positive's 0.
    caught_noise = 1.645 * (2 / 2 + 2 / 1) ** 0.5
    false_positive_noise = 1.0
    domain = itertools.product(
        range(5, 11),  # cases the candidate catches: 0 .. n-1
        (0, 2, 4),  # missed cases the candidate leaves undecided
        (0, 2),  # missed cases both baseline runs leave undecided
        (False, True),  # the candidate's run excludes case 0
        (None, (0.15, 0.05)),  # fixed limits: recall gain, false positive rise
    )
    lost = [
        "The candidate did not complete 1 cases that the current version completes: "
        "case-00."
    ]
    mismatches: list[tuple[int, str]] = []
    outcomes = set()
    for index, (caught, undecided, baseline_undecided, excluded, limits) in enumerate(
        domain
    ):
        root = tmp_path / str(index)
        candidate_undecided = set(range(caught, caught + undecided))
        base_undecided = set(range(10, 10 + baseline_undecided))
        baseline, candidate = view_runs(
            root,
            set(range(caught)),
            baseline={
                "undecided": base_undecided,
                "false_positives": dict.fromkeys(base_undecided, 1),
            },
            undecided=candidate_undecided,
            false_positives=dict.fromkeys(candidate_undecided, 1),
            excluded={0} if excluded else set(),
        )
        config = (
            GateConfig()
            if limits is None
            else GateConfig(
                minimum_recall_gain=limits[0],
                maximum_false_positive_rise_per_case=limits[1],
            )
        )

        report = evaluate_gate(config, baseline, candidate, "held_out")

        paired = [i for i in range(CASE_COUNT) if not (excluded and i == 0)]
        # Caught defects and false positives of one run on the paired cases, with its undecided matches left false positives or credited.
        totals = {
            "current": {
                False: (sum(1 for i in paired if i < 5), baseline_undecided),
                True: (sum(1 for i in paired if i < 5) + baseline_undecided, 0),
            },
            "candidate": {
                False: (sum(1 for i in paired if i < caught), undecided),
                True: (sum(1 for i in paired if i < caught) + undecided, 0),
            },
        }

        def clears(
            credit_current: bool, credit_candidate: bool
        ) -> tuple[float, float, bool]:
            current_caught, current_false = totals["current"][credit_current]
            candidate_caught, candidate_false = totals["candidate"][credit_candidate]
            caught_change = candidate_caught - current_caught
            false_change = candidate_false - current_false
            return (
                caught_change,
                false_change,
                caught_change > caught_noise
                and false_change <= false_positive_noise
                and (
                    limits is None
                    or (
                        caught_change / len(paired) >= limits[0]
                        and false_change / len(paired) <= limits[1]
                    )
                ),
            )

        # Both baseline runs leave their undecided matches on paired cases, the candidate its own.
        waiting = {"baseline": 2 * baseline_undecided, "candidate": undecided}
        strict_clears = clears(False, False)[2]
        strict = report.scenarios["strict"]
        if any(waiting.values()):
            expected_verdict = "needs_human"
            expected_reasons = [
                waiting_reason(waiting["baseline"], waiting["candidate"]),
                *(lost if excluded else []),
            ]
        else:
            expected_verdict = (
                "pass" if strict_clears and not excluded else "needs_human"
            )
            expected_reasons = [
                *strict.noise_failures,
                *(lost if excluded else []),
                *strict.limit_failures,
            ]
        mismatches += [
            (index, what)
            for what, matches in (
                ("verdict", report.verdict == expected_verdict),
                ("reasons", report.reasons == expected_reasons),
                ("pending", report.pending_adjudication == waiting),
                *(
                    (
                        f"scenario {name}",
                        (
                            scenario.caught_defects.change,
                            scenario.false_positives.change,
                            scenario.passed,
                            scenario.caught_defects.noise
                            == pytest.approx(caught_noise),
                            scenario.false_positives.noise,
                        )
                        == (
                            *clears(*SCENARIO_CREDITS[name]),
                            True,
                            false_positive_noise,
                        ),
                    )
                    for name, scenario in report.scenarios.items()
                ),
                # With nothing waiting, crediting the undecided matches changes nothing.
                (
                    "scenarios coincide",
                    any(waiting.values())
                    or all(s == strict for s in report.scenarios.values()),
                ),
                # Without confirmed thresholds no verdict binds, a pass included.
                ("binding", (report.mode, report.binding) == ("dry_run", False)),
            )
            if not matches
        ]
        outcomes.add(
            (tuple(sorted(report.scenarios)), any(waiting.values()), strict_clears)
        )

    assert not mismatches, f"{len(mismatches)} mismatches (state, check): {mismatches}"
    # Every report has the four scenarios, and the domain holds a strict pass and a strict failure both with and without matches that wait.
    names = tuple(sorted(SCENARIO_CREDITS))
    assert outcomes == {
        (names, waits, clears) for waits in (False, True) for clears in (False, True)
    }


def test_without_thresholds_the_gate_is_an_advisory_noise_check(tmp_path: Path) -> None:
    baseline, candidate = view_runs(tmp_path, set(range(7)))

    report = evaluate_gate(GateConfig(), baseline, candidate, "held_out")

    assert all(
        report.config[name] is None
        for name in (
            "minimum_recall_gain",
            "maximum_false_positive_rise_per_case",
            "minimum_paired_coverage",
        )
    )
    assert not any(s.limit_failures for s in report.scenarios.values())
    assert (report.verdict, report.mode, report.binding) == (
        "needs_human",
        "dry_run",
        False,
    )
    assert any("thresholds wait for" in note for note in report.notes)


def test_enforce_without_confirmed_thresholds_is_refused_by_the_command(
    tmp_path: Path,
) -> None:
    view_runs(tmp_path, set(range(10)))
    config = tmp_path / "enforce.json"
    config.write_text(
        json.dumps({"mode": "enforce", "minimum_recall_gain": 0.1}), encoding="utf-8"
    )

    exit_code = main(
        [
            "gate",
            "--baseline-run",
            str(tmp_path / "a1"),
            "--baseline-run",
            str(tmp_path / "a2"),
            "--candidate-run",
            str(tmp_path / "c"),
            "--config",
            str(config),
            "--output-directory",
            str(tmp_path / "gate"),
        ]
    )

    assert exit_code == 1
    assert not (tmp_path / "gate").exists()


ENFORCE_THRESHOLDS = {
    "minimum_recall_gain": 0.1,
    "maximum_false_positive_rise_per_case": 0.1,
    "minimum_paired_coverage": 0.9,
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


@pytest.mark.parametrize("unset", [*ENFORCE_THRESHOLDS, "every threshold"])
def test_enforce_is_refused_until_every_fixed_threshold_is_set(
    tmp_path: Path, unset: str
) -> None:
    """enforce bound a verdict when a configuration named only who confirmed the thresholds: a binding pass rested on the noise test alone, with no limit on false positives and no measured coverage."""
    view_runs(tmp_path, set(range(10)))
    confirmed = ENFORCE_CONFIRMED
    missing = [
        name for name in ENFORCE_THRESHOLDS if unset in (name, "every threshold")
    ]
    settings = {
        **confirmed,
        **{
            name: value
            for name, value in ENFORCE_THRESHOLDS.items()
            if name not in missing
        },
    }
    config = tmp_path / "enforce.json"
    config.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(ValidationError, match=f"enforce needs {', '.join(missing)};"):
        GateConfig.model_validate(settings)
    exit_code = main(
        [
            "gate",
            "--baseline-run",
            str(tmp_path / "a1"),
            "--baseline-run",
            str(tmp_path / "a2"),
            "--candidate-run",
            str(tmp_path / "c"),
            "--config",
            str(config),
            "--output-directory",
            str(tmp_path / "gate"),
        ]
    )
    assert (exit_code, (tmp_path / "gate").exists()) == (1, False)
    # With every threshold set and confirmed, and the view and the cases pinned, enforce is accepted.
    assert GateConfig.model_validate({**confirmed, **ENFORCE_THRESHOLDS}).mode == (
        "enforce"
    )


def enforced_gate(
    tmp_path: Path,
    config_text: str,
    *extra: str,
    view: str = "model_only",
    scoring_protocol: str = "evidence-v2",
    recorded: dict[str, object] | None = None,
) -> int:
    """The gate command under this configuration on the cases of dataset_cases, with runs the view reads that were scored on them, in model_only with this protocol; recorded replaces more fields of every run's run_configuration."""
    cases = dataset_cases()
    tmp_path.mkdir(parents=True, exist_ok=True)
    if view == "model_only":
        view_runs(
            tmp_path,
            set(range(10)),
            shared={
                **fingerprinted(cases),
                "scoring_protocol": scoring_protocol,
                **(recorded or {}),
            },
        )
    else:
        gate_runs_on(tmp_path, cases, set(range(10)))
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]), encoding="utf-8"
    )
    config = tmp_path / "config.json"
    config.write_text(config_text, encoding="utf-8")
    return main(
        [
            "gate",
            "--baseline-run",
            str(tmp_path / "a1"),
            "--baseline-run",
            str(tmp_path / "a2"),
            "--candidate-run",
            str(tmp_path / "c"),
            "--view",
            view,
            "--cases",
            str(cases_file),
            "--config",
            str(config),
            "--output-directory",
            str(tmp_path / "gate"),
            *extra,
        ]
    )


@pytest.mark.parametrize(
    ("pin", "value", "missing"),
    [
        ("required_view", None, "required_view model_only"),
        ("required_view", "legacy", "required_view model_only"),
        ("required_cases_sha256", None, "required_cases_sha256"),
        ("required_cases_sha256", " ", "required_cases_sha256"),
    ],
    ids=["view unset", "view legacy", "cases unset", "cases blank"],
)
def test_enforce_binds_only_the_formal_view_on_pinned_cases(
    tmp_path: Path, pin: str, value: str | None, missing: str
) -> None:
    """enforce bound a verdict read in the legacy view, which counts the audit's findings as the reviewer's, and one on cases no configuration pinned, where the frozen check trusts the version name a manifest gives."""
    fingerprint = dataset_fingerprint(dataset_cases())
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": fingerprint,
        pin: value,
    }

    with pytest.raises(ValidationError, match=f"enforce needs {missing};"):
        GateConfig.model_validate(settings)
    # Under a configuration that pins both, runs read in legacy are refused before any verdict, and model_only binds.
    pinned = json.dumps(
        {
            **ENFORCE_CONFIRMED,
            **ENFORCE_THRESHOLDS,
            "required_cases_sha256": fingerprint,
        }
    )
    assert enforced_gate(tmp_path / "legacy", pinned, view="legacy") == 1
    assert not (tmp_path / "legacy" / "gate").exists()
    assert enforced_gate(tmp_path / "formal", pinned) == 0


@pytest.mark.parametrize(
    ("pin", "value", "refusal"),
    [
        ("required_split", None, "enforce needs required_split;"),
        (
            "required_scoring_protocol",
            None,
            "enforce needs required_scoring_protocol;",
        ),
        # A blank protocol names no protocol, so it is refused in any mode.
        (
            "required_scoring_protocol",
            " ",
            "Input should be 'lines-v1' or 'evidence-v2'",
        ),
    ],
    ids=["split unset", "protocol unset", "protocol blank"],
)
def test_enforce_binds_only_on_the_split_and_the_protocol_it_pins(
    tmp_path: Path,
    pin: str,
    value: str | None,
    refusal: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """enforce bound a verdict on whichever split --split named, the calibration split a reviewer may be tuned on included, and on runs of whichever scoring protocol they were scored with, since a configuration could leave both unpinned."""
    fingerprint = dataset_fingerprint(dataset_cases())
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": fingerprint,
        pin: value,
    }

    with pytest.raises(ValidationError, match=refusal):
        GateConfig.model_validate(settings)
    # Under a configuration that pins both, another split is refused before any verdict.
    pinned = json.dumps(
        {
            **ENFORCE_CONFIRMED,
            **ENFORCE_THRESHOLDS,
            "required_cases_sha256": fingerprint,
        }
    )
    capsys.readouterr()
    assert enforced_gate(tmp_path / "dev", pinned, "--split", "calibration") == 1
    assert "the gate requires the held_out split, not calibration" in (
        capsys.readouterr().err
    )
    assert not (tmp_path / "dev" / "gate").exists()
    assert enforced_gate(tmp_path / "holdout", pinned) == 0


@pytest.mark.parametrize(
    "protocol",
    ["", " evidence-v2", "evidence-v2 ", "evidence_v2", "Evidence-v2", "lines-v2"],
)
@pytest.mark.parametrize("mode", ["dry_run", "enforce"])
def test_a_scoring_protocol_pin_names_a_protocol_exactly(
    tmp_path: Path, mode: str, protocol: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pinned scoring protocol was any string: one with a stray space passed the enforce check and then refused every run, and a misspelled one was accepted until the gate compared it with the runs, so a configuration that could never give a verdict looked valid."""
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": dataset_fingerprint(dataset_cases()),
        "mode": mode,
        "required_scoring_protocol": protocol,
    }

    with pytest.raises(
        ValidationError, match="Input should be 'lines-v1' or 'evidence-v2'"
    ):
        GateConfig.model_validate(settings)
    capsys.readouterr()
    assert enforced_gate(tmp_path, json.dumps(settings)) == 1
    assert "required_scoring_protocol" in capsys.readouterr().err
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize("protocol", ["evidence-v2", "lines-v1"])
def test_the_split_and_the_protocol_a_verdict_is_pinned_to_are_in_gate_json(
    tmp_path: Path, protocol: str
) -> None:
    """gate.json must name the split and the protocol a binding verdict was pinned to, and leave out a split nobody pinned, as before a split could be pinned. A lines-v1 pin binds on runs scored lines-v1, under which nothing waits for a person, and refuses runs of the other protocol."""
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": dataset_fingerprint(dataset_cases()),
        "required_scoring_protocol": protocol,
    }
    other = "lines-v1" if protocol == "evidence-v2" else "evidence-v2"

    assert (
        enforced_gate(
            tmp_path / "pinned", json.dumps(settings), scoring_protocol=protocol
        )
        == 0
    )
    saved = json.loads(
        (tmp_path / "pinned" / "gate" / "gate.json").read_text(encoding="utf-8")
    )
    assert (
        saved["binding"],
        saved["scoring_protocol"],
        saved["config"]["required_split"],
        saved["config"]["required_scoring_protocol"],
    ) == (True, protocol, "held_out", protocol)
    assert (
        enforced_gate(tmp_path / "other", json.dumps(settings), scoring_protocol=other)
        == 1
    )
    assert not (tmp_path / "other" / "gate").exists()
    unpinned = json.dumps({"required_scoring_protocol": protocol})
    assert enforced_gate(tmp_path / "dry", unpinned, scoring_protocol=protocol) == 0
    saved = json.loads(
        (tmp_path / "dry" / "gate" / "gate.json").read_text(encoding="utf-8")
    )
    assert (saved["binding"], "required_split" in saved["config"]) == (False, False)


# Every setting enforce needs, with the name its refusal gives when it is left out.
ENFORCE_NEEDS = {
    "thresholds_confirmed_by": "thresholds_confirmed_by",
    "thresholds_confirmed_on": "thresholds_confirmed_on",
    **{name: name for name in ENFORCE_THRESHOLDS},
    "required_view": "required_view model_only",
    "required_cases_sha256": "required_cases_sha256",
    "required_split": "required_split",
    "required_scoring_protocol": "required_scoring_protocol",
    "required_match_decisions_sha256": "required_match_decisions_sha256",
    "required_duplicate_groups_sha256": "required_duplicate_groups_sha256",
}


@pytest.mark.parametrize("unset", list(ENFORCE_NEEDS))
def test_enforce_needs_each_pin_whatever_else_the_configuration_sets(
    unset: str,
) -> None:
    """Each setting enforce needs is refused when it alone is left out, with every other one and the optional dataset version set: none stands in for another."""
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_dataset_version": "v1.2",
    }
    assert set(ENFORCE_NEEDS) <= set(settings)
    assert GateConfig.model_validate(settings).mode == "enforce"
    del settings[unset]

    with pytest.raises(ValidationError, match=f"enforce needs {ENFORCE_NEEDS[unset]};"):
        GateConfig.model_validate(settings)


DECISIONS_A, DECISIONS_B = "a" * 64, "b" * 64


@pytest.mark.parametrize(
    ("pin", "recorded"),
    [("match_decisions", "decisions"), ("duplicate_groups", "groups")],
)
def test_enforce_binds_only_on_the_decisions_and_groups_it_pins(
    tmp_path: Path, pin: str, recorded: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A binding verdict given with nothing waiting was reversed by a decision given later to every run, an answer to another run's question about the same finding or a row left blank in an earlier file, while enforce went on binding: it never named the decisions or the confirmed groups it rested on."""
    name = f"{pin}_sha256"
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": dataset_fingerprint(dataset_cases()),
    }
    given = {name: DECISIONS_A}

    # Runs scored without any, as the pin none says.
    assert enforced_gate(tmp_path / "none", json.dumps(settings)) == 0
    # The same runs scored with some refuse to bind under none, until the new input is pinned on purpose.
    capsys.readouterr()
    assert enforced_gate(tmp_path / "given", json.dumps(settings), recorded=given) == 1
    assert (
        f"the gate requires the {pin.replace('_', ' ')} none, the runs were scored "
        f"with ['{DECISIONS_A}']"
    ) in capsys.readouterr().err
    assert not (tmp_path / "given" / "gate").exists()
    pinned = {**settings, f"required_{name}": DECISIONS_A}
    assert enforced_gate(tmp_path / "pinned", json.dumps(pinned), recorded=given) == 0
    saved = json.loads(
        (tmp_path / "pinned" / "gate" / "gate.json").read_text(encoding="utf-8")
    )
    assert (saved["binding"], saved["config"][f"required_{name}"]) == (
        True,
        DECISIONS_A,
    )
    assert saved["fingerprints"][name] == DECISIONS_A
    # Another input is refused, and runs scored without any are refused under a fingerprint.
    other = {**settings, f"required_{name}": DECISIONS_B}
    assert enforced_gate(tmp_path / "other", json.dumps(other), recorded=given) == 1
    assert enforced_gate(tmp_path / "absent", json.dumps(pinned)) == 1
    assert not (tmp_path / "other" / "gate").exists()
    assert not (tmp_path / "absent" / "gate").exists()
    # A dry run refuses on the pin too, so the pin means the same in either mode.
    dry = json.dumps({f"required_{name}": "none"})
    assert enforced_gate(tmp_path / "dry", dry, recorded=given) == 1
    assert enforced_gate(tmp_path / "dry-none", dry) == 0


@pytest.mark.parametrize(
    "value",
    ["", " none", "None", "null", DECISIONS_A.upper(), DECISIONS_A[:-1], "decisions"],
)
@pytest.mark.parametrize(
    "pin", ["required_match_decisions_sha256", "required_duplicate_groups_sha256"]
)
@pytest.mark.parametrize("mode", ["dry_run", "enforce"])
def test_a_decisions_or_groups_pin_is_a_fingerprint_or_none(
    mode: str, pin: str, value: str
) -> None:
    """A pin that is neither none nor a fingerprint as the runs record it could never match a run."""
    settings = {**ENFORCE_CONFIRMED, **ENFORCE_THRESHOLDS, "mode": mode, pin: value}

    with pytest.raises(ValidationError, match=pin):
        GateConfig.model_validate(settings)


def test_a_configuration_that_pins_no_decisions_or_groups_serializes_as_before() -> (
    None
):
    """gate.json records the configuration; one that pins neither must record it as it did before they could be pinned."""
    assert set(GateConfig().model_dump(mode="json")) == {
        "schema_version",
        "mode",
        "thresholds_confirmed_by",
        "thresholds_confirmed_on",
        "noise_multiplier",
        "minimum_recall_gain",
        "maximum_false_positive_rise_per_case",
        "minimum_paired_coverage",
        "required_dataset_version",
        "required_cases_sha256",
        "required_scoring_protocol",
        "required_view",
    }
    pinned = GateConfig(
        required_match_decisions_sha256="none",
        required_duplicate_groups_sha256=DECISIONS_A,
    ).model_dump(mode="json")
    assert (
        pinned["required_match_decisions_sha256"],
        pinned["required_duplicate_groups_sha256"],
    ) == ("none", DECISIONS_A)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("minimum_recall_gain", "NaN"),
        ("minimum_recall_gain", "-Infinity"),
        ("minimum_recall_gain", "-0.1"),
        ("minimum_recall_gain", "1.5"),
        ("maximum_false_positive_rise_per_case", "NaN"),
        ("maximum_false_positive_rise_per_case", "Infinity"),
        ("maximum_false_positive_rise_per_case", "-0.1"),
        ("minimum_paired_coverage", "NaN"),
        ("minimum_paired_coverage", "0"),
        ("minimum_paired_coverage", "1.5"),
        ("noise_multiplier", "Infinity"),
        ("noise_multiplier", "NaN"),
        ("noise_multiplier", "0"),
        ("noise_multiplier", "-1"),
    ],
)
def test_a_threshold_that_is_not_a_usable_number_is_refused(
    tmp_path: Path, setting: str, value: str
) -> None:
    """A NaN or infinite threshold counted as set, and every comparison with it is false, so a binding pass rested on the noise test alone while gate.json recorded the threshold as null; an out-of-range one could never hold or never fail."""
    fingerprint = dataset_fingerprint(dataset_cases())
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": fingerprint,
    }
    settings.pop(setting, None)
    # The JSON parser reads the NaN and Infinity literals that json.dumps writes for such floats.
    text = json.dumps(settings)[:-1] + f', "{setting}": {value}}}'

    with pytest.raises(ValidationError, match=setting):
        GateConfig.model_validate_json(text)
    assert enforced_gate(tmp_path, text) == 1
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize(
    ("setting", "value", "exit_code"),
    [
        ("minimum_recall_gain", 0, 0),
        ("minimum_recall_gain", 1, NEEDS_HUMAN_EXIT_CODE),
        ("maximum_false_positive_rise_per_case", 0, 0),
        ("minimum_paired_coverage", 1, 0),
    ],
)
def test_a_threshold_at_the_edge_of_its_range_is_accepted_and_applied(
    tmp_path: Path, setting: str, value: float, exit_code: int
) -> None:
    """Every range includes its edges: a recall gain of 0 or of 1, no rise in false positives at all, and every case of the split; each binds as set."""
    settings = {
        **ENFORCE_CONFIRMED,
        **ENFORCE_THRESHOLDS,
        "required_cases_sha256": dataset_fingerprint(dataset_cases()),
        setting: value,
    }

    assert enforced_gate(tmp_path, json.dumps(settings)) == exit_code
    saved = json.loads((tmp_path / "gate" / "gate.json").read_text(encoding="utf-8"))
    assert (saved["binding"], saved["config"][setting]) == (True, value)


@pytest.mark.parametrize(
    "setting", ["thresholds_confirmed_by", "thresholds_confirmed_on"]
)
def test_a_blank_confirmation_of_the_thresholds_is_no_confirmation(
    setting: str,
) -> None:
    """Under enforce, a name or a date of nothing but spaces says nobody confirmed the thresholds."""
    with pytest.raises(ValidationError, match=f"enforce needs {setting};"):
        GateConfig.model_validate(
            {**ENFORCE_CONFIRMED, **ENFORCE_THRESHOLDS, setting: "   "}
        )


def test_the_noise_multiplier_on_the_command_line_must_be_finite(
    tmp_path: Path,
) -> None:
    view_runs(tmp_path, set(range(10)))

    def gate(multiplier: str) -> int:
        return main(
            [
                "gate",
                "--baseline-run",
                str(tmp_path / "a1"),
                "--baseline-run",
                str(tmp_path / "a2"),
                "--candidate-run",
                str(tmp_path / "c"),
                "--noise-multiplier",
                multiplier,
                "--output-directory",
                str(tmp_path / f"gate-{multiplier}"),
            ]
        )

    assert (gate("inf"), gate("nan"), gate("2")) == (1, 1, 0)


# gate.json as the gate wrote it before it read model_only, for the scenario below.
EARLIER_LEGACY_REPORT = {
    "verdict": "incomplete",
    "reasons": [
        "False positives rose by more than the noise.",
        "The candidate did not complete 2 cases that the current version completes: case-14, case-15.",
        "Only 14 of 20 cases of the dataset's held_out split were completed by every run (70%); the configuration asks for 90%.",
        "Recall rose by +0.357, less than the required 0.500.",
        "False positives per case rose by +0.286, more than the allowed 0.100.",
    ],
    "notes": [
        "Dry run: this verdict is advisory and does not block anything. The thresholds wait for an independent judge check, an A/A test and the team's confirmation."
    ],
    "split": "held_out",
    "dataset_version": "v1.2",
    "noise_multiplier": 1.645,
    "baseline_runs": ["a1", "a2"],
    "candidate_runs": ["c"],
    "paired_case_count": 14,
    "paired_pull_request_count": 14,
    "labeled_defect_count": 14,
    "undecided_count": 0,
    "caught_defects": {
        "baseline_counts": [5, 5],
        "candidate_counts": [10],
        "change": 5.0,
        "noise": 2.849223578450803,
    },
    "false_positives": {
        "baseline_counts": [0, 0],
        "candidate_counts": [4],
        "change": 4.0,
        "noise": 1.0,
    },
    "excluded_cases": ["case-14", "case-15"],
    "smallest_passing_gain_by_run_count": {
        "1": 3.29,
        "2": 2.3263813101037414,
        "3": 1.8994823856338687,
        "5": 1.4713327291948617,
    },
    "schema_version": "eval-gate/1",
    "mode": "dry_run",
    "binding": False,
    "evaluation_view": "legacy",
    "scoring_protocol": None,
    "paired_coverage": 0.7,
    "dataset_split_case_count": 20,
    "config": {
        "schema_version": "eval-gate-config/1",
        "mode": "dry_run",
        "thresholds_confirmed_by": "",
        "thresholds_confirmed_on": "",
        "noise_multiplier": 1.645,
        "minimum_recall_gain": 0.5,
        "maximum_false_positive_rise_per_case": 0.1,
        "minimum_paired_coverage": 0.9,
        "required_dataset_version": None,
        "required_cases_sha256": None,
        "required_scoring_protocol": None,
        "required_view": None,
    },
}


def test_the_legacy_gate_reproduces_an_earlier_report(tmp_path: Path) -> None:
    """A legacy gate.json equals the one the gate wrote before it read model_only, apart from the fields added since."""
    cases = dataset_cases()
    gate_runs_on(
        tmp_path,
        cases,
        set(range(10)),
        listed=16,
        incomplete={14, 15},
        false_positives={0: 2, 1: 2},
    )
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]), encoding="utf-8"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "minimum_paired_coverage": 0.9,
                "minimum_recall_gain": 0.5,
                "maximum_false_positive_rise_per_case": 0.1,
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "gate",
                "--baseline-run",
                str(tmp_path / "a1"),
                "--baseline-run",
                str(tmp_path / "a2"),
                "--candidate-run",
                str(tmp_path / "c"),
                "--view",
                "legacy",
                "--cases",
                str(cases_file),
                "--config",
                str(config),
                "--output-directory",
                str(tmp_path / "gate"),
            ]
        )
        == 0
    )

    saved = json.loads((tmp_path / "gate" / "gate.json").read_text(encoding="utf-8"))
    added = {"scenarios", "excluded_by_view", "fingerprints", "pending_adjudication"}
    assert {name: value for name, value in saved.items() if name not in added} == (
        EARLIER_LEGACY_REPORT
    )
    assert saved["pending_adjudication"] == {"baseline": 0, "candidate": 0}


# From saved runs through rescore and views to the gate.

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


def score_and_gate(
    root: Path, runs: list[str], view: str, *extra: str
) -> dict[str, object]:
    """Rescore or views every run, then gate the first two against the rest; returns gate.json."""
    command = "views" if view == "model_only" else "rescore"
    for name in runs:
        assert (
            main(
                [
                    command,
                    "--cases",
                    str(root / "replay_cases"),
                    "--run",
                    str(root / name),
                    "--scoring",
                    "lines-v1",
                    "--output-directory",
                    str(root / f"{name}-{view}"),
                    *extra,
                ]
            )
            == 0
        )
    arguments = ["gate", "--view", view, "--cases", str(root / "replay_cases")]
    for role, name in zip(("baseline", "baseline", *["candidate"] * len(runs)), runs):
        arguments += [f"--{role}-run", str(root / f"{name}-{view}")]
    assert main([*arguments, "--output-directory", str(root / f"gate-{view}")]) == 0
    return json.loads((root / f"gate-{view}" / "gate.json").read_text(encoding="utf-8"))


def test_the_formal_gate_sees_a_reviewer_regression_the_audit_hides(
    tmp_path: Path,
) -> None:
    """Read from cases.json, the gate counted the audit's findings as the reviewer's: a candidate that stopped finding ten defects the audit also reports passed."""
    replay_cases(tmp_path)
    audit = set(range(10))
    write_replay_run(tmp_path, "a1", "p-a", audit, set(range(15)), set(range(8)))
    write_replay_run(
        tmp_path, "a2", "p-a", audit, set(range(15)), set(range(6)) | {8, 9}
    )
    # The candidate finds six more port defects and stops reporting the performance defects of the first ten cases.
    write_replay_run(tmp_path, "c1", "p-b", audit, set(range(10, 15)), set(range(14)))

    legacy = score_and_gate(tmp_path, ["a1", "a2", "c1"], "legacy")
    model_only = score_and_gate(tmp_path, ["a1", "a2", "c1"], "model_only")

    assert legacy["caught_defects"]["baseline_counts"] == [23, 23]  # type: ignore[index]
    assert legacy["caught_defects"]["candidate_counts"] == [29]  # type: ignore[index]
    assert legacy["verdict"] == "pass"
    assert model_only["caught_defects"]["candidate_counts"] == [19]  # type: ignore[index]
    assert (model_only["verdict"], model_only["reasons"]) == (
        "needs_human",
        ["Recall fell by more than the noise."],
    )
    assert (model_only["paired_coverage"], model_only["dataset_split_case_count"]) == (
        1.0,
        20,
    )
    # Both views of a run were scored on the same recorded cases and labels.
    assert model_only["fingerprints"] == legacy["fingerprints"]


def test_views_and_rescore_record_what_the_gate_compares(tmp_path: Path) -> None:
    """Runs scored with different decisions or duplicate groups could not be told apart, and views.json carried no counts the gate could read."""
    cases_path = replay_cases(tmp_path)
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        write_replay_run(
            tmp_path,
            name,
            prompt,
            set(),
            set(range(15)),
            set(range(8)),
            unattributed={3} if name == "c1" else None,
        )
    decisions = tmp_path / "decisions.json"
    decisions.write_text(
        json.dumps(
            [
                {
                    "sample_id": "case-00",
                    "head_commit_sha": "b" * 40,
                    "finding_id": "f-1",
                    "rule_id": "DOCS_MATCH_CODE",
                    "file_path": GUIDE,
                    "line_start": 5,
                    "line_end": 5,
                    "quote": "quoted text",
                    "claim": "A claim.",
                    "ambiguity": "lines_only",
                    "labels": [],
                    "decision": "port",
                    "decided_by": "annotator-a",
                }
            ]
        ),
        encoding="utf-8",
    )
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps(
            [
                {
                    "group_id": "g1",
                    "sample_id": "case-01",
                    "head_commit_sha": "b" * 40,
                    "finding_ids": ["f-2", "f-3"],
                    "status": "confirmed",
                    "decided_by": "maintainer",
                }
            ]
        ),
        encoding="utf-8",
    )

    def views(name: str, *extra: str) -> Path:
        output = tmp_path / f"{name}-views{len(extra)}"
        arguments = ["views", "--cases", str(cases_path), "--run", str(tmp_path / name)]
        assert (
            main(
                [
                    *arguments,
                    "--scoring",
                    "evidence-v2",
                    *extra,
                    "--output-directory",
                    str(output),
                ]
            )
            == 0
        )
        return output

    inputs = ("--match-decisions", str(decisions), "--duplicates", str(groups))
    scored = [views(name, *inputs) for name in ("a1", "a2", "c1")]
    assert (
        main(
            [
                "rescore",
                "--cases",
                str(cases_path),
                "--run",
                str(tmp_path / "a1"),
                "--scoring",
                "evidence-v2",
                "--match-decisions",
                str(decisions),
                "--output-directory",
                str(tmp_path / "rescored"),
            ]
        )
        == 0
    )

    recorded = json.loads((scored[0] / "views.json").read_text(encoding="utf-8"))[
        "run_configuration"
    ]
    rescored = json.loads(
        (tmp_path / "rescored" / "baseline.json").read_text(encoding="utf-8")
    )
    cases = load_cases(cases_path)
    assert (
        recorded["dataset"]
        == rescored["dataset"]
        == {
            "version": "synthetic-1",
            "cases_sha256": dataset_fingerprint(cases),
            "labels_sha256": labels_fingerprint(cases),
        }
    )
    # One decision file gives every run scored with it the same fingerprint, in views and in rescore.
    assert (
        recorded["match_decisions_sha256"]
        == rescored["match_decisions_sha256"]
        is not None
    )
    assert recorded["duplicate_groups_sha256"] is not None
    assert (recorded["scoring_protocol"], recorded["prompt_versions"]) == (
        "evidence-v2",
        ["p-a"],
    )

    candidate = load_view_run(scored[2])
    assert candidate.cases["case-03"].execution == "excluded"
    assert candidate.cases["case-03"].excluded_reason.startswith("unknown source")
    assert (candidate.cases["case-00"].matched, candidate.cases["case-00"].labeled) == (
        ["perf", "port"],
        ["perf", "port"],
    )
    report = evaluate_gate(
        GateConfig(),
        [load_view_run(scored[0]), load_view_run(scored[1])],
        [candidate],
        "held_out",
    )
    assert "case-03" in report.excluded_cases
    assert list(report.excluded_by_view) == [scored[2].name]
    # The same runs scored without the decisions, or without the groups, are not comparable with these.
    for extra in (("--duplicates", str(groups)), ("--match-decisions", str(decisions))):
        other = load_view_run(views("c1", *extra))
        with pytest.raises(ValueError, match="given to some runs only"):
            evaluate_gate(
                GateConfig(),
                [load_view_run(scored[0]), load_view_run(scored[1])],
                [other],
                "held_out",
            )


STYLE_NIT = ReplayDefect(
    defect_id="heading",
    rule_id="STYLE",
    file_path=GUIDE,
    line_start=20,
    line_end=20,
    kind="nit",
    note="The heading is in title case where the style asks for sentence case.",
)
SKIPPED_LABEL = ReplayDefect(
    defect_id="anchor",
    rule_id="LINKS",
    file_path=GUIDE,
    line_start=30,
    line_end=30,
    kind="skip",
    note="The anchor link works only on the rendered site.",
)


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


def gate_of(root: Path, scored: list[Path]) -> dict[str, object]:
    """The gate on views outputs, the first two the current version; returns gate.json."""
    arguments = ["gate", "--cases", str(root / "replay_cases")]
    for role, directory in zip(("baseline", "baseline", "candidate"), scored):
        arguments += [f"--{role}-run", str(directory)]
    assert main([*arguments, "--output-directory", str(root / "gate")]) == 0
    return json.loads((root / "gate" / "gate.json").read_text(encoding="utf-8"))


def test_the_gate_reads_the_labels_and_credited_counts_views_writes(
    tmp_path: Path,
) -> None:
    """From saved runs through views to the gate: the recall denominator holds the defects only, never a nit or a skipped label, and the credited counts take each undecided match out of the false positives."""
    replay_cases(tmp_path, labels=[PORT_LABEL, STYLE_NIT, SKIPPED_LABEL])
    for name, prompt, caught, undecided, false_positives in (
        ("a1", "p-a", set(range(8)), {8, 9}, {10}),
        ("a2", "p-a", set(range(8)), {8, 9}, {10}),
        ("c1", "p-b", set(range(12)), {12}, {13, 14}),
    ):
        write_replay_run(
            tmp_path,
            name,
            prompt,
            set(),
            set(),
            caught,
            undecided=undecided,
            false_positives=false_positives,
        )

    scored = [views_of(tmp_path, name, f"{name}-views") for name in ("a1", "a2", "c1")]
    saved = gate_of(tmp_path, scored)

    rows = json.loads((scored[2] / "views.json").read_text(encoding="utf-8"))["cases"]
    assert {tuple(row["labeled"]) for row in rows} == {("port",)}
    assert saved["labeled_defect_count"] == 20
    counts = {
        name: (
            scenario["caught_defects"]["baseline_counts"],  # type: ignore[index]
            scenario["caught_defects"]["candidate_counts"],  # type: ignore[index]
            scenario["false_positives"]["baseline_counts"],  # type: ignore[index]
            scenario["false_positives"]["candidate_counts"],  # type: ignore[index]
        )
        for name, scenario in saved["scenarios"].items()  # type: ignore[union-attr]
    }
    assert counts == {
        "strict": ([8, 8], [12], [3, 3], [3]),
        "all_undecided_credited": ([10, 10], [13], [1, 1], [2]),
        "only_baseline_credited": ([10, 10], [12], [1, 1], [3]),
        "only_candidate_credited": ([8, 8], [13], [3, 3], [2]),
    }
    assert saved["scenarios"]["strict"]["recall_gain"] == 0.2  # type: ignore[index]
    assert (saved["verdict"], saved["undecided_count"]) == ("needs_human", 5)
    # The gate reads what views counts as waiting for a person, per side.
    assert saved["pending_adjudication"] == {"baseline": 4, "candidate": 1}
    assert saved["reasons"] == [waiting_reason(4, 1)]


def test_groups_nobody_confirmed_leave_the_runs_comparable(tmp_path: Path) -> None:
    """Only confirmed groups merge findings, so candidate and rejected groups must neither change the recorded groups fingerprint nor make the gate refuse runs scored without them."""
    replay_cases(tmp_path)
    for name, prompt, caught in (
        ("a1", "p-a", set(range(8))),
        ("a2", "p-a", set(range(6)) | {8, 9}),
        ("c1", "p-b", set(range(14))),
    ):
        write_replay_run(tmp_path, name, prompt, set(), set(range(15)), caught)
    confirmed = {
        "group_id": "g1",
        "sample_id": "case-01",
        "head_commit_sha": "b" * 40,
        "finding_ids": ["f-2", "f-3"],
        "status": "confirmed",
        "decided_by": "maintainer",
    }
    unconfirmed = [
        {**confirmed, "group_id": "g2", "status": "candidate"},
        {**confirmed, "group_id": "g3", "status": "rejected"},
    ]
    files = {}
    for name, groups in (
        ("confirmed", [confirmed]),
        ("confirmed and unconfirmed", [confirmed, *unconfirmed]),
        ("unconfirmed", unconfirmed),
    ):
        files[name] = tmp_path / f"{name.replace(' ', '-')}.json"
        files[name].write_text(json.dumps(groups), encoding="utf-8")

    def recorded(directory: Path) -> object:
        views = json.loads((directory / "views.json").read_text(encoding="utf-8"))
        return views["run_configuration"]["duplicate_groups_sha256"]

    with_confirmed, with_both = (
        views_of(
            tmp_path,
            "c1",
            f"c1-{name.replace(' ', '-')}",
            "--duplicates",
            str(files[name]),
        )
        for name in ("confirmed", "confirmed and unconfirmed")
    )
    assert recorded(with_confirmed) == recorded(with_both) is not None
    scored = [
        views_of(tmp_path, "a1", "a1-views", "--duplicates", str(files["unconfirmed"])),
        views_of(tmp_path, "a2", "a2-views"),
        views_of(tmp_path, "c1", "c1-views"),
    ]
    assert recorded(scored[0]) is None
    saved = gate_of(tmp_path, scored)
    assert saved["fingerprints"]["duplicate_groups_sha256"] is None  # type: ignore[index]


def test_runs_that_list_other_labels_for_a_case_are_refused(tmp_path: Path) -> None:
    """Runs that agree on the dataset fingerprint can still list other labels for a case, for example views outputs written by another version of the tool; such runs must not be paired."""
    baseline, _ = view_runs(tmp_path / "views", set(range(10)))
    directory = tmp_path / "relabeled"
    shutil.copytree(tmp_path / "views" / "c", directory)
    saved = json.loads((directory / "views.json").read_text(encoding="utf-8"))
    saved["cases"][3]["labeled"] = ["defect-3", "nit-3"]
    (directory / "views.json").write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(ValueError, match="case-03: a1 and relabeled pin different"):
        decide_gate(baseline, [load_view_run(directory)], "held_out")


# Runs whose findings still wait for a person, through views and the gate.

FLAG_LABEL = PORT_LABEL.model_copy(
    update={
        "defect_id": "flag",
        "line_start": 12,
        "line_end": 12,
        "note": "The --stage-arg flag does not exist in the command line parser.",
    }
)
PORT_CLAIM = "The guide says port 8000, the server uses 8080"
FLAG_CLAIM = "No --stage-arg flag exists; the command line parser rejects it"
UNLIKE_ANY_LABEL = "This paragraph repeats the previous one word for word"
RUNS = ("a1", "a2", "c1")


def question(
    case_index: int, finding: Finding, decision: str, labels: list[ReplayDefect]
) -> dict[str, object]:
    """A filled-in undecided.json entry on the case of this index."""
    return {
        "sample_id": f"case-{case_index:02d}",
        "head_commit_sha": "b" * 40,
        "finding_id": finding_key(finding),
        "rule_id": finding.rule_id,
        "file_path": finding.file_path,
        "line_start": finding.line_start,
        "line_end": finding.line_end,
        "quote": finding.quote,
        "claim": finding.claim,
        "ambiguity": "lines_only",
        "labels": [label.model_dump(mode="json") for label in labels],
        "decision": decision,
        "decided_by": "annotator-a",
    }


def members_in_id_order(name: str, index: int) -> tuple[Finding, Finding]:
    """Two findings on the port and the flag lines, worded unlike either label; the one on the flag line has the larger id, so a confirmed group of the two merges it away."""
    for suffix in range(100):
        on_port, on_flag = (
            review_finding(
                "DOCS_MATCH_CODE",
                line,
                f"{UNLIKE_ANY_LABEL} ({name} {index} {suffix}).",
            )
            for line in (5, 12)
        )
        if finding_key(on_port) < finding_key(on_flag):
            return on_port, on_flag
        else:
            pass
    raise AssertionError("no suffix puts the pair in that order")


def test_a_member_a_confirmed_group_merged_away_leaves_the_gate_to_a_person(
    tmp_path: Path,
) -> None:
    """A confirmed group merged an undecided finding away before views took the credited counts, so the gate passed a candidate that the same runs fail once a person places that finding on the label it lies on."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    groups, decisions = [], []
    for name in ("a1", "a2"):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            findings[i] = [
                review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            ]
            if i < 2:
                on_port, on_flag = members_in_id_order(name, i)
                findings[i] += [on_port, on_flag]
                groups.append(
                    {
                        "group_id": f"{name}-{i}",
                        "sample_id": f"case-{i:02d}",
                        "head_commit_sha": "b" * 40,
                        "finding_ids": [finding_key(on_port), finding_key(on_flag)],
                        "status": "confirmed",
                        "decided_by": "maintainer",
                    }
                )
                decisions += [
                    question(i, on_flag, "flag", [FLAG_LABEL]),
                    question(i, on_port, "flag", [PORT_LABEL]),
                ]
            else:
                pass
        write_findings_run(tmp_path, name, "p-a", findings)
    write_findings_run(
        tmp_path,
        "c1",
        "p-b",
        {
            i: [
                review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} (c1 {i})."),
                *(
                    [review_finding("DOCS_MATCH_CODE", 12, f"{FLAG_CLAIM} (c1 {i}).")]
                    if i < 2
                    else []
                ),
            ]
            for i in range(CASE_COUNT)
        },
    )
    groups_file, decisions_file = tmp_path / "groups.json", tmp_path / "decided.json"
    groups_file.write_text(json.dumps(groups), encoding="utf-8")
    decisions_file.write_text(json.dumps(decisions), encoding="utf-8")
    grouped = ("--duplicates", str(groups_file))

    undecided = gate_of(
        tmp_path,
        [views_of(tmp_path, name, f"{name}-undecided", *grouped) for name in RUNS],
    )
    decided = gate_of(
        tmp_path,
        [
            views_of(
                tmp_path,
                name,
                f"{name}-decided",
                *grouped,
                "--match-decisions",
                str(decisions_file),
            )
            for name in RUNS
        ],
    )

    # Each current run leaves two cases with one undecided match scored and one merged away.
    assert (undecided["verdict"], undecided["reasons"]) == (
        "needs_human",
        [waiting_reason(8, 0)],
    )
    assert undecided["pending_adjudication"] == {"baseline": 8, "candidate": 0}
    least = undecided["scenarios"]["only_baseline_credited"]  # type: ignore[index]
    assert least["caught_defects"]["baseline_counts"] == [22, 22]
    assert (decided["verdict"], decided["reasons"]) == (
        "needs_human",
        ["Recall did not rise by more than the noise."],
    )
    assert decided["pending_adjudication"] == {"baseline": 0, "candidate": 0}


def test_a_stale_decision_on_a_replaced_label_leaves_the_gate_to_a_person(
    tmp_path: Path,
) -> None:
    """A finding whose person's decision named a label that a new label replaced is asked again with the new label in view, but the credited counts never offered that label, so the gate passed a candidate that the same runs fail once the person picks it."""
    flag_new = PORT_LABEL.model_copy(
        update={
            "defect_id": "flag-new",
            "line_start": 30,
            "line_end": 30,
            "note": "Readers are told to pass an option that the program does not offer.",
            "replaces": ["flag-old"],
        }
    )
    flag_old = flag_new.model_copy(
        update={
            "defect_id": "flag-old",
            "line_start": 20,
            "line_end": 20,
            "replaces": [],
        }
    )
    replay_cases(tmp_path, labels=[PORT_LABEL, flag_new])
    earlier, later = [], []
    for name in ("a1", "a2"):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            findings[i] = [
                review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            ]
            if i < 2:
                stale = review_finding(
                    "DOCS_MATCH_CODE", 20, f"{FLAG_CLAIM} ({name} {i})."
                )
                findings[i].append(stale)
                earlier.append(question(i, stale, "flag-old", [flag_old]))
                later.append(question(i, stale, "flag-new", [flag_new]))
            else:
                pass
        write_findings_run(tmp_path, name, "p-a", findings)
    write_findings_run(
        tmp_path,
        "c1",
        "p-b",
        {
            i: [
                review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} (c1 {i})."),
                *(
                    [
                        review_finding(
                            "DOCS_MATCH_CODE",
                            30,
                            "Readers must pass an option the program does not offer "
                            f"(c1 {i}).",
                        )
                    ]
                    if i < 2
                    else []
                ),
            ]
            for i in range(CASE_COUNT)
        },
    )
    earlier_file, later_file = tmp_path / "earlier.json", tmp_path / "later.json"
    earlier_file.write_text(json.dumps(earlier), encoding="utf-8")
    later_file.write_text(json.dumps(later), encoding="utf-8")
    stale_decisions = ("--match-decisions", str(earlier_file))

    stale = gate_of(
        tmp_path,
        [views_of(tmp_path, name, f"{name}-stale", *stale_decisions) for name in RUNS],
    )
    decided = gate_of(
        tmp_path,
        [
            views_of(
                tmp_path,
                name,
                f"{name}-decided",
                *stale_decisions,
                "--match-decisions",
                str(later_file),
            )
            for name in RUNS
        ],
    )

    assert (stale["verdict"], stale["reasons"]) == (
        "needs_human",
        [waiting_reason(4, 0)],
    )
    least = stale["scenarios"]["only_baseline_credited"]  # type: ignore[index]
    assert least["caught_defects"]["baseline_counts"] == [22, 22]
    assert (decided["verdict"], decided["reasons"]) == (
        "needs_human",
        ["Recall did not rise by more than the noise."],
    )


# Four labels on four lines of every case, each with a claim that catches it.
GRID_LABELS = [
    PORT_LABEL,
    FLAG_LABEL.model_copy(update={"line_start": 10, "line_end": 10}),
    PORT_LABEL.model_copy(
        update={
            "defect_id": "table",
            "line_start": 15,
            "line_end": 15,
            "note": "The table header row lists a column that the API removed.",
        }
    ),
    PORT_LABEL.model_copy(
        update={
            "defect_id": "option",
            "line_start": 20,
            "line_end": 20,
            "note": "Readers are told to pass an option that the program does not offer.",
        }
    ),
]
GRID_CLAIMS = [
    PORT_CLAIM,
    FLAG_CLAIM,
    "The table header lists a column the API removed",
    "Readers must pass an option the program does not offer",
]


def grid_findings(name: str, index: int, caught: int, undecided: int) -> list[Finding]:
    """The first caught labels of GRID_LABELS caught, and each of the next undecided ones with a finding on its line worded unlike it."""
    return [
        *(
            review_finding(
                "DOCS_MATCH_CODE",
                GRID_LABELS[j].line_start,
                f"{GRID_CLAIMS[j]} ({name} {index}).",
            )
            for j in range(caught)
        ),
        *(
            review_finding(
                "DOCS_MATCH_CODE",
                GRID_LABELS[j].line_start,
                f"{UNLIKE_ANY_LABEL} ({name} {index} {j}).",
            )
            for j in range(caught, caught + undecided)
        ),
    ]


@pytest.mark.parametrize(
    ("count", "states", "waiting"),
    [
        pytest.param(
            CASE_COUNT,
            {
                "a1": {0: (0, 2), 1: (1, 0)},
                "a2": {0: (0, 2), 1: (0, 0)},
                "c1": {0: (3, 0), 1: (1, 0)},
            },
            4,
            id="a pass that a split of the decisions overturns",
        ),
        pytest.param(
            CASE_COUNT,
            {
                "a1": {0: (0, 0), 1: (0, 1)},
                "a2": {0: (1, 0), 1: (1, 1)},
                "c1": {0: (0, 0), 1: (3, 0)},
            },
            2,
            id="a failure that a split of the decisions overturns",
        ),
        pytest.param(
            3,
            {
                "a1": {0: (1, 0), 1: (0, 0), 2: (0, 0)},
                "a2": {0: (0, 1), 1: (0, 0), 2: (0, 1)},
                "c1": {0: (1, 0), 1: (1, 0), 2: (1, 0)},
            },
            2,
            id="a pass that some of the decisions overturn",
        ),
    ],
)
def test_no_verdict_rests_on_how_a_person_will_split_the_decisions(
    tmp_path: Path,
    count: int,
    states: dict[str, dict[int, tuple[int, int]]],
    waiting: int,
) -> None:
    """Deciding some undecided matches of a side for the reviewer and others against it moves the noise beyond every scenario, so the gate passed, or reported a definite failure for, runs whose result a person's decisions then reversed.

    states gives, per run and case, the labels caught and the undecided matches; every other case catches the first label in every run.
    """
    replay_cases(tmp_path, count, labels=GRID_LABELS)
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        write_findings_run(
            tmp_path,
            name,
            prompt,
            {
                i: grid_findings(name, i, *states[name].get(i, (1, 0)))
                for i in range(count)
            },
        )

    saved = gate_of(
        tmp_path, [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    )

    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(waiting, 0)],
    )
    assert saved["pending_adjudication"] == {"baseline": waiting, "candidate": 0}


# The questions views writes for model_only, beside each run's views.json.

QUESTIONS = "model_only_undecided.json"
AUDIT_ON_PORT = review_finding(
    "PERFORMANCE_EVIDENCE", 5, PORT_LABEL.note, relation="introduced"
)


def asked(scored: Path) -> list[dict[str, object]]:
    """The questions views wrote beside a run's views.json, or none when it wrote no such file."""
    path = scored / QUESTIONS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def answer_all(questions: list[dict[str, object]], answer: str, path: Path) -> Path:
    """These questions, each answered with answer, written to path as a decision file."""
    path.write_text(
        json.dumps(
            [{**q, "decision": answer, "decided_by": "annotator-a"} for q in questions]
        ),
        encoding="utf-8",
    )
    return path


def test_a_match_only_model_only_leaves_undecided_is_asked_beside_views_json(
    tmp_path: Path,
) -> None:
    """A model finding worded like a label that the audit's finding caught is undecided in model_only, which leaves the audit out, but a plain false positive in the scoring rescore asks from, so the gate waited on findings no question file asked about."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            if i < 2 and name == "c1":
                # Worded like port, on a line no label covers.
                findings[i] = [
                    AUDIT_ON_PORT,
                    review_finding("DOCS_MATCH_CODE", 9, f"{PORT_CLAIM} (c1 {i})."),
                ]
            elif i < 2:
                findings[i] = [AUDIT_ON_PORT]
            else:
                findings[i] = [
                    review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
                ]
        write_findings_run(tmp_path, name, prompt, findings)

    scored = [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    waiting = gate_of(tmp_path, scored)
    rescored = tmp_path / "c1-rescored"
    assert (
        main(
            [
                "rescore",
                "--cases",
                str(tmp_path / "replay_cases"),
                "--run",
                str(tmp_path / "c1"),
                "--scoring",
                "evidence-v2",
                "--output-directory",
                str(rescored),
            ]
        )
        == 0
    )

    assert (waiting["verdict"], waiting["reasons"]) == (
        "needs_human",
        [waiting_reason(0, 2)],
    )
    # rescore scores the audit's finding too, so it asks nothing here.
    assert json.loads((rescored / "undecided.json").read_text(encoding="utf-8")) == []
    questions = asked(scored[2])
    assert [
        (
            q["sample_id"],
            q["pending_kind"],
            q["ambiguity"],
            [label["defect_id"] for label in q["labels"]],  # type: ignore[union-attr]
        )
        for q in questions
    ] == [
        ("case-00", "undecided", "wording_only", ["port"]),
        ("case-01", "undecided", "wording_only", ["port"]),
    ]
    # views.json names the same findings as the questions, and counts them.
    rows = json.loads((scored[2] / "views.json").read_text(encoding="utf-8"))["cases"]
    assert {
        row["sample_id"]: row["views"]["model_only"]["pending_findings"]
        for row in rows
        if "pending_findings" in row["views"]["model_only"]
    } == {q["sample_id"]: {q["finding_id"]: "undecided"} for q in questions}
    assert (
        "2 findings on the cases model_only scores still wait for a person (2 "
        "undecided matches); views.json counts them per case under "
        "pending_adjudication, "
        f"{QUESTIONS} asks about each of them"
    ) in (scored[2] / "views.md").read_text(encoding="utf-8")
    assert (asked(scored[0]), asked(scored[1])) == ([], [])
    answers = answer_all(questions, "port", tmp_path / "answers.json")
    decided = gate_of(
        tmp_path,
        [
            views_of(
                tmp_path, name, f"{name}-decided", "--match-decisions", str(answers)
            )
            for name in RUNS
        ],
    )
    assert (decided["verdict"], decided["reasons"]) == ("pass", [])
    # A file answered where views wrote it is never written over by the next views run.
    answer_all(questions, "port", scored[2] / QUESTIONS)
    same_directory = [
        "views",
        "--cases",
        str(tmp_path / "replay_cases"),
        "--run",
        str(tmp_path / "c1"),
        "--scoring",
        "evidence-v2",
        "--output-directory",
        str(scored[2]),
        "--match-decisions",
    ]
    assert main([*same_directory, str(scored[2] / QUESTIONS)]) == 1
    assert [q["decision"] for q in asked(scored[2])] == ["port", "port"]
    # Nor is it removed when the same answers come from another file.
    assert main([*same_directory, str(answers)]) == 1
    assert [q["decision"] for q in asked(scored[2])] == ["port", "port"]
    # Questions nobody answered go once views scores into that directory with nothing left to ask.
    (scored[2] / QUESTIONS).write_text(json.dumps(questions), encoding="utf-8")
    assert main([*same_directory, str(answers)]) == 0
    assert not (scored[2] / QUESTIONS).exists()


@pytest.mark.parametrize("scoring", ["evidence-v2", "lines-v1"])
def test_a_stale_verdict_waits_only_where_a_decision_can_settle_it(
    tmp_path: Path, scoring: str
) -> None:
    """A saved verdict on a label that a new label replaced kept the gate waiting for a person with no question to answer, and under lines-v1, which takes no decision and where a verdict moves only the judged figures, it kept these runs from any verdict for good."""
    flag_new = FLAG_LABEL.model_copy(
        update={
            "defect_id": "flag-new",
            "note": "The --stage-arg flag was renamed and the guide still spells it the old way.",
            "replaces": ["flag-old"],
        }
    )
    replay_cases(tmp_path, labels=[PORT_LABEL, flag_new])
    stray = review_finding(
        "DOCS_MATCH_CODE",
        30,
        "The troubleshooting table lists an exit code nobody documents.",
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        write_findings_run(
            tmp_path,
            name,
            prompt,
            {
                i: [
                    review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i})."),
                    *([stray] if name == "c1" and i == 5 else []),
                ]
                for i in range(CASE_COUNT)
                if name == "c1" or i >= 2
            },
            (
                {
                    5: {
                        finding_key(stray): {
                            "verdict": "same_defect",
                            "defect_id": "flag-old",
                            "reason": "judged before the label was replaced",
                        }
                    }
                }
                if name == "c1"
                else None
            ),
        )

    scored = [
        views_of(tmp_path, name, f"{name}-views", scoring=scoring) for name in RUNS
    ]
    saved = gate_of(tmp_path, scored)

    if scoring == "evidence-v2":
        assert (saved["verdict"], saved["reasons"]) == (
            "needs_human",
            [waiting_reason(0, 1)],
        )
        [question] = asked(scored[2])
        assert (
            question["sample_id"],
            question["finding_id"],
            question["pending_kind"],
            question["ambiguity"],
            [label["defect_id"] for label in question["labels"]],  # type: ignore[union-attr]
            question["stale_reason"],
        ) == (
            "case-05",
            finding_key(stray),
            "stale_judgement",
            "stale_judgement",
            ["flag-new"],
            "label flag-old was replaced by flag-new",
        )
        answers = answer_all([question], "none", tmp_path / "answers.json")
        saved = gate_of(
            tmp_path,
            [
                views_of(
                    tmp_path, name, f"{name}-decided", "--match-decisions", str(answers)
                )
                for name in RUNS
            ],
        )
    else:
        # The verdict moves only the judged figures, which the gate never reads.
        assert [asked(directory) for directory in scored] == [[], [], []]
    assert (saved["verdict"], saved["reasons"], saved["pending_adjudication"]) == (
        "pass",
        [],
        {"baseline": 0, "candidate": 0},
    )


@pytest.mark.parametrize(
    ("asked_runs", "waiting", "answered"),
    [
        pytest.param(
            ("c1",),
            (0, 2),
            (
                "needs_human",
                [
                    "Recall did not rise by more than the noise.",
                    "False positives rose by more than the noise.",
                ],
            ),
            id="a pass the answers turn into a failure",
        ),
        pytest.param(
            ("a1", "a2"),
            (4, 0),
            ("pass", []),
            id="a failure the answers turn into a pass",
        ),
    ],
)
def test_a_question_rescore_asks_about_a_model_finding_waits_in_model_only(
    tmp_path: Path,
    asked_runs: tuple[str, ...],
    waiting: tuple[int, int],
    answered: tuple[str, list[str]],
) -> None:
    """rescore asks its questions from the scoring of every finding, so where the audit's finding took a label, it asked about a model finding that model_only credits to that label by the rule; model_only counted nothing waiting and the gate gave a definite verdict that answering those questions reversed."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            # On the port and the flag lines, worded like port less strongly than the audit's finding.
            spanning = review_finding(
                "DOCS_MATCH_CODE",
                5,
                f"The launch command shows port 8000 for the server ({name} {i}).",
            ).model_copy(update={"line_end": 12})
            if i >= 2:
                findings[i] = [port]
            elif name in asked_runs:
                findings[i] = [AUDIT_ON_PORT, spanning]
            elif "c1" in asked_runs:
                findings[i] = [AUDIT_ON_PORT]
            else:
                # A repeat of the audit's finding on line 5 alone, never asked.
                findings[i] = [AUDIT_ON_PORT, port]
        write_findings_run(tmp_path, name, prompt, findings)

    scored = [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    saved = gate_of(tmp_path, scored)
    questions = [question for directory in scored for question in asked(directory)]
    rescored = []
    for name in RUNS:
        assert (
            main(
                [
                    "rescore",
                    "--cases",
                    str(tmp_path / "replay_cases"),
                    "--run",
                    str(tmp_path / name),
                    "--scoring",
                    "evidence-v2",
                    "--output-directory",
                    str(tmp_path / f"{name}-rescored"),
                ]
            )
            == 0
        )
        rescored += json.loads(
            (tmp_path / f"{name}-rescored" / "undecided.json").read_text("utf-8")
        )

    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(*waiting)],
    )
    # model_only asks the questions rescore asks about these model findings, nothing else.
    assert [
        {key: value for key, value in q.items() if key != "pending_kind"}
        for q in questions
    ] == rescored
    assert {q["pending_kind"] for q in questions} == {"legacy_undecided"}
    answers = answer_all(questions, "none", tmp_path / "answers.json")
    decided = gate_of(
        tmp_path,
        [
            views_of(
                tmp_path, name, f"{name}-decided", "--match-decisions", str(answers)
            )
            for name in RUNS
        ],
    )
    assert (decided["verdict"], decided["reasons"]) == answered
    assert decided["pending_adjudication"] == {"baseline": 0, "candidate": 0}


# On the port and the flag lines, worded like both: rescore asks which one it reports.
AUDIT_ON_PORT_AND_FLAG = review_finding(
    "PERFORMANCE_EVIDENCE",
    5,
    f"{PORT_LABEL.note} Also {FLAG_LABEL.note}",
    relation="introduced",
).model_copy(update={"line_end": 12})


def rescore_asks(
    root: Path, name: str, output_name: str, *extra: str
) -> list[dict[str, object]]:
    """The questions rescore writes in undecided.json for one saved run, scored with evidence-v2."""
    output = root / output_name
    assert (
        main(
            [
                "rescore",
                "--cases",
                str(root / "replay_cases"),
                "--run",
                str(root / name),
                "--scoring",
                "evidence-v2",
                *extra,
                "--output-directory",
                str(output),
            ]
        )
        == 0
    )
    return json.loads((output / "undecided.json").read_text(encoding="utf-8"))


def without_kind(questions: list[dict[str, object]]) -> list[dict[str, object]]:
    """The questions views wrote, as undecided.json would have them."""
    return [
        {key: value for key, value in question.items() if key != "pending_kind"}
        for question in questions
    ]


@pytest.mark.parametrize(
    ("spanning_runs", "waiting", "settled"),
    [
        pytest.param(
            ("c1",),
            [(4, 2), (0, 2)],
            (
                "needs_human",
                [
                    "Recall did not rise by more than the noise.",
                    "False positives rose by more than the noise.",
                ],
            ),
            id="a pass the answers turn into a failure",
        ),
        pytest.param(
            ("a1", "a2"),
            [(4, 2), (4, 0)],
            ("pass", []),
            id="a failure the answers turn into a pass",
        ),
    ],
)
def test_a_question_rescore_asks_about_an_audit_finding_waits_in_model_only(
    tmp_path: Path,
    spanning_runs: tuple[str, ...],
    waiting: list[tuple[int, int]],
    settled: tuple[str, list[str]],
) -> None:
    """rescore asked which label the audit's finding on the port and the flag lines reports while model_only counted nothing waiting, so the gate gave a definite verdict; answering port took that label from a model finding the rule credited with it, and answering the question that then left about the model finding reversed the verdict."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            # On the port and the flag lines, worded like port less strongly than the audit's finding.
            spanning = review_finding(
                "DOCS_MATCH_CODE",
                5,
                f"The launch command shows port 8000 for the server ({name} {i}).",
            ).model_copy(update={"line_end": 12})
            if i >= 2:
                findings[i] = [port]
            elif name in spanning_runs:
                findings[i] = [AUDIT_ON_PORT_AND_FLAG, spanning]
            elif "c1" in spanning_runs:
                findings[i] = [AUDIT_ON_PORT_AND_FLAG]
            else:
                findings[i] = [AUDIT_ON_PORT_AND_FLAG, port]
        write_findings_run(tmp_path, name, prompt, findings)

    scored = [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    saved = gate_of(tmp_path, scored)

    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(*waiting[0])],
    )
    # Every run asks, as rescore asks it, which label the audit's finding reports.
    for name, directory in zip(RUNS, scored):
        assert without_kind(asked(directory)) == rescore_asks(
            tmp_path, name, f"{name}-rescored"
        )
        assert {q["pending_kind"] for q in asked(directory)} == {"audit_undecided"}
    audit_answers = answer_all(
        [q for directory in scored for q in asked(directory)],
        "port",
        tmp_path / "audit-answers.json",
    )
    first = ("--match-decisions", str(audit_answers))
    scored = [views_of(tmp_path, name, f"{name}-first", *first) for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(*waiting[1])],
    )
    # The audit's finding took port, so the model finding the rule credited with it is asked about now.
    questions = [q for directory in scored for q in asked(directory)]
    assert {q["pending_kind"] for q in questions} == {"legacy_undecided"}
    assert without_kind(questions) == [
        question
        for name in spanning_runs
        for question in rescore_asks(tmp_path, name, f"{name}-first-rescored", *first)
    ]
    model_answers = answer_all(questions, "none", tmp_path / "model-answers.json")
    both = (*first, "--match-decisions", str(model_answers))
    scored = [views_of(tmp_path, name, f"{name}-settled", *both) for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == settled
    assert saved["pending_adjudication"] == {"baseline": 0, "candidate": 0}
    # With nothing waiting, no file asks anything more, so no answer is left that could move the verdict.
    assert [asked(directory) for directory in scored] == [[], [], []]
    for name in RUNS:
        assert rescore_asks(tmp_path, name, f"{name}-settled-rescored", *both) == []
        coverage = json.loads(
            (tmp_path / f"{name}-settled-rescored" / "coverage.json").read_text(
                encoding="utf-8"
            )
        )
        assert coverage["stale_judgements"] == []


def test_a_stale_decision_on_an_audit_finding_waits_in_model_only(
    tmp_path: Path,
) -> None:
    """rescore asked again about the audit's finding whose decision named a retired label, showing the label that replaced it, while model_only counted nothing waiting, so the gate passed a candidate; answering with that label took it from a model finding the rule credited with it, and answering the question that then left about the model finding made the pass a failure."""
    flag_new = FLAG_LABEL.model_copy(
        update={
            "defect_id": "flag-new",
            "line_start": 30,
            "line_end": 30,
            "note": "Readers are told to pass an option that the program does not offer.",
            "replaces": ["flag-old"],
        }
    )
    flag_old = flag_new.model_copy(update={"defect_id": "flag-old", "replaces": []})
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL, flag_new])
    audit = review_finding(
        "PERFORMANCE_EVIDENCE", 30, flag_new.note, relation="introduced"
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            if i >= 2:
                findings[i] = [
                    review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
                ]
            elif name == "c1":
                # On the flag and the flag-new lines, worded like flag-new less strongly than the audit's finding.
                findings[i] = [
                    audit,
                    review_finding(
                        "DOCS_MATCH_CODE",
                        12,
                        f"Readers pass an option the tool lacks ({name} {i}).",
                    ).model_copy(update={"line_end": 30}),
                ]
            else:
                findings[i] = [audit]
        write_findings_run(tmp_path, name, prompt, findings)
    earlier = tmp_path / "earlier.json"
    earlier.write_text(
        json.dumps([question(i, audit, "flag-old", [flag_old]) for i in range(2)]),
        encoding="utf-8",
    )
    stale = ("--match-decisions", str(earlier))

    scored = [views_of(tmp_path, name, f"{name}-views", *stale) for name in RUNS]
    saved = gate_of(tmp_path, scored)

    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(4, 2)],
    )
    for name, directory in zip(RUNS, scored):
        assert without_kind(asked(directory)) == rescore_asks(
            tmp_path, name, f"{name}-rescored", *stale
        )
        assert [
            (
                q["pending_kind"],
                q["ambiguity"],
                q["stale_decision"],
                [label["defect_id"] for label in q["labels"]],  # type: ignore[union-attr]
            )
            for q in asked(directory)
        ] == [("audit_undecided", "stale_decision", "flag-old", ["flag-new"])] * 2
    later = answer_all(asked(scored[0]), "flag-new", tmp_path / "later.json")
    replaced = (*stale, "--match-decisions", str(later))
    scored = [views_of(tmp_path, name, f"{name}-replaced", *replaced) for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(0, 2)],
    )
    assert {q["pending_kind"] for q in asked(scored[2])} == {"legacy_undecided"}
    model_answers = answer_all(asked(scored[2]), "none", tmp_path / "model.json")
    every = (*replaced, "--match-decisions", str(model_answers))
    scored = [views_of(tmp_path, name, f"{name}-settled", *every) for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"], saved["pending_adjudication"]) == (
        "needs_human",
        [
            "Recall did not rise by more than the noise.",
            "False positives rose by more than the noise.",
        ],
        {"baseline": 0, "candidate": 0},
    )
    assert [asked(directory) for directory in scored] == [[], [], []]


def test_a_question_about_the_audits_finding_waits_where_another_run_could_lose_a_label(
    tmp_path: Path,
) -> None:
    """The audit's findings are the same in every run and one decision applies to every run that holds the finding, so whether an answer about the audit's finding can take a label from a model finding depends on the other compared runs: waiting only where the run that asks holds such a model finding gave a definite failure here, which the answers then turned into a pass."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    # Worded as flag's defect on no label's line: a plain false positive where a model finding holds flag, asked about where flag is missed.
    worded_like_flag = review_finding(
        "PERFORMANCE_EVIDENCE", 44, f"{FLAG_CLAIM}.", relation="introduced"
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            # On the port and the flag lines, worded like flag: it holds flag by the rule while port is missed.
            flag = review_finding(
                "DOCS_MATCH_CODE", 5, f"{FLAG_CLAIM} ({name} {i})."
            ).model_copy(update={"line_end": 12})
            if i >= 2:
                findings[i] = [port]
            elif name == "c1":
                findings[i] = [worded_like_flag, port]
            else:
                findings[i] = [worded_like_flag, flag]
        write_findings_run(tmp_path, name, prompt, findings)

    scored = [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(0, 2)],
    )
    # Only the candidate's run asks about the audit's finding, and no model finding of that run holds flag.
    assert [[q["pending_kind"] for q in asked(d)] for d in scored] == [
        [],
        [],
        ["audit_undecided", "audit_undecided"],
    ]
    first = answer_all(asked(scored[2]), "flag", tmp_path / "audit-answers.json")
    scored = [
        views_of(tmp_path, name, f"{name}-first", "--match-decisions", str(first))
        for name in RUNS
    ]
    saved = gate_of(tmp_path, scored)
    # The answer took flag from the current version's model findings, which now wait in their runs.
    assert (saved["verdict"], saved["reasons"]) == (
        "needs_human",
        [waiting_reason(4, 0)],
    )
    assert [[q["pending_kind"] for q in asked(d)] for d in scored] == [
        ["legacy_undecided", "legacy_undecided"],
        ["legacy_undecided", "legacy_undecided"],
        [],
    ]
    second = answer_all(
        [q for d in scored for q in asked(d)], "none", tmp_path / "model-answers.json"
    )
    both = ("--match-decisions", str(first), "--match-decisions", str(second))
    scored = [views_of(tmp_path, name, f"{name}-settled", *both) for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == ("pass", [])
    assert saved["caught_defects"]["baseline_counts"] == [18, 18]  # type: ignore[index]


def test_a_question_about_the_audits_finding_no_answer_can_carry_holds_no_verdict_back(
    tmp_path: Path,
) -> None:
    """The audit anchors its findings on the first line of a file, worded from a template; on a label's line rescore asks about it in every run, though no answer to it can take a label from a model finding in any run. The question stays in every run's question file, the views say no answer about it reaches model_only, and the gate decides as if it were not there; answered either way, every count and the verdict stay as they were."""
    title = PORT_LABEL.model_copy(
        update={
            "defect_id": "title",
            "line_start": 1,
            "line_end": 1,
            "note": "The page title still names the old product.",
        }
    )
    replay_cases(tmp_path, labels=[PORT_LABEL, title])
    on_title = review_finding(
        "PERFORMANCE_EVIDENCE",
        1,
        "Performance claim is missing comparable evidence: Hardware.",
        relation="introduced",
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            if i >= 2:
                findings[i] = [port]
            elif name == "c1":
                findings[i] = [on_title, port]
            else:
                findings[i] = [on_title]
        write_findings_run(tmp_path, name, prompt, findings)

    scored = [views_of(tmp_path, name, f"{name}-views") for name in RUNS]
    saved = gate_of(tmp_path, scored)
    assert (saved["verdict"], saved["reasons"]) == ("pass", [])
    assert saved["pending_adjudication"] == {"baseline": 0, "candidate": 0}
    # Each run still asks the same two questions, one per case, and says no answer to them reaches model_only.
    assert [[q["pending_kind"] for q in asked(d)] for d in scored] == [
        ["audit_undecided", "audit_undecided"]
    ] * 3
    assert {q["finding_id"] for d in scored for q in asked(d)} == {
        finding_key(on_title)
    }
    for directory in scored:
        rows = json.loads((directory / "views.json").read_text(encoding="utf-8"))
        flags = [
            row["views"]["model_only"].get("left_out_reaches_view")
            for row in rows["cases"]
        ]
        assert flags == [False, False] + [None] * (CASE_COUNT - 2)
    assert (
        f"6 questions about findings the model_only view leaves out still wait in the "
        f"runs' {QUESTIONS}, on cases where views found, in no run, answers a "
        "question could offer that make rescore ask about a finding the view scores, "
        "and no run scores a finding another run leaves out; they do not hold the "
        "verdict back. Score every run with the same views before comparing them."
    ) in saved[
        "notes"
    ]  # type: ignore[operator]
    for answer in ("title", "none"):
        answers = answer_all(asked(scored[0]), answer, tmp_path / f"{answer}.json")
        decided = gate_of(
            tmp_path,
            [
                views_of(
                    tmp_path,
                    name,
                    f"{name}-{answer}",
                    "--match-decisions",
                    str(answers),
                )
                for name in RUNS
            ],
        )
        assert (decided["verdict"], decided["reasons"]) == ("pass", [])
        assert decided["caught_defects"] == saved["caught_defects"]
        assert decided["false_positives"] == saved["false_positives"]


# Audit-side changes that no answer can carry to a model finding: the label they sit on is one no model finding of any run is near.
UNRELATED_AUDIT_SIDE = (
    "no audit finding",
    "an audit finding on a label",
    "the same, decided as that label",
    "the same, decided as no label",
    "the same, with a decision on a deleted label",
    "an audit finding on no label, with a verdict on a deleted label",
    "two audit findings",
    "the same two in the other order",
    "a confirmed group of it and a model finding",
    "the candidate's audit adds findings on the label",
    "the report records that the audit failed",
)


def unrelated_audit_side_run(root: Path, change: str) -> list[Path]:
    """Three runs, the first two of the current version, under one audit-side change; returns their views outputs.

    Cases 0 and 1 hold the change; the current version misses port there and the candidate catches it, elsewhere every run catches port.
    """
    title = PORT_LABEL.model_copy(
        update={
            "defect_id": "title",
            "line_start": 1,
            "line_end": 1,
            "note": "The page title still names the old product.",
        }
    )
    replay_cases(root, labels=[PORT_LABEL, title])
    on_title = [
        review_finding(
            "PERFORMANCE_EVIDENCE",
            1,
            f"Performance claim is missing comparable evidence: {what}.",
            relation="introduced",
        )
        for what in ("Hardware", "Batch size")
    ]
    # On no label's line: a false positive in the scoring of every finding, so only a stale verdict on it is asked about.
    off_label = review_finding(
        "PERFORMANCE_EVIDENCE",
        41,
        "Performance claim is missing comparable evidence: Driver.",
        relation="introduced",
    )
    if change == "no audit finding":
        audit: list[Finding] = []
    elif change.endswith("a verdict on a deleted label"):
        audit = [off_label]
    elif change.startswith("two") or change.startswith("the same two"):
        audit = on_title if change.startswith("two") else on_title[::-1]
    else:
        audit = on_title[:1]
    judgements = (
        {
            i: {
                finding_key(off_label): {
                    "verdict": "same_defect",
                    "defect_id": "gone",
                    "reason": "the same title",
                }
            }
            for i in (0, 1)
        }
        if change.endswith("a verdict on a deleted label")
        else None
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            if i >= 2:
                findings[i] = [port]
            elif name == "c1" and change.startswith("the candidate's audit"):
                findings[i] = [*audit, *on_title[1:], port]
            elif name == "c1":
                findings[i] = [*audit, port]
            else:
                findings[i] = list(audit)
        write_findings_run(root, name, prompt, findings, judgements)
        if change == "the report records that the audit failed":
            for path in (root / name).glob("*/report.json"):
                raw = json.loads(path.read_text(encoding="utf-8"))
                path.write_text(
                    json.dumps({**raw, "audit_execution": "failed"}), encoding="utf-8"
                )
        else:
            pass
    extra: list[str] = []
    decision = {
        "the same, decided as that label": "title",
        "the same, decided as no label": "none",
        "the same, with a decision on a deleted label": "gone",
    }.get(change)
    if decision is not None:
        decisions = root / "decisions.json"
        decisions.write_text(
            json.dumps(
                [
                    {
                        **question(i, on_title[0], decision, [title]),
                        "decided_by": "annotator-a",
                    }
                    for i in (0, 1)
                ]
            ),
            encoding="utf-8",
        )
        extra += ["--match-decisions", str(decisions)]
    elif change.startswith("a confirmed group"):
        groups = root / "groups.json"
        groups.write_text(
            json.dumps(
                [
                    {
                        "group_id": f"g{i}",
                        "sample_id": f"case-{i:02d}",
                        "head_commit_sha": "b" * 40,
                        "finding_ids": [
                            finding_key(on_title[0]),
                            finding_key(
                                review_finding(
                                    "DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} (c1 {i})."
                                )
                            ),
                        ],
                        "status": "confirmed",
                        "decided_by": "maintainer",
                    }
                    for i in (0, 1)
                ]
            ),
            encoding="utf-8",
        )
        extra += ["--duplicates", str(groups)]
    else:
        pass
    return [views_of(root, name, f"{name}-views", *extra) for name in RUNS]


def model_only_figures(directory: Path) -> list[dict[str, object]]:
    """What views reports for model_only on the held-out split: the counts, rates and effective cases."""
    views = json.loads((directory / "views.json").read_text(encoding="utf-8"))
    names = (
        "true_positive_count",
        "false_positive_count",
        "false_negative_count",
        "recall",
        "false_positives_per_case",
        "effective_case_count",
        "effective_coverage",
        "excluded_by_reason",
    )
    return [
        {name: figures[name] for name in names}
        for figures in views["figures"]
        if figures["view"] == "model_only" and figures["split"] == "held_out"
    ]


@pytest.mark.parametrize("change", UNRELATED_AUDIT_SIDE[1:])
def test_an_audit_side_change_no_answer_can_carry_leaves_the_formal_gate_as_it_was(
    tmp_path: Path, change: str
) -> None:
    """With the model's findings held fixed, an audit-side change on a label no model finding of any run is near leaves every model_only figure, the noise inputs, the coverage and the gate's verdict as they were without the audit's findings; only the input fingerprints the change is part of, and a note on the questions that do not hold the verdict back, differ."""
    without = unrelated_audit_side_run(tmp_path / "without", "no audit finding")
    with_change = unrelated_audit_side_run(tmp_path / "with", change)
    base = gate_of(tmp_path / "without", without)
    changed = gate_of(tmp_path / "with", with_change)

    assert (base["verdict"], base["reasons"]) == ("pass", [])
    for name in (
        "verdict",
        "reasons",
        "caught_defects",
        "false_positives",
        "scenarios",
        "pending_adjudication",
        "paired_case_count",
        "paired_coverage",
        "labeled_defect_count",
        "undecided_count",
        "excluded_cases",
        "excluded_by_view",
        "smallest_passing_gain_by_run_count",
    ):
        assert changed[name] == base[name], name
    assert [model_only_figures(d) for d in with_change] == [
        model_only_figures(d) for d in without
    ]
    added = [n for n in changed["notes"] if n not in base["notes"]]  # type: ignore[union-attr]
    assert all("do not hold the verdict back" in n for n in added), added
    asked_somewhere = any(asked(d) for d in with_change)
    assert bool(added) == asked_somewhere, change


# flag-old changed meaning: flag-new replaces it, on line 30 and worded otherwise.
FLAG_NEW_LABEL = PORT_LABEL.model_copy(
    update={
        "defect_id": "flag-new",
        "line_start": 30,
        "line_end": 30,
        "note": "Readers are told to pass an option that the program does not offer.",
        "replaces": ["flag-old"],
    }
)
ON_FLAG_AND_FLAG_NEW = "Readers pass an option the tool lacks"


def spanning(line_start: int, line_end: int, claim: str) -> Finding:
    """A model finding over these lines."""
    return review_finding("DOCS_MATCH_CODE", line_start, claim).model_copy(
        update={"line_end": line_end}
    )


def verdict_on(finding: Finding, label_id: str) -> dict[str, dict[str, object]]:
    """A saved judge verdict that the finding reports the label."""
    return {
        finding_key(finding): {
            "verdict": "same_defect",
            "defect_id": label_id,
            "reason": "judged against the old label",
        }
    }


def answered_until_settled(
    root: Path, rounds: list[tuple[str, str, Finding | None]]
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """The gate after each round answers the questions of one kind in every run's file, about one finding or about any, with one label, as one decision file for every run; returns the first gate and every later one."""
    scored = [views_of(root, name, f"{name}-0") for name in RUNS]
    first = gate_of(root, scored)
    files: list[str] = []
    later = []
    for number, (kind, answer, about) in enumerate(rounds, start=1):
        questions = [
            q
            for d in scored
            for q in asked(d)
            if q["pending_kind"] == kind
            and (about is None or q["finding_id"] == finding_key(about))
        ]
        assert questions, (number, kind)
        files += [
            "--match-decisions",
            str(answer_all(questions, answer, root / f"answers-{number}.json")),
        ]
        scored = [views_of(root, name, f"{name}-{number}", *files) for name in RUNS]
        later.append(gate_of(root, scored))
    return first, later


def test_a_verdict_one_run_holds_keeps_waiting_a_question_another_run_could_answer(
    tmp_path: Path,
) -> None:
    """A judge verdict is saved per run: one run's verdict on the audit's finding named a label that a new label replaced, so only that run's question offered the new label, and only another run had a model finding that answer could displace. No run tried that answer where it mattered, the gate passed, and answering the questions the runs' own files showed then failed the candidate."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL, FLAG_NEW_LABEL])
    # On no label's line: a false positive, asked about only through a verdict on it.
    off_label = review_finding(
        "PERFORMANCE_EVIDENCE",
        41,
        "The release notes skip the migration step.",
        relation="introduced",
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            if i >= 2:
                findings[i] = [port]
            elif name == "c1":
                # Catches flag-new by the rule, and lies on the missed flag's line.
                findings[i] = [
                    off_label,
                    spanning(12, 30, f"{ON_FLAG_AND_FLAG_NEW} ({name} {i})."),
                ]
            else:
                findings[i] = [off_label]
        write_findings_run(
            tmp_path,
            name,
            prompt,
            findings,
            (
                {i: verdict_on(off_label, "flag-old") for i in (0, 1)}
                if name == "a1"
                else None
            ),
        )

    first, later = answered_until_settled(
        tmp_path,
        [
            ("audit_stale_judgement", "flag-new", off_label),
            ("legacy_undecided", "none", None),
        ],
    )

    assert (first["verdict"], first["reasons"]) == (
        "needs_human",
        [waiting_reason(2, 0)],
    )
    # The answers the files offered turn it into a definite failure.
    assert later[-1]["pending_adjudication"] == {"baseline": 0, "candidate": 0}
    assert "False positives rose by more than the noise." in later[-1]["reasons"]  # type: ignore[operator]


def test_a_verdict_asked_only_after_another_answer_keeps_the_question_waiting(
    tmp_path: Path,
) -> None:
    """One run's verdict on the audit's finding is asked only once an answer about another audit finding leaves it a plain false positive; its question then offers the label that replaced the verdict's own, which displaces a model finding of another run. A gate that looked only at the questions asked at the start passed what those answers then failed."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL, FLAG_NEW_LABEL])
    # On the flag line, worded unlike it: asked with flag shown.
    on_flag_line = review_finding(
        "PERFORMANCE_EVIDENCE",
        12,
        "The changelog entry for this release is missing.",
        relation="introduced",
    )
    # Worded like flag on no label's line: asked while flag is missed.
    worded_like_flag = review_finding(
        "PERFORMANCE_EVIDENCE", 44, f"{FLAG_CLAIM}.", relation="introduced"
    )
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            if i >= 2:
                findings[i] = [port]
            elif name == "c1":
                # Catches flag-new by the rule, and lies on the missed port's line.
                findings[i] = [
                    on_flag_line,
                    worded_like_flag,
                    spanning(5, 30, f"{ON_FLAG_AND_FLAG_NEW} ({name} {i})."),
                ]
            else:
                findings[i] = [on_flag_line, worded_like_flag]
        write_findings_run(
            tmp_path,
            name,
            prompt,
            findings,
            (
                {i: verdict_on(worded_like_flag, "flag-old") for i in (0, 1)}
                if name == "a1"
                else None
            ),
        )

    first, later = answered_until_settled(
        tmp_path,
        [
            ("audit_undecided", "flag", on_flag_line),
            ("audit_stale_judgement", "flag-new", worded_like_flag),
            ("legacy_undecided", "none", None),
        ],
    )

    assert first["verdict"] == "needs_human"
    assert first["reasons"] == [waiting_reason(8, 4)]
    assert later[-1]["pending_adjudication"] == {"baseline": 0, "candidate": 0}
    assert "Recall did not rise by more than the noise." in later[-1]["reasons"]  # type: ignore[operator]


def test_a_question_whose_finding_id_another_run_scores_keeps_waiting(
    tmp_path: Path,
) -> None:
    """A decision belongs to a finding id, and a model finding identical to the audit's in file, lines, rule and claim has its id: an answer about the audit's finding in the current version's runs also decided the candidate's model finding, whose run held no audit finding, so the gate passed what one such answer failed."""
    replay_cases(tmp_path, labels=[PORT_LABEL, FLAG_LABEL])
    # On the port and the flag lines, worded partly like port: displaced onto the missed flag by a stronger model finding.
    audit_claim = "The launch command documents port 8000 for this server."
    on_both = review_finding(
        "PERFORMANCE_EVIDENCE", 5, audit_claim, relation="introduced"
    ).model_copy(update={"line_end": 12})
    the_models_own = on_both.model_copy(update={"change_relation": "undetermined"})
    assert finding_key(on_both) == finding_key(the_models_own)
    for name, prompt in (("a1", "p-a"), ("a2", "p-a"), ("c1", "p-b")):
        findings: dict[int, list[Finding]] = {}
        for i in range(CASE_COUNT):
            port = review_finding("DOCS_MATCH_CODE", 5, f"{PORT_CLAIM} ({name} {i}).")
            exact = review_finding(
                "DOCS_MATCH_CODE", 5, f"{PORT_LABEL.note} ({name} {i})"
            )
            flag = review_finding("DOCS_MATCH_CODE", 12, f"{FLAG_CLAIM} ({name} {i}).")
            if i in (0, 1) and name == "c1":
                findings[i] = [the_models_own]
            elif i in (0, 1):
                findings[i] = [on_both, exact]
            elif i in (2, 3) and name == "c1":
                findings[i] = [port, flag]
            else:
                findings[i] = [port]
        write_findings_run(tmp_path, name, prompt, findings)

    first, later = answered_until_settled(
        tmp_path, [("audit_undecided", "none", on_both)]
    )

    assert first["verdict"] == "needs_human"
    assert later[-1]["pending_adjudication"] == {"baseline": 0, "candidate": 0}
    assert "Recall did not rise by more than the noise." in later[-1]["reasons"]  # type: ignore[operator]


def two_open_questions(root: Path) -> Path:
    """A run whose two cases each leave one undecided match, scored by views into root/out; returns that directory."""
    replay_cases(root, 2, labels=[PORT_LABEL, FLAG_LABEL])
    write_findings_run(
        root,
        "run",
        "p-a",
        {
            0: [review_finding("DOCS_MATCH_CODE", 12, f"{UNLIKE_ANY_LABEL}.")],
            1: [
                review_finding(
                    "DOCS_MATCH_CODE", 5, "This sentence uses the passive voice twice."
                )
            ],
        },
    )
    return views_of(root, "run", "out")


def views_into(root: Path, output: Path, *decision_files: Path) -> int:
    """The exit code of views on root/run into output, given these decision files."""
    return main(
        [
            "views",
            "--cases",
            str(root / "replay_cases"),
            "--run",
            str(root / "run"),
            "--scoring",
            "evidence-v2",
            *(
                argument
                for path in decision_files
                for argument in ("--match-decisions", str(path))
            ),
            "--output-directory",
            str(output),
        ]
    )


@pytest.mark.parametrize(
    "given",
    [
        "nothing",
        "nothing, and the file cannot be read",
        "another file",
        "every answer from another file",
        "the file after another one",
        "the file spelled otherwise",
        "the file itself",
    ],
)
def test_views_never_writes_over_or_removes_answers_in_its_output_directory(
    tmp_path: Path, given: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """views wrote fresh questions over a model_only_undecided.json answered where views had written it, or removed it once nothing was left to ask, whenever that file was not the first of the decision files, or was given under another spelling of its path, so the answers the gate asks for were lost."""
    out = two_open_questions(tmp_path)
    questions = asked(out)
    answered = out / QUESTIONS
    # The second question is answered where views wrote it; the first is left open.
    answered.write_text(
        json.dumps(
            [
                questions[0],
                {**questions[1], "decision": "none", "decided_by": "annotator-a"},
            ]
        ),
        encoding="utf-8",
    )
    if given == "nothing, and the file cannot be read":
        answered.write_text('[{"decision": "none"', encoding="utf-8")
    else:
        pass
    before = answered.read_text(encoding="utf-8")
    decision_files = {
        "nothing": [],
        "nothing, and the file cannot be read": [],
        "another file": [answer_all(questions[:1], "none", tmp_path / "one.json")],
        "every answer from another file": [
            answer_all(questions, "none", tmp_path / "every.json")
        ],
        "the file after another one": [
            answer_all(questions[:1], "none", tmp_path / "one.json"),
            answered,
        ],
        "the file spelled otherwise": [
            tmp_path / ".." / tmp_path.name / "out" / QUESTIONS
        ],
        "the file itself": [answered],
    }[given]
    capsys.readouterr()

    exit_code = views_into(tmp_path, out, *decision_files)

    assert exit_code == 1
    assert answered.read_text(encoding="utf-8") == before
    assert f"{out / QUESTIONS} " in capsys.readouterr().err


@pytest.mark.parametrize(
    "given", ["the file itself", "after another file", "spelled otherwise"]
)
def test_views_never_writes_over_a_question_file_it_is_given(
    tmp_path: Path, given: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """views reads a question file it is given with --match-decisions and never writes over it where it lies, also when nobody has answered it yet: the file is refused wherever it comes among the decision files and however its path is spelled."""
    out = two_open_questions(tmp_path)
    questions = asked(out)
    before = (out / QUESTIONS).read_text(encoding="utf-8")
    decision_files = {
        "the file itself": [out / QUESTIONS],
        "after another file": [
            answer_all(questions[:1], "none", tmp_path / "one.json"),
            out / QUESTIONS,
        ],
        "spelled otherwise": [tmp_path / ".." / tmp_path.name / "out" / QUESTIONS],
    }[given]
    capsys.readouterr()

    assert views_into(tmp_path, out, *decision_files) == 1
    assert (out / QUESTIONS).read_text(encoding="utf-8") == before
    assert capsys.readouterr().err.startswith(
        f"{out / QUESTIONS} is given with --match-decisions"
    )


def test_views_scores_again_where_nobody_answered_the_questions(
    tmp_path: Path,
) -> None:
    """Questions nobody answered may be written over: views scores the run again into the directory that holds them, with answers from a file elsewhere of the same name, and keeps only what still waits, then nothing."""
    out = two_open_questions(tmp_path)
    questions = asked(out)
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first = answer_all(questions[:1], "none", tmp_path / "first" / QUESTIONS)
    second = answer_all(questions[1:], "none", tmp_path / "second" / QUESTIONS)

    assert views_into(tmp_path, out, first) == 0
    assert asked(out) == questions[1:]
    assert views_into(tmp_path, out, first, second) == 0
    assert not (out / QUESTIONS).exists()


def test_the_advice_views_gives_for_a_question_file_it_is_given_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """views refused an answered question file given back with its own output directory and advised copying it elsewhere first, but the copy left the answers in the directory, so views refused again: the file has to move."""
    out = two_open_questions(tmp_path)
    questions = asked(out)
    answer_all(questions, "none", out / QUESTIONS)
    before = (out / QUESTIONS).read_text(encoding="utf-8")
    capsys.readouterr()

    assert views_into(tmp_path, out, out / QUESTIONS) == 1
    assert capsys.readouterr().err == (
        f"{out / QUESTIONS} is given with --match-decisions, and views would write "
        f"over it; move the answered file out of {out} first and give it from "
        "there, or give another --output-directory\n"
    )
    assert (out / QUESTIONS).read_text(encoding="utf-8") == before
    moved = (out / QUESTIONS).rename(tmp_path / "answered.json")
    assert views_into(tmp_path, out, moved) == 0
    assert not (out / QUESTIONS).exists()
    assert moved.read_text(encoding="utf-8") == before


def test_a_question_file_saved_with_a_byte_order_mark_is_read_like_any_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """views reads decision files saved with a byte order mark, as Notepad or Excel save them, so a question file in its output directory saved so is read the same way: written over when nobody answered it, removed once nothing waits, refused and kept when it holds an answer."""
    out = two_open_questions(tmp_path)
    questions = asked(out)
    mark = "\ufeff"

    # Unanswered: scored again, it keeps only what still waits.
    (out / QUESTIONS).write_text(mark + json.dumps(questions), encoding="utf-8")
    first = answer_all(questions[:1], "none", tmp_path / "first.json")
    assert views_into(tmp_path, out, first) == 0
    assert asked(out) == questions[1:]
    # Answered where it lies: refused, and kept byte for byte.
    answered = mark + json.dumps(
        [{**questions[1], "decision": "none", "decided_by": "annotator-a"}]
    )
    (out / QUESTIONS).write_text(answered, encoding="utf-8")
    capsys.readouterr()
    assert views_into(tmp_path, out, first) == 1
    assert capsys.readouterr().err.startswith(f"{out / QUESTIONS} holds answers")
    assert (out / QUESTIONS).read_text(encoding="utf-8") == answered
    # Moved out and given from there, its answer is read, and nothing is left to ask.
    moved = (out / QUESTIONS).rename(tmp_path / "second.json")
    assert views_into(tmp_path, out, first, moved) == 0
    assert not (out / QUESTIONS).exists()
    # Unanswered once more, with nothing left to ask, it is removed.
    (out / QUESTIONS).write_text(mark + json.dumps(questions), encoding="utf-8")
    assert views_into(tmp_path, out, first, moved) == 0
    assert not (out / QUESTIONS).exists()


@pytest.mark.parametrize("questions_present", [True, False])
def test_a_decision_file_that_does_not_exist_is_named(
    tmp_path: Path, questions_present: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --match-decisions path that does not exist stopped views with the operating system's error while its output directory held a question file."""
    out = two_open_questions(tmp_path)
    before = (out / QUESTIONS).read_text(encoding="utf-8")
    missing = tmp_path / "missing.json"
    output = out if questions_present else tmp_path / "fresh"
    capsys.readouterr()

    assert views_into(tmp_path, output, missing) == 1
    assert capsys.readouterr().err == (
        f"{missing} is given with --match-decisions but is not a file; give an "
        "answered model_only_undecided.json or undecided.json\n"
    )
    assert (out / QUESTIONS).read_text(encoding="utf-8") == before
    assert not (tmp_path / "fresh").exists()
