# SPDX-License-Identifier: Apache-2.0
"""A saved review may be scored again only against the input it reviewed."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.adjudicate import Judgement
from scripts.docs_review.evaluate import EvaluationThresholds, evaluate_samples
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    MatchRecord,
    ReplayDefect,
    finding_key,
)
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import (
    ReplayCase,
    ReplayMaterial,
    rescore_run,
    reviewer_dirty_files,
    run_replay,
    score_report,
)
from scripts.review_docs import main
from tests.unit_test.scripts.test_docs_review_replay import (
    GUIDE,
    FixedClock,
    ScriptedModel,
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


# A saved verdict or decision may name a label that a later dataset version
# deleted, downgraded to a nit or turned into skip. A rescore must then finish,
# keep the finding a false positive, and say which verdicts need another look.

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


def saved_two_finding_run(
    tmp_path: Path, judgement: dict[str, object] | None = None
) -> tuple[ReplayCase, Path]:
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head, defects=labels(port="defect", flag="defect"))
    run_replay(
        [case],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=tmp_path / "out",
        thresholds=THRESHOLDS,
        model_settings=None,
        budget=sample_budget(),
        reviewer=ScriptedReviewer([findings_json(PORT_FINDING, FLAG_FINDING)]),
        clock=FixedClock(),
        scoring=LINES_V1,
    )
    if judgement is not None:
        rows = json.loads((tmp_path / "out/cases.json").read_text(encoding="utf-8"))
        rows[0]["judgements"] = {FLAG_KEY: judgement}
        (tmp_path / "out/cases.json").write_text(json.dumps(rows), encoding="utf-8")
    else:
        pass
    return case, tmp_path / "out"


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def figures(report: object) -> tuple[int, int, int]:
    assert isinstance(report, dict)
    return (
        report["true_positive_count"],
        report["false_positive_count"],
        report["false_negative_count"],
    )


SAME_FLAG = {"verdict": "same_defect", "defect_id": "flag", "reason": "same flag"}


@pytest.mark.parametrize(
    "flag_kind, judged_figures, stale_reason",
    [
        ("defect", (2, 0, 0), None),
        (None, (1, 1, 0), "label flag is not in the case"),
        ("skip", (1, 1, 0), "label flag is now skip"),
    ],
    ids=["label kept", "label deleted", "label now skip"],
)
def test_a_judge_verdict_on_a_changed_label_stays_a_false_positive(
    tmp_path: Path,
    flag_kind: str | None,
    judged_figures: tuple[int, int, int],
    stale_reason: str | None,
) -> None:
    case, run = saved_two_finding_run(tmp_path, judgement=SAME_FLAG)
    relabeled = case.model_copy(
        update={"labeled_defects": labels(port="defect", flag=flag_kind)}
    )

    rescore_run([relabeled], run, tmp_path / "rescored", THRESHOLDS, scoring=LINES_V1)

    evaluation = read_json(tmp_path / "rescored/evaluation.json")
    coverage = read_json(tmp_path / "rescored/coverage.json")
    assert isinstance(evaluation, dict) and isinstance(coverage, dict)
    assert figures(evaluation["judged"]["total"]) == judged_figures
    # The strict figures never depend on the judge.
    strict_misses = 1 if flag_kind == "defect" else 0
    assert figures(evaluation["total"]) == (1, 1, strict_misses)
    if stale_reason is None:
        assert coverage["stale_judgements"] == []
    else:
        assert coverage["stale_judgements"] == [
            {
                "sample_id": "guide",
                "head_commit_sha": case.head_commit_sha,
                "finding_id": FLAG_KEY,
                "verdict": "same_defect",
                "defect_id": "flag",
                "judge_reason": "same flag",
                "reason_code": "target_invalid",
                "stale_reason": stale_reason,
            }
        ]
    # The verdict itself is kept, not dropped.
    rows = read_json(tmp_path / "rescored/cases.json")
    assert isinstance(rows, list)
    assert rows[0]["judgements"][FLAG_KEY]["defect_id"] == "flag"


def test_a_stale_verdict_is_not_moved_to_another_label(tmp_path: Path) -> None:
    case, run = saved_two_finding_run(tmp_path, judgement=SAME_FLAG)
    renamed = labels(port="defect") + [
        labels(flag="defect")[0].model_copy(update={"defect_id": "flag-renamed"})
    ]

    rescore_run(
        [case.model_copy(update={"labeled_defects": renamed})],
        run,
        tmp_path / "rescored",
        THRESHOLDS,
        scoring=LINES_V1,
    )

    evaluation = read_json(tmp_path / "rescored/evaluation.json")
    assert isinstance(evaluation, dict)
    # The renamed label on the same lines is missed: the verdict named another id.
    assert figures(evaluation["judged"]["total"]) == (1, 1, 1)


def decide(case: ReplayCase, decision: str) -> dict[tuple[str, str], dict[str, str]]:
    return {(case.sample_id, case.head_commit_sha): {FLAG_KEY: decision}}


@pytest.mark.parametrize(
    "flag_kind, strict_figures, outcome, stale_reason",
    [
        ("defect", (2, 0, 0), "caught", None),
        (None, (1, 1, 0), "undecided", "label flag is not in the case"),
        ("skip", (1, 1, 0), "undecided", "label flag is now skip"),
        # A nit is still a label a finding may report; it counts neither way.
        ("nit", (1, 0, 0), "neutral", None),
    ],
    ids=["label kept", "label deleted", "label now skip", "label now nit"],
)
def test_a_person_decision_on_a_changed_label_is_asked_again(
    tmp_path: Path,
    flag_kind: str | None,
    strict_figures: tuple[int, int, int],
    outcome: str,
    stale_reason: str | None,
) -> None:
    case, run = saved_two_finding_run(tmp_path)
    relabeled = case.model_copy(
        update={"labeled_defects": labels(port="defect", flag=flag_kind)}
    )

    rescore_run(
        [relabeled],
        run,
        tmp_path / "rescored",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag"),
    )

    evaluation = read_json(tmp_path / "rescored/evaluation.json")
    coverage = read_json(tmp_path / "rescored/coverage.json")
    matches = read_json(tmp_path / "rescored/matches.json")
    questions = read_json(tmp_path / "rescored/undecided.json")
    assert isinstance(evaluation, dict) and isinstance(coverage, dict)
    assert isinstance(matches, dict) and isinstance(questions, list)
    assert figures(evaluation["total"]) == strict_figures
    record = next(r for r in matches["guide"] if r["finding_id"] == FLAG_KEY)
    assert record["outcome"] == outcome
    if stale_reason is None:
        assert "stale_decision" not in record
        assert coverage["stale_match_decisions"] == []
        assert questions == []
    else:
        assert record["ambiguity"] == "stale_decision"
        assert (record["stale_decision"], record["stale_reason"]) == (
            "flag",
            stale_reason,
        )
        assert coverage["stale_match_decisions"] == [
            {
                "sample_id": "guide",
                "head_commit_sha": case.head_commit_sha,
                "finding_id": FLAG_KEY,
                "decision": "flag",
                "stale_reason": stale_reason,
            }
        ]
        [question] = questions
        assert question["finding_id"] == FLAG_KEY
        assert question["decision"] == ""
        assert (question["stale_decision"], question["stale_reason"]) == (
            "flag",
            stale_reason,
        )


def test_a_stale_decision_is_not_matched_to_another_label_by_the_rule(
    tmp_path: Path,
) -> None:
    case, run = saved_two_finding_run(tmp_path)
    # The flag label is gone, and a new label with the same wording now lies on
    # the finding's own line: the rule alone would credit it.
    moved = labels(flag="defect")[0].model_copy(
        update={"defect_id": "flag-moved", "line_start": 20, "line_end": 20}
    )
    relabeled = case.model_copy(
        update={"labeled_defects": [*labels(port="defect"), moved]}
    )

    rescore_run(
        [relabeled],
        run,
        tmp_path / "rescored",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag"),
    )
    without_decision = rescore_run(
        [relabeled], run, tmp_path / "plain", THRESHOLDS, scoring=EVIDENCE_V2
    )

    evaluation = read_json(tmp_path / "rescored/evaluation.json")
    assert isinstance(evaluation, dict)
    assert figures(evaluation["total"]) == (1, 1, 1)
    assert without_decision.results[0].matched == ["flag-moved", "port"]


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
FLAG_DEFECT = [*PORT_ONLY, flag_label()]
FLAG_NIT = [*PORT_ONLY, flag_label(kind="nit")]
FLAG_SKIP = [*PORT_ONLY, flag_label(kind="skip")]
# The flag label changed meaning: a new id on its line, the old id retired.
FLAG_REPLACED = [*PORT_ONLY, flag_label("flag-new", note=OTHER_NOTE, replaces=["flag"])]
FLAG_REPLACED_ONCE = [
    *PORT_ONLY,
    flag_label("flag-b", note=OTHER_NOTE, replaces=["flag"]),
]
FLAG_REPLACED_TWICE = [
    *PORT_ONLY,
    flag_label("flag-c", note=OTHER_NOTE, replaces=["flag", "flag-b"]),
]
NOW_SKIP = "label flag is now skip"
GONE = "label flag is not in the case"


@pytest.mark.parametrize(
    ("then", "now", "decided", "judged"),
    [
        pytest.param(
            FLAG_DEFECT,
            FLAG_NIT,
            [((2, 0, 0), None), ((1, 0, 0), None)],
            [((2, 0, 0), None), ((1, 0, 0), None)],
            id="defect to nit",
        ),
        # The judge is never shown a nit, so no verdict can name one: see the next test.
        pytest.param(
            FLAG_NIT,
            FLAG_DEFECT,
            [((1, 0, 0), None), ((2, 0, 0), None)],
            None,
            id="nit to defect",
        ),
        pytest.param(
            FLAG_DEFECT,
            FLAG_SKIP,
            [((2, 0, 0), None), ((1, 1, 0), NOW_SKIP)],
            [((2, 0, 0), None), ((1, 1, 0), NOW_SKIP)],
            id="defect to skip",
        ),
        pytest.param(
            FLAG_NIT,
            FLAG_SKIP,
            [((1, 0, 0), None), ((1, 1, 0), NOW_SKIP)],
            [((1, 0, 0), None), ((1, 1, 0), NOW_SKIP)],
            id="nit to skip",
        ),
        pytest.param(
            FLAG_DEFECT,
            PORT_ONLY,
            [((2, 0, 0), None), ((1, 1, 0), GONE)],
            [((2, 0, 0), None), ((1, 1, 0), GONE)],
            id="removed",
        ),
        pytest.param(
            FLAG_DEFECT,
            FLAG_REPLACED,
            [((2, 0, 0), None), ((1, 1, 1), "label flag was replaced by flag-new")],
            [((2, 0, 0), None), ((1, 1, 1), "label flag was replaced by flag-new")],
            id="replaced",
        ),
        pytest.param(
            FLAG_REPLACED_ONCE,
            FLAG_REPLACED_TWICE,
            [
                ((1, 1, 1), "label flag was replaced by flag-b"),
                ((1, 1, 1), "label flag was replaced by flag-c"),
            ],
            [
                ((1, 1, 1), "label flag was replaced by flag-b"),
                ((1, 1, 1), "label flag was replaced by flag-c"),
            ],
            id="replaced twice",
        ),
    ],
)
def test_a_label_change_keeps_or_retires_decisions_and_verdicts_by_its_kind(
    tmp_path: Path,
    then: list[ReplayDefect],
    now: list[ReplayDefect],
    decided: list[tuple[tuple[int, int, int], str | None]],
    judged: list[tuple[tuple[int, int, int], str | None]] | None,
) -> None:
    """A verdict on a label downgraded to a nit used to be a stale false positive, and a decision or verdict on a replaced label said only that the label was gone.

    A severity change keeps a valid match: a nit scores neither way on both paths and an upgraded nit scores the person's decision. A label that is removed, skipped or replaced makes both stale: the finding is a false positive, the decision is asked again, and the label that replaced it gets no credit.
    """
    case = make_case("a" * 40, "b" * 40, defects=then)
    plain = synthetic_run(tmp_path / "plain", case)
    with_verdict = synthetic_run(tmp_path / "judged", case, {FLAG_KEY: SAME_FLAG})
    for state, labels_then_or_now in enumerate((then, now)):
        relabeled = case.model_copy(update={"labeled_defects": labels_then_or_now})
        out = tmp_path / f"decided{state}"
        rescore_run(
            [relabeled],
            plain,
            out,
            THRESHOLDS,
            scoring=EVIDENCE_V2,
            decisions=decide(case, "flag"),
        )
        expected_figures, reason = decided[state]
        evaluation = read_json(out / "evaluation.json")
        coverage = read_json(out / "coverage.json")
        questions = read_json(out / "undecided.json")
        assert isinstance(evaluation, dict) and isinstance(coverage, dict)
        assert isinstance(questions, list)
        assert figures(evaluation["total"]) == expected_figures
        assert [e["stale_reason"] for e in coverage["stale_match_decisions"]] == (
            [] if reason is None else [reason]
        )
        # A stale decision is asked again, with the label that replaced the one it named.
        assert [
            (q["finding_id"], q["stale_decision"], q["stale_reason"]) for q in questions
        ] == ([] if reason is None else [(FLAG_KEY, "flag", reason)])
        if reason is not None and "replaced by " in reason:
            replacement = reason.rsplit("replaced by ", 1)[1]
            assert replacement in [
                label["defect_id"] for label in questions[0]["labels"]
            ]
        else:
            pass
        for scoring in (LINES_V1, EVIDENCE_V2) if judged is not None else ():
            out = tmp_path / f"judged{state}-{scoring}"
            rescore_run([relabeled], with_verdict, out, THRESHOLDS, scoring=scoring)
            expected_figures, reason = judged[state]
            evaluation = read_json(out / "evaluation.json")
            coverage = read_json(out / "coverage.json")
            rows = read_json(out / "cases.json")
            assert isinstance(evaluation, dict) and isinstance(coverage, dict)
            assert isinstance(rows, list)
            assert figures(evaluation["judged"]["total"]) == expected_figures, scoring
            assert [e["stale_reason"] for e in coverage["stale_judgements"]] == (
                [] if reason is None else [reason]
            ), scoring
            assert rows[0]["judgements"] == {FLAG_KEY: SAME_FLAG}


def test_a_nit_upgraded_to_a_defect_scores_a_person_decision_while_no_verdict_names_it(
    tmp_path: Path,
) -> None:
    """The judge is shown defects only, so a label that was a nit when it answered can be credited after an upgrade by a person's decision, never by a verdict."""
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head, defects=FLAG_NIT)
    judge = ScriptedModel(
        ['{"verdict": "same_defect", "defect_id": "flag", "reason": "same flag"}']
    )
    run_replay(
        [case],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=tmp_path / "out",
        thresholds=THRESHOLDS,
        model_settings=None,
        budget=sample_budget(),
        reviewer=ScriptedReviewer([findings_json(PORT_FINDING, FLAG_FINDING)]),
        clock=FixedClock(),
        judge=judge,
        scoring=LINES_V1,
    )
    upgraded = case.model_copy(update={"labeled_defects": FLAG_DEFECT})

    rescore_run([upgraded], tmp_path / "out", tmp_path / "judge", THRESHOLDS)
    rescore_run(
        [upgraded],
        tmp_path / "out",
        tmp_path / "person",
        THRESHOLDS,
        decisions=decide(case, "flag"),
    )

    [prompt] = judge.prompts
    assert "- port " in prompt and "- flag " not in prompt
    rows = read_json(tmp_path / "out/cases.json")
    assert isinstance(rows, list)
    assert rows[0]["judgements"][FLAG_KEY]["verdict"] == "unjudged"
    judged = read_json(tmp_path / "judge/evaluation.json")
    person = read_json(tmp_path / "person/evaluation.json")
    assert isinstance(judged, dict) and isinstance(person, dict)
    assert figures(judged["judged"]["total"]) == (1, 1, 1)
    assert figures(person["total"]) == (2, 0, 0)


def test_valid_and_stale_decisions_in_one_rescore(tmp_path: Path) -> None:
    case, run = saved_two_finding_run(tmp_path)
    port_key = finding_key(PORT_FINDING)
    decisions = {
        (case.sample_id, case.head_commit_sha): {port_key: "port", FLAG_KEY: "flag"}
    }
    relabeled = case.model_copy(update={"labeled_defects": labels(port="defect")})

    first = rescore_run(
        [relabeled],
        run,
        tmp_path / "first",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decisions,
    )
    second = rescore_run(
        [relabeled],
        run,
        tmp_path / "second",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decisions,
    )

    [result] = first.results
    assert result.matched == ["port"]
    assert [finding_key(f) for f in result.undecided] == [FLAG_KEY]
    for name in ("evaluation.json", "matches.json", "undecided.json", "coverage.json"):
        first_text = (tmp_path / "first" / name).read_text(encoding="utf-8")
        second_text = (tmp_path / "second" / name).read_text(encoding="utf-8")
        assert first_text.replace("first", "second") == second_text, name
    assert second.evaluation.true_positive_count == 1


def test_records_without_stale_decisions_serialize_as_before() -> None:
    record = MatchRecord(
        finding_id="f",
        rule_id="DOCS_MATCH_CODE",
        file_path=GUIDE,
        line_start=1,
        line_end=1,
        outcome="false_positive",
        basis="none",
    )

    assert set(record.model_dump(mode="json")) == {
        "finding_id",
        "rule_id",
        "file_path",
        "line_start",
        "line_end",
        "outcome",
        "basis",
        "defect_id",
        "ambiguity",
        "candidates",
    }


def test_a_re_answered_stale_decision_replaces_the_old_one_and_is_recorded(
    tmp_path: Path,
) -> None:
    case, run = saved_two_finding_run(tmp_path)
    # The flag label was deleted after a person decided the flag finding reports it.
    relabeled = case.model_copy(update={"labeled_defects": labels(port="defect")})
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([relabeled.model_dump(mode="json")]), encoding="utf-8"
    )
    rescore_run(
        [relabeled],
        run,
        tmp_path / "asked",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag"),
    )
    asked = read_json(tmp_path / "asked/undecided.json")
    assert isinstance(asked, list)
    [question] = asked
    old = {**question, "decision": "flag", "decided_by": "maintainer"}
    for name in ("stale_decision", "stale_reason"):
        old.pop(name)
    new = {**question, "decision": "none", "decided_by": "annotator-a"}
    (tmp_path / "old.json").write_text(json.dumps([old]), encoding="utf-8")
    (tmp_path / "new.json").write_text(json.dumps([new]), encoding="utf-8")

    def rescore_with(name: str, *files: str) -> int:
        return main(
            [
                "rescore",
                "--cases",
                str(cases_file),
                "--run",
                str(run),
                "--output-directory",
                str(tmp_path / name),
                "--scoring",
                "evidence-v2",
                *(
                    part
                    for f in files
                    for part in ("--match-decisions", str(tmp_path / f))
                ),
            ]
        )

    assert rescore_with("both", "old.json", "new.json") == 0
    coverage = read_json(tmp_path / "both/coverage.json")
    evaluation = read_json(tmp_path / "both/evaluation.json")
    assert isinstance(coverage, dict) and isinstance(evaluation, dict)
    assert coverage["replaced_decisions"] == [
        {
            "sample_id": "guide",
            "head_commit_sha": case.head_commit_sha,
            "finding_id": FLAG_KEY,
            "old_decision": "flag",
            "old_decided_by": "maintainer",
            "old_decided_in": str(tmp_path / "old.json"),
            "new_decision": "none",
            "new_decided_by": "annotator-a",
            "new_decided_in": str(tmp_path / "new.json"),
            "reason": "the earlier decision is stale: label flag is not in the case",
        }
    ]
    # Decided again, so no longer stale; the flag finding is now a false positive.
    assert coverage["stale_match_decisions"] == []
    assert figures(evaluation["total"]) == (1, 1, 0)
    # The new file alone replaces nothing, and coverage.json has no such key.
    assert rescore_with("new_only", "new.json") == 0
    assert "replaced_decisions" not in read_json(tmp_path / "new_only/coverage.json")
    # The stale decision given last cannot replace the valid one.
    assert rescore_with("reversed", "new.json", "old.json") == 1


@pytest.mark.parametrize("command", ["rescore", "views"])
def test_a_re_answered_decision_on_a_replaced_label_names_the_new_label(
    tmp_path: Path, command: str
) -> None:
    """rescore and views used to record a decision on a replaced label as replaced because the label was simply gone."""
    case = make_case("a" * 40, "b" * 40, defects=FLAG_DEFECT)
    run = synthetic_run(tmp_path / "run", case)
    replaced = case.model_copy(update={"labeled_defects": FLAG_REPLACED})
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([replaced.model_dump(mode="json")]), encoding="utf-8"
    )
    rescore_run(
        [replaced],
        run,
        tmp_path / "asked",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag"),
    )
    asked = read_json(tmp_path / "asked/undecided.json")
    assert isinstance(asked, list)
    [question] = asked
    old = {**question, "decision": "flag", "decided_by": "maintainer"}
    for name in ("stale_decision", "stale_reason"):
        old.pop(name)
    new = {**question, "decision": "flag-new", "decided_by": "annotator-a"}
    (tmp_path / "old.json").write_text(json.dumps([old]), encoding="utf-8")
    (tmp_path / "new.json").write_text(json.dumps([new]), encoding="utf-8")

    exit_code = main(
        [
            command,
            "--cases",
            str(cases_file),
            "--run",
            str(run),
            "--output-directory",
            str(tmp_path / "out"),
            "--scoring",
            "evidence-v2",
            "--match-decisions",
            str(tmp_path / "old.json"),
            "--match-decisions",
            str(tmp_path / "new.json"),
        ]
    )

    assert exit_code == 0
    written = read_json(
        tmp_path / "out" / ("coverage.json" if command == "rescore" else "views.json")
    )
    assert isinstance(written, dict)
    assert [r["reason"] for r in written["replaced_decisions"]] == [
        "the earlier decision is stale: label flag was replaced by flag-new"
    ]


@pytest.mark.parametrize(
    ("kind", "shown"),
    [("defect", ["flag-new"]), ("nit", ["flag-new"]), ("skip", [])],
)
def test_a_stale_question_offers_only_replacing_labels_the_case_scores(
    tmp_path: Path, kind: str, shown: list[str]
) -> None:
    """The question for a decision on a retired label offered the label that replaced it also when that label was now skip, an answer that left the decision stale again and the finding asked once more."""
    case = make_case("a" * 40, "b" * 40, defects=FLAG_DEFECT)
    run = synthetic_run(tmp_path / "run", case)
    replacing = flag_label("flag-new", kind=kind, note=OTHER_NOTE, replaces=["flag"])
    replaced = case.model_copy(update={"labeled_defects": [*PORT_ONLY, replacing]})

    rescore_run(
        [replaced],
        run,
        tmp_path / "asked",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag"),
    )

    questions = read_json(tmp_path / "asked/undecided.json")
    assert isinstance(questions, list)
    [question] = questions
    assert question["stale_reason"] == "label flag was replaced by flag-new"
    assert [label["defect_id"] for label in question["labels"]] == shown
    # Every label the question shows is an answer that settles the finding.
    for label_id in shown:
        answered = rescore_run(
            [replaced],
            run,
            tmp_path / f"answered-{label_id}",
            THRESHOLDS,
            scoring=EVIDENCE_V2,
            decisions=decide(case, label_id),
        )
        assert answered.results[0].stale_match_decisions() == []
        assert answered.results[0].undecided == []


@pytest.mark.parametrize(
    ("finding", "replacing_note", "shown"),
    [
        pytest.param(
            FLAG_FINDING,
            FLAG_NOTE,
            ["flag-new"],
            id="a replacing label the finding is a candidate for",
        ),
        pytest.param(
            claimed(5, "This sentence uses the passive voice twice."),
            OTHER_NOTE,
            ["port", "flag-new"],
            id="a candidate and a replacing label",
        ),
    ],
)
def test_a_stale_question_shows_its_candidates_then_the_replacing_labels_once(
    tmp_path: Path, finding: Finding, replacing_note: str, shown: list[str]
) -> None:
    """The question about a decision on a retired label shows the labels the finding is a candidate for, then the labels that replaced the retired one and that it is not a candidate for already, so each label appears once and the candidates come first."""
    case = make_case("a" * 40, "b" * 40, defects=FLAG_DEFECT)
    run = synthetic_run(tmp_path / "run", case, findings=[finding])
    replacing = flag_label("flag-new", note=replacing_note, replaces=["flag"])
    replaced = case.model_copy(update={"labeled_defects": [*PORT_ONLY, replacing]})

    rescore_run(
        [replaced],
        run,
        tmp_path / "asked",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions={
            (case.sample_id, case.head_commit_sha): {finding_key(finding): "flag"}
        },
    )

    questions = read_json(tmp_path / "asked/undecided.json")
    assert isinstance(questions, list)
    [question] = questions
    assert (question["ambiguity"], question["stale_decision"]) == (
        "stale_decision",
        "flag",
    )
    assert [label["defect_id"] for label in question["labels"]] == shown


# A person's decision outranks a judge verdict on the same finding, also once
# the decision is stale; every saved verdict and decision stays on record.

FLAG_OLD = ReplayDefect(
    defect_id="flag-old",
    rule_id="DOCS_MATCH_CODE",
    file_path=GUIDE,
    line_start=14,
    line_end=14,
    note=FLAG_NOTE,
)
AT_DECISION = [*FLAG_DEFECT, FLAG_OLD]
SAME_PORT = {"verdict": "same_defect", "defect_id": "port", "reason": "same port"}
REAL = {"verdict": "real_defect", "defect_id": None, "reason": "a real problem"}
VERDICTS: dict[str, dict[str, object]] = {
    "same flag": SAME_FLAG,
    "same port": SAME_PORT,
    "same flag-old": {
        "verdict": "same_defect",
        "defect_id": "flag-old",
        "reason": "same flag-old",
    },
    "real": REAL,
    "not": {"verdict": "not_a_defect", "defect_id": None, "reason": "wrong claim"},
    "unjudged": {
        "verdict": "unjudged",
        "defect_id": None,
        "reason": "judge request failed",
    },
}
STALE = "a person's decision on the finding is stale ({}); it stays a false positive until a person decides it again"


@pytest.mark.parametrize(
    ("now", "decision", "strict", "reason", "stale_decision"),
    [
        pytest.param(
            FLAG_DEFECT,
            "flag-old",
            (1, 1, 1),
            STALE.format("label flag-old is not in the case"),
            "label flag-old is not in the case",
            id="stale, label deleted",
        ),
        pytest.param(
            [*FLAG_DEFECT, FLAG_OLD.model_copy(update={"kind": "skip"})],
            "flag-old",
            (1, 1, 1),
            STALE.format("label flag-old is now skip"),
            "label flag-old is now skip",
            id="stale, label now skip",
        ),
        pytest.param(
            [
                *FLAG_DEFECT,
                flag_label("flag-new", note=OTHER_NOTE, replaces=["flag-old"]),
            ],
            "flag-old",
            (1, 1, 2),
            STALE.format("label flag-old was replaced by flag-new"),
            "label flag-old was replaced by flag-new",
            id="stale, label replaced",
        ),
        pytest.param(
            AT_DECISION,
            "none",
            (1, 1, 2),
            "a person decided the finding reports no label; that decision scores it",
            None,
            id="valid none",
        ),
        pytest.param(
            AT_DECISION,
            "flag-old",
            (2, 0, 1),
            "a person decided the finding reports flag-old; that decision scores it",
            None,
            id="valid label",
        ),
    ],
)
def test_a_person_decision_outranks_every_saved_verdict(
    tmp_path: Path,
    now: list[ReplayDefect],
    decision: str,
    strict: tuple[int, int, int],
    reason: str,
    stale_decision: str | None,
) -> None:
    """A saved verdict used to score a finding a person had decided: over a valid none, and again as soon as the person's decision went stale, while the verdict on a finding the decision credited was dropped from the rescored run."""
    case = make_case("a" * 40, "b" * 40, defects=AT_DECISION)
    relabeled = case.model_copy(update={"labeled_defects": now})
    for name, verdict in VERDICTS.items():
        run = synthetic_run(tmp_path / name / "run", case, {FLAG_KEY: verdict})
        out = tmp_path / name / "out"

        rescore_run(
            [relabeled],
            run,
            out,
            THRESHOLDS,
            scoring=EVIDENCE_V2,
            decisions=decide(case, decision),
        )

        evaluation = read_json(out / "evaluation.json")
        coverage = read_json(out / "coverage.json")
        rows = read_json(out / "cases.json")
        assert isinstance(evaluation, dict) and isinstance(coverage, dict)
        assert isinstance(rows, list)
        # The judged figures follow the person, whatever the verdict says.
        assert figures(evaluation["total"]) == strict, name
        assert figures(evaluation["judged"]["total"]) == strict, name
        # One entry per verdict; the person wins over a verdict whose own label is gone too.
        assert [
            (e["finding_id"], e["reason_code"], e["stale_reason"])
            for e in coverage["stale_judgements"]
        ] == [(FLAG_KEY, "suspended_by_decision", reason)], name
        assert rows[0]["judgements"] == {FLAG_KEY: verdict}, name
        assert [e["stale_reason"] for e in coverage["stale_match_decisions"]] == (
            [] if stale_decision is None else [stale_decision]
        ), name


def test_rescoring_a_rescore_scores_as_rescoring_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rescore kept only the verdicts of findings still unmatched, so a rescore of its output lost the others and could score unlike a rescore of the run."""
    monkeypatch.setattr("scripts.docs_review.replay.checkout_commit_sha", lambda: None)
    case = make_case("a" * 40, "b" * 40, defects=FLAG_DEFECT)
    port_key = finding_key(PORT_FINDING)
    run = synthetic_run(tmp_path / "run", case, {FLAG_KEY: SAME_FLAG, port_key: REAL})
    labels_now = {"defect": FLAG_DEFECT, "nit": FLAG_NIT, "replaced": FLAG_REPLACED}
    states = list(itertools.product(labels_now, (None, "flag", "none")))
    scored = (
        "evaluation.json",
        "cases.json",
        "matches.json",
        "undecided.json",
        "dataset.json",
        "replay.md",
    )

    def rescore_into(name: str, source: Path, state: tuple[str, str | None]) -> Path:
        relabeled = case.model_copy(update={"labeled_defects": labels_now[state[0]]})
        rescore_run(
            [relabeled],
            source,
            tmp_path / name,
            THRESHOLDS,
            scoring=EVIDENCE_V2,
            decisions=None if state[1] is None else decide(case, state[1]),
        )
        return tmp_path / name

    def coverage_without_origin(directory: Path) -> object:
        coverage = read_json(directory / "coverage.json")
        assert isinstance(coverage, dict)
        coverage.pop("rescored_from")
        return coverage

    once = {
        state: rescore_into(f"once-{n}", run, state) for n, state in enumerate(states)
    }
    for n, state in enumerate(states):
        again = rescore_into(f"again-{n}", run, state)
        for name in (*scored, "coverage.json", "baseline.json"):
            assert (again / name).read_bytes() == (once[state] / name).read_bytes(), (
                state,
                name,
            )
    for (m, earlier), (n, state) in itertools.product(enumerate(states), repeat=2):
        chained = rescore_into(f"chained-{m}-{n}", once[earlier], state)
        for name in scored:
            assert (chained / name).read_text(encoding="utf-8") == (
                once[state] / name
            ).read_text(encoding="utf-8"), (earlier, state, name)
        assert coverage_without_origin(chained) == coverage_without_origin(
            once[state]
        ), (earlier, state)


# The small domain of the next test: two labels, each a defect, a nit, a skip,
# deleted, or replaced by a new defect no finding reports; the flag finding
# lies off every label with flag's wording, the port finding on port's line
# with its wording; each finding may carry a decision and a verdict.
LABEL_STATES = ("defect", "nit", "skip", "deleted", "replaced")
DECISION_CHOICES = (None, "port", "flag", "none")
VERDICT_CHOICES = (None, "same port", "same flag", "real", "not")
PORT_KEY = finding_key(PORT_FINDING)


def labels_in(states: dict[str, str]) -> list[ReplayDefect]:
    built = []
    for defect_id, line, note in (("port", 5, PORT_NOTE), ("flag", 12, FLAG_NOTE)):
        state = states[defect_id]
        if state == "replaced":
            built.append(
                ReplayDefect(
                    defect_id=f"{defect_id}-new",
                    rule_id="DOCS_MATCH_CODE",
                    file_path=GUIDE,
                    line_start=line + 30,
                    line_end=line + 30,
                    note=OTHER_NOTE,
                    replaces=[defect_id],
                )
            )
        elif state != "deleted":
            built.append(
                ReplayDefect(
                    defect_id=defect_id,
                    rule_id="DOCS_MATCH_CODE",
                    file_path=GUIDE,
                    line_start=line,
                    line_end=line,
                    kind=state,  # type: ignore[arg-type]
                    note=note,
                )
            )
        else:
            pass
    return built


def verdict_of(choice: str) -> Judgement:
    if choice.startswith("same "):
        return Judgement(verdict="same_defect", defect_id=choice[5:], reason=choice)
    elif choice == "real":
        return Judgement(verdict="real_defect", reason=choice)
    else:
        return Judgement(verdict="not_a_defect", reason=choice)


def expected_scores(
    states: dict[str, str],
    decisions: dict[str, str],
    verdicts: dict[str, str],
    order: list[str],
) -> tuple[object, ...]:
    """What the confirmed rules give on the small domain, worked out from the states alone."""

    def problem(label: str) -> str | None:
        if states[label] in ("defect", "nit"):
            return None
        elif states[label] == "skip":
            return f"label {label} is now skip"
        elif states[label] == "replaced":
            return f"label {label} was replaced by {label}-new"
        else:
            return f"label {label} is not in the case"

    every_defect = {label for label, state in states.items() if state == "defect"} | {
        f"{label}-new" for label, state in states.items() if state == "replaced"
    }
    outcome: dict[str, str] = {}
    claims: dict[str, tuple[float, str]] = {}
    for key in (FLAG_KEY, PORT_KEY):
        decision = decisions.get(key)
        if decision is None and key == PORT_KEY and states["port"] == "defect":
            claims[key] = (1.0, "port")
        elif decision is None and key == PORT_KEY and states["port"] == "nit":
            outcome[key] = "neutral"
        elif decision is None:
            pass
        elif decision == "none":
            outcome[key] = "false_positive"
        elif problem(decision) is not None:
            outcome[key] = "stale"
        elif states[decision] == "nit":
            outcome[key] = "neutral"
        else:
            claims[key] = (2.0, decision)
    matched: set[str] = set()
    # A person's decision outweighs the wording, and equal claims go by finding id.
    for key in sorted(claims, key=lambda k: (-claims[k][0], k)):
        outcome[key] = "repeat" if claims[key][1] in matched else "caught"
        matched.add(claims[key][1])
    missed = every_defect - matched
    outcome.setdefault(FLAG_KEY, "undecided" if "flag" in missed else "false_positive")
    outcome.setdefault(PORT_KEY, "false_positive")
    extra = [k for k in order if outcome[k] in ("false_positive", "undecided", "stale")]
    caught = set(matched)
    judged_false_positives = 0
    for key in extra:
        choice = None if key in decisions else verdicts.get(key)
        label = choice[5:] if choice and choice.startswith("same ") else None
        if label is not None and states[label] == "defect":
            caught.add(label)
        elif (label is not None and states[label] == "nit") or choice == "real":
            pass
        else:
            judged_false_positives += 1
    entries = []
    for key in order:
        choice, decision = verdicts.get(key), decisions.get(key)
        label = choice[5:] if choice and choice.startswith("same ") else None
        if choice is None:
            continue
        elif outcome[key] == "stale" and decision is not None:
            entries.append(
                (key, "suspended_by_decision", STALE.format(problem(decision)))
            )
        elif decision is not None:
            named = "no label" if decision == "none" else decision
            entries.append(
                (
                    key,
                    "suspended_by_decision",
                    f"a person decided the finding reports {named}; that decision scores it",
                )
            )
        elif key in extra and label is not None and problem(label) is not None:
            entries.append((key, "target_invalid", problem(label)))
        else:
            pass
    return (
        (len(matched), len(extra), len(missed)),
        sum(outcome[k] in ("undecided", "stale") for k in order),
        (len(caught), judged_false_positives, len(every_defect - caught)),
        entries,
        [
            (k, decisions[k], problem(decisions[k]))
            for k in order
            if outcome[k] == "stale"
        ],
    )


def test_a_person_outranks_the_judge_on_every_small_case() -> None:
    """Every combination of label state, decisions and verdicts on two findings, in both report orders, against the rules worked out independently.

    Human authority: a decided finding scores as decided, whatever its verdict. No resurrection: a stale decision keeps its finding a false positive in both figures. No label counts twice. The report order changes no figure.
    """
    checked = 0
    for port_state, flag_state in itertools.product(LABEL_STATES, repeat=2):
        states = {"port": port_state, "flag": flag_state}
        case = make_case("a" * 40, "b" * 40, defects=labels_in(states))
        for flag_decision, port_decision in itertools.product(
            DECISION_CHOICES, repeat=2
        ):
            decisions = {
                key: decision
                for key, decision in (
                    (FLAG_KEY, flag_decision),
                    (PORT_KEY, port_decision),
                )
                if decision is not None
            }
            results = {
                tuple(finding_key(f) for f in order): score_report(
                    case,
                    complete_report(case, list(order)),
                    EVIDENCE_V2,
                    decisions=decisions,
                )
                for order in (
                    (FLAG_FINDING, PORT_FINDING),
                    (PORT_FINDING, FLAG_FINDING),
                )
            }
            for flag_verdict, port_verdict in itertools.product(
                VERDICT_CHOICES, repeat=2
            ):
                verdicts = {
                    key: choice
                    for key, choice in (
                        (FLAG_KEY, flag_verdict),
                        (PORT_KEY, port_verdict),
                    )
                    if choice is not None
                }
                seen = []
                for order, result in results.items():
                    result.judgements = {k: verdict_of(c) for k, c in verdicts.items()}
                    judged_sample = result.judged_sample()
                    strict = evaluate_samples([result.sample], THRESHOLDS)
                    judged = evaluate_samples([judged_sample], THRESHOLDS)
                    actual = (
                        figures(strict.model_dump()),
                        len(result.undecided),
                        figures(judged.model_dump()),
                        [
                            (e["finding_id"], e["reason_code"], e["stale_reason"])
                            for e in result.stale_judgements()
                        ],
                        [
                            (e["finding_id"], e["decision"], e["stale_reason"])
                            for e in result.stale_match_decisions()
                        ],
                    )
                    context = (states, decisions, verdicts, order)
                    assert actual == expected_scores(
                        states, decisions, verdicts, list(order)
                    ), context
                    # No label is credited twice, by the matching or by a verdict.
                    credited = [
                        d.defect_id
                        for d in judged_sample.predicted_defects
                        if not d.defect_id.startswith("unlabeled-")
                    ]
                    assert len(credited) == len(set(credited)), context
                    # A verdict on a decided finding changes nothing.
                    result.judgements = {
                        k: verdict_of(c)
                        for k, c in verdicts.items()
                        if k not in decisions
                    }
                    without = evaluate_samples([result.judged_sample()], THRESHOLDS)
                    assert figures(without.model_dump()) == actual[2], context
                    seen.append((actual[0], actual[1], actual[2], sorted(actual[3])))
                    checked += 1
                # The report order is not part of the contract.
                assert seen[0] == seen[1], (states, decisions, verdicts)
    assert (
        checked
        == len(LABEL_STATES) ** 2
        * len(DECISION_CHOICES) ** 2
        * len(VERDICT_CHOICES) ** 2
        * 2
    )


def test_replay_md_names_set_aside_verdicts_and_stale_decisions(
    tmp_path: Path,
) -> None:
    """replay.md used to count a verdict on a finding a person had decided as held for review, and said nothing of the person's stale decision."""
    case = make_case("a" * 40, "b" * 40, defects=AT_DECISION)
    run = synthetic_run(tmp_path / "run", case, {FLAG_KEY: REAL})

    rescore_run(
        [case.model_copy(update={"labeled_defects": FLAG_DEFECT})],
        run,
        tmp_path / "out",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decide(case, "flag-old"),
    )

    text = (tmp_path / "out/replay.md").read_text(encoding="utf-8")
    assert (
        f"- Stale decision: guide {FLAG_KEY}: flag-old, label flag-old is not in the case"
        in text
    )
    assert (
        f"- Verdict set aside: guide {FLAG_KEY}: "
        + STALE.format("label flag-old is not in the case")
        in text
    )
    assert "0 findings the judge called real unlabeled defects are held" in text
    assert "1 verdicts are set aside because a person decided their findings" in text


def test_a_replay_records_dirty_reviewer_files_and_a_rescore_keeps_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "scripts.docs_review.replay.reviewer_dirty_files",
        lambda repository=None: ["scripts/docs_review/memory.md"],
    )
    case, run = saved_run(tmp_path)

    rescore(case, run, tmp_path / "rescored")

    for directory in (run, tmp_path / "rescored"):
        record = read_json(directory / "baseline.json")
        assert isinstance(record, dict)
        assert record["reviewer_files_dirty"] is True
        assert record["reviewer_dirty_files"] == ["scripts/docs_review/memory.md"]


def test_a_run_that_could_not_tell_its_reviewer_state_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside a git checkout the state is unknown: no key, exactly as older runs.
    monkeypatch.setattr(
        "scripts.docs_review.replay.reviewer_dirty_files", lambda repository=None: None
    )
    case, run = saved_run(tmp_path)

    rescore(case, run, tmp_path / "rescored")

    for directory in (run, tmp_path / "rescored"):
        record = read_json(directory / "baseline.json")
        assert isinstance(record, dict)
        assert "reviewer_files_dirty" not in record
        assert "reviewer_dirty_files" not in record


def test_reviewer_dirty_files_names_only_uncommitted_reviewer_files(
    tmp_path: Path,
) -> None:
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }

    def git(*arguments: str) -> None:
        subprocess.run(
            ["git", "-C", str(tmp_path / "repo"), *arguments],
            check=True,
            capture_output=True,
            env=environment,
        )

    directory = tmp_path / "repo/scripts/docs_review"
    directory.mkdir(parents=True)
    git("init", "-q")
    for name in ("memory.md", "agent.py", "notes.md"):
        (directory / name).write_text("one", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    (tmp_path / "outside").mkdir()

    clean = reviewer_dirty_files(directory)
    (directory / "memory.md").write_text("two", encoding="utf-8")
    # Not a reviewer file: an edit there does not change what the reviewer does.
    (directory / "notes.md").write_text("two", encoding="utf-8")
    dirty = reviewer_dirty_files(directory)

    assert clean == []
    assert dirty == ["scripts/docs_review/memory.md"]
    assert reviewer_dirty_files(tmp_path / "outside") is None


# rescore never writes over a question file in its output directory that holds an answer.

UNLIKE_PORT = "Something on the port line that reads unlike the port label."
UNLIKE_FLAG = "Something on the flag line that reads unlike the flag label."
QUESTIONS = "undecided.json"


def asking_run(root: Path, broken: bool = False) -> tuple[Path, Path]:
    """A cases file and a saved run with two findings that each wait for a person; broken adds a later case whose saved report cannot be read."""
    case = make_case("a" * 40, "b" * 40, defects=labels(port="defect", flag="defect"))
    run = synthetic_run(
        root / "run", case, findings=[claimed(5, UNLIKE_PORT), claimed(12, UNLIKE_FLAG)]
    )
    cases = [case]
    if broken:
        other = case.model_copy(update={"sample_id": "guide-2"})
        cases.append(other)
        (run / other.sample_id).mkdir()
        (run / other.sample_id / "report.json").write_text("{", encoding="utf-8")
        rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
        rows.append({**rows[0], "sample_id": other.sample_id})
        (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    else:
        pass
    cases_file = root / "cases.json"
    cases_file.write_text(
        json.dumps([c.model_dump(mode="json") for c in cases]), encoding="utf-8"
    )
    return cases_file, run


def rescore_into(cases_file: Path, run: Path, output: Path, *decisions: Path) -> int:
    arguments = [
        "rescore",
        "--cases",
        str(cases_file),
        "--run",
        str(run),
        "--scoring",
        "evidence-v2",
        "--output-directory",
        str(output),
    ]
    for path in decisions:
        arguments += ["--match-decisions", str(path)]
    return main(arguments)


def files_in(directory: Path) -> dict[str, bytes]:
    """Every file under directory, by its relative path, with its bytes."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def answered(questions: list[dict[str, object]], count: int) -> list[object]:
    """The questions with the first count of them answered none."""
    return [
        {**q, "decision": "none", "decided_by": "annotator-a"} if i < count else q
        for i, q in enumerate(questions)
    ]


def holds_answers(output: Path) -> str:
    return (
        f"{output / QUESTIONS} holds answers, or cannot be read as questions, and "
        "rescore would write over it; give it with --match-decisions and another "
        f"--output-directory, or move it out of {output} first\n"
    )


ANSWERED_FILES = {
    "partially answered": lambda q: json.dumps(answered(q, 1), indent=2).encode(),
    "fully answered": lambda q: json.dumps(answered(q, 2), indent=2).encode(),
    "with a byte order mark": lambda q: b"\xef\xbb\xbf"
    + json.dumps(answered(q, 1)).encode(),
    "malformed": lambda q: b'[{"decision": "none"',
    "not utf-8": lambda q: b'[{"decision": "n\xffne"}]',
    "not a list": lambda q: json.dumps(answered(q, 2)[0]).encode(),
    "not a list of questions": lambda q: json.dumps(["none"]).encode(),
}


@pytest.mark.parametrize("content", list(ANSWERED_FILES), ids=list(ANSWERED_FILES))
def test_rescore_keeps_a_question_file_that_holds_an_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    """rescore used to write fresh questions over an undecided.json in its output directory that a person had answered, or begun to answer, where rescore wrote it, so the answers were lost without a word."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    questions = json.loads((out / QUESTIONS).read_text(encoding="utf-8"))
    assert [q["ambiguity"] for q in questions] == ["lines_only", "lines_only"]
    (out / QUESTIONS).write_bytes(ANSWERED_FILES[content](questions))
    before = files_in(out)
    capsys.readouterr()

    assert rescore_into(cases_file, run, out) == 1

    assert capsys.readouterr().err == holds_answers(out)
    assert files_in(out) == before


@pytest.mark.parametrize(
    ("command", "name", "overwrite"),
    [
        ("rescore", QUESTIONS, "write over it"),
        ("views", "model_only_undecided.json", "write over it or remove it"),
    ],
)
def test_a_question_file_that_cannot_be_read_is_kept(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    name: str,
    overwrite: str,
) -> None:
    """A question file that cannot be read at all, here a directory where the file should be, used to stop rescore and views with a bare system error; both now say why they keep it, as for a file that holds answers."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    (out / name).mkdir(parents=True)
    (out / name / "answers.txt").write_text("none", encoding="utf-8")
    before = files_in(out)

    exit_code = main(
        [
            command,
            "--cases",
            str(cases_file),
            "--run",
            str(run),
            "--scoring",
            "evidence-v2",
            "--output-directory",
            str(out),
        ]
    )

    assert exit_code == 1
    assert capsys.readouterr().err == (
        f"{out / name} holds answers, or cannot be read as questions, and "
        f"{command} would {overwrite}; give it with --match-decisions and another "
        f"--output-directory, or move it out of {out} first\n"
    )
    assert files_in(out) == before


def test_rescore_scores_again_where_nobody_answered_the_questions(
    tmp_path: Path,
) -> None:
    """Questions nobody answered may be written over: rescoring into the same directory again gives the same output, also over an empty file and over one written before questions had a decision field."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    first = files_in(out)
    questions = json.loads(first[QUESTIONS])
    older = [
        {
            key: value
            for key, value in q.items()
            if key not in ("decision", "decided_by", "note")
        }
        for q in questions
    ]

    for content in (first[QUESTIONS], b"[]", json.dumps(older).encode()):
        (out / QUESTIONS).write_bytes(content)
        assert rescore_into(cases_file, run, out) == 0
        assert files_in(out) == first


@pytest.mark.parametrize("is_answered", [True, False], ids=["answered", "unanswered"])
@pytest.mark.parametrize(
    "spelling",
    [
        "as written",
        "relative",
        "with a dot",
        "through a subdirectory",
        "second of two",
        "output directory with a dot",
    ],
)
def test_rescore_never_writes_over_a_question_file_it_is_given(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    is_answered: bool,
    spelling: str,
) -> None:
    """rescore used to read an undecided.json it was given from its own output directory and then write over it, so the decisions match_decisions_sha256 records were no longer in any file; the file is refused wherever it comes among the decision files and however its path is spelled."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    questions = json.loads((out / QUESTIONS).read_text(encoding="utf-8"))
    (out / QUESTIONS).write_text(
        json.dumps(answered(questions, 2 if is_answered else 0)), encoding="utf-8"
    )
    other = tmp_path / "other.json"
    other.write_text("[]", encoding="utf-8")
    (out / "sub").mkdir()
    monkeypatch.chdir(out)
    output, decisions = {
        "as written": (out, [out / QUESTIONS]),
        "relative": (out, [Path(QUESTIONS)]),
        "with a dot": (out, [out / "." / QUESTIONS]),
        "through a subdirectory": (out, [out / "sub" / ".." / QUESTIONS]),
        "second of two": (out, [other, out / QUESTIONS]),
        "output directory with a dot": (Path("."), [out / QUESTIONS]),
    }[spelling]
    before = files_in(out)
    capsys.readouterr()

    assert rescore_into(cases_file, run, output, *decisions) == 1

    assert (
        f"{output / QUESTIONS} is given with --match-decisions, and rescore would "
        "write over it; move the answered file out of"
    ) in capsys.readouterr().err
    assert files_in(out) == before


@pytest.mark.parametrize("spelling", ["in another letter case", "through a hard link"])
def test_rescore_refuses_another_name_for_the_question_file_it_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], spelling: str
) -> None:
    """A name for the undecided.json rescore writes that differs from the output directory's, in another letter case where the file system ignores case, or a hard link elsewhere, is the same file and is refused as such; where the file system tells case apart the other spelling names no file and is refused as missing."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    questions = json.loads((out / QUESTIONS).read_text(encoding="utf-8"))
    (out / QUESTIONS).write_text(json.dumps(answered(questions, 2)), encoding="utf-8")
    if spelling == "through a hard link":
        other = tmp_path / "answers.json"
        os.link(out / QUESTIONS, other)
    else:
        other = tmp_path / out.name.upper() / QUESTIONS.upper()
    before = files_in(out)
    capsys.readouterr()

    assert rescore_into(cases_file, run, out, other) == 1

    error = capsys.readouterr().err
    if other.is_file():
        assert (
            f"{out / QUESTIONS} is given with --match-decisions, and rescore would "
            "write over it"
        ) in error
    else:
        assert f"{other} is given with --match-decisions but is not a file" in error
    assert files_in(out) == before


def test_the_advice_rescore_gives_for_an_answered_question_file_works(
    tmp_path: Path,
) -> None:
    """The answered file, moved out of the output directory and given from there, is scored into that directory and left as it was, and rescoring with it again works; another file of the same name is no reason to refuse."""
    cases_file, run = asking_run(tmp_path)
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    questions = json.loads((out / QUESTIONS).read_text(encoding="utf-8"))
    (out / QUESTIONS).write_text(json.dumps(answered(questions, 2)), encoding="utf-8")
    assert rescore_into(cases_file, run, out, out / QUESTIONS) == 1
    (tmp_path / "answers").mkdir()
    moved = (out / QUESTIONS).rename(tmp_path / "answers" / QUESTIONS)
    kept = moved.read_bytes()

    for _ in range(2):
        assert rescore_into(cases_file, run, out, moved) == 0
        assert json.loads((out / QUESTIONS).read_text(encoding="utf-8")) == []
        assert moved.read_bytes() == kept
    baseline = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["match_decisions_sha256"] is not None


def test_rescoring_a_run_into_its_own_directory_keeps_its_answers(
    tmp_path: Path,
) -> None:
    """Rescoring a run into its own directory used to write over the undecided.json a person had answered there, given or not."""
    cases_file, run = asking_run(tmp_path)
    assert rescore_into(cases_file, run, run) == 0
    assert rescore_into(cases_file, run, run) == 0
    questions = json.loads((run / QUESTIONS).read_text(encoding="utf-8"))
    (run / QUESTIONS).write_text(json.dumps(answered(questions, 1)), encoding="utf-8")
    before = files_in(run)

    assert rescore_into(cases_file, run, run) == 1
    assert rescore_into(cases_file, run, run, run / QUESTIONS) == 1

    assert files_in(run) == before


def test_rescore_checks_the_question_file_before_it_writes_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The question file is checked before rescore writes any output: with a case whose saved report cannot be read, an answered file in the output directory is refused for itself and nothing there changes, and an answered file given from elsewhere is left as it was when the scoring fails."""
    cases_file, run = asking_run(tmp_path / "good")
    out = tmp_path / "out"
    assert rescore_into(cases_file, run, out) == 0
    questions = json.loads((out / QUESTIONS).read_text(encoding="utf-8"))
    (out / QUESTIONS).write_text(json.dumps(answered(questions, 2)), encoding="utf-8")
    # rescore would write this case's report again before it reaches the broken one.
    (out / "guide" / "report.md").write_text("kept", encoding="utf-8")
    broken_cases, broken_run = asking_run(tmp_path / "broken", broken=True)
    before = files_in(out)
    capsys.readouterr()

    assert rescore_into(broken_cases, broken_run, out) == 1
    assert capsys.readouterr().err == holds_answers(out)
    assert files_in(out) == before

    moved = (out / QUESTIONS).rename(tmp_path / "answers.json")
    kept = moved.read_bytes()
    assert rescore_into(broken_cases, broken_run, out, moved) == 1
    assert "Invalid JSON" in capsys.readouterr().err
    assert moved.read_bytes() == kept


def test_replay_keeps_a_question_file_that_holds_an_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """replay, run into its output directory again, used to write fresh questions over an undecided.json a person had answered there, so the answers were lost without a word; questions nobody answered are still written over."""
    cases_file, run = asking_run(tmp_path / "asked")
    assert rescore_into(cases_file, run, tmp_path / "asked" / "out") == 0
    questions = json.loads(
        (tmp_path / "asked" / "out" / QUESTIONS).read_text(encoding="utf-8")
    )
    base, head = guide_repository(tmp_path / "repo")
    replayed_cases = tmp_path / "replayed.json"
    replayed_cases.write_text(
        json.dumps([make_case(base, head).model_dump(mode="json")]), encoding="utf-8"
    )
    out = tmp_path / "out"
    arguments = [
        "replay",
        "--repository",
        str(tmp_path / "repo"),
        "--cases",
        str(replayed_cases),
        "--ledger",
        str(tmp_path / "ledger"),
        "--output-directory",
        str(out),
        "--precision-minimum",
        "0.5",
        "--recall-minimum",
        "0.5",
    ]
    assert main(arguments) == 0
    (out / QUESTIONS).write_text(json.dumps(questions), encoding="utf-8")
    assert main(arguments) == 0
    assert json.loads((out / QUESTIONS).read_text(encoding="utf-8")) == []
    (out / QUESTIONS).write_text(json.dumps(answered(questions, 1)), encoding="utf-8")
    before = files_in(out)
    capsys.readouterr()

    assert main(arguments) == 1

    assert capsys.readouterr().err == (
        f"{out / QUESTIONS} holds answers, or cannot be read as questions, and "
        "replay would write over it; give another --output-directory, or move it "
        f"out of {out} first\n"
    )
    assert files_in(out) == before


@pytest.mark.parametrize(
    ("field", "typed"),
    [("note", "the port line moved"), ("decided_by", "annotator-a")],
)
@pytest.mark.parametrize(
    ("command", "name", "overwrite"),
    [
        ("rescore", QUESTIONS, "write over it"),
        ("views", "model_only_undecided.json", "write over it or remove it"),
    ],
)
def test_a_question_file_with_only_a_note_or_a_name_is_kept(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    typed: str,
    command: str,
    name: str,
    overwrite: str,
) -> None:
    """A question file where a person had typed only a note, or only their name, before deciding used to count as unanswered, so rescore wrote over it and views wrote over it or removed it."""
    cases_file, run = asking_run(tmp_path)
    assert rescore_into(cases_file, run, tmp_path / "asked") == 0
    questions = json.loads((tmp_path / "asked" / QUESTIONS).read_text(encoding="utf-8"))
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_text(
        json.dumps([{**questions[0], field: typed}, *questions[1:]], indent=2),
        encoding="utf-8",
    )
    before = files_in(out)
    capsys.readouterr()

    exit_code = main(
        [
            command,
            "--cases",
            str(cases_file),
            "--run",
            str(run),
            "--scoring",
            "evidence-v2",
            "--output-directory",
            str(out),
        ]
    )

    assert exit_code == 1
    assert capsys.readouterr().err == (
        f"{out / name} holds answers, or cannot be read as questions, and "
        f"{command} would {overwrite}; give it with --match-decisions and another "
        f"--output-directory, or move it out of {out} first\n"
    )
    assert files_in(out) == before


@pytest.mark.parametrize(
    "now",
    [
        pytest.param(FLAG_DEFECT, id="label deleted"),
        pytest.param(
            [*FLAG_DEFECT, FLAG_OLD.model_copy(update={"kind": "skip"})],
            id="label now skip",
        ),
        pytest.param(
            [
                *FLAG_DEFECT,
                flag_label("flag-new", note=OTHER_NOTE, replaces=["flag-old"]),
            ],
            id="label replaced",
        ),
    ],
)
def test_a_rescore_of_a_rescore_keeps_every_verdict_on_a_stale_decision(
    tmp_path: Path, now: list[ReplayDefect]
) -> None:
    """Every kind of saved verdict on a finding whose person's decision went stale stays on record and set aside through a rescore of a rescore, which scores as the first rescore does: the person's stale decision never lets the verdict score again."""
    case = make_case("a" * 40, "b" * 40, defects=AT_DECISION)
    relabeled = case.model_copy(update={"labeled_defects": now})
    for name, verdict in VERDICTS.items():
        run = synthetic_run(tmp_path / name / "run", case, {FLAG_KEY: verdict})
        once, twice = tmp_path / name / "once", tmp_path / name / "twice"
        for source, out in ((run, once), (once, twice)):
            rescore_run(
                [relabeled],
                source,
                out,
                THRESHOLDS,
                scoring=EVIDENCE_V2,
                decisions=decide(case, "flag-old"),
            )

        for file in ("evaluation.json", "cases.json", "matches.json", "undecided.json"):
            assert (twice / file).read_bytes() == (once / file).read_bytes(), (
                name,
                file,
            )
        coverage = [read_json(out / "coverage.json") for out in (once, twice)]
        for entry in coverage:
            assert isinstance(entry, dict)
            entry.pop("rescored_from")
        assert coverage[0] == coverage[1], name
        rows = read_json(twice / "cases.json")
        evaluation = read_json(twice / "evaluation.json")
        assert isinstance(rows, list) and isinstance(evaluation, dict)
        assert rows[0]["judgements"] == {FLAG_KEY: verdict}, name
        assert figures(evaluation["judged"]["total"]) == figures(
            evaluation["total"]
        ), name
        assert [
            (e["finding_id"], e["reason_code"])
            for e in coverage[1]["stale_judgements"]  # type: ignore[index]
        ] == [(FLAG_KEY, "suspended_by_decision")], name
