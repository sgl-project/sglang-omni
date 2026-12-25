# SPDX-License-Identifier: Apache-2.0
"""A saved review may be scored again only against the input it reviewed."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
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


def synthetic_run(
    root: Path,
    case: ReplayCase,
    judgements: dict[str, dict[str, object]] | None = None,
) -> Path:
    """A saved run of one complete review of the port and flag findings, as replay writes it, with no repository or model."""
    report = Report(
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
        findings=[PORT_FINDING, FLAG_FINDING],
        check_results=[],
        author_confirmation="",
        usage_cost_cents=0,
        incomplete_reason="",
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
