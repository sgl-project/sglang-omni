# SPDX-License-Identifier: Apache-2.0
"""What becomes of a retired label id as the labels that replace it change in turn."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import EVIDENCE_V2, ReplayDefect
from scripts.docs_review.mine import merge_cases
from scripts.docs_review.replay import ReplayCase, rescore_run
from tests.unit_test.scripts.test_docs_review_replay import make_case
from tests.unit_test.scripts.test_docs_review_rescore import (
    FLAG_KEY,
    OTHER_NOTE,
    PORT_ONLY,
    flag_label,
    synthetic_run,
)

THRESHOLDS = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)
THIRD_NOTE = "The third wording of the flag label after a second change of meaning."
# The case as first labeled: the flag finding reports label a.
FIRST = make_case("a" * 40, "b" * 40, defects=[*PORT_ONLY, flag_label("a")])
VERDICT_ON_A = {"verdict": "same_defect", "defect_id": "a", "reason": "same as a"}


def relabeled(labels: list[ReplayDefect]) -> ReplayCase:
    """FIRST with these labels, checked as loading the case file checks it."""
    return ReplayCase.model_validate(
        {
            **FIRST.model_dump(mode="json"),
            "labeled_defects": [label.model_dump(mode="json") for label in labels],
        }
    )


def scored_on(
    tmp_path: Path, case: ReplayCase
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """A saved person's decision naming a, and on its own a saved verdict naming a: the flag finding's record under each, and the judged figures and stale verdicts of the second."""
    run = synthetic_run(tmp_path / "run", FIRST, judgements={FLAG_KEY: VERDICT_ON_A})
    decided = rescore_run(
        [case],
        run,
        tmp_path / "decided",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions={(FIRST.sample_id, FIRST.head_commit_sha): {FLAG_KEY: "a"}},
    )
    judged = rescore_run(
        [case], run, tmp_path / "judged", THRESHOLDS, scoring=EVIDENCE_V2
    )
    [record] = [r for r in decided.results[0].match_records if r.finding_id == FLAG_KEY]
    coverage = json.loads(
        (tmp_path / "decided" / "coverage.json").read_text(encoding="utf-8")
    )
    judged_coverage = json.loads(
        (tmp_path / "judged" / "coverage.json").read_text(encoding="utf-8")
    )
    assert judged.judged_evaluation is not None
    return (
        {
            "outcome": record.outcome,
            "stale": [e["stale_reason"] for e in coverage["stale_match_decisions"]],
        },
        {
            "caught": judged.judged_evaluation.true_positive_count,
            "stale": [
                (e["reason_code"], e["stale_reason"])
                for e in judged_coverage["stale_judgements"]
            ],
        },
        {"mined_again": mined_again(case)},
    )


def mined_again(case: ReplayCase) -> bool:
    """Whether mining the pull request again brings the comment labeled a back into the case."""
    [merged] = merge_cases([case], [FIRST])
    return "a" in {label.defect_id for label in merged.labeled_defects}


@pytest.mark.parametrize(
    ("labels", "replaced_by"),
    [
        pytest.param(
            [*PORT_ONLY, flag_label("b", note=OTHER_NOTE, replaces=["a"])],
            "b",
            id="a replaced by b",
        ),
        pytest.param(
            [*PORT_ONLY, flag_label("c", note=THIRD_NOTE, replaces=["a", "b"])],
            "c",
            id="b replaced by c, which lists a and b",
        ),
        pytest.param(
            [
                *PORT_ONLY,
                flag_label("c", kind="skip", note=THIRD_NOTE, replaces=["a", "b"]),
            ],
            "c",
            id="c changed to skip",
        ),
        pytest.param(
            [*PORT_ONLY, flag_label("c", note=THIRD_NOTE, replaces=["a", "x"])],
            "c",
            id="a and another label merged into c",
        ),
        pytest.param(
            [
                *PORT_ONLY,
                flag_label("b1", note=OTHER_NOTE, replaces=["a"]),
                flag_label("b2", note=THIRD_NOTE, replaces=["a"]),
            ],
            "b1, b2",
            id="a split into b1 and b2",
        ),
    ],
)
def test_a_retired_id_stays_retired_while_a_label_of_the_case_names_it(
    tmp_path: Path, labels: list[ReplayDefect], replaced_by: str
) -> None:
    """While a label of the case lists a under replaces, also a label now skip: a decision and a verdict naming a are stale and name what replaced it, no credit passes to the new labels, mining leaves the old comment out, and the case refuses a label with the old id."""
    case = relabeled(labels)
    gone = f"label a was replaced by {replaced_by}"

    decision, verdict, mining = scored_on(tmp_path, case)

    assert "a" in case.retired_label_ids
    assert decision == {"outcome": "undecided", "stale": [gone]}
    assert verdict == {"caught": 1, "stale": [("target_invalid", gone)]}
    assert mining == {"mined_again": False}
    with pytest.raises(ValueError, match="are replaced by another label"):
        relabeled([*labels, flag_label("a")])


def test_known_limitation_deleting_the_replacing_label_frees_the_retired_id(
    tmp_path: Path,
) -> None:
    """Documents a known limitation, not the wanted behaviour: a retired id is recorded only by the labels that replace it.

    After a, then b, was replaced by c, deleting c leaves nothing that says a was retired. The decision and the verdict naming a are still stale, but mining brings the comment labeled a back under its old id, and then the old decision and the old verdict score it again with no person deciding. Closing this needs a record of retired ids that outlives the labels.
    """
    deleted = relabeled([*PORT_ONLY])

    decision, verdict, mining = scored_on(tmp_path / "deleted", deleted)

    assert deleted.retired_label_ids == set()
    assert decision == {"outcome": "undecided", "stale": ["label a is not in the case"]}
    assert verdict == {
        "caught": 1,
        "stale": [("target_invalid", "label a is not in the case")],
    }
    assert mining == {"mined_again": True}
    [mined] = merge_cases([deleted], [FIRST])
    decision, verdict, _ = scored_on(tmp_path / "mined", mined)
    assert decision == {"outcome": "caught", "stale": []}
    assert verdict == {"caught": 2, "stale": []}


def test_known_limitation_a_replacing_label_must_list_every_id_its_predecessor_retired(
    tmp_path: Path,
) -> None:
    """Documents a known limitation, not the wanted behaviour: when c replaces b but lists only b, nothing records that b had retired a, so a is free again and mining brings it back; the documented process has c list a and b."""
    forgetful = relabeled(
        [*PORT_ONLY, flag_label("c", note=THIRD_NOTE, replaces=["b"])]
    )

    decision, _, mining = scored_on(tmp_path, forgetful)

    assert forgetful.retired_label_ids == {"b"}
    assert decision == {"outcome": "undecided", "stale": ["label a is not in the case"]}
    assert mining == {"mined_again": True}
