# SPDX-License-Identifier: Apache-2.0
"""How findings are matched to labels: by place and by problem, one to one, in any order."""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import pytest

from scripts.docs_review.matching import (
    AnchorRange,
    CaseMatch,
    MatchQuestion,
    ReplayDefect,
    finding_key,
    load_match_decisions,
    match_by_evidence,
    match_by_lines,
    resolve_match_decisions,
    wording_overlap,
)
from scripts.docs_review.models import Finding

GUIDE = "docs/cookbook/guide.md"
PORT_NOTE = (
    "The launch command documents port 8000, but the server listens on port 8080."
)
FLAG_NOTE = "The --stage-arg flag does not exist in the command line parser."
PORT_CLAIM = "The guide documents port 8000 while the server actually listens on 8080."
FLAG_CLAIM = "No --stage-arg flag exists; the command line parser rejects it."
PLACEMENT_CLAIM = (
    "This recipe belongs in the cookbook, not in the platform installation guide."
)


def label(
    defect_id: str,
    note: str,
    line_start: int,
    line_end: int | None = None,
    kind: str = "defect",
    anchors: list[AnchorRange] | None = None,
) -> ReplayDefect:
    return ReplayDefect(
        defect_id=defect_id,
        rule_id="DOCS_MATCH_CODE",
        file_path=GUIDE,
        line_start=line_start,
        line_end=line_end or line_start,
        kind=kind,
        note=note,
        additional_anchors=anchors or [],
    )


def report(
    claim: str,
    line_start: int,
    line_end: int | None = None,
    rule_id: str = "DOCS_MATCH_CODE",
) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=GUIDE,
        line_start=line_start,
        line_end=line_end or line_start,
        quote="text",
        claim=claim,
        evidence_file_path=GUIDE,
        evidence_line_start=1,
        evidence_line_end=1,
        evidence_quote="text",
        impact="The reader cannot follow the step.",
        suggested_fix="Correct it.",
        change_relation="introduced",
        certainty="supported",
    )


def outcome_by_claim(match: CaseMatch, findings: list[Finding]) -> dict[str, str]:
    outcomes = {record.finding_id: record.outcome for record in match.records}
    return {finding.claim: outcomes[finding_key(finding)] for finding in findings}


def every_order(
    labels: list[ReplayDefect], findings: list[Finding]
) -> tuple[CaseMatch, dict[str, str]]:
    """Score every order of labels and findings, check they agree, and return the result."""
    results = [
        match_by_evidence(list(ordered_labels), list(ordered_findings), [])
        for ordered_labels in permutations(labels)
        for ordered_findings in permutations(findings)
    ]
    first = results[0]
    for result in results[1:]:
        assert sorted(result.matched) == sorted(first.matched)
        assert sorted(result.missed) == sorted(first.missed)
        assert len(result.extra) == len(first.extra)
        assert result.matched_if_credited_count == first.matched_if_credited_count
        assert result.extra_if_credited_count == first.extra_if_credited_count
        assert outcome_by_claim(result, findings) == outcome_by_claim(first, findings)
    return first, outcome_by_claim(first, findings)


def test_overlapping_defects_are_both_caught_in_every_order() -> None:
    wide = label("wide", PORT_NOTE, 3, 7)
    narrow = label("narrow", FLAG_NOTE, 6)

    match, outcomes = every_order(
        [wide, narrow], [report(PORT_CLAIM, 3), report(FLAG_CLAIM, 6)]
    )

    assert sorted(match.matched) == ["narrow", "wide"]
    assert match.missed == [] and match.extra == []
    assert set(outcomes.values()) == {"caught"}


def test_lines_v1_keeps_the_order_dependence_of_the_published_figures() -> None:
    wide = label("wide", PORT_NOTE, 3, 7)
    narrow = label("narrow", FLAG_NOTE, 6)
    findings = [report(PORT_CLAIM, 3), report(FLAG_CLAIM, 6)]

    assert match_by_lines([wide, narrow], findings, []).matched == ["wide"]
    assert match_by_lines([narrow, wide], findings, []).matched == ["wide", "narrow"]


def test_two_defects_on_one_line_are_matched_to_their_own_findings() -> None:
    labels = [label("port", PORT_NOTE, 5), label("flag", FLAG_NOTE, 5)]
    findings = [report(PORT_CLAIM, 5), report(FLAG_CLAIM, 5)]

    match, _ = every_order(labels, findings)

    assert sorted(match.matched) == ["flag", "port"]
    defect_by_finding = {r.finding_id: r.defect_id for r in match.records}
    assert defect_by_finding == {
        finding_key(findings[0]): "port",
        finding_key(findings[1]): "flag",
    }


def test_a_finding_that_fits_several_defects_is_marked_for_review() -> None:
    """Crediting one of them would be a guess, but the count it could reach is the maximum matching, not a greedy one."""
    both = "The launch command documents port 8000, but the server listens on port 8080; the --stage-arg flag does not exist."
    labels = [label("port", PORT_NOTE, 5), label("flag", FLAG_NOTE, 5)]
    findings = [report(both, 5), report(PORT_CLAIM, 5)]

    match, outcomes = every_order(labels, findings)

    assert match.matched == ["port"]
    assert outcomes == {both: "undecided", PORT_CLAIM: "caught"}
    assert match.matched_if_credited_count == 2
    assert {record.ambiguity for record in match.records} == {None, "several_labels"}

    decided = match_by_evidence(
        labels, findings, [], {finding_key(findings[0]): "flag"}
    )
    assert sorted(decided.matched) == ["flag", "port"] and decided.extra == []


def test_undecided_findings_are_matched_for_the_most_labels_they_can_reach() -> None:
    """One finding may be either label and the other only the first; a greedy count would stop at one."""
    labels = [label("a", "Wrong value.", 3, 7), label("b", "Wrong name.", 6)]

    match, outcomes = every_order(
        labels, [report(PLACEMENT_CLAIM, 6), report("The licence year is old.", 3)]
    )

    assert match.matched == [] and set(outcomes.values()) == {"undecided"}
    assert match.matched_if_credited_count == 2


def test_repeated_reports_of_one_defect_count_once_at_any_anchor() -> None:
    anchored = label(
        "port",
        PORT_NOTE,
        5,
        anchors=[AnchorRange(file_path=GUIDE, line_start=40, line_end=41)],
    )
    findings = [
        report(PORT_CLAIM, 5),
        report("Port 8000 is documented, the server listens on 8080.", 40),
        report("The server listens on port 8080 and not on the documented 8000.", 41),
    ]

    match, outcomes = every_order([anchored], findings)
    only_on_anchor = match_by_evidence([anchored], findings[1:2], [])

    assert match.matched == ["port"]
    assert match.extra == [] and match.undecided == []
    assert sorted(outcomes.values()) == ["caught", "repeat", "repeat"]
    assert only_on_anchor.matched == ["port"] and only_on_anchor.extra == []


def test_an_unrelated_finding_on_the_same_line_earns_nothing() -> None:
    match, outcomes = every_order(
        [label("port", PORT_NOTE, 5)], [report(PLACEMENT_CLAIM, 4, 6)]
    )

    assert match.matched == [] and match.missed == ["port"]
    assert outcomes == {PLACEMENT_CLAIM: "undecided"}
    assert len(match.extra) == 1
    assert (match.matched_if_credited_count, match.extra_if_credited_count) == (1, 0)


def test_the_labeled_rule_alone_does_not_make_a_match() -> None:
    finding = report(PLACEMENT_CLAIM, 5, rule_id="DOCS_MATCH_CODE")
    match = match_by_evidence([label("port", PORT_NOTE, 5)], [finding], [])

    assert match.matched == []
    (record,) = match.records
    assert record.candidates[0].rule_agrees and record.candidates[0].on_label_lines


def test_the_same_problem_on_other_lines_is_a_question_not_a_miss() -> None:
    match, outcomes = every_order(
        [label("port", PORT_NOTE, 5)], [report(PORT_CLAIM, 80)]
    )

    assert match.matched == []
    assert outcomes == {PORT_CLAIM: "undecided"}
    assert match.records[0].candidates[0].on_label_lines is False
    assert match.records[0].ambiguity == "wording_only"


def test_a_second_finding_may_be_the_defect_nobody_caught() -> None:
    """The label note is too vague to compare, so the second finding must not vanish as a repeat."""
    vague = label("vague", "Wrong parameter.", 5)
    second = "The documented port 8000 is wrong because the server listens on 8080 by default."

    match, outcomes = every_order(
        [label("port", PORT_NOTE, 5), vague], [report(PORT_CLAIM, 5), report(second, 5)]
    )

    assert match.matched == ["port"] and match.missed == ["vague"]
    assert sorted(outcomes.values()) == ["caught", "undecided"]
    assert match.matched_if_credited_count == 2


def test_an_unrelated_finding_on_a_nit_is_not_excused() -> None:
    nit = label(
        "style", "Prefers one sentence for the port 8000 remark.", 5, kind="nit"
    )

    related = match_by_evidence(
        [nit], [report("One sentence for the port 8000 remark reads better.", 5)], []
    )
    unrelated = match_by_evidence([nit], [report(PLACEMENT_CLAIM, 5)], [])

    assert len(related.neutral) == 1 and related.extra == []
    assert unrelated.neutral == [] and len(unrelated.undecided) == 1


def test_a_finding_that_fits_a_nit_better_does_not_catch_the_defect() -> None:
    nit = label("place", PLACEMENT_CLAIM, 5, kind="nit")
    defect = label(
        "guide",
        "The installation guide recipe documents port 8000 and the server listens on 8080.",
        5,
    )

    match, _ = every_order([defect, nit], [report(PLACEMENT_CLAIM, 5)])

    assert match.matched == []


def test_counts_add_up_for_hits_misses_and_false_positives() -> None:
    labels = [label("port", PORT_NOTE, 5), label("flag", FLAG_NOTE, 20)]
    findings = [report(PORT_CLAIM, 5), report("The licence year is out of date.", 60)]

    match, outcomes = every_order(labels, findings)

    assert match.matched == ["port"] and match.missed == ["flag"]
    assert [finding.line_start for finding in match.extra] == [60]
    assert outcomes["The licence year is out of date."] == "false_positive"
    assert match.undecided == []


def test_an_ignored_rule_neither_matches_nor_lends_its_rule() -> None:
    checklist = report(PORT_CLAIM, 5, rule_id="CONTRIBUTOR_CHECKLIST")
    caught = report(
        "Port 8000 is documented, the server listens on 8080.", 5, rule_id="OTHER"
    )

    match = match_by_evidence(
        [label("port", PORT_NOTE, 5)], [checklist, caught], ["CONTRIBUTOR_CHECKLIST"]
    )

    assert match.matched == ["port"] and match.ignored == [checklist]
    # Rule agreement belongs to the finding that was matched, not to any finding on the lines.
    assert match.rule_agreed == []


@pytest.mark.parametrize(
    ("decision", "matched", "false_positive_count"),
    [("port", ["port"], 0), ("none", [], 1)],
)
def test_a_person_decides_an_undecided_finding(
    decision: str, matched: list[str], false_positive_count: int
) -> None:
    finding = report(PLACEMENT_CLAIM, 5)

    match = match_by_evidence(
        [label("port", PORT_NOTE, 5)], [finding], [], {finding_key(finding): decision}
    )

    assert match.matched == matched
    assert len(match.extra) == false_positive_count
    assert match.undecided == []
    assert match.records[0].basis == "person"


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        ([label("port", PORT_NOTE, 5)], "label gone is not in the case"),
        (
            [label("port", PORT_NOTE, 5), label("gone", PORT_NOTE, 5, kind="skip")],
            "label gone is now skip",
        ),
    ],
    ids=["deleted or mistyped", "now skip"],
)
def test_a_decision_naming_a_label_the_case_no_longer_scores_is_asked_again(
    labels: list[ReplayDefect], reason: str
) -> None:
    finding = report(PLACEMENT_CLAIM, 5)

    match = match_by_evidence(labels, [finding], [], {finding_key(finding): "gone"})

    # Not credited, not matched to the port label by the rule, and asked again.
    assert match.matched == []
    assert match.undecided == [finding] and match.extra == [finding]
    record = match.records[0]
    assert (record.outcome, record.basis, record.ambiguity) == (
        "undecided",
        "none",
        "stale_decision",
    )
    assert (record.stale_decision, record.stale_reason) == ("gone", reason)


def replacing(defect_id: str, *retired: str, line: int = 5) -> ReplayDefect:
    """A label for the changed meaning, on the finding's lines and with its wording, so only the rule could credit it."""
    return label(defect_id, PLACEMENT_CLAIM, line).model_copy(
        update={"replaces": list(retired)}
    )


@pytest.mark.parametrize(
    ("labels", "decision", "reason"),
    [
        ([replacing("new", "old")], "old", "label old was replaced by new"),
        # a, then b, then c: the last label lists every id it retires.
        (
            [replacing("third", "first", "second")],
            "first",
            "label first was replaced by third",
        ),
        (
            [replacing("third", "first", "second")],
            "second",
            "label second was replaced by third",
        ),
        # One meaning split in two: both replacements are named.
        (
            [replacing("left", "old"), replacing("right", "old", line=6)],
            "old",
            "label old was replaced by left, right",
        ),
    ],
    ids=["replaced", "first of a chain", "second of a chain", "split in two"],
)
def test_a_decision_on_a_replaced_label_is_stale_and_names_the_replacement(
    labels: list[ReplayDefect], decision: str, reason: str
) -> None:
    """A decision naming a label retired for a new one used to say the label was not in the case, with no word of what replaced it."""
    finding = report(PLACEMENT_CLAIM, 5)

    match = match_by_evidence(labels, [finding], [], {finding_key(finding): decision})
    without_decision = match_by_evidence(labels, [finding], [])

    # The rule alone would credit the new label; the stale decision never does.
    assert without_decision.matched != []
    assert match.matched == []
    assert match.undecided == [finding] and match.extra == [finding]
    record = match.records[0]
    assert (record.outcome, record.ambiguity) == ("undecided", "stale_decision")
    assert (record.stale_decision, record.stale_reason) == (decision, reason)


def test_a_replacing_label_another_finding_caught_adds_no_credit() -> None:
    """The credited count offers a stale decision's finding the label that replaced the stale one only while nothing else caught it, so a caught label is never counted twice."""
    new = replacing("new", "old")
    stale = report(FLAG_CLAIM, 40)
    decided = {finding_key(stale): "old"}

    alone = match_by_evidence([new], [stale], [], decided)
    beside_a_catch = match_by_evidence(
        [new], [report(PLACEMENT_CLAIM, 5), stale], [], decided
    )

    assert (alone.matched, alone.matched_if_credited_count) == ([], 1)
    assert (beside_a_catch.matched, beside_a_catch.undecided) == (["new"], [stale])
    assert beside_a_catch.matched_if_credited_count == 1


def test_a_re_answered_decision_on_a_replaced_label_names_the_replacement(
    tmp_path: Path,
) -> None:
    """Replacing a decision on a retired label used to record only that the label was not in the case."""
    finding_id, files = stale_question_files(tmp_path)
    kinds = {("guide", "a" * 40): {"port": "defect"}}
    replacements = {("guide", "a" * 40): {"gone": ["port"]}}

    decisions, replaced = resolve_match_decisions(
        [files["gone"], files["port"]], kinds, replacements
    )

    assert decisions == {("guide", "a" * 40): {finding_id: "port"}}
    assert [r.reason for r in replaced] == [
        "the earlier decision is stale: label gone was replaced by port"
    ]
    # A decision naming the retired id still cannot replace a valid one.
    with pytest.raises(ValueError, match="the later decision is stale"):
        resolve_match_decisions([files["port"], files["gone"]], kinds, replacements)


def test_decisions_need_a_name_and_must_agree(tmp_path: Path) -> None:
    finding = report(PLACEMENT_CLAIM, 5)
    question = MatchQuestion(
        sample_id="guide",
        head_commit_sha="a" * 40,
        finding_id=finding_key(finding),
        rule_id=finding.rule_id,
        file_path=finding.file_path,
        line_start=5,
        line_end=5,
        quote=finding.quote,
        claim=finding.claim,
        ambiguity="lines_only",
        labels=[label("port", PORT_NOTE, 5)],
    )

    def write(name: str, **answer: str) -> Path:
        path = tmp_path / name
        path.write_text(
            json.dumps([question.model_copy(update=answer).model_dump(mode="json")]),
            encoding="utf-8",
        )
        return path

    blank = write("blank.json")
    unsigned = write("unsigned.json", decision="none")
    none = write("none.json", decision="none", decided_by="maintainer")
    port = write("port.json", decision="port", decided_by="maintainer")

    assert load_match_decisions([blank]) == {}
    assert load_match_decisions([none]) == {
        ("guide", "a" * 40): {finding_key(finding): "none"}
    }
    with pytest.raises(ValueError, match="no decided_by"):
        load_match_decisions([unsigned])
    with pytest.raises(ValueError, match="decided twice"):
        load_match_decisions([none, port])


def test_the_comparison_ignores_shared_paths_and_common_words() -> None:
    note = "docs/cookbook/guide.md:5 says the recipe needs a page in the repository."
    claim = "docs/cookbook/guide.md:5 says the licence is wrong in the repository."

    assert wording_overlap(report(claim, 5), label("a", note, 5)) == 0.0
    assert wording_overlap(report(claim, 5), label("a", "", 5)) == 0.0


def test_decisions_saved_with_a_byte_order_mark_are_read(tmp_path: Path) -> None:
    finding = report(PLACEMENT_CLAIM, 5)
    question = MatchQuestion(
        sample_id="guide",
        head_commit_sha="a" * 40,
        finding_id=finding_key(finding),
        rule_id=finding.rule_id,
        file_path=finding.file_path,
        line_start=5,
        line_end=5,
        quote=finding.quote,
        claim=finding.claim,
        ambiguity="lines_only",
        labels=[label("port", PORT_NOTE, 5)],
        decision="none",
        decided_by="maintainer",
    )
    path = tmp_path / "decided.json"
    # Notepad and Excel on Windows save UTF-8 with a byte order mark.
    path.write_text(
        json.dumps([question.model_dump(mode="json")]), encoding="utf-8-sig"
    )

    assert load_match_decisions([path]) == {
        ("guide", "a" * 40): {finding_key(finding): "none"}
    }


def stale_question_files(tmp_path: Path) -> tuple[str, dict[str, Path]]:
    """A finding decided in an old file and again in new ones, as after a re-adjudication."""
    finding = report(PLACEMENT_CLAIM, 5)
    question = MatchQuestion(
        sample_id="guide",
        head_commit_sha="a" * 40,
        finding_id=finding_key(finding),
        rule_id=finding.rule_id,
        file_path=finding.file_path,
        line_start=5,
        line_end=5,
        quote=finding.quote,
        claim=finding.claim,
        ambiguity="lines_only",
        labels=[label("port", PORT_NOTE, 5)],
    )
    files = {}
    for name, decision in (
        ("gone", "gone"),
        ("port", "port"),
        ("none", "none"),
        ("skipped", "skipped"),
        ("nit", "nit"),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                [
                    question.model_copy(
                        update={"decision": decision, "decided_by": f"by-{name}"}
                    ).model_dump(mode="json")
                ]
            ),
            encoding="utf-8",
        )
        files[name] = path
    return finding_key(finding), files


# The current labels of the case: "gone" was deleted, "skipped" is now skip,
# "nit" was downgraded to nit, "port" is still a defect.
CURRENT = {("guide", "a" * 40): {"port": "defect", "nit": "nit", "skipped": "skip"}}


def test_a_later_decision_replaces_a_confirmed_stale_one(tmp_path: Path) -> None:
    finding_id, files = stale_question_files(tmp_path)

    to_label, replaced_by_label = resolve_match_decisions(
        [files["gone"], files["port"]], CURRENT
    )
    to_none, replaced_by_none = resolve_match_decisions(
        [files["skipped"], files["none"]], CURRENT
    )

    assert to_label == {("guide", "a" * 40): {finding_id: "port"}}
    assert to_none == {("guide", "a" * 40): {finding_id: "none"}}
    [replacement] = replaced_by_label
    assert (
        replacement.old_decision,
        replacement.old_decided_by,
        replacement.old_decided_in,
        replacement.new_decision,
        replacement.new_decided_by,
        replacement.new_decided_in,
    ) == ("gone", "by-gone", str(files["gone"]), "port", "by-port", str(files["port"]))
    assert replacement.reason == (
        "the earlier decision is stale: label gone is not in the case"
    )
    assert replaced_by_none[0].reason == (
        "the earlier decision is stale: label skipped is now skip"
    )


@pytest.mark.parametrize(
    "order, message",
    [
        # Both still scored: a real conflict, never resolved by file order.
        (("port", "none"), "both still name a label the case scores"),
        # A downgrade to nit keeps the label scored, so the old decision is not stale.
        (("nit", "port"), "both still name a label the case scores"),
        # The new decision names a label the case does not score.
        (("gone", "skipped"), "both are stale"),
        # The stale decision comes last: it cannot replace a valid one.
        (("port", "gone"), "the later decision is stale"),
    ],
    ids=["both valid", "downgraded to nit", "new one invalid", "stale one last"],
)
def test_a_decision_is_replaced_only_when_the_earlier_one_is_stale(
    tmp_path: Path, order: tuple[str, str], message: str
) -> None:
    _, files = stale_question_files(tmp_path)

    with pytest.raises(ValueError, match=message):
        resolve_match_decisions([files[name] for name in order], CURRENT)


def test_without_the_cases_labels_staleness_cannot_be_confirmed(
    tmp_path: Path,
) -> None:
    _, files = stale_question_files(tmp_path)

    with pytest.raises(ValueError, match="neither decision can be confirmed stale"):
        resolve_match_decisions([files["gone"], files["port"]], {})
    # load_match_decisions knows no labels: two different decisions stay an error.
    with pytest.raises(ValueError, match="decided twice"):
        load_match_decisions([files["gone"], files["port"]])


def test_resolving_files_without_conflicts_equals_loading_them(tmp_path: Path) -> None:
    _, files = stale_question_files(tmp_path)

    resolved, replaced = resolve_match_decisions(
        [files["port"], files["port"]], CURRENT
    )

    assert replaced == []
    assert resolved == load_match_decisions([files["port"], files["port"]])
