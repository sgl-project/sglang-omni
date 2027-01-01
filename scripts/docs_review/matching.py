# SPDX-License-Identifier: Apache-2.0
"""Labels of a replay case, and the rules that decide which label a finding reports.

Two scoring protocols exist. lines-v1 credits any finding on a label's lines and is kept so that published figures can be reproduced. evidence-v2 also asks whether the finding and the label describe the same problem, gives each label to one finding at most, and leaves what it cannot tell to a person.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from scripts.docs_review.evaluate import EvaluationDefect
from scripts.docs_review.models import Finding

DefectKind = Literal["defect", "nit", "skip", "unadjudicated"]
LabelOrigin = Literal[
    "human_review",
    "automated_review",
    "review_reply",
    "adjudicated_finding",
    "regression_probe",
    "control_verification",
    "integrity_review",
]
ANY_RULE = "ANY"


class AnchorRange(BaseModel):
    """Another place where the same defect is visible."""

    file_path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    source: str = ""

    @model_validator(mode="after")
    def check_line_order(self) -> AnchorRange:
        if self.line_end < self.line_start:
            raise ValueError("line_end must not precede line_start")
        else:
            return self

    def overlaps(self, finding: Finding) -> bool:
        return (
            finding.file_path == self.file_path
            and finding.line_start <= self.line_end
            and finding.line_end >= self.line_start
        )


class ReplayDefect(BaseModel):
    """A human review comment, anchored to lines of one file.

    rule_id names the rule a matching finding should cite; None
    accepts a finding under any rule on the same lines. kind is what
    the adjudication decided the comment was. additional_anchors are
    other places where the same defect shows: a finding on any of them
    catches this label, and the label still counts once. origin says
    where the label came from. replaces names the retired ids of labels
    whose meaning changed into this one; a decision or verdict naming
    one of them is stale and never credits this label.
    """

    defect_id: str = Field(min_length=1, pattern=r"\S")
    rule_id: str | None = None
    file_path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    accepted_rule_ids: list[str] = Field(default_factory=list)
    kind: DefectKind = "defect"
    note: str = ""
    source: str = ""
    additional_anchors: list[AnchorRange] = Field(default_factory=list)
    origin: LabelOrigin | None = None
    replaces: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def omit_unset_extensions(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Labels without anchors, origin or replaced ids serialize as they did in v1."""
        data: dict[str, object] = handler(self)
        if not data.get("additional_anchors"):
            data.pop("additional_anchors", None)
        else:
            pass
        if data.get("origin") is None:
            data.pop("origin", None)
        else:
            pass
        if not data.get("replaces"):
            data.pop("replaces", None)
        else:
            pass
        return data

    @model_validator(mode="after")
    def check_line_order(self) -> ReplayDefect:
        if self.line_end < self.line_start:
            raise ValueError("line_end must not precede line_start")
        else:
            return self

    @model_validator(mode="after")
    def check_replaced_ids(self) -> ReplayDefect:
        if self.defect_id in self.replaces:
            raise ValueError(f"label {self.defect_id} cannot replace itself")
        elif any(not retired.strip() for retired in self.replaces):
            raise ValueError(f"label {self.defect_id} replaces a blank id")
        else:
            return self

    def accepts(self, finding: Finding, require_rule: bool = False) -> bool:
        """A finding on this label's file and lines.

        By default the rule is not required: labelers disagree on which rule
        a defect falls under more often than reviewers miss the defect, so
        requiring it measures the taxonomy rather than the review. Rule
        agreement is reported separately; require_rule restores the
        stricter match.
        """
        on_lines = (
            finding.file_path == self.file_path
            and finding.line_start <= self.line_end
            and finding.line_end >= self.line_start
        ) or any(anchor.overlaps(finding) for anchor in self.additional_anchors)
        if require_rule and not self.rule_agrees(finding):
            return False
        else:
            return on_lines

    def rule_agrees(self, finding: Finding) -> bool:
        return self.rule_id is None or finding.rule_id in {
            self.rule_id,
            *self.accepted_rule_ids,
        }

    def labeled(self) -> EvaluationDefect:
        return EvaluationDefect(
            defect_id=self.defect_id,
            rule_id=self.rule_id or ANY_RULE,
            file_path=self.file_path,
        )


ScoringProtocol = Literal["lines-v1", "evidence-v2"]
LINES_V1: ScoringProtocol = "lines-v1"
EVIDENCE_V2: ScoringProtocol = "evidence-v2"
MatchOutcome = Literal[
    "caught", "repeat", "neutral", "false_positive", "undecided", "ignored"
]
MatchBasis = Literal["lines", "wording", "person", "none"]
# Why a person has to look: the finding may report more than one label, shares only the lines of a label, describes a missed defect from other lines, or a person's decision names a label that is no longer a defect or nit of the case (deleted, now skip, or replaced by a new label); in the questions views writes for model_only, also a judge's verdict that names such a label.
Ambiguity = Literal[
    "duplicate_conflict",
    "several_labels",
    "lines_only",
    "wording_only",
    "stale_decision",
    "stale_judgement",
]
NO_LABEL = "none"
# note (onedaydayy): chosen on the dev split of v1.2 only. Below it nearly every pair that merely shared lines was found; raising it sends more clear matches to a person, lowering it credits unrelated findings.
MINIMUM_WORDING_OVERLAP = 0.30
MINIMUM_SHARED_WORDS = 2

# Words that say nothing about which problem a text describes.
COMMON_WORDS = frozenset(
    """
    a about above across add added adds after again all also an and another any are as at base be because been before being below but by can cannot case commit convention could defect did do does doc docs each every existing file files finding first for from had has have head how if in into is it its label labeled last later line lines made make makes many may might more most must new no nor not of off old on one only or other over own page per pr pull reader readers repository request reviewer same say says section sentence should since so some state stated states still than that the their them then there these they this those through to two under until up use used user users uses using via was were what when where whether which while who why will with without would
    """.split()
)
PATH_PATTERN = re.compile(
    r"\b(?:[\w.-]+/[\w./-]+|[\w-]+\.(?:md|rst|py|yaml|toml))(?::[\d-]+)?"
)
WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
# apply-findings and earlier relabelings put these around the description of the problem.
LABEL_BOILERPLATE_PATTERN = re.compile(
    r"^Reviewer finding[^:]*:|\[label from[^\]]*\]|\(This dataset first labeled[^)]*\)"
)
WORD_ENDINGS = ("ings", "ing", "edly", "ed", "ies", "es", "s")


class MatchCandidate(BaseModel):
    """A label a finding may report, with the evidence for it."""

    defect_id: str
    kind: DefectKind
    on_label_lines: bool
    wording_overlap: float
    rule_agrees: bool


class MatchRecord(BaseModel):
    """What became of one finding, and why, so that every figure can be traced."""

    finding_id: str
    rule_id: str
    file_path: str
    line_start: int
    line_end: int
    outcome: MatchOutcome
    basis: MatchBasis
    defect_id: str | None = None
    ambiguity: Ambiguity | None = None
    candidates: list[MatchCandidate] = Field(default_factory=list)
    # A person's decision that names a label the case no longer scores, and why; the finding is asked again.
    stale_decision: str | None = None
    stale_reason: str | None = None

    @model_serializer(mode="wrap")
    def omit_unset_staleness(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Records without a stale decision serialize as they did before."""
        data: dict[str, object] = handler(self)
        for name in ("stale_decision", "stale_reason"):
            if data.get(name) is None:
                data.pop(name, None)
            else:
                pass
        return data


class MatchQuestion(BaseModel):
    """One finding the rules cannot place, for a person to decide.

    decision is the id of the label the finding reports, or none when it reports none of them; blank means not decided yet. stale_decision is an earlier decision that names a label the case no longer scores, with stale_reason saying what became of it; a stale_judgement question has no such decision, and stale_reason says what became of the label the judge's verdict names.
    """

    sample_id: str
    head_commit_sha: str
    finding_id: str
    rule_id: str
    file_path: str
    line_start: int
    line_end: int
    quote: str
    claim: str
    ambiguity: Ambiguity
    labels: list[ReplayDefect]
    decision: str = ""
    decided_by: str = ""
    note: str = ""
    stale_decision: str = ""
    stale_reason: str = ""

    @model_serializer(mode="wrap")
    def omit_unset_staleness(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Questions without a stale decision serialize as they did before."""
        data: dict[str, object] = handler(self)
        for name in ("stale_decision", "stale_reason"):
            if not data.get(name):
                data.pop(name, None)
            else:
                pass
        return data


@dataclass(kw_only=True)
class CaseMatch:
    """The outcome of every finding of one case.

    An undecided finding is also in extra: until a person decides, it earns no credit. The if_credited counts say how the case would score if every undecided finding went the reviewer's way, each one to a missed label its question shows.
    """

    matched: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    extra: list[Finding] = field(default_factory=list)
    neutral: list[Finding] = field(default_factory=list)
    ignored: list[Finding] = field(default_factory=list)
    undecided: list[Finding] = field(default_factory=list)
    rule_agreed: list[str] = field(default_factory=list)
    matched_if_credited_count: int = 0
    extra_if_credited_count: int = 0
    records: list[MatchRecord] = field(default_factory=list)


def finding_key(finding: Finding) -> str:
    raw = f"{finding.file_path}:{finding.line_start}-{finding.line_end}:{finding.rule_id}:{finding.claim}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def content_words(text: str) -> set[str]:
    """The words that can tell two problems apart; an identifier also counts as its parts."""
    words: set[str] = set()
    for identifier in WORD_PATTERN.findall(PATH_PATTERN.sub(" ", text)):
        lowered = identifier.lower()
        for word in {lowered, *re.split(r"[._-]", lowered)}:
            is_informative = len(word) > 2 or any(letter.isdigit() for letter in word)
            if not is_informative or word in COMMON_WORDS:
                continue
            else:
                pass
            for ending in WORD_ENDINGS:
                if word.endswith(ending) and len(word) - len(ending) >= 4:
                    word = word[: -len(ending)]
                    break
                else:
                    pass
            words.add(word)
    return words


def wording_overlap(finding: Finding, label: ReplayDefect) -> float:
    """How much of the shorter description, claim or label note, the other one shares."""
    claim_words = content_words(finding.claim)
    note_words = content_words(LABEL_BOILERPLATE_PATTERN.sub(" ", label.note))
    shared_count = len(claim_words & note_words)
    if shared_count < MINIMUM_SHARED_WORDS:
        return 0.0
    else:
        return shared_count / min(len(claim_words), len(note_words))


def match_record(
    finding: Finding,
    outcome: MatchOutcome,
    basis: MatchBasis,
    defect_id: str | None = None,
    candidates: list[MatchCandidate] | None = None,
) -> MatchRecord:
    return MatchRecord(
        finding_id=finding_key(finding),
        rule_id=finding.rule_id,
        file_path=finding.file_path,
        line_start=finding.line_start,
        line_end=finding.line_end,
        outcome=outcome,
        basis=basis,
        defect_id=defect_id,
        candidates=candidates or [],
    )


def match_by_lines(
    labels: list[ReplayDefect],
    findings: list[Finding],
    ignored_rule_ids: list[str],
    require_rule: bool = False,
) -> CaseMatch:
    """lines-v1: a finding catches the first defect label it shares a line with.

    Do not change this; the published v1 to v1.2 figures come from it.
    """
    defects = [label for label in labels if label.kind == "defect"]
    nits = [label for label in labels if label.kind == "nit"]
    result = CaseMatch()
    for finding in findings:
        if finding.rule_id in ignored_rule_ids:
            result.ignored.append(finding)
            result.records.append(match_record(finding, "ignored", "none"))
            continue
        else:
            pass
        accepting = [
            defect for defect in defects if defect.accepts(finding, require_rule)
        ]
        if accepting:
            defect_id = accepting[0].defect_id
            if defect_id in result.matched:
                outcome: MatchOutcome = "repeat"
            else:
                outcome = "caught"
                result.matched.append(defect_id)
            result.records.append(match_record(finding, outcome, "lines", defect_id))
        elif any(nit.accepts(finding, require_rule) for nit in nits):
            result.neutral.append(finding)
            result.records.append(match_record(finding, "neutral", "lines"))
        else:
            result.extra.append(finding)
            result.records.append(match_record(finding, "false_positive", "none"))
    result.missed = [d.defect_id for d in defects if d.defect_id not in result.matched]
    result.rule_agreed = [
        defect.defect_id
        for defect in defects
        if defect.defect_id in result.matched
        and any(defect.accepts(f) and defect.rule_agrees(f) for f in findings)
    ]
    result.matched_if_credited_count = len(result.matched)
    result.extra_if_credited_count = len(result.extra)
    return result


def match_by_evidence(
    labels: list[ReplayDefect],
    findings: list[Finding],
    ignored_rule_ids: list[str],
    decisions: dict[str, str] | None = None,
) -> CaseMatch:
    """evidence-v2: a finding can report a label when it is on one of its anchors and describes the same problem.

    Those pairs go through a maximum one-to-one matching. A finding that fits several defects, or that only shares the lines or only the wording of a label, is undecided until a person places it. decisions maps a finding id to a label id or none, and overrides the rule.

    A decision that names a label the case no longer scores (deleted, now skip, or replaced by a new label) is stale: the finding is undecided again, earns no credit and is not matched to another label by the rule, not even to the label that replaced it, and its record keeps the old decision and the reason, so that a person decides it again. Its credited count may still give it a label that replaced the stale one, which its question shows. A label downgraded to a nit is still scored, so a decision naming it keeps the finding neutral.
    """
    decided = decisions or {}
    kind_of_any_label = {label.defect_id: label.kind for label in labels}
    replaced_by = label_replacements(labels)
    stale_by_finding: dict[str, tuple[str, str]] = {}
    scored = sorted(
        (label for label in labels if label.kind in ("defect", "nit")),
        key=lambda label: label.defect_id,
    )
    kind_by_id = {label.defect_id: label.kind for label in scored}
    result = CaseMatch()
    records: dict[str, MatchRecord] = {}
    candidates_by_finding: dict[str, list[MatchCandidate]] = {}
    # How strongly each finding reports each defect; a person's decision outweighs any wording.
    weights: dict[str, dict[str, float]] = {}
    nit_by_finding: dict[str, str] = {}
    open_findings: list[Finding] = []
    for finding in findings:
        finding_id = finding_key(finding)
        if finding.rule_id in ignored_rule_ids:
            result.ignored.append(finding)
            records[finding_id] = match_record(finding, "ignored", "none")
            continue
        else:
            open_findings.append(finding)
        candidates = [
            MatchCandidate(
                defect_id=label.defect_id,
                kind=label.kind,
                on_label_lines=label.accepts(finding),
                wording_overlap=round(wording_overlap(finding, label), 3),
                rule_agrees=label.rule_agrees(finding),
            )
            for label in scored
        ]
        candidates_by_finding[finding_id] = [
            c
            for c in candidates
            if c.on_label_lines
            or (c.kind == "defect" and c.wording_overlap >= MINIMUM_WORDING_OVERLAP)
        ]
        decision = decided.get(finding_id)
        reason = (
            None
            if decision is None
            else stale_reason(decision, kind_of_any_label, replaced_by)
        )
        if decision is None:
            same_problem = {
                c.defect_id: c.wording_overlap
                for c in candidates
                if c.on_label_lines and c.wording_overlap >= MINIMUM_WORDING_OVERLAP
            }
        elif reason is not None:
            stale_by_finding[finding_id] = (decision, reason)
            same_problem = {}
        elif decision == NO_LABEL:
            same_problem = {}
        else:
            same_problem = {decision: 2.0}
        defect_weights = {
            defect_id: weight
            for defect_id, weight in same_problem.items()
            if kind_by_id[defect_id] == "defect"
        }
        nit_weights = {
            defect_id: weight
            for defect_id, weight in same_problem.items()
            if kind_by_id[defect_id] == "nit"
        }
        if nit_weights and not defect_weights:
            nit_by_finding[finding_id] = max(nit_weights, key=lambda i: nit_weights[i])
        elif nit_weights and max(nit_weights.values()) > max(defect_weights.values()):
            # The wording fits a nit better than the defect on the same lines, so crediting the defect would be a guess.
            pass
        elif len(defect_weights) == 1:
            weights[finding_id] = defect_weights
        else:
            # It fits no defect, or several different ones, and then crediting either would be a guess.
            pass

    defect_by_finding = maximum_matching(weights)
    result.matched = [
        label.defect_id
        for label in scored
        if label.defect_id in defect_by_finding.values()
    ]
    result.missed = [
        label.defect_id
        for label in scored
        if label.kind == "defect" and label.defect_id not in result.matched
    ]
    missed_by_finding: dict[str, dict[str, float]] = {}
    for finding in open_findings:
        finding_id = finding_key(finding)
        candidates = candidates_by_finding[finding_id]
        is_stale = finding_id in stale_by_finding
        basis: MatchBasis = (
            "person" if finding_id in decided and not is_stale else "wording"
        )
        missed_candidates = {
            c.defect_id: c.wording_overlap
            for c in candidates
            if c.defect_id in result.missed
        }
        # A second report of a caught defect is a repeat, unless it also lies on a defect nobody caught: then it may be that one.
        is_repeat = finding_id in weights and (
            finding_id in decided
            or not any(
                c.on_label_lines and c.defect_id in result.missed for c in candidates
            )
        )
        defect_id: str | None = None
        if is_stale:
            outcome: MatchOutcome = "undecided"
            basis = "none"
            result.extra.append(finding)
            result.undecided.append(finding)
            # Its question also shows the labels that replaced the stale decision's label, and a person may place it on one of them.
            replacing = replaced_by.get(stale_by_finding[finding_id][0], [])
            missed_by_finding[finding_id] = {
                **{
                    label_id: 0.0 for label_id in replacing if label_id in result.missed
                },
                **missed_candidates,
            }
        elif finding_id in defect_by_finding:
            defect_id = defect_by_finding[finding_id]
            outcome = "caught"
            if any(c.defect_id == defect_id and c.rule_agrees for c in candidates):
                result.rule_agreed.append(defect_id)
            else:
                pass
        elif is_repeat:
            defect_id = max(
                weights[finding_id], key=lambda i: (weights[finding_id][i], i)
            )
            outcome = "repeat"
        elif finding_id in nit_by_finding:
            defect_id = nit_by_finding[finding_id]
            outcome = "neutral"
            result.neutral.append(finding)
        elif decided.get(finding_id) != NO_LABEL and (
            missed_candidates or any(c.on_label_lines for c in candidates)
        ):
            outcome, basis = "undecided", "none"
            result.extra.append(finding)
            result.undecided.append(finding)
            missed_by_finding[finding_id] = missed_candidates
        else:
            outcome = "false_positive"
            basis = "person" if finding_id in decided else "none"
            result.extra.append(finding)
        records[finding_id] = match_record(
            finding, outcome, basis, defect_id, candidates
        )
        if is_stale:
            old_decision, why_stale = stale_by_finding[finding_id]
            records[finding_id].ambiguity = "stale_decision"
            records[finding_id].stale_decision = old_decision
            records[finding_id].stale_reason = why_stale
        elif outcome == "undecided":
            if any(
                c.on_label_lines and c.wording_overlap >= MINIMUM_WORDING_OVERLAP
                for c in candidates
            ):
                records[finding_id].ambiguity = "several_labels"
            elif any(c.on_label_lines for c in candidates):
                records[finding_id].ambiguity = "lines_only"
            else:
                records[finding_id].ambiguity = "wording_only"
        else:
            pass
    result.matched_if_credited_count = len(result.matched) + len(
        maximum_matching(missed_by_finding)
    )
    result.extra_if_credited_count = len(result.extra) - len(result.undecided)
    result.records = [records[finding_key(finding)] for finding in findings]
    return result


def maximum_matching(weights: dict[str, dict[str, float]]) -> dict[str, str]:
    """The most finding-to-label pairs that use every finding and every label at most once.

    Augmenting paths over a fixed order, strongest first and then by id, so the order of the input cannot change the result.
    """
    finding_by_label: dict[str, str] = {}

    def assign(finding_id: str, tried: set[str]) -> bool:
        of_finding = weights[finding_id]
        for defect_id in sorted(of_finding, key=lambda i: (-of_finding[i], i)):
            if defect_id in tried:
                continue
            else:
                tried.add(defect_id)
            holder = finding_by_label.get(defect_id)
            if holder is None or assign(holder, tried):
                finding_by_label[defect_id] = finding_id
                return True
            else:
                pass
        return False

    for finding_id in sorted(
        weights, key=lambda i: (-max(weights[i].values(), default=0.0), i)
    ):
        assign(finding_id, set())
    return {finding_id: label for label, finding_id in finding_by_label.items()}


def load_match_decisions(paths: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    """A person's decisions from filled-in undecided.json files, by sample id and head commit."""
    decisions: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for path in paths:
        # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
        raw: object = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a JSON list")
        else:
            questions = [MatchQuestion.model_validate(entry) for entry in raw]
        for question in questions:
            if not question.decision:
                continue
            elif not question.decided_by.strip():
                raise ValueError(
                    f"{path}: {question.sample_id} {question.finding_id} has a "
                    "decision but no decided_by"
                )
            else:
                pass
            by_finding = decisions[(question.sample_id, question.head_commit_sha)]
            earlier = by_finding.setdefault(question.finding_id, question.decision)
            if earlier != question.decision:
                raise ValueError(
                    f"{question.sample_id} {question.finding_id} is decided twice: "
                    f"{earlier} and {question.decision}"
                )
            else:
                pass
    return decisions


class ReplacedDecision(BaseModel):
    """A stale decision that a later decision replaced, kept so the change can be traced."""

    sample_id: str
    head_commit_sha: str
    finding_id: str
    old_decision: str
    old_decided_by: str
    old_decided_in: str
    new_decision: str
    new_decided_by: str
    new_decided_in: str
    reason: str


def label_replacements(labels: list[ReplayDefect]) -> dict[str, list[str]]:
    """Each retired label id, with the ids of the labels that replace it."""
    replaced_by: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        for retired in label.replaces:
            replaced_by[retired].append(label.defect_id)
    return {retired: sorted(set(ids)) for retired, ids in replaced_by.items()}


def label_problem(
    label_id: str,
    kinds: dict[str, DefectKind],
    replaced_by: dict[str, list[str]] | None = None,
) -> str | None:
    """Why a label id names no defect or nit of the case, or None when it names one.

    The label was deleted, is now skip (or another kind that is not scored), or was retired for a label that replaces it. A downgrade to nit keeps the label scored.
    """
    replacements = (replaced_by or {}).get(label_id)
    if kinds.get(label_id) in ("defect", "nit"):
        return None
    elif label_id in kinds:
        return f"label {label_id} is now {kinds[label_id]}"
    elif replacements:
        return f"label {label_id} was replaced by {', '.join(replacements)}"
    else:
        return f"label {label_id} is not in the case"


def stale_reason(
    decision: str,
    kinds: dict[str, DefectKind],
    replaced_by: dict[str, list[str]] | None = None,
) -> str | None:
    """Why a decision no longer counts, or None when it names a scored label or none.

    The same rule as match_by_evidence: a label that was deleted, replaced, or whose kind is no longer defect or nit, is not scored. A downgrade to nit keeps the label scored, so it does not make a decision stale.
    """
    if decision == NO_LABEL:
        return None
    else:
        return label_problem(decision, kinds, replaced_by)


def resolve_match_decisions(
    paths: list[Path],
    label_kinds: dict[tuple[str, str], dict[str, DefectKind]],
    replacements_by_case: dict[tuple[str, str], dict[str, list[str]]] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, str]], list[ReplacedDecision]]:
    """load_match_decisions, where a later decision may replace a confirmed stale one.

    Files are read in the order given. A finding decided twice keeps the later decision only when the earlier one is stale against the current labels (it names a label that was deleted, is now skip, or was replaced) and the later one names a label the case scores, or none. Every replacement is returned so the caller can record it; replacements_by_case (retired label ids and the labels that replace them, by case) lets its reason name the new label. Anything else that decides a finding twice is refused: two decisions that are both still valid, a later decision that names a label the case does not score, or a case whose labels are not given, so staleness cannot be confirmed.
    """
    decisions: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    origin: dict[tuple[str, str, str], tuple[str, str]] = {}
    replaced: list[ReplacedDecision] = []
    for path in paths:
        # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
        raw: object = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list):
            raise ValueError(f"{path}: expected a JSON list")
        else:
            questions = [MatchQuestion.model_validate(entry) for entry in raw]
        for question in questions:
            if not question.decision:
                continue
            elif not question.decided_by.strip():
                raise ValueError(
                    f"{path}: {question.sample_id} {question.finding_id} has a "
                    "decision but no decided_by"
                )
            else:
                pass
            case_key = (question.sample_id, question.head_commit_sha)
            key = (*case_key, question.finding_id)
            by_finding = decisions[case_key]
            earlier = by_finding.get(question.finding_id)
            if earlier is None:
                by_finding[question.finding_id] = question.decision
                origin[key] = (question.decided_by, str(path))
                continue
            elif earlier == question.decision:
                continue
            else:
                pass
            twice = (
                f"{question.sample_id} {question.finding_id} is decided twice: "
                f"{earlier} and {question.decision}"
            )
            kinds = label_kinds.get(case_key)
            replaced_by = (replacements_by_case or {}).get(case_key)
            if kinds is None:
                raise ValueError(
                    f"{twice}; the case is not among the cases given, so neither "
                    "decision can be confirmed stale"
                )
            else:
                old_reason = stale_reason(earlier, kinds, replaced_by)
                new_reason = stale_reason(question.decision, kinds, replaced_by)
            if old_reason is not None and new_reason is None:
                old_by, old_in = origin[key]
                replaced.append(
                    ReplacedDecision(
                        sample_id=question.sample_id,
                        head_commit_sha=question.head_commit_sha,
                        finding_id=question.finding_id,
                        old_decision=earlier,
                        old_decided_by=old_by,
                        old_decided_in=old_in,
                        new_decision=question.decision,
                        new_decided_by=question.decided_by,
                        new_decided_in=str(path),
                        reason=f"the earlier decision is stale: {old_reason}",
                    )
                )
                by_finding[question.finding_id] = question.decision
                origin[key] = (question.decided_by, str(path))
            elif old_reason is None and new_reason is None:
                raise ValueError(
                    f"{twice}; both still name a label the case scores (or none), so "
                    "one of them has to be removed"
                )
            elif old_reason is None:
                raise ValueError(
                    f"{twice}; the later decision is stale ({new_reason}) while the "
                    "earlier one is not; give the older file first, or remove the "
                    "stale decision"
                )
            else:
                raise ValueError(
                    f"{twice}; both are stale ({old_reason}; {new_reason}), so "
                    "neither can replace the other"
                )
    return decisions, replaced
