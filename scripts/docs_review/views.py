# SPDX-License-Identifier: Apache-2.0
"""Score one saved run from several points of view, each with its own scope and denominators.

- legacy: every finding of the report, as the published v1 to v1.2 figures
  counted them, kept to reproduce them. It must equal rescore on the same
  labels and protocol.
- model_only: the findings of the model reviewer, on the technical labels:
  the reviewer itself, and the view of an ablation. A case with any
  finding of unknown source leaves this view as a whole, labels and
  findings, and is counted as excluded for that reason.
- audit_only: the findings of the deterministic audit (audit.py), on labels
  of the audit's own rules. Without such labels it reports counts only and
  marks every metric not computable.

There is no end-to-end view yet: one that merges the model's and the
audit's findings across sources and judges the whole report waits for final
audit labels.

A view never fills a metric it cannot support: a precision without any
scored finding, a recall without any labeled defect, or any audit metric
without audit labels is reported as not computable, with the reason.

Duplicate groups say which findings report one underlying issue. Only a group a person confirmed merges findings; a candidate group is listed and merges nothing. A member whose person's decision went stale is never merged away: it counts as a false positive until a person decides it again. An undecided member a group merges away is still asked about, so the case's credited counts keep what deciding it could give.

Every view reports, beside its figures, how many cases of the dataset it
declared, how many it scored and why it left the others out. The technical
views are also scored on their common effective sample, the cases scored in
every one of them (by sample id and head), so they can be compared on the
same cases. audit_only is scored on the declared audit sample instead.

Each case row carries the case's identity and labels and, per view, the counts the evaluation gate reads, and in model_only what still waits for a person (PENDING_KINDS), with the ids of those findings; the same findings are the questions of MODEL_ONLY_QUESTIONS, so what a person is asked for model_only is what the gate counts as waiting, and it holds every question rescore asks on the case and every verdict rescore lists as target_invalid there. left_out_reaches_view says whether answers to the questions about findings model_only leaves out could make rescore ask about one of its own; the gate lets those questions hold a verdict back only on a case some compared run marks so, where a finding id one run leaves out is one another run scores, or where a run's row has such a question and predates the field. run_configuration records what produced the figures, with the fingerprints of the dataset, labels, match decisions and confirmed duplicate groups, so the gate can refuse runs scored on other inputs.

audit_only scores a sampled case only when the run proves that the audit
ran on it: findings attributed to the audit (by a native field, the marker
or a re-run of the audit), or, with none, a re-run of the audit on the same
input that reproduced the empty result. An empty finding list alone proves
nothing. The model's own failure does not matter: the audit is
deterministic and its findings are in the report either way.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from scripts.docs_review.adjudicate import Judgement
from scripts.docs_review.audit_labels import AuditLabelSet, AuditMetric, score_audit
from scripts.docs_review.evaluate import (
    EvaluationReport,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    NO_LABEL,
    MatchQuestion,
    MatchRecord,
    ReplacedDecision,
    ScoringProtocol,
    finding_key,
    label_replacements,
)
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import (
    LINES_AND_RULE_MATCHING,
    SPLITS,
    TARGET_INVALID,
    CaseResult,
    ReplayCase,
    Split,
    dataset_version,
    match_decisions_fingerprint,
    match_question,
    matching_description,
    resolve_scoring_protocol,
    score_report,
)
from scripts.docs_review.sources import (
    CaseSources,
    FindingSource,
    FindingSourceRecord,
    SourceRecords,
    native_sources,
    sources_for_report,
)

ViewName = Literal["legacy", "model_only", "audit_only"]
VIEWS: tuple[ViewName, ...] = ("legacy", "model_only", "audit_only")
VIEWS_SCHEMA = "evaluation-views/1"
# Findings of these rules from the model are kept out of the technical views
# exactly as the case's ignored_rule_ids keeps them out of legacy, and are
# listed as pending scope: some may describe a documentation defect.
PROCESS_RULE_IDS = frozenset({"CONTRIBUTOR_CHECKLIST"})
NotComputable = Literal["not_computable"]
TECHNICAL_VIEWS: tuple[ViewName, ...] = ("legacy", "model_only")
# Execution evidence is independent of the model review.
AuditExecution = Literal[
    "executed_with_findings",
    "executed_without_findings",
    "not_executed",
    "failed",
    "unconfirmed",
]
# Why a case of the dataset is not scored, as counted per view.
NO_REPORT = "no report"
HEAD_MISMATCH = "head mismatch"
FRESH_REPLAY = "needs a fresh replay"
INPUT_UNVERIFIED = "input unverified"
INCOMPLETE_REVIEW = "incomplete review"
# A complete case model_only leaves out: a finding it cannot attribute could be
# the model's, so neither its labels nor its findings can be scored fairly.
UNKNOWN_SOURCE = "unknown source"
# What on a case of model_only still waits for a person, each finding under one kind: an undecided match the case scores, an undecided member a confirmed group merged away, a person's decision on a label deleted or now skip, one on a retired label (asked again with the labels that replaced it), a judge verdict on a label the case no longer scores that no person has decided over, a finding the rule credits here that the scoring of every finding leaves undecided, so that rescore asks about it, and, for a finding this view leaves out (the audit's, or the model's under a process rule), any question rescore asks about it and any such verdict on it. An answer to any of them can decide a finding here or take a label from one, so nothing rescore asks on the case is left out. Conflicting duplicate credits wait in either protocol. Otherwise lines-v1 has no undecided match, takes no decision, and a verdict changes only its judged figures, which the gate never reads.
PendingKind = Literal[
    "undecided",
    "merged_undecided",
    "stale_decision",
    "retired_label",
    "stale_judgement",
    "legacy_undecided",
    "audit_undecided",
    "audit_stale_judgement",
]
PENDING_KINDS: tuple[PendingKind, ...] = (
    "undecided",
    "merged_undecided",
    "stale_decision",
    "retired_label",
    "stale_judgement",
    "legacy_undecided",
    "audit_undecided",
    "audit_stale_judgement",
)
# The kinds of a question about a finding model_only leaves out: an answer to one moves its counts only through what it leaves to be asked next, so the gate lets it hold a verdict back only on a case some compared run marks as reached, where a left-out finding id is scored in another run, or where a run's row has such a question and predates the mark (see decide_gate).
LEFT_OUT_KINDS: tuple[PendingKind, ...] = ("audit_undecided", "audit_stale_judgement")
# The most sets of answers about left-out findings this implementation scores a case with; a case that would need more is taken as one they reach, so its questions keep waiting.
MAXIMUM_ANSWER_SETS = 4096
# Written beside views.json while anything waits: one question per waiting finding of model_only, as undecided.json asks them.
MODEL_ONLY_QUESTIONS = "model_only_undecided.json"


@dataclass(kw_only=True)
class AuditObservation:
    """What a run can say about the audit on one case of the dataset.

    missing is empty when the case can be scored in audit_only; otherwise it
    is the reason, its kind before any colon.
    """

    split: Split
    execution: AuditExecution | None = None
    fired_rules: set[str] = field(default_factory=set)
    policy_version: str = ""
    missing: str = ""


def audit_observation(
    split: Split,
    report: Report,
    sources: list[FindingSourceRecord],
    case_sources: CaseSources | None,
) -> AuditObservation:
    """Whether the run proves the audit ran on this case, and what it reported.

    Executed with findings: at least one finding is attributed to the audit
    and none is of unknown source. Executed without findings: no finding is
    the audit's and a re-run of the audit on the same input (input hash
    matched) reproduced that. An incomplete placeholder alone cannot locate the failure.
    An explicit audit failure is distinct from failure to verify a saved report.
    """
    unknown = sum(1 for r in sources if r.finding_source == "unknown")
    audit_rules = {
        r.rule_id for r in sources if r.finding_source == "deterministic_audit"
    }
    if unknown:
        return AuditObservation(
            split=split,
            execution="unconfirmed",
            missing=f"unknown source: {unknown} findings could not be attributed",
        )
    elif not report.policy_version or not report.review_input_sha256:
        return AuditObservation(
            split=split,
            execution="unconfirmed",
            missing="audit execution unconfirmed: missing policy or review input hash",
        )
    elif (
        case_sources is not None
        and case_sources.audit_rerun != "not_run"
        and (
            case_sources.audit_rerun != "matched"
            or case_sources.input_hash_check != "matched"
            or case_sources.policy_version != report.policy_version
        )
    ):
        return AuditObservation(
            split=split,
            execution="unconfirmed",
            missing=f"audit execution unconfirmed: verification {case_sources.audit_rerun}, input hash {case_sources.input_hash_check}",
        )
    elif audit_rules:
        return AuditObservation(
            split=split,
            execution="executed_with_findings",
            fired_rules=audit_rules,
            policy_version=report.policy_version,
        )
    elif case_sources is not None and case_sources.audit_rerun == "matched":
        return AuditObservation(
            split=split,
            execution="executed_without_findings",
            policy_version=report.policy_version,
        )
    else:
        verified = case_sources.audit_rerun if case_sources is not None else "not_run"
        return AuditObservation(
            split=split,
            execution="unconfirmed",
            missing="audit execution unconfirmed: no finding is the audit's and no "
            f"re-run of the audit on the same input confirms that (re-run: {verified})",
        )


class DuplicateGroup(BaseModel):
    """Findings of one case that may report one underlying issue."""

    group_id: str
    sample_id: str
    head_commit_sha: str
    finding_ids: list[str] = Field(min_length=2)
    status: Literal["confirmed", "candidate", "rejected"] = "candidate"
    decided_by: str = ""
    note: str = ""


class Metric(BaseModel):
    value: float | NotComputable
    reason: str = ""


class ViewFigures(BaseModel):
    """One view on one split; every count says what it was counted over."""

    view: ViewName
    split: Split | Literal["total"]
    case_count: int
    complete_case_count: int
    completion_rate: Metric
    true_positive_count: int | None
    false_positive_count: int | None
    false_negative_count: int | None
    precision: Metric
    recall: Metric
    f1: Metric
    false_positives_per_case: Metric
    scored_finding_count: int
    out_of_scope_finding_count: int
    pending_scope_finding_count: int
    unknown_source_finding_count: int
    undecided_finding_count: int
    merged_duplicate_count: int
    finding_count_by_source: dict[str, int]
    warnings: list[str] = Field(default_factory=list)
    # audit_only with audit labels: the sampling, coverage and per-rule detail.
    audit_detail: dict[str, object] | None = None
    # Declared: the dataset's cases of the split, or for audit_only with audit
    # labels the sampled cases. Effective: the cases this view's figures count.
    declared_case_count: int = 0
    effective_case_count: int = 0
    excluded_case_count: int = 0
    excluded_by_reason: dict[str, int] = Field(default_factory=dict)
    effective_coverage: Metric = Field(
        default_factory=lambda: Metric(value="not_computable", reason="not recorded")
    )
    # model_only: what still waits for a person on the effective cases, by kind.
    pending_adjudication: dict[PendingKind, int] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def omit_nothing_pending(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Figures with nothing waiting for a person serialize as they did before it was recorded."""
        data: dict[str, object] = handler(self)
        if not data.get("pending_adjudication"):
            data.pop("pending_adjudication", None)
        else:
            pass
        return data


class CommonSampleFigures(BaseModel):
    """The technical views on the cases every one of them scored, by sample id and head."""

    split: Split | Literal["total"]
    views: list[ViewName]
    declared_case_count: int
    common_case_count: int
    coverage: Metric
    figures: dict[str, dict[str, object]]
    warnings: list[str] = Field(default_factory=list)


class PendingQuestion(MatchQuestion):
    """The question about one finding that waits for a person in model_only, and why it waits; read as an undecided.json entry, answered it is a match decision."""

    pending_kind: PendingKind


class DuplicateQuestion(PendingQuestion):
    """The original match of one member of a group credited with different defects."""

    group: DuplicateGroup
    match: MatchRecord
    finding_source: Literal["model_reviewer"] = "model_reviewer"
    previous_decision: str | None
    judgement: Judgement | None


@dataclass(kw_only=True)
class ViewCase:
    """How one case scores in one view.

    complete is the model review's own state, the same in every view;
    excluded is why this view leaves a complete case out, and then result is None.
    """

    sample_id: str
    split: Split
    complete: bool
    result: CaseResult | None
    excluded: str = ""
    out_of_scope: list[str] = field(default_factory=list)
    pending_scope: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    merged: dict[str, str] = field(default_factory=dict)
    by_source: dict[str, int] = field(default_factory=dict)
    head_commit_sha: str = ""
    fired_rules: set[str] = field(default_factory=set)
    # model_only only: a question for each finding that still waits for a person; empty when nothing does.
    waiting: list[PendingQuestion] = field(default_factory=list)
    # model_only only: whether some answers about the findings it leaves out could make rescore ask about one of its own.
    left_out_reaches_view: bool = False

    @property
    def pending(self) -> dict[PendingKind, int]:
        """The waiting findings counted by kind, so the counts are those of the questions; empty when nothing waits."""
        counts = Counter(question.pending_kind for question in self.waiting)
        return {kind: counts[kind] for kind in PENDING_KINDS} if counts else {}


def metric(numerator: float, denominator: float, what: str) -> Metric:
    if denominator == 0:
        return Metric(value="not_computable", reason=f"no {what}")
    else:
        return Metric(value=round(numerator / denominator, 6))


def f1_of(precision: Metric, recall: Metric) -> Metric:
    if precision.value == "not_computable" or recall.value == "not_computable":
        return Metric(
            value="not_computable", reason="precision or recall is not computable"
        )
    elif precision.value + recall.value == 0:
        return Metric(value=0.0)
    else:
        p, r = precision.value, recall.value
        return Metric(value=round(2 * p * r / (p + r), 6))


def keep_in_view(
    view: ViewName, source: FindingSource, rule_id: str
) -> Literal["scored", "out_of_scope", "pending_scope", "excluded"]:
    """What a finding of this source and rule is in this view."""
    if view == "legacy":
        return "scored"
    elif view == "audit_only":
        return "scored" if source == "deterministic_audit" else "excluded"
    elif source == "deterministic_audit":
        return "out_of_scope"
    elif source == "unknown":
        return "excluded"
    elif rule_id in PROCESS_RULE_IDS:
        return "pending_scope"
    else:
        return "scored"


def merge_confirmed_duplicates(
    result: CaseResult, groups: list[DuplicateGroup], left_out: set[str]
) -> tuple[dict[str, str], dict[str, DuplicateGroup]]:
    """Findings to drop because a confirmed group already counts them: id -> the id that stands for the group.

    The second mapping keeps each disputed credit with its group for adjudication.
    The member that stands for the group follows what the members scored,
    never their order in the report: a credited member (caught, repeat or
    neutral), otherwise a member whose person's decision is stale, otherwise
    an undecided member, otherwise any; the smallest finding id among equals.
    The other false positives and undecided findings of the group are
    dropped. A member whose decision is stale is never dropped: the group was
    confirmed against labels that have changed since, so it counts as a
    false positive and an undecided finding until a person decides it again.
    """
    outcome_by_id = {r.finding_id: r.outcome for r in result.match_records}
    stale_ids = {
        r.finding_id for r in result.match_records if r.stale_decision is not None
    }
    dropped: dict[str, str] = {}
    disputed: dict[str, DuplicateGroup] = {}
    credits = {
        record.finding_id: record.defect_id
        for record in result.match_records
        if record.outcome in ("caught", "repeat")
    }
    grouped_ids: set[str] = set()
    declarations: dict[str, DuplicateGroup] = {}
    for group in groups:
        if declarations.setdefault(group.group_id, group) != group:
            raise ValueError(
                f"{group.sample_id}: conflicting declarations for group {group.group_id}"
            )
        elif group.status != "confirmed":
            continue
        else:
            # An absent member can connect two groups across runs. A finding left out of this view cannot.
            declared = set(group.finding_ids) - left_out
        if len(declared) < 2:
            continue
        elif grouped_ids.intersection(declared):
            raise ValueError(
                f"{group.sample_id}: overlapping confirmed groups at {group.group_id}"
            )
        else:
            grouped_ids.update(declared)
            members = sorted(declared.intersection(outcome_by_id))
        if len(members) < 2:
            continue
        elif len({credits[member] for member in members if member in credits}) > 1:
            disputed.update({member: group for member in members if member in credits})
        else:
            pass
        # False sorts first: credited, then stale, then undecided, then by id.
        representative = min(
            members,
            key=lambda member: (
                outcome_by_id.get(member) not in ("caught", "repeat", "neutral"),
                member not in stale_ids,
                outcome_by_id.get(member) != "undecided",
                member,
            ),
        )
        for member in members:
            if (
                member != representative
                and member not in stale_ids
                and outcome_by_id.get(member) in ("false_positive", "undecided")
            ):
                dropped[member] = representative
            else:
                pass
    return dropped, disputed


def score_view_case(
    view: ViewName,
    case: ReplayCase,
    report: Report,
    sources: list[FindingSourceRecord],
    scoring: ScoringProtocol,
    decisions: dict[str, str] | None,
    groups: list[DuplicateGroup],
    require_rule: bool = False,
    judgements: dict[str, Judgement] | None = None,
) -> ViewCase:
    if len(sources) != len(report.findings):
        raise ValueError(f"{case.sample_id}: one source per finding is required")
    else:
        pass
    view_case = ViewCase(
        sample_id=case.sample_id,
        split=case.split,
        complete=report.execution == "complete",
        result=None,
        head_commit_sha=case.head_commit_sha,
    )
    kept: list[Finding] = []
    for finding, record in zip(report.findings, sources):
        view_case.by_source[record.finding_source] = (
            view_case.by_source.get(record.finding_source, 0) + 1
        )
        place = keep_in_view(view, record.finding_source, finding.rule_id)
        if record.finding_source == "unknown":
            view_case.unknown.append(record.finding_id)
        else:
            pass
        if place == "scored":
            kept.append(finding)
            view_case.fired_rules.add(finding.rule_id)
        elif place == "out_of_scope":
            view_case.out_of_scope.append(record.finding_id)
        elif place == "pending_scope":
            view_case.pending_scope.append(record.finding_id)
        else:
            pass
    if not view_case.complete:
        return view_case
    elif view == "model_only" and view_case.unknown:
        view_case.excluded = (
            f"{UNKNOWN_SOURCE}: {len(view_case.unknown)} findings could not be "
            "attributed"
        )
        return view_case
    else:
        pass
    filtered = report.model_copy(update={"findings": kept})
    unmerged = score_report(case, filtered, scoring, require_rule, decisions)
    # legacy reproduces the published figures, which merged nothing.
    kept_ids = {finding_key(finding) for finding in kept}
    left_out = {record.finding_id for record in sources} - kept_ids
    dropped, disputed = (
        ({}, {})
        if view == "legacy"
        else merge_confirmed_duplicates(unmerged, groups, left_out)
    )
    if view != "model_only":
        disputed = {}
    else:
        pass
    if dropped or disputed:
        retained = {finding_key(finding): finding for finding in kept}
        representatives: dict[str, Finding] = {}
        for finding_id, group in disputed.items():
            representatives.setdefault(group.group_id, retained[finding_id])
        merged_report = report.model_copy(
            update={
                "findings": [
                    finding
                    for finding in kept
                    if finding_key(finding) not in dropped
                    and finding_key(finding) not in disputed
                ]
            }
        )
        result = score_report(
            case,
            merged_report,
            scoring,
            require_rule,
            decisions,
            list(representatives.values()),
        )
        if dropped and not disputed:
            # A person is still asked about a merged-away member, so the credited count keeps what deciding it could give.
            result.matched_if_credited_count = max(
                result.matched_if_credited_count, unmerged.matched_if_credited_count
            )
        else:
            pass
    else:
        result = unmerged
    view_case.result = result
    view_case.merged = dropped
    if view == "model_only" and scoring == EVIDENCE_V2:

        def waiting_under(every_finding: CaseResult) -> list[PendingQuestion]:
            return pending_adjudication(
                case, kept, unmerged, result, dropped, judgements or {}, every_finding
            )

        def scored_with(answers: dict[str, str]) -> CaseResult:
            """Every finding of the report scored with these answers added to the decisions."""
            return score_report(
                case, report, scoring, require_rule, {**(decisions or {}), **answers}
            )

        every_finding = scored_with({})
        view_case.waiting = waiting_under(every_finding)
        view_case.left_out_reaches_view = left_out_answers_reach_view(
            case,
            kept_ids,
            {*view_case.out_of_scope, *view_case.pending_scope},
            every_finding,
            view_case.waiting,
            lambda answers: waiting_under(scored_with(answers)),
        )
    else:
        pass
    if disputed:
        waiting = {question.finding_id: question for question in view_case.waiting}
        records = {record.finding_id: record for record in unmerged.match_records}
        for finding_id, group in disputed.items():
            record = records[finding_id]
            question = waiting.get(finding_id) or match_question(
                case, retained[finding_id], record, "duplicate_conflict", "", ""
            )
            if question.ambiguity == "duplicate_conflict":
                question.labels = sorted(
                    case.defects, key=lambda label: label.defect_id
                )
            else:
                pass
            waiting[finding_id] = DuplicateQuestion(
                **question.model_dump(exclude={"pending_kind"}),
                pending_kind=(
                    waiting[finding_id].pending_kind
                    if finding_id in waiting
                    else "undecided"
                ),
                group=group,
                match=record,
                previous_decision=(decisions or {}).get(finding_id),
                judgement=(judgements or {}).get(finding_id),
            )
        view_case.waiting = list(waiting.values())
    else:
        pass
    return view_case


def left_out_answers_reach_view(
    case: ReplayCase,
    own: set[str],
    left_out: set[str],
    every_finding: CaseResult,
    waiting: list[PendingQuestion],
    waiting_under: Callable[[dict[str, str]], list[PendingQuestion]],
) -> bool:
    """Whether answers about the findings model_only leaves out can make rescore ask about one of its own findings that does not wait yet, whose answer could then move its counts.

    own are the ids of the view's findings, left_out those of the findings it leaves out, every_finding scores every finding of the report with the decisions given, and waiting_under says what waits with answers added to them. Each finding the view leaves out, the audit's or the model's under a process rule, that could take or give up a label is left as it is or given any answer a question about it could offer in any compared run: no label, a label it is a candidate for, or any label of the case that replaced a retired one, since another run may hold a saved verdict on it that this run does not. The case is scored once per set of such answers, so a chain of answers through several of them is covered; a decision applies in every run that holds the finding, so the gate reads this from every compared run, and itself checks the ids one run leaves out and another scores. A finding left out with the id of one of the view's own shares its decisions, so it reaches the view. Scoring every set is how this implementation keeps such dependencies waiting, bounded at MAXIMUM_ANSWER_SETS per case.
    """
    if own & left_out:
        return True
    else:
        replaced_by = label_replacements(case.labeled_defects)
    scored_labels = {
        label.defect_id
        for label in case.labeled_defects
        if label.kind in ("defect", "nit")
    }
    # Another compared run may hold a saved verdict on the same finding that this run does not, and its question then offers the labels replacing that verdict's label: every label replacing a retired one is a possible answer in every run.
    replacing = {
        label_id
        for label_ids in replaced_by.values()
        for label_id in label_ids
        if label_id in scored_labels
    }
    choices: dict[str, list[str]] = {}
    for record in every_finding.match_records:
        if record.finding_id not in left_out or record.outcome == "ignored":
            continue
        else:
            labels = {
                candidate.defect_id for candidate in record.candidates
            } | replacing
        if labels or record.basis == "person" or record.stale_decision is not None:
            # Left as it is (the empty answer), or each answer its question would offer.
            choices[record.finding_id] = ["", NO_LABEL, *sorted(labels)]
        else:
            pass
    if math.prod(len(answers) for answers in choices.values()) > MAXIMUM_ANSWER_SETS:
        # Too many to score: taken as reaching the view, which only keeps the questions waiting.
        return True
    else:
        before = {question.finding_id for question in waiting}
    for answers in itertools.product(*choices.values()):
        given = {
            finding_id: answer
            for finding_id, answer in zip(choices, answers, strict=True)
            if answer
        }
        if given and any(
            question.finding_id in own and question.finding_id not in before
            for question in waiting_under(given)
        ):
            return True
        else:
            pass
    return False


def pending_adjudication(
    case: ReplayCase,
    findings: list[Finding],
    unmerged: CaseResult,
    result: CaseResult,
    dropped: dict[str, str],
    judgements: dict[str, Judgement],
    every_finding: CaseResult,
) -> list[PendingQuestion]:
    """A question for each finding of this case that still waits for a person in this view, each finding once and in report order; empty when nothing does.

    result scores the findings a confirmed group left (dropped holds the others), unmerged every finding of the view, with the run's saved verdicts. every_finding scores every finding of the report, the audit's included, as rescore does: every question it asks in undecided.json and every verdict it lists as target_invalid waits here too, whichever finding it is about. An answer to one decides a finding of this view, or decides another finding in the scoring of every finding and so can take a label from one of this view, which rescore then asks about.
    """
    retired = case.retired_label_ids
    in_view = {finding_key(finding) for finding in findings}
    finding_by_id = {
        finding_key(finding): finding for finding in every_finding.report.findings
    }
    waiting: dict[str, PendingQuestion] = {}

    def wait(record: MatchRecord, kind: PendingKind, question: MatchQuestion) -> None:
        waiting[record.finding_id] = PendingQuestion(
            **dict(question), pending_kind=kind
        )

    def wait_on_stale_verdicts(scored: CaseResult, kind: PendingKind) -> None:
        records = {record.finding_id: record for record in scored.match_records}
        for entry in replace(scored, judgements=judgements).stale_judgements():
            finding_id = str(entry["finding_id"])
            if entry["reason_code"] == TARGET_INVALID and finding_id not in waiting:
                # A person answers it like a match: the labels that replaced the verdict's own are in view.
                question = match_question(
                    case,
                    finding_by_id[finding_id],
                    records[finding_id],
                    "stale_judgement",
                    retired_label_id=str(entry["defect_id"] or ""),
                    stale_reason=str(entry["stale_reason"]),
                )
                wait(records[finding_id], kind, question)
            else:
                pass

    for record in result.match_records:
        if record.outcome != "undecided":
            continue
        elif record.stale_decision is None:
            kind: PendingKind = "undecided"
        elif record.stale_decision in retired:
            kind = "retired_label"
        else:
            kind = "stale_decision"
        wait(record, kind, question_about(case, finding_by_id, record))
    for record in unmerged.match_records:
        if record.finding_id in dropped and record.outcome == "undecided":
            wait(
                record,
                "merged_undecided",
                question_about(case, finding_by_id, record),
            )
        else:
            pass
    wait_on_stale_verdicts(unmerged, "stale_judgement")
    for record in every_finding.match_records:
        if record.ambiguity is not None and record.finding_id not in waiting:
            # rescore asks about it: a finding the rule credits here while the audit's finding took its label there, or one this view leaves out.
            wait(
                record,
                (
                    "legacy_undecided"
                    if record.finding_id in in_view
                    else "audit_undecided"
                ),
                question_about(case, finding_by_id, record),
            )
        else:
            pass
    # One of the view's own findings with such a verdict there already waits, so what is left is one the view leaves out.
    wait_on_stale_verdicts(every_finding, "audit_stale_judgement")
    return [waiting[key] for key in dict.fromkeys(finding_by_id) if key in waiting]


def question_about(
    case: ReplayCase, finding_by_id: dict[str, Finding], record: MatchRecord
) -> MatchQuestion:
    """The question undecided.json asks about the finding of this undecided record."""
    assert record.ambiguity is not None
    return match_question(
        case,
        finding_by_id[record.finding_id],
        record,
        record.ambiguity,
        retired_label_id=record.stale_decision or "",
        stale_reason=record.stale_reason or "",
    )


def as_metric(value: AuditMetric) -> Metric:
    return Metric(value=value.value, reason=value.reason)


def audit_sample_of(
    split: Split | Literal["total"],
    audit_labels: AuditLabelSet,
    observations: dict[tuple[str, str], AuditObservation],
    dataset_cases: dict[str, tuple[str, Split]],
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], str]]:
    """The sampled cases of a split, and why each one that cannot be scored cannot.

    A sampled case belongs to its dataset case's split; one the dataset does
    not have is only in the total.
    """
    keys: list[tuple[str, str]] = []
    unscorable: dict[tuple[str, str], str] = {}
    for key in audit_labels.sample:
        sample_id, head = key
        observation = observations.get(key)
        known = dataset_cases.get(sample_id)
        case_split = (
            observation.split
            if observation is not None
            else known[1] if known is not None else None
        )
        if split != "total" and case_split != split:
            continue
        else:
            keys.append(key)
        if observation is not None:
            if observation.missing:
                unscorable[key] = observation.missing
            else:
                pass
        elif known is not None:
            unscorable[key] = (
                f"{HEAD_MISMATCH}: the label is for {head[:9]}, the dataset has the "
                f"case at {known[0][:9]}"
            )
        else:
            unscorable[key] = (
                "not in the dataset: the sample names a case --cases lacks"
            )
    return keys, unscorable


def figures_of(
    view: ViewName,
    split: Split | Literal["total"],
    cases: list[ViewCase],
    thresholds: EvaluationThresholds,
    audit_labels: AuditLabelSet | None = None,
    allow_partial_audit: bool = False,
    statuses: dict[tuple[str, str], str] | None = None,
    observations: dict[tuple[str, str], AuditObservation] | None = None,
    dataset_cases: dict[str, tuple[str, Split]] | None = None,
) -> ViewFigures:
    """One view on one split.

    statuses gives every dataset case of the split and whether it was scored
    ("complete") or why not; without it the declared cases are the ones the
    view saw. A complete case this view excludes counts under its own reason.
    """
    complete = [c for c in cases if c.complete]
    effective = [c for c in complete if c.result is not None]
    if statuses is None:
        statuses = {
            (c.sample_id, c.head_commit_sha): (
                "complete" if c.complete else INCOMPLETE_REVIEW
            )
            for c in cases
        }
    else:
        pass
    view_statuses = dict(statuses)
    for c in complete:
        if c.result is None:
            view_statuses[(c.sample_id, c.head_commit_sha)] = c.excluded.split(":", 1)[
                0
            ]
        else:
            pass
    declared = len(view_statuses)
    excluded_by_reason = dict(
        sorted(Counter(s for s in view_statuses.values() if s != "complete").items())
    )
    technical_coverage = dict(
        declared_case_count=declared,
        effective_case_count=len(effective),
        excluded_case_count=declared - len(effective),
        excluded_by_reason=excluded_by_reason,
        effective_coverage=metric(len(effective), declared, "declared cases"),
    )
    by_source: dict[str, int] = {}
    for c in cases:
        for source, count in c.by_source.items():
            by_source[source] = by_source.get(source, 0) + count
    scored_findings = sum(
        len(c.result.report.findings) - len(c.result.ignored)
        for c in effective
        if c.result is not None
    )
    pending: Counter[PendingKind] = Counter()
    for c in effective:
        pending.update(c.pending)
    warnings: list[str] = []
    unknown_count = sum(len(c.unknown) for c in cases)
    unknown_cases = sum(1 for c in complete if c.result is None)
    if unknown_count and view == "model_only":
        warnings.append(
            f"{unknown_count} findings of unknown source are left out of this view, "
            f"and with them {unknown_cases} complete cases as a whole"
        )
    elif unknown_count and view == "audit_only":
        warnings.append(
            f"{unknown_count} findings of unknown source are left out of this view"
        )
    else:
        pass
    common = dict(
        view=view,
        split=split,
        case_count=len(cases),
        complete_case_count=len(complete),
        completion_rate=metric(len(complete), len(cases), "cases"),
        scored_finding_count=scored_findings,
        out_of_scope_finding_count=sum(len(c.out_of_scope) for c in cases),
        pending_scope_finding_count=sum(len(c.pending_scope) for c in cases),
        unknown_source_finding_count=unknown_count,
        undecided_finding_count=sum(
            len(c.result.undecided) for c in effective if c.result is not None
        ),
        merged_duplicate_count=sum(len(c.merged) for c in cases),
        finding_count_by_source=by_source,
        pending_adjudication=(
            {kind: pending[kind] for kind in PENDING_KINDS} if pending.total() else {}
        ),
    )
    if view == "audit_only" and audit_labels is not None:
        if observations is None:
            raise ValueError(
                "audit_only with audit labels needs what the run says about the "
                "audit on every dataset case"
            )
        else:
            pass
        keys, unscorable = audit_sample_of(
            split, audit_labels, observations, dataset_cases or {}
        )
        restricted = audit_labels.model_copy(update={"sample": keys})
        scorable = {k: o for k, o in observations.items() if not o.missing}
        score = score_audit(
            restricted,
            {k: o.fired_rules for k, o in scorable.items()},
            allow_partial=allow_partial_audit,
            unscorable=unscorable,
            policy_versions={
                k: o.policy_version for k, o in scorable.items() if o.policy_version
            },
        )
        if score.partial:
            warnings.append(
                f"audit_only is partial: {score.valid_label_count} of "
                f"{score.expected_label_count} sampled case-rule labels are scored, "
                f"{score.missing_label_count} are missing"
            )
        else:
            pass
        warnings.append(f"audit labels sampled as: {score.sampling}")
        effective = [k for k in keys if k not in unscorable]
        execution_states = Counter(
            (
                observations[k].execution or "not observed"
                if k in observations
                else "not observed"
            )
            for k in keys
        )
        return ViewFigures(
            **common,
            true_positive_count=score.true_positive_count,
            false_positive_count=score.false_positive_count,
            false_negative_count=score.false_negative_count,
            precision=as_metric(score.precision),
            recall=as_metric(score.recall),
            f1=as_metric(score.f1),
            false_positives_per_case=Metric(
                value="not_computable",
                reason="audit labels are scored per sampled case and rule",
            ),
            warnings=warnings,
            audit_detail={
                "partial": score.partial,
                "complete_coverage": score.complete_coverage,
                "sampled_case_count": score.sampled_case_count,
                "declared_label_count": score.expected_label_count,
                "valid_label_count": score.valid_label_count,
                "missing_label_count": score.missing_label_count,
                "coverage": score.coverage,
                "missing_by_reason": score.missing_by_reason,
                "execution_states": dict(sorted(execution_states.items())),
                "final_label_count": score.final_label_count,
                "expected_label_count": score.expected_label_count,
                "true_negative_count": score.true_negative_count,
                "not_applicable_count": score.not_applicable_count,
                "fired_where_not_applicable": score.fired_where_not_applicable,
                "missing_labels": score.missing_labels,
            },
            declared_case_count=len(keys),
            effective_case_count=len(effective),
            excluded_case_count=len(keys) - len(effective),
            excluded_by_reason=dict(
                sorted(Counter(r.split(":", 1)[0] for r in unscorable.values()).items())
            ),
            effective_coverage=metric(len(effective), len(keys), "sampled cases"),
        )
    elif view == "audit_only":
        missing = Metric(
            value="not_computable",
            reason="no labels of the audit's rules: the technical labels do not judge pull request process",
        )
        return ViewFigures(
            **common,
            true_positive_count=None,
            false_positive_count=None,
            false_negative_count=None,
            precision=missing,
            recall=missing,
            f1=missing,
            false_positives_per_case=missing,
            warnings=warnings,
            declared_case_count=declared,
            effective_case_count=0,
            excluded_case_count=declared,
            excluded_by_reason={"no audit labels": declared} if declared else {},
            effective_coverage=Metric(
                value="not_computable", reason="no labels of the audit's rules"
            ),
        )
    else:
        pass
    evaluation: EvaluationReport = evaluate_samples(
        [c.result.sample for c in effective if c.result is not None], thresholds
    )
    tp = evaluation.true_positive_count
    fp = evaluation.false_positive_count
    fn = evaluation.false_negative_count
    precision = metric(tp, tp + fp, "scored findings")
    recall = metric(tp, tp + fn, "labeled defects")
    return ViewFigures(
        **common,
        true_positive_count=tp,
        false_positive_count=fp,
        false_negative_count=fn,
        precision=precision,
        recall=recall,
        f1=f1_of(precision, recall),
        false_positives_per_case=metric(fp, len(effective), "effective cases"),
        warnings=warnings,
        **technical_coverage,  # type: ignore[arg-type]
    )


class ViewsResult(BaseModel):
    schema_version: Literal["evaluation-views/1"] = VIEWS_SCHEMA
    run_id: str | None
    dataset: dict[str, object]
    scoring_protocol: ScoringProtocol
    # Where the protocol came from: --scoring, or the run's own record.
    scoring_protocol_source: str = ""
    require_rule: bool = False
    # Per split: dataset cases, those with a report in the run, those scored
    # (same commits and input) and those whose model review completed.
    case_coverage: dict[str, dict[str, int]] = Field(default_factory=dict)
    # What the run says about the audit, per dataset case.
    audit_execution: dict[str, int] = Field(default_factory=dict)
    common_sample: list[CommonSampleFigures] = Field(default_factory=list)
    match_decisions_count: int
    # Stale decisions a later decision file replaced, as rescore records them.
    replaced_decisions: list[ReplacedDecision] = Field(default_factory=list)
    # Decisions that name a label the case no longer scores, as rescore lists
    # them; their findings count as false positives until a person decides again.
    stale_match_decisions: list[dict[str, object]] = Field(default_factory=list)
    # What produced these figures, as the gate reads it: the run's prompt,
    # policy, model and reviewer commit, and the dataset, labels, protocol,
    # match decisions and confirmed duplicate groups this scoring used.
    run_configuration: dict[str, object] = Field(default_factory=dict)
    source_records: dict[str, object]
    duplicate_groups: dict[str, int]
    figures: list[ViewFigures]
    cases: list[dict[str, object]]
    fresh_replay_required: dict[str, str]
    unverified_inputs: list[str]
    unverified_inputs_scored: bool
    without_output: list[str]
    # The questions of MODEL_ONLY_QUESTIONS, case by case: written to that file, never to views.json.
    model_only_questions: list[PendingQuestion] = Field(
        default_factory=list, exclude=True
    )


def load_duplicate_groups(path: Path | None) -> list[DuplicateGroup]:
    if path is None:
        return []
    else:
        # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
        raw: object = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of duplicate groups")
    else:
        groups = [DuplicateGroup.model_validate(item) for item in raw]
    for group in groups:
        if group.status == "confirmed" and not group.decided_by.strip():
            raise ValueError(
                f"{path}: group {group.group_id} is confirmed but names no decided_by"
            )
        else:
            pass
    return groups


def duplicate_groups_fingerprint(groups: list[DuplicateGroup]) -> str | None:
    """A hash of the confirmed groups, the only ones that merge findings; None when there are none."""
    confirmed = sorted(
        [group.sample_id, group.head_commit_sha, sorted(group.finding_ids)]
        for group in groups
        if group.status == "confirmed"
    )
    if confirmed:
        return hashlib.sha256(json.dumps(confirmed).encode()).hexdigest()
    else:
        return None


def duplicate_candidates(
    case: ReplayCase, report: Report, sources: list[FindingSourceRecord]
) -> list[DuplicateGroup]:
    """Pairs of findings from different sources on overlapping lines of one file: for a person, never merged here."""
    candidates: list[DuplicateGroup] = []
    pairs = list(zip(report.findings, sources))
    for i, (first, first_source) in enumerate(pairs):
        for second, second_source in pairs[i + 1 :]:
            if (
                first_source.finding_source != second_source.finding_source
                and first.file_path == second.file_path
                and first.line_start <= second.line_end
                and second.line_start <= first.line_end
            ):
                ids = [first_source.finding_id, second_source.finding_id]
                candidates.append(
                    DuplicateGroup(
                        group_id=f"{case.sample_id}:{ids[0]}+{ids[1]}",
                        sample_id=case.sample_id,
                        head_commit_sha=case.head_commit_sha,
                        finding_ids=ids,
                        status="candidate",
                        note="different sources on overlapping lines of one file",
                    )
                )
            else:
                pass
    return candidates


def score_views(
    cases: list[ReplayCase],
    run_directory: Path,
    thresholds: EvaluationThresholds,
    scoring: ScoringProtocol | None = None,
    source_records: SourceRecords | None = None,
    decisions: dict[tuple[str, str], dict[str, str]] | None = None,
    duplicate_groups: list[DuplicateGroup] | None = None,
    allow_unverified_inputs: bool = False,
    dataset: dict[str, object] | None = None,
    require_rule: bool | None = None,
    audit_labels: AuditLabelSet | None = None,
    allow_partial_audit: bool = False,
    scoring_origin: str = "given with --scoring",
) -> ViewsResult:
    """Every view of a saved run, on the same cases and the same reports.

    A case is used only under the conditions rescore_run applies: its report
    reviewed the same commits and, when the run recorded it, the same input.
    Without a scoring protocol the run's own is used (resolve_scoring_protocol).
    """
    groups = duplicate_groups or []
    summary: object = json.loads(
        (run_directory / "cases.json").read_text(encoding="utf-8")
    )
    baseline: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(summary, list) or not isinstance(baseline, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        entries = {str(entry["sample_id"]): entry for entry in summary}
    if len(entries) != len(summary):
        raise ValueError(f"{run_directory}: cases.json repeats a sample id")
    else:
        protocol, protocol_source = resolve_scoring_protocol(
            scoring, baseline, origin=scoring_origin
        )
    if decisions and protocol == LINES_V1:
        # As rescore: lines-v1 has no undecided matches, so decisions would be ignored.
        raise ValueError("match decisions need the evidence-v2 scoring")
    else:
        pass
    recorded_rule = baseline.get("matching") == LINES_AND_RULE_MATCHING
    if protocol == LINES_V1 and recorded_rule and require_rule is False:
        raise ValueError("cannot disable the recorded rule requirement for lines-v1")
    require_rule = protocol == LINES_V1 and (recorded_rule or bool(require_rule))
    if require_rule:
        protocol_source += " (same rule required)"
    case_records = source_records.by_case() if source_records is not None else {}
    unverified_inputs: list[str] = []
    per_view: dict[ViewName, list[ViewCase]] = {view: [] for view in VIEWS}
    case_rows: list[dict[str, object]] = []
    stale_decisions: list[dict[str, object]] = []
    fresh_replay_required: dict[str, str] = {}
    without_output: list[str] = []
    # Every dataset case: whether it was scored ("complete") or why not, and
    # what the run says about the audit on it.
    statuses: dict[tuple[str, str], tuple[Split, str]] = {}
    observations: dict[tuple[str, str], AuditObservation] = {}
    dataset_cases = {c.sample_id: (c.head_commit_sha, c.split) for c in cases}
    reports_present = Counter[str]()
    native_field_count = 0
    for case in cases:
        key = (case.sample_id, case.head_commit_sha)
        report_path = run_directory / case.sample_id / "report.json"
        entry = entries.get(case.sample_id)
        if entry is None or not report_path.exists():
            without_output.append(case.sample_id)
            statuses[key] = (case.split, NO_REPORT)
            observations[key] = AuditObservation(
                split=case.split, missing=f"{NO_REPORT}: the run has no report"
            )
            continue
        else:
            raw_report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            report = Report.model_validate(raw_report)
            reports_present[case.split] += 1
        recorded_input = entry.get("input_sha256")
        if (report.base_commit_sha, report.head_commit_sha) != (
            case.base_commit_sha,
            case.head_commit_sha,
        ):
            fresh_replay_required[case.sample_id] = "the report reviewed other commits"
            statuses[key] = (case.split, HEAD_MISMATCH)
            observations[key] = AuditObservation(
                split=case.split,
                missing=f"{HEAD_MISMATCH}: the report reviewed other commits",
            )
            continue
        elif recorded_input is not None and recorded_input != case.input_sha256:
            fresh_replay_required[case.sample_id] = (
                "the title or the text visible to the reviewer changed"
            )
            statuses[key] = (case.split, FRESH_REPLAY)
            observations[key] = AuditObservation(
                split=case.split,
                missing=f"{FRESH_REPLAY}: the title or the text visible to the "
                "reviewer changed",
            )
            continue
        elif recorded_input is None:
            unverified_inputs.append(case.sample_id)
        else:
            pass
        natives = native_sources(raw_report, report_path)
        native_field_count += sum(native is not None for native in natives)
        sources = sources_for_report(
            source_records, case.sample_id, report_path, report, natives
        )
        evidence = case_records.get(key)
        recorded_execution = raw_report.get("audit_execution")
        if recorded_execution == "not_executed":
            observation = AuditObservation(
                split=case.split,
                execution="not_executed",
                missing="audit not executed: recorded by the report",
            )
        elif recorded_execution == "failed":
            observation = AuditObservation(
                split=case.split,
                execution="failed",
                missing="audit failed: the saved report records a failure",
            )
        elif recorded_execution is not None:
            # A value this code does not know is not read as a run that succeeded.
            observation = AuditObservation(
                split=case.split,
                execution="unconfirmed",
                missing="audit execution unconfirmed: the report records "
                f"audit_execution={recorded_execution!r}",
            )
        else:
            observation = audit_observation(case.split, report, sources, evidence)
        verified_input = evidence.verified_case_input_sha256 if evidence else None
        if not observation.missing and (
            (verified_input is not None and verified_input != case.input_sha256)
            or (
                recorded_input is None
                and (
                    evidence is None
                    or evidence.audit_rerun != "matched"
                    or verified_input is None
                )
            )
        ):
            observation = AuditObservation(
                split=case.split,
                execution="unconfirmed",
                missing=f"{INPUT_UNVERIFIED}: no matching verification for this case input",
            )
        observations[key] = observation
        if recorded_input is None and not allow_unverified_inputs:
            statuses[key] = (case.split, INPUT_UNVERIFIED)
            continue
        statuses[key] = (
            case.split,
            "complete" if report.execution == "complete" else INCOMPLETE_REVIEW,
        )
        case_decisions = (decisions or {}).get((case.sample_id, case.head_commit_sha))
        # Every verdict the run saved; one whose label the case no longer scores waits for a person.
        judgements = {
            str(key): Judgement.model_validate(value)
            for key, value in dict(entry.get("judgements") or {}).items()
        }
        case_groups = [
            g
            for g in groups
            if (g.sample_id, g.head_commit_sha)
            == (case.sample_id, case.head_commit_sha)
        ]
        row: dict[str, object] = {
            "sample_id": case.sample_id,
            "pull_request_number": case.pull_request_number,
            "base_commit_sha": case.base_commit_sha,
            "head_commit_sha": case.head_commit_sha,
            "split": case.split,
            "execution": report.execution,
            "labeled": [defect.defect_id for defect in case.defects],
            "findings": [
                {
                    "finding_id": record.finding_id,
                    "rule_id": record.rule_id,
                    "finding_source": record.finding_source,
                    "method": record.method,
                }
                for record in sources
            ],
            "duplicate_candidates": [
                g.finding_ids for g in duplicate_candidates(case, report, sources)
            ],
            "views": {},
        }
        for view in VIEWS:
            view_case = score_view_case(
                view,
                case,
                report,
                sources,
                protocol,
                case_decisions,
                case_groups,
                require_rule,
                judgements,
            )
            per_view[view].append(view_case)
            # legacy scores every finding of the case, so it holds every stale decision.
            if view == "legacy" and view_case.result is not None:
                stale_decisions.extend(view_case.result.stale_match_decisions())
            else:
                pass
            views_row = row["views"]
            assert isinstance(views_row, dict)
            views_row[view] = (
                {
                    "matched": list(view_case.result.matched),
                    "missed": list(view_case.result.missed),
                    "false_positive_ids": [
                        finding_key(f) for f in view_case.result.extra
                    ],
                    "undecided_ids": [
                        finding_key(f) for f in view_case.result.undecided
                    ],
                    "matched_if_credited_count": (
                        view_case.result.matched_if_credited_count
                    ),
                    "extra_if_credited_count": view_case.result.extra_if_credited_count,
                    "findings_sha256": view_case.result.findings_sha256,
                    "out_of_scope": view_case.out_of_scope,
                    "pending_scope": view_case.pending_scope,
                    "merged_duplicates": view_case.merged,
                    **(
                        {
                            "pending_adjudication": view_case.pending,
                            "pending_findings": {
                                question.finding_id: question.pending_kind
                                for question in view_case.waiting
                            },
                        }
                        if view_case.waiting
                        else {}
                    ),
                    # Written where it is true or where a question about a left-out finding waits, so the gate tells "no" from a row that never said.
                    **(
                        {"left_out_reaches_view": view_case.left_out_reaches_view}
                        if view_case.left_out_reaches_view
                        or any(
                            question.pending_kind in LEFT_OUT_KINDS
                            for question in view_case.waiting
                        )
                        else {}
                    ),
                }
                if view_case.result is not None
                else (
                    {
                        "excluded": view_case.excluded,
                        "unknown_source": view_case.unknown,
                    }
                    if view_case.complete
                    else {"incomplete": True}
                )
            )
        case_rows.append(row)
    figures: list[ViewFigures] = []
    case_keys: dict[tuple[str, str], tuple[frozenset, frozenset]] = {}
    for view in VIEWS:
        for split in (*SPLITS, "total"):
            split_cases = [
                c for c in per_view[view] if split == "total" or c.split == split
            ]
            figures.append(
                figures_of(
                    view,
                    split,
                    split_cases,
                    thresholds,
                    audit_labels,
                    allow_partial_audit,
                    statuses={
                        key: status
                        for key, (case_split, status) in statuses.items()
                        if split == "total" or case_split == split
                    },
                    observations=observations,
                    dataset_cases=dataset_cases,
                )
            )
            case_keys[(view, split)] = case_key_sets(split_cases)
    check_same_denominators(figures, case_keys)
    common_sample = [
        common_sample_figures(
            split,
            per_view,
            thresholds,
            sum(1 for s, _ in statuses.values() if split == "total" or s == split),
        )
        for split in (*SPLITS, "total")
    ]
    run_id = baseline.get("run_id")
    return ViewsResult(
        run_id=run_id if isinstance(run_id, str) else None,
        dataset=dataset or {},
        scoring_protocol=protocol,
        scoring_protocol_source=protocol_source,
        require_rule=require_rule,
        case_coverage={
            split: {
                "declared": sum(
                    1 for s, _ in statuses.values() if split == "total" or s == split
                ),
                "with_report": (
                    sum(reports_present.values())
                    if split == "total"
                    else reports_present[split]
                ),
                "scored": sum(
                    1
                    for s, status in statuses.values()
                    if (split == "total" or s == split)
                    and status in ("complete", INCOMPLETE_REVIEW)
                ),
                "model_complete": sum(
                    1
                    for s, status in statuses.values()
                    if (split == "total" or s == split) and status == "complete"
                ),
            }
            for split in (*SPLITS, "total")
        },
        audit_execution=dict(
            sorted(
                Counter(
                    o.execution or "not observed" for o in observations.values()
                ).items()
            )
        ),
        common_sample=common_sample,
        match_decisions_count=sum(len(v) for v in (decisions or {}).values()),
        stale_match_decisions=stale_decisions,
        run_configuration={
            "prompt_versions": baseline.get("prompt_versions"),
            "policy_versions": baseline.get("policy_versions"),
            "model_config_sha256": baseline.get("model_config_sha256"),
            "reviewer_commit_sha": baseline.get("reviewer_commit_sha"),
            "matching": matching_description(protocol, require_rule),
            "dataset": dataset or dataset_version(None, cases),
            "scoring_protocol": protocol,
            "match_decisions_sha256": match_decisions_fingerprint(decisions),
            "duplicate_groups_sha256": duplicate_groups_fingerprint(groups),
        },
        source_records=(
            {
                "provided": True,
                "run_id": source_records.run_id,
                "counts": source_records.counts(),
            }
            if source_records is not None
            else {
                "provided": False,
                "method": (
                    "native source fields, else the marker, recovered while scoring"
                    if native_field_count
                    else "marker, recovered while scoring"
                ),
            }
        ),
        duplicate_groups={
            status: sum(1 for g in groups if g.status == status)
            for status in ("confirmed", "candidate", "rejected")
        },
        figures=figures,
        cases=case_rows,
        fresh_replay_required=fresh_replay_required,
        unverified_inputs=unverified_inputs,
        unverified_inputs_scored=allow_unverified_inputs,
        without_output=without_output,
        model_only_questions=[
            question for c in per_view["model_only"] for question in c.waiting
        ],
    )


def case_key_sets(cases: list[ViewCase]) -> tuple[frozenset, frozenset]:
    """The (sample id, head) of every case a view saw, and of those whose model review completed."""
    return (
        frozenset((c.sample_id, c.head_commit_sha) for c in cases),
        frozenset((c.sample_id, c.head_commit_sha) for c in cases if c.complete),
    )


def check_same_denominators(
    figures: list[ViewFigures],
    case_keys: dict[tuple[str, str], tuple[frozenset, frozenset]] | None = None,
) -> None:
    """Every view sees the same cases on each split; a view that drops cases would not be comparable.

    The run-level counts must agree, and with case_keys ((view, split) to
    the (sample id, head) of the cases seen and of those complete) so must
    the cases themselves: equal counts of other cases, or of the same cases
    at other heads, are not the same denominator. A view's own effective
    sample (ViewFigures.effective_case_count) may differ, by the cases it
    excludes, and is reported with the reasons.
    """
    by_split: dict[str, set[tuple[int, int]]] = {}
    for figure in figures:
        by_split.setdefault(figure.split, set()).add(
            (figure.case_count, figure.complete_case_count)
        )
    uneven = {
        split: sorted(counts) for split, counts in by_split.items() if len(counts) > 1
    }
    if uneven:
        raise ValueError(f"the views counted different cases: {uneven}")
    else:
        pass
    first: dict[str, tuple[str, tuple[frozenset, frozenset]]] = {}
    for (view, split), keys in (case_keys or {}).items():
        if split not in first:
            first[split] = (view, keys)
            continue
        else:
            reference_view, reference = first[split]
        for kind, ours, theirs in (
            ("cases", keys[0], reference[0]),
            ("complete cases", keys[1], reference[1]),
        ):
            if ours != theirs:
                differing = sorted(ours ^ theirs)[:5]
                raise ValueError(
                    f"the views counted different {kind} on {split}: {view} and "
                    f"{reference_view} differ in {differing}"
                )
            else:
                pass


def common_sample_figures(
    split: Split | Literal["total"],
    per_view: dict[ViewName, list[ViewCase]],
    thresholds: EvaluationThresholds,
    declared: int,
) -> CommonSampleFigures:
    """The technical views scored again on the cases each of them scored, by sample id and head."""
    effective = {
        view: {
            (c.sample_id, c.head_commit_sha): c
            for c in per_view[view]
            if (split == "total" or c.split == split)
            and c.complete
            and c.result is not None
        }
        for view in TECHNICAL_VIEWS
    }
    common = set.intersection(*(set(keys) for keys in effective.values()))
    warnings: list[str] = []
    if not common:
        warnings.append(
            f"no case of {split} is scored in every technical view: the views "
            "cannot be compared on common cases"
        )
    else:
        pass
    figures: dict[str, dict[str, object]] = {}
    for view in TECHNICAL_VIEWS:
        samples = [
            effective[view][key].result.sample  # type: ignore[union-attr]
            for key in sorted(common)
        ]
        evaluation = evaluate_samples(samples, thresholds)
        tp = evaluation.true_positive_count
        fp = evaluation.false_positive_count
        fn = evaluation.false_negative_count
        precision = metric(tp, tp + fp, "scored findings")
        recall = metric(tp, tp + fn, "labeled defects")
        figures[view] = {
            "effective_case_count": len(effective[view]),
            "true_positive_count": tp if common else None,
            "false_positive_count": fp if common else None,
            "false_negative_count": fn if common else None,
            "precision": precision.model_dump(),
            "recall": recall.model_dump(),
            "f1": f1_of(precision, recall).model_dump(),
            "false_positives_per_case": metric(
                fp, len(common), "common cases"
            ).model_dump(),
        }
    return CommonSampleFigures(
        split=split,
        views=list(TECHNICAL_VIEWS),
        declared_case_count=declared,
        common_case_count=len(common),
        coverage=metric(len(common), declared, "declared cases"),
        figures=figures,
        warnings=warnings,
    )


def render_views(result: ViewsResult) -> str:
    def shown(m: Metric) -> str:
        return "n/c" if m.value == "not_computable" else f"{m.value:.2f}"

    def excluded_of(f: ViewFigures) -> str:
        return (
            ", ".join(f"{reason} {n}" for reason, n in f.excluded_by_reason.items())
            or "none"
        )

    lines = [
        "# Evaluation views",
        "",
        f"Scoring protocol `{result.scoring_protocol}`; "
        f"{result.match_decisions_count} match decisions; "
        f"dataset `{result.dataset.get('version', 'unrecorded')}`.",
    ]
    if result.scoring_protocol_source:
        lines.append(f"The protocol is {result.scoring_protocol_source}.")
    else:
        pass
    if result.replaced_decisions:
        lines.append(
            f"{len(result.replaced_decisions)} stale decisions were replaced by later "
            "ones; views.json lists them under replaced_decisions."
        )
    else:
        pass
    if result.stale_match_decisions:
        lines.append(
            f"{len(result.stale_match_decisions)} match decisions are stale: they name "
            "a label the case no longer scores, so their findings count as false "
            "positives until a person decides them again; views.json lists them "
            "under stale_match_decisions."
        )
    else:
        pass
    pending = next(
        f.pending_adjudication
        for f in result.figures
        if f.view == "model_only" and f.split == "total"
    )
    if pending:
        described = {
            "undecided": "undecided matches",
            "merged_undecided": "undecided matches a confirmed group merged away",
            "stale_decision": "stale decisions",
            "retired_label": "decisions on a retired label",
            "stale_judgement": "stale verdicts",
            "legacy_undecided": "matches the rule credits that rescore asks about",
            "audit_undecided": "findings the view leaves out that rescore asks about",
            "audit_stale_judgement": "stale verdicts on findings the view leaves out",
        }
        lines.append(
            f"{sum(pending.values())} findings on the cases model_only scores still "
            "wait for a person ("
            + ", ".join(
                f"{count} {described[kind]}" for kind, count in pending.items() if count
            )
            + "); views.json counts them per case under pending_adjudication, "
            f"{MODEL_ONLY_QUESTIONS} asks about each of them, and the gate neither "
            "passes nor fails while any of them is on a case every compared run "
            "scored."
        )
    else:
        pass
    lines.extend(
        [
            "",
            "| view | split | complete/cases | TP | FP | FN | precision | recall | F1 | FP per case | out of scope | pending scope | unknown | merged |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for f in result.figures:
        counts = [
            "n/c" if value is None else str(value)
            for value in (
                f.true_positive_count,
                f.false_positive_count,
                f.false_negative_count,
            )
        ]
        partial = bool(f.audit_detail and f.audit_detail.get("partial"))
        lines.append(
            f"| {f.view}{' (partial)' if partial else ''} | {f.split} | "
            f"{f.complete_case_count}/{f.case_count} | "
            + " | ".join(counts)
            + f" | {shown(f.precision)} | {shown(f.recall)} | {shown(f.f1)} | "
            f"{shown(f.false_positives_per_case)} | {f.out_of_scope_finding_count} | "
            f"{f.pending_scope_finding_count} | {f.unknown_source_finding_count} | "
            f"{f.merged_duplicate_count} |"
        )
    lines.extend(
        [
            "",
            "## Effective samples",
            "",
            "Declared: the dataset's cases. Effective: the cases a view's figures count. Coverage: effective over declared.",
            "",
            "| view | split | effective/declared | coverage | excluded |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| {f.view} | {f.split} | {f.effective_case_count}/{f.declared_case_count} "
        f"| {shown(f.effective_coverage)} | {excluded_of(f)} |"
        for f in result.figures
        if f.audit_detail is None
    )
    audit_figures = [f for f in result.figures if f.audit_detail is not None]
    if audit_figures:
        lines.extend(
            [
                "",
                "## audit_only: execution, labels and computability",
                "",
                "A sampled case counts only when the run proves the audit ran on it, and a label only when it is final. Every audit metric needs every sampled label, unless partial.",
                "",
                "| split | audit execution confirmed | excluded cases | final labels scored | metrics |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for f in audit_figures:
            detail = f.audit_detail or {}
            states = detail.get("execution_states")
            executions = (
                ", ".join(f"{state} {count}" for state, count in states.items())
                if isinstance(states, dict) and states
                else "none observed"
            )
            if (
                f.precision.value == "not_computable"
                and f.recall.value == "not_computable"
            ):
                metrics = "not computable: " + "; ".join(
                    sorted({f.precision.reason, f.recall.reason})
                )
            else:
                metrics = (
                    f"precision {shown(f.precision)}, recall {shown(f.recall)}"
                    + (" (partial)" if detail.get("partial") else "")
                )
            lines.append(
                f"| {f.split} | {f.effective_case_count} of {f.declared_case_count} "
                f"sampled cases ({executions}) | {excluded_of(f)} | "
                f"{detail.get('valid_label_count')} of "
                f"{detail.get('expected_label_count')} | {metrics} |"
            )
    else:
        pass
    if result.common_sample:
        lines.extend(
            [
                "",
                "## Technical views on their common effective sample",
                "",
                "| split | common/declared | coverage | "
                + " | ".join(f"{v} precision / recall" for v in TECHNICAL_VIEWS)
                + " |",
                "| --- | --- | --- | "
                + " | ".join("---" for _ in TECHNICAL_VIEWS)
                + " |",
            ]
        )
        for common in result.common_sample:
            cells = []
            for view in TECHNICAL_VIEWS:
                values = common.figures[view]
                p = Metric.model_validate(values["precision"])
                r = Metric.model_validate(values["recall"])
                cells.append(f"{shown(p)} / {shown(r)}")
            lines.append(
                f"| {common.split} | {common.common_case_count}/"
                f"{common.declared_case_count} | {shown(common.coverage)} | "
                + " | ".join(cells)
                + " |"
            )
    else:
        pass
    partial_audit = [
        f
        for f in result.figures
        if f.audit_detail is not None and f.audit_detail.get("partial")
    ]
    if partial_audit:
        lines.append("")
        lines.extend(
            f"audit_only on {f.split} is partial: "
            f"{f.audit_detail.get('valid_label_count')} of "  # type: ignore[union-attr]
            f"{f.audit_detail.get('declared_label_count')} sampled case-rule labels "  # type: ignore[union-attr]
            f"are scored; missing by reason {f.audit_detail.get('missing_by_reason')}."  # type: ignore[union-attr]
            for f in partial_audit
        )
    else:
        pass
    lines.append("")
    lines.append(
        "n/c: not computable; `views.json` gives the reason. legacy repeats the "
        "published scoring; model_only scores the model reviewer on the technical "
        "labels and leaves out every case with a finding of unknown source; "
        "audit_only needs labels of the audit's rules. There is no "
        "end-to-end view yet: it waits for final audit labels."
    )
    warnings = sorted(
        {w for f in result.figures for w in f.warnings}
        | {w for c in result.common_sample for w in c.warnings}
    )
    if warnings:
        lines.append("")
        lines.extend(f"- Warning: {w}" for w in warnings)
    else:
        pass
    lines.append("")
    return "\n".join(lines)
