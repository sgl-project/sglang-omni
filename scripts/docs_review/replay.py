# SPDX-License-Identifier: Apache-2.0
"""Replay historical pull requests through the reviewer and score the findings.

A replay case pins a pull request to the revision a human reviewed, the
materials that existed at the review cutoff, and the defects the human
review found. The reviewer sees only those materials. Its findings are
matched to the labeled defects by the matching module, and the
result is scored with the evaluation module, in total and per split.

A case belongs to the calibration or the held_out split. Figures
on the held-out split are the ones to quote; the calibration split is
the one a reviewer's prompt or skill may have been tuned on.

A human review comment is labeled a defect (the reviewer should find
it), a nit (a finding there counts neither way) or skip (not a
defect; a finding there is a false positive). Cases still marked
unadjudicated are refused, so the checked-in dataset is always one
a person has read.

The summary records the model, its settings and the prompt and policy
versions, so a run is a named baseline that a later run can be compared
with; compare_runs sets several such runs side by side.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, model_validator

from scripts.docs_review.evaluate import (
    EvaluationDefect,
    EvaluationMaterial,
    EvaluationReport,
    EvaluationSample,
    EvaluationThresholds,
    evaluate_samples,
)
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    Ambiguity,
    DefectKind,
    MatchQuestion,
    MatchRecord,
    ReplacedDecision,
    ReplayDefect,
    ScoringProtocol,
    finding_key,
    label_problem,
    label_replacements,
    match_by_evidence,
    match_by_lines,
)
from scripts.docs_review.models import (
    BudgetConfig,
    Clock,
    DocumentationReviewer,
    Finding,
    ModelSettings,
    Report,
    ReviewRequest,
)
from scripts.docs_review.reporting import render_markdown
from scripts.docs_review.review import run_review

if TYPE_CHECKING:
    from scripts.docs_review.adjudicate import Judgement, TextModel

# The fields of a question a person fills in; a question file with any of them set holds answers.
ANSWER_FIELDS = ("decision", "decided_by", "note")
MaterialKind = Literal["pull_request", "comment", "evidence"]
Split = Literal["calibration", "held_out"]
SPLITS: tuple[Split, ...] = ("calibration", "held_out")
LINES_AND_RULE_MATCHING = "file, lines and rule"
# What a run's baseline.json "matching" field says about the scoring
# protocol, for runs written before baseline.json recorded scoring_protocol.
# Only the exact strings replay has written are read; anything else needs
# --scoring.
MATCHING_FIELD_PROTOCOLS: dict[str, ScoringProtocol] = {
    "file and lines": LINES_V1,
    LINES_AND_RULE_MATCHING: LINES_V1,
    "evidence-v2: file, lines and wording, one to one": EVIDENCE_V2,
}
# The rule ids the review skill lets a finding cite; a labeled defect names
# one of them so a finding can be matched by rule.
RULE_IDS = frozenset(
    {
        "DOCS_MATCH_CODE",
        "CLAIMS_HAVE_EVIDENCE",
        "NO_DUPLICATED_SHARED_CONTENT",
        "CONTRIBUTOR_CHECKLIST",
        "PERFORMANCE_EVIDENCE",
        "COOKBOOK_RECIPE",
        "API_CONTRACT",
        "ARCHITECTURE_CONSISTENCY",
        "OTHER",
    }
)


# Why a saved verdict does not score: the label it names is not scored any
# more, or a person decided the finding, which wins when both apply.
TARGET_INVALID = "target_invalid"
SUSPENDED_BY_DECISION = "suspended_by_decision"


class ReplayMaterial(BaseModel):
    """Text the reviewer may see, with the time it became available."""

    kind: MaterialKind
    available_at: datetime
    body: str


class ReplayCase(BaseModel):
    """One historical pull request at the revision a human reviewed."""

    sample_id: str = Field(min_length=1, pattern=r"\S")
    pull_request_number: int = Field(ge=1)
    base_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    head_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    review_cutoff_time: datetime
    split: Split = "held_out"
    title: str = ""
    merged_at: datetime | None = None
    labeled_defects: list[ReplayDefect] = Field(default_factory=list)
    materials: list[ReplayMaterial] = Field(default_factory=list)
    ignored_rule_ids: list[str] = Field(default_factory=list)
    include_paths: list[str] = Field(default_factory=list)
    source: str = ""
    # Free-form groupings, such as the regression set a case belongs to
    # ("dev30") or the kind of problem it probes; not used in scoring.
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_distinct_defects(self) -> ReplayCase:
        defect_ids = [defect.defect_id for defect in self.labeled_defects]
        # A retired id never comes back, so a decision or verdict naming it stays stale.
        still_present = sorted(set(defect_ids) & self.retired_label_ids)
        if len(defect_ids) != len(set(defect_ids)):
            raise ValueError(f"{self.sample_id}: defect ids must be distinct")
        elif still_present:
            raise ValueError(
                f"{self.sample_id}: labels {', '.join(still_present)} are replaced by "
                "another label and must leave the case"
            )
        else:
            return self

    @property
    def retired_label_ids(self) -> set[str]:
        """Ids of labels that a label of this case replaces."""
        return set(label_replacements(self.labeled_defects))

    @property
    def defects(self) -> list[ReplayDefect]:
        return [d for d in self.labeled_defects if d.kind == "defect"]

    @property
    def nits(self) -> list[ReplayDefect]:
        return [d for d in self.labeled_defects if d.kind == "nit"]

    @property
    def unadjudicated(self) -> list[ReplayDefect]:
        return [d for d in self.labeled_defects if d.kind == "unadjudicated"]

    def visible_text(self, kind: MaterialKind) -> str:
        bodies = [
            material.body
            for material in self.materials
            if material.kind == kind
            and material.available_at <= self.review_cutoff_time
        ]
        return "\n\n".join(bodies)

    @property
    def input_sha256(self) -> str:
        """A hash of everything the reviewer is given, and of nothing about the labels or the scoring."""
        reviewer_input = {
            "pull_request_number": self.pull_request_number,
            "base_commit_sha": self.base_commit_sha,
            "head_commit_sha": self.head_commit_sha,
            "title": self.title,
            "pull_request_text": self.visible_text("pull_request"),
            "comment_text": self.visible_text("comment"),
            "evidence_text": self.visible_text("evidence"),
            "include_paths": self.include_paths,
        }
        canonical = json.dumps(reviewer_input, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(kw_only=True)
class CaseResult:
    case: ReplayCase
    report: Report
    sample: EvaluationSample
    matched: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    extra: list[Finding] = field(default_factory=list)
    neutral: list[Finding] = field(default_factory=list)
    ignored: list[Finding] = field(default_factory=list)
    latency_seconds: float = 0.0
    request_count: int | None = None
    # Caught defects whose finding cited the labeled rule (or an accepted
    # alternative).
    rule_agreed: list[str] = field(default_factory=list)
    # Findings the matching rules leave to a person; also in extra until then.
    undecided: list[Finding] = field(default_factory=list)
    matched_if_credited_count: int = 0
    extra_if_credited_count: int = 0
    # What the review was given; None for a saved report that never recorded it.
    input_sha256: str | None = None
    match_records: list[MatchRecord] = field(default_factory=list)
    # Judge verdicts by finding key: same_defect (with the defect id),
    # real_defect (held for human review), not_a_defect (a false positive)
    # or unjudged (the judge failed). Empty without a judge. Every verdict
    # the run saved is kept, also on findings that no longer need it.
    judgements: dict[str, "Judgement"] = field(default_factory=dict)

    def decided_records(self) -> dict[str, MatchRecord]:
        """The match records of the findings a person decided, by finding id, whether the decision is still valid or stale."""
        return {
            record.finding_id: record
            for record in self.match_records
            if record.basis == "person" or record.stale_decision is not None
        }

    def scoring_judgements(self) -> dict[str, "Judgement"]:
        """The verdicts the judged figures use: those on extra findings no person decided."""
        decided = self.decided_records()
        return {
            key: self.judgements[key]
            for key in (finding_key(finding) for finding in self.extra)
            if key in self.judgements and key not in decided
        }

    def judged_sample(self) -> EvaluationSample:
        """The sample with the judge's verdicts applied to the extra findings.

        A finding the judge says reports a labeled defect counts as that
        defect, and one that reports a label since downgraded to a nit counts
        neither way, as a person's decision naming it does; one it says is a
        real unlabeled defect is held for human review and counts neither
        way; the rest stay false positives. An unjudged finding keeps its
        strict status, so a failing judge cannot improve the judged figures.
        Nor can a stale verdict: one that names a label the case no longer
        scores (deleted, now skip, or replaced) keeps the finding a false
        positive, and stale_judgements lists it for another look. A person's
        decision outranks any verdict: a finding a person decided keeps its
        strict status, a stale decision included, until a person decides it
        again.
        """
        predicted = [
            d
            for d in self.sample.predicted_defects
            if not d.defect_id.startswith("unlabeled-")
        ]
        caught = {d.defect_id for d in predicted}
        defect_by_id = {d.defect_id: d for d in self.case.defects}
        nit_ids = {d.defect_id for d in self.case.nits}
        scoring = self.scoring_judgements()
        unlabeled = 0
        for finding in self.extra:
            judgement = scoring.get(finding_key(finding))
            if (
                judgement is not None
                and judgement.verdict == "same_defect"
                and judgement.defect_id in defect_by_id
            ):
                if judgement.defect_id not in caught:
                    defect = defect_by_id[judgement.defect_id]
                    predicted.append(defect.labeled())
                    caught.add(defect.defect_id)
                else:
                    pass
            elif judgement is not None and (
                judgement.verdict == "real_defect"
                or (
                    judgement.verdict == "same_defect"
                    and judgement.defect_id in nit_ids
                )
            ):
                pass
            else:
                unlabeled += 1
                predicted.append(
                    EvaluationDefect(
                        defect_id=f"unlabeled-{unlabeled}",
                        rule_id=finding.rule_id,
                        file_path=finding.file_path,
                    )
                )
        return self.sample.model_copy(update={"predicted_defects": predicted})

    def stale_judgements(self) -> list[dict[str, object]]:
        """The saved verdicts that do not score, each once, with a reason code.

        suspended_by_decision: a person decided the finding (a label, none,
        or a decision that is now stale), so the decision scores it and the
        verdict does not; this code wins when both apply. target_invalid: a
        same_defect verdict on an extra finding names a label the case no
        longer scores (deleted, now skip, or replaced by a new label); a
        downgrade to nit keeps the verdict, which then counts neither way.
        The verdicts themselves stay in the case summary; this says why each
        one does not apply, so a person or the judge can look again.
        """
        decided = self.decided_records()
        extra_ids = {finding_key(finding) for finding in self.extra}
        kind_by_id = {d.defect_id: d.kind for d in self.case.labeled_defects}
        replaced_by = label_replacements(self.case.labeled_defects)
        stale: list[dict[str, object]] = []
        for key in dict.fromkeys(finding_key(f) for f in self.report.findings):
            judgement = self.judgements.get(key)
            record = decided.get(key)
            reason: str | None
            if judgement is None:
                continue
            elif record is not None and record.stale_decision is not None:
                code = SUSPENDED_BY_DECISION
                reason = (
                    f"a person's decision on the finding is stale "
                    f"({record.stale_reason}); it stays a false positive until a "
                    "person decides it again"
                )
            elif record is not None:
                code = SUSPENDED_BY_DECISION
                reason = (
                    "a person decided the finding reports "
                    f"{record.defect_id or 'no label'}; that decision scores it"
                )
            elif key not in extra_ids or judgement.verdict != "same_defect":
                continue
            elif judgement.defect_id:
                code = TARGET_INVALID
                reason = label_problem(judgement.defect_id, kind_by_id, replaced_by)
            else:
                code = TARGET_INVALID
                reason = "the verdict names no label"
            if reason is None:
                continue
            else:
                pass
            stale.append(
                {
                    "sample_id": self.case.sample_id,
                    "head_commit_sha": self.case.head_commit_sha,
                    "finding_id": key,
                    "verdict": judgement.verdict,
                    "defect_id": judgement.defect_id,
                    "judge_reason": judgement.reason,
                    "reason_code": code,
                    "stale_reason": reason,
                }
            )
        return stale

    def stale_match_decisions(self) -> list[dict[str, object]]:
        """A person's match decisions that name a label the case no longer scores; their findings are asked again in undecided.json."""
        return [
            {
                "sample_id": self.case.sample_id,
                "head_commit_sha": self.case.head_commit_sha,
                "finding_id": record.finding_id,
                "decision": record.stale_decision,
                "stale_reason": record.stale_reason,
            }
            for record in self.match_records
            if record.stale_decision is not None
        ]

    @property
    def complete(self) -> bool:
        return self.report.execution == "complete"

    @property
    def findings_sha256(self) -> str | None:
        """A hash of the scored findings, so a copied run can be told from a repeat."""
        scored = [f for f in self.report.findings if f not in self.ignored]
        if not scored:
            return None
        else:
            text = json.dumps([f.model_dump(mode="json") for f in scored])
            return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, object]:
        return {
            "sample_id": self.case.sample_id,
            "pull_request_number": self.case.pull_request_number,
            "base_commit_sha": self.case.base_commit_sha,
            "head_commit_sha": self.case.head_commit_sha,
            "input_sha256": self.input_sha256,
            "split": self.case.split,
            "execution": self.report.execution,
            "incomplete_reason": self.report.incomplete_reason,
            "labeled": [defect.defect_id for defect in self.case.defects],
            "matched": list(self.matched),
            "rule_agreed": list(self.rule_agreed),
            "missed": list(self.missed),
            "extra_count": len(self.extra),
            "neutral_count": len(self.neutral),
            "ignored_count": len(self.ignored),
            "undecided_count": len(self.undecided),
            "matched_if_credited_count": self.matched_if_credited_count,
            "extra_if_credited_count": self.extra_if_credited_count,
            "findings_sha256": self.findings_sha256,
            "usage_cost_cents": self.report.usage_cost_cents,
            "latency_seconds": round(self.latency_seconds, 3),
            "request_count": self.request_count,
            "judgements": {
                key: judgement.model_dump(mode="json")
                for key, judgement in self.judgements.items()
            },
        }


@dataclass(kw_only=True)
class ReplayRun:
    results: list[CaseResult]
    evaluation: EvaluationReport
    evaluations_by_split: dict[str, EvaluationReport]
    samples: list[EvaluationSample]
    judged_evaluation: EvaluationReport | None = None
    judged_by_split: dict[str, EvaluationReport] = field(default_factory=dict)


def case_files(path: Path) -> list[Path]:
    """The case file, or every *.json file of a case directory, in name order."""
    if path.is_dir():
        return sorted(p for p in path.glob("*.json") if p.is_file())
    else:
        return [path]


def pull_request_splits(cases: list[ReplayCase]) -> dict[int, Split]:
    """The split of every pull request; refuses one whose revisions are in both."""
    split_by_pull_request: dict[int, Split] = {}
    mixed: set[int] = set()
    for case in cases:
        split = split_by_pull_request.setdefault(case.pull_request_number, case.split)
        if split != case.split:
            mixed.add(case.pull_request_number)
        else:
            pass
    if mixed:
        raise ValueError(
            "pull requests with revisions in both splits: "
            + ", ".join(f"#{number}" for number in sorted(mixed))
            + "; put each in one with the split command"
        )
    else:
        return split_by_pull_request


def load_cases(path: Path, allow_unadjudicated: bool = False) -> list[ReplayCase]:
    """Load cases from one JSON list or from a directory of them."""
    cases: list[ReplayCase] = []
    for file in case_files(path):
        raw: object = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{file}: cases file must be a JSON list")
        else:
            cases.extend(ReplayCase.model_validate(entry) for entry in raw)
    sample_ids = [case.sample_id for case in cases]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample ids must be distinct")
    else:
        pass
    pending = [case.sample_id for case in cases if case.unadjudicated]
    if pending and not allow_unadjudicated:
        raise ValueError(
            "cases with unadjudicated review comments cannot be scored; "
            "label each as defect, nit or skip first: " + ", ".join(pending)
        )
    elif not allow_unadjudicated:
        pull_request_splits(cases)
    else:
        pass
    return cases


def label_kinds_by_case(
    cases: list[ReplayCase],
) -> dict[tuple[str, str], dict[str, DefectKind]]:
    """Every current label of each case and its kind, by sample id and head commit."""
    return {
        (case.sample_id, case.head_commit_sha): {
            label.defect_id: label.kind for label in case.labeled_defects
        }
        for case in cases
    }


def label_replacements_by_case(
    cases: list[ReplayCase],
) -> dict[tuple[str, str], dict[str, list[str]]]:
    """Each retired label id of each case and the labels that replace it, by sample id and head commit."""
    return {
        (case.sample_id, case.head_commit_sha): label_replacements(case.labeled_defects)
        for case in cases
    }


def dataset_fingerprint(cases: list[ReplayCase]) -> str:
    """A hash of the cases' content, independent of file layout and line endings."""
    canonical = json.dumps(
        [c.model_dump(mode="json") for c in sorted(cases, key=lambda c: c.sample_id)],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def labels_fingerprint(cases: list[ReplayCase]) -> str:
    """A hash of the labels alone, so a run can tell a label change from a new case."""
    canonical = json.dumps(
        {
            c.sample_id: sorted(
                (d.model_dump(mode="json") for d in c.labeled_defects),
                key=lambda label: str(label["defect_id"]),
            )
            for c in cases
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def manifest_path(cases_path: Path) -> Path:
    """replay_cases/ is described by replay_cases.manifest.json next to it."""
    return cases_path.with_name(cases_path.stem + ".manifest.json")


def freeze_dataset(
    cases_path: Path,
    version: str,
    frozen_at: datetime,
    annotation_protocol: str | None = None,
    scoring_protocol: str | None = None,
    previous_revision: str | None = None,
) -> dict[str, object]:
    """Record a version of the dataset: its fingerprint and the cases per split.

    The annotation and scoring protocol versions are recorded next to the
    dataset version, and a manifest being replaced is kept as previous
    with the git revision where it can still be checked out.
    """
    cases = load_cases(cases_path)
    manifest: dict[str, object] = {
        "version": version,
        "frozen_at": frozen_at.isoformat(),
        "cases_sha256": dataset_fingerprint(cases),
        "labels_sha256": labels_fingerprint(cases),
        "case_count": len(cases),
        "pull_request_count": len({c.pull_request_number for c in cases}),
        "splits": {
            split: sorted(c.sample_id for c in cases if c.split == split)
            for split in SPLITS
        },
    }
    if annotation_protocol is not None:
        manifest["annotation_protocol"] = annotation_protocol
    else:
        pass
    if scoring_protocol is not None:
        manifest["scoring_protocol"] = scoring_protocol
    else:
        pass
    existing = manifest_path(cases_path)
    if existing.exists():
        earlier: object = json.loads(existing.read_text(encoding="utf-8"))
        if (
            isinstance(earlier, dict)
            and earlier.get("version") == version
            and earlier.get("cases_sha256") != manifest["cases_sha256"]
        ):
            raise ValueError(
                f"{version} is already frozen with other cases "
                f"({str(earlier.get('cases_sha256'))[:12]}); use a new version name"
            )
        elif isinstance(earlier, dict) and earlier.get("version") != version:
            manifest["previous"] = {
                "version": earlier.get("version"),
                "cases_sha256": earlier.get("cases_sha256"),
                "frozen_at": earlier.get("frozen_at"),
                "git_revision": previous_revision,
            }
        else:
            pass
    else:
        pass
    manifest_path(cases_path).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def dataset_version(
    cases_path: Path | None, cases: list[ReplayCase]
) -> dict[str, object]:
    """Which frozen version these cases are, or that they differ from it, with the fingerprints of the cases and of their labels."""
    fingerprint = dataset_fingerprint(cases)
    labels = labels_fingerprint(cases)
    manifest_file = manifest_path(cases_path) if cases_path else None
    if manifest_file is None or not manifest_file.exists():
        return {
            "version": "unversioned",
            "cases_sha256": fingerprint,
            "labels_sha256": labels,
        }
    else:
        pass
    manifest: object = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert isinstance(manifest, dict)
    pull_request_splits(cases)
    if manifest.get("cases_sha256") == fingerprint:
        version = str(manifest["version"])
    else:
        version = f"{manifest['version']}+modified"
    return {"version": version, "cases_sha256": fingerprint, "labels_sha256": labels}


def commit_is_present(repository: Path, commit_sha: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", f"{commit_sha}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def fetch_ref(repository: Path, remote: str, ref: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repository), "fetch", "--no-tags", remote, ref],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def fetch_pull_request(repository: Path, remote: str, pull_request_number: int) -> None:
    """Fetch the pull request head so a squash-merged revision is reachable."""
    if not fetch_ref(repository, remote, f"refs/pull/{pull_request_number}/head"):
        raise RuntimeError(
            f"could not fetch refs/pull/{pull_request_number}/head from {remote}"
        )
    else:
        pass


def ensure_commits(repository: Path, case: ReplayCase, remote: str) -> None:
    """Make the base and head reachable, from the pull request head or by sha.

    A revision that a later force-push replaced is not under
    refs/pull/<number>/head any more, but GitHub still serves it when
    asked for by its sha.
    """
    commits = (case.base_commit_sha, case.head_commit_sha)
    if all(commit_is_present(repository, commit) for commit in commits):
        return
    else:
        fetch_pull_request(repository, remote, case.pull_request_number)
    for commit in commits:
        if not commit_is_present(repository, commit):
            fetch_ref(repository, remote, commit)
        else:
            pass
    missing = [
        commit for commit in commits if not commit_is_present(repository, commit)
    ]
    if missing:
        raise RuntimeError(
            f"{case.sample_id}: commits not found after fetching "
            f"refs/pull/{case.pull_request_number}/head and the shas from {remote}: "
            + ", ".join(missing)
        )
    else:
        pass


def score_report(
    case: ReplayCase,
    report: Report,
    scoring: ScoringProtocol,
    require_rule: bool = False,
    decisions: dict[str, str] | None = None,
    disputed_groups: list[Finding] | None = None,
) -> CaseResult:
    """Match a report's findings to the case's labels; each unmatched finding becomes its own id."""
    if scoring == LINES_V1:
        match = match_by_lines(
            case.labeled_defects, report.findings, case.ignored_rule_ids, require_rule
        )
    else:
        match = match_by_evidence(
            case.labeled_defects, report.findings, case.ignored_rule_ids, decisions
        )
    if disputed_groups:
        # One undecided prediction per group, with no label chosen for it.
        match.extra.extend(disputed_groups)
        match.undecided.extend(disputed_groups)
        report = report.model_copy(
            update={"findings": [*report.findings, *disputed_groups]}
        )
        match.matched_if_credited_count = min(
            len(case.defects), match.matched_if_credited_count + len(disputed_groups)
        )
    else:
        pass
    sample = EvaluationSample(
        sample_id=case.sample_id,
        review_cutoff_time=case.review_cutoff_time,
        labeled_defects=[defect.labeled() for defect in case.defects],
        predicted_defects=[
            *(d.labeled() for d in case.defects if d.defect_id in match.matched),
            *(
                EvaluationDefect(
                    defect_id=f"unlabeled-{number}",
                    rule_id=finding.rule_id,
                    file_path=finding.file_path,
                )
                for number, finding in enumerate(match.extra, start=1)
            ),
        ],
        materials=[
            EvaluationMaterial(available_at=material.available_at, body=material.body)
            for material in case.materials
        ],
    )
    return CaseResult(
        case=case,
        report=report,
        sample=sample,
        matched=match.matched,
        missed=match.missed,
        extra=match.extra,
        neutral=match.neutral,
        ignored=match.ignored,
        rule_agreed=match.rule_agreed,
        undecided=match.undecided,
        matched_if_credited_count=match.matched_if_credited_count,
        extra_if_credited_count=match.extra_if_credited_count,
        match_records=match.records,
    )


def build_request(
    case: ReplayCase,
    repository: Path,
    ledger_path: Path,
    model_settings: ModelSettings | None,
    budget: BudgetConfig | None,
) -> ReviewRequest:
    """Build the request with the fields this reviewer version accepts.

    The reviewer's request type has changed between versions: one takes
    comments and evidence as separate texts, another takes a title and
    folds everything else into the pull request text. The replay passes
    what exists, so the same case file scores either reviewer.
    """
    accepted = {f.name for f in dataclasses.fields(ReviewRequest)}
    pull_request_text = case.visible_text("pull_request")
    comment_text = case.visible_text("comment")
    evidence_text = case.visible_text("evidence")
    arguments: dict[str, object] = {
        "repository": repository,
        "base_commit_sha": case.base_commit_sha,
        "head_commit_sha": case.head_commit_sha,
        "pull_request_number": case.pull_request_number,
        "model_settings": model_settings,
        "budget": budget,
        "ledger_path": ledger_path,
        # A replay is deliberate: a second revision of the same pull request
        # in one ledger is a follow-up round, not an unauthorized retry.
        "follow_up_authorized": True,
    }
    if "comment_text" in accepted:
        arguments["comment_text"] = comment_text
    elif comment_text:
        pull_request_text += "\n\n## Comments before the review\n\n" + comment_text
    else:
        pass
    if "evidence_text" in accepted:
        arguments["evidence_text"] = evidence_text
    elif evidence_text:
        pull_request_text += "\n\n## Evidence\n\n" + evidence_text
    else:
        pass
    arguments["pull_request_text"] = pull_request_text
    if "pull_request_title" in accepted:
        arguments["pull_request_title"] = case.title
    else:
        pass
    if "include_paths" in accepted:
        arguments["include_paths"] = list(case.include_paths)
    else:
        pass
    return ReviewRequest(**{k: v for k, v in arguments.items() if k in accepted})


def replay_case(
    case: ReplayCase,
    repository: Path,
    ledger_path: Path,
    model_settings: ModelSettings | None,
    budget: BudgetConfig | None,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
    require_rule: bool = False,
    scoring: ScoringProtocol = EVIDENCE_V2,
) -> CaseResult:
    request = build_request(case, repository, ledger_path, model_settings, budget)
    requests_before = request_count_of(reviewer)
    started = time.perf_counter()
    report = run_review(request, reviewer, clock).report
    latency = time.perf_counter() - started
    requests_after = request_count_of(reviewer)
    if requests_before is None or requests_after is None:
        request_count = None
    else:
        request_count = requests_after - requests_before
    result = score_report(case, report, scoring, require_rule)
    result.input_sha256 = case.input_sha256
    result.latency_seconds = latency
    result.request_count = request_count
    return result


def judge_finding(
    judge: "TextModel", case: ReplayCase, finding: Finding
) -> "Judgement":
    from scripts.docs_review.adjudicate import judge_finding as judge_one

    return judge_one(judge, case, finding)


def failed_case(case: ReplayCase, reason: str) -> CaseResult:
    """An incomplete result for a case the replay could not review."""
    report = Report(
        advisory=True,
        execution="incomplete",
        outcome="incomplete",
        review_input_sha256="",
        policy_version="",
        prompt_version="",
        repository_identity="",
        base_commit_sha=case.base_commit_sha,
        head_commit_sha=case.head_commit_sha,
        merge_base_commit_sha="",
        reviewed_paths=[],
        findings=[],
        check_results=[],
        author_confirmation="",
        usage_cost_cents=0,
        incomplete_reason=reason[:500],
    )
    sample = EvaluationSample(
        sample_id=case.sample_id,
        review_cutoff_time=case.review_cutoff_time,
        labeled_defects=[defect.labeled() for defect in case.defects],
        predicted_defects=[],
        materials=[],
    )
    return CaseResult(
        case=case,
        report=report,
        sample=sample,
        missed=[d.defect_id for d in case.defects],
    )


def request_count_of(reviewer: object) -> int | None:
    count = getattr(reviewer, "request_count", None)
    if isinstance(count, int):
        return count
    else:
        return None


def run_replay(
    cases: list[ReplayCase],
    repository: Path,
    ledger_path: Path,
    output_directory: Path,
    thresholds: EvaluationThresholds,
    model_settings: ModelSettings | None,
    budget: BudgetConfig | None,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
    remote: str = "origin",
    judge: "TextModel | None" = None,
    workers: int = 1,
    require_rule: bool = False,
    cases_path: Path | None = None,
    judge_model_name: str | None = None,
    scoring: ScoringProtocol = EVIDENCE_V2,
) -> ReplayRun:
    """Replay every case and score it.

    ledger_path is a directory with one ledger per case. A shared
    ledger would refuse the third review round of one pull request and
    would serialize parallel workers; one per case keeps each case's cache
    and spend separate. Revisions are fetched first, one case at a time,
    because concurrent fetches contend for the same git lock; the reviews
    then run on up to workers threads, and results keep case order.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    ledger_path.mkdir(parents=True, exist_ok=True)
    # Before any review: what the reviewer files were when the model was called.
    dirty_files = reviewer_dirty_files()
    for case in cases:
        ensure_commits(repository, case, remote)

    def run_one(case: ReplayCase) -> CaseResult:
        try:
            result = replay_case(
                case,
                repository,
                ledger_path / f"{case.sample_id}.sqlite",
                model_settings,
                budget,
                reviewer,
                clock,
                require_rule,
                scoring,
            )
        except (OSError, RuntimeError, ValueError) as error:
            # One case that cannot be collected (for example a command line
            # longer than the platform allows) must not stop the run.
            result = failed_case(case, f"replay error: {type(error).__name__}: {error}")
            result.input_sha256 = case.input_sha256
        if judge is not None and result.complete:
            result.judgements = {
                finding_key(finding): judge_finding(judge, case, finding)
                for finding in result.extra
            }
        else:
            pass
        write_case_output(output_directory / case.sample_id, result)
        return result

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, cases))
    else:
        results = [run_one(case) for case in cases]
    settings = model_settings.model_dump(mode="json") if model_settings else {}
    return finish_run(
        results,
        output_directory,
        thresholds,
        settings,
        require_rule=require_rule,
        judged=judge is not None,
        call_cost_cents=budget.call_cost_cents if budget else None,
        dataset=dataset_version(cases_path, cases),
        reviewer_commit=checkout_commit_sha(),
        judge_model_name=judge_model_name,
        scoring=scoring,
        reviewer_dirty_files=dirty_files,
    )


def matching_description(scoring: ScoringProtocol, require_rule: bool) -> str:
    """The matching rules a run was scored with, as baseline.json records them."""
    if scoring == EVIDENCE_V2:
        return "evidence-v2: file, lines and wording, one to one"
    elif require_rule:
        return LINES_AND_RULE_MATCHING
    else:
        return "file and lines"


def match_decisions_fingerprint(
    decisions: dict[tuple[str, str], dict[str, str]] | None,
) -> str | None:
    """A hash of every decision given, over all the cases the files cover; None without decisions."""
    if decisions:
        return hashlib.sha256(
            json.dumps(
                sorted(
                    [*case, *entry]
                    for case, by_finding in decisions.items()
                    for entry in by_finding.items()
                )
            ).encode()
        ).hexdigest()
    else:
        return None


def finish_run(
    results: list[CaseResult],
    output_directory: Path,
    thresholds: EvaluationThresholds,
    settings: dict[str, object],
    require_rule: bool,
    judged: bool,
    call_cost_cents: int | None = None,
    dataset: dict[str, object] | None = None,
    reviewer_commit: str | None = None,
    judge_model_name: str | None = None,
    scoring: ScoringProtocol = EVIDENCE_V2,
    match_decisions_sha256: str | None = None,
    scoring_protocol_source: str = "",
    run_id: str | None = None,
    reviewer_dirty_files: list[str] | None = None,
    unscored_reports: list[dict[str, object]] | None = None,
) -> ReplayRun:
    """Score the results and write every output file of a run.

    reviewer_commit and run_id name the run that called the model; a rescore passes them on, and only the scoring fields describe the checkout that scored. reviewer_dirty_files are the reviewer files that had uncommitted changes when the run called the model (None when that is not known); a rescore passes them on too.
    """
    complete = [result for result in results if result.complete]
    samples = [result.sample for result in complete]
    evaluation = evaluate_samples(samples, thresholds)
    by_split = {
        split: evaluate_samples(
            [r.sample for r in complete if r.case.split == split], thresholds
        )
        for split in SPLITS
    }
    if judged:
        judged_evaluation: EvaluationReport | None = evaluate_samples(
            [r.judged_sample() for r in complete], thresholds
        )
        judged_by_split = {
            split: evaluate_samples(
                [r.judged_sample() for r in complete if r.case.split == split],
                thresholds,
            )
            for split in SPLITS
        }
    else:
        judged_evaluation = None
        judged_by_split = {}
    (output_directory / "dataset.json").write_text(
        json.dumps([sample.model_dump(mode="json") for sample in samples], indent=2)
        + "\n",
        encoding="utf-8",
    )
    # The visible materials of every sample are already in dataset.json;
    # repeating them in each figure block made this file megabytes long.
    slim = {"visible_material_by_sample"}
    evaluation_json: dict[str, object] = {
        "total": evaluation.model_dump(mode="json", exclude=slim),
        "splits": {
            split: report.model_dump(mode="json", exclude=slim)
            for split, report in by_split.items()
        },
    }
    if judged_evaluation is not None:
        evaluation_json["judged"] = {
            "total": judged_evaluation.model_dump(mode="json", exclude=slim),
            "splits": {
                split: report.model_dump(mode="json", exclude=slim)
                for split, report in judged_by_split.items()
            },
        }
    else:
        pass
    (output_directory / "evaluation.json").write_text(
        json.dumps(evaluation_json, indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "cases.json").write_text(
        json.dumps([result.summary() for result in results], indent=2) + "\n",
        encoding="utf-8",
    )
    write_match_files(complete, output_directory)
    baseline = describe_baseline(results, settings)
    baseline["matching"] = matching_description(scoring, require_rule)
    baseline["undecided_count"] = sum(len(r.undecided) for r in complete)
    baseline["match_decisions_sha256"] = match_decisions_sha256
    if unscored_reports:
        baseline["unscored_reports"] = unscored_reports
    else:
        pass
    baseline["scoring_code_sha256"] = scoring_code_sha256()
    baseline["reviewer_commit_sha"] = reviewer_commit
    if reviewer_dirty_files is not None:
        # The commit alone does not say what ran when reviewer files were edited.
        baseline["reviewer_files_dirty"] = bool(reviewer_dirty_files)
        baseline["reviewer_dirty_files"] = reviewer_dirty_files
    else:
        pass
    baseline["judge_model_name"] = judge_model_name
    baseline["judge_is_reviewer_model"] = (
        judge_model_name is not None and judge_model_name == baseline["model_name"]
    )
    baseline["model_config_sha256"] = model_config_fingerprint(settings)
    baseline["run_id"] = run_id or (
        f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-"
        f"{str(baseline['model_config_sha256'])[:8]}"
    )
    baseline["scoring_protocol"] = scoring
    if scoring_protocol_source:
        baseline["scoring_protocol_source"] = scoring_protocol_source
    baseline["scoring_commit_sha"] = checkout_commit_sha()
    baseline["call_cost_cents"] = call_cost_cents
    baseline["dataset"] = dataset or {"version": "unversioned"}
    (output_directory / "baseline.json").write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "replay.md").write_text(
        render_replay(
            results, evaluation, by_split, baseline, judged_evaluation, judged_by_split
        ),
        encoding="utf-8",
    )
    return ReplayRun(
        results=results,
        evaluation=evaluation,
        evaluations_by_split=by_split,
        samples=samples,
        judged_evaluation=judged_evaluation,
        judged_by_split=judged_by_split,
    )


def resolve_scoring_protocol(
    explicit: str | None,
    baseline: dict[str, object],
    *,
    origin: str = "given with --scoring",
) -> tuple[ScoringProtocol, str]:
    """The scoring protocol for a saved run, and where it came from.

    In order: the protocol asked for; the run's scoring_protocol; a matching
    field of an older run that names one protocol; otherwise an error, never
    a silent default.
    """
    recorded = baseline.get("scoring_protocol")
    matching = baseline.get("matching")
    historical = (
        MATCHING_FIELD_PROTOCOLS.get(matching) if isinstance(matching, str) else None
    )
    metadata = f"scoring_protocol={recorded!r}, matching={matching!r}"
    if explicit is not None:
        if explicit not in (LINES_V1, EVIDENCE_V2):
            raise ValueError(f"unknown scoring protocol {explicit!r}")
        source = f"{origin} {explicit}"
        if (recorded is not None and recorded != explicit) or (
            matching is not None and historical != explicit
        ):
            source += f" (overrides {metadata})"
        return explicit, source  # type: ignore[return-value]
    if recorded is not None and recorded not in (LINES_V1, EVIDENCE_V2):
        raise ValueError(f"unknown scoring_protocol ({metadata}); pass --scoring")
    if matching is not None and historical is None:
        raise ValueError(f"unknown matching ({metadata}); pass --scoring")
    if recorded is not None:
        if historical is not None and historical != recorded:
            raise ValueError(
                f"conflicting scoring settings ({metadata}); pass --scoring"
            )
        return recorded, "the run's scoring_protocol"  # type: ignore[return-value]
    if historical is not None:
        return historical, f"the run's matching field {matching!r}"
    raise ValueError("the run records no readable protocol; pass --scoring")


def holds_answers(questions_path: Path) -> bool:
    if questions_path.exists():
        try:
            entries: object = json.loads(questions_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            # A file the command cannot read as questions may still hold answers someone typed.
            entries = None
    else:
        entries = []
    # A note or a name typed before the decision is a person's work as much as the decision.
    return not isinstance(entries, list) or any(
        not isinstance(entry, dict) or any(entry.get(name) for name in ANSWER_FIELDS)
        for entry in entries
    )


def report_entries(
    run_directory: Path, baseline: dict[str, object]
) -> dict[str, dict[str, object]]:
    """Read original report metadata independently of which cases a previous rescore could score."""
    summary: object = json.loads(
        (run_directory / "cases.json").read_text(encoding="utf-8")
    )
    unscored = baseline.get("unscored_reports", [])
    if not isinstance(summary, list) or not isinstance(unscored, list):
        raise ValueError(f"{run_directory}: not a replay output directory")
    else:
        entries = {str(entry["sample_id"]): entry for entry in summary + unscored}
    if len(entries) != len(summary) + len(unscored):
        raise ValueError(f"{run_directory}: cases.json repeats a sample id")
    else:
        return entries


def preserve_report(directory: Path, raw_report: bytes) -> None:
    """Keep the exact bytes a source record hashes, including when rescoring in place."""
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "report.json"
    if not report_path.exists():
        with report_path.open("xb") as output:
            output.write(raw_report)
    elif report_path.read_bytes() != raw_report:
        raise ValueError(f"{report_path} already holds a different report")
    else:
        pass


def rescore_run(
    cases: list[ReplayCase],
    run_directory: Path,
    output_directory: Path,
    thresholds: EvaluationThresholds,
    latency_from: Path | None = None,
    require_rule: bool | None = None,
    cases_path: Path | None = None,
    scoring: ScoringProtocol | None = None,
    decisions: dict[tuple[str, str], dict[str, str]] | None = None,
    allow_unverified_inputs: bool = False,
    replaced_decisions: list[ReplacedDecision] | None = None,
    decision_files: list[Path] | None = None,
) -> ReplayRun:
    """Score a finished run's reports against the current labels.

    No model is called. Use it after labels change, for example once a
    person has reviewed the run's unmatched findings, so the same reviewer
    output is scored against the corrected ground truth. Latency and
    request counts come from the run, or from latency_from for cases
    whose review there was not served from a cache. lines-v1 follows the
    run on the rule unless require_rule is given. decisions are a person's
    answers to the matches evidence-v2 left undecided.

    A report is reused only for the input it reviewed. A case whose commits,
    title or visible text changed is listed in coverage.json as needing a
    fresh replay. A report from before runs recorded their input cannot be
    checked beyond its commits and is left out unless
    allow_unverified_inputs is set; coverage.json lists it either way.

    replaced_decisions are stale decisions that a later decision replaced
    (see resolve_match_decisions); coverage.json lists them when there are any.
    """
    if decisions and scoring == LINES_V1:
        raise ValueError("match decisions need the evidence-v2 scoring")
    else:
        pass
    from scripts.docs_review.adjudicate import Judgement

    baseline: object = json.loads(
        (run_directory / "baseline.json").read_text(encoding="utf-8")
    )
    if not isinstance(baseline, dict):
        raise ValueError(f"{run_directory}: not a replay output directory")
    elif holds_answers(output_directory / "undecided.json"):
        raise ValueError(f"{output_directory / 'undecided.json'} holds answers")
    else:
        by_id = report_entries(run_directory, baseline)
    if scoring is None:
        if (
            baseline.get("matching") is not None
            or baseline.get("scoring_protocol") is not None
        ):
            resolve_scoring_protocol(None, baseline)
        scoring = EVIDENCE_V2
        _, protocol_source = resolve_scoring_protocol(
            scoring, baseline, origin="rescore default"
        )
    else:
        _, protocol_source = resolve_scoring_protocol(scoring, baseline)
    recorded_rule = baseline.get("matching") == LINES_AND_RULE_MATCHING
    if scoring == LINES_V1 and recorded_rule and require_rule is False:
        raise ValueError("cannot disable the recorded rule requirement for lines-v1")
    require_rule = scoring == LINES_V1 and (recorded_rule or bool(require_rule))
    earlier: dict[str, dict[str, object]] = {}
    if latency_from is not None:
        raw: object = json.loads(
            (latency_from / "cases.json").read_text(encoding="utf-8")
        )
        if isinstance(raw, list):
            earlier = {str(entry["sample_id"]): entry for entry in raw}
        else:
            pass
    else:
        pass
    # A derived artifact must never write through a link to raw evidence or a decision file.
    outputs = [
        output_directory / name
        for name in (
            "dataset.json",
            "evaluation.json",
            "cases.json",
            "matches.json",
            "undecided.json",
            "baseline.json",
            "replay.md",
            "coverage.json",
        )
    ]
    outputs.extend(output_directory / case.sample_id / "report.md" for case in cases)
    for path in outputs:
        if path.is_symlink() or (
            path.exists()
            and (
                path.stat().st_nlink > 1
                or any(path.samefile(source) for source in decision_files or [])
            )
        ):
            raise ValueError(
                f"{path}: linked output or match decision, use a fresh directory"
            )
        else:
            pass
    results: list[CaseResult] = []
    unscored_reports: list[dict[str, object]] = []
    judged = False
    without_output: list[str] = []
    fresh_replay_required: dict[str, str] = {}
    unverified_inputs: list[str] = []
    for case in cases:
        entry = by_id.get(case.sample_id)
        report_path = run_directory / case.sample_id / "report.json"
        if entry is None or not report_path.exists():
            without_output.append(case.sample_id)
            continue
        else:
            pass
        raw_report = report_path.read_bytes()
        report = Report.model_validate_json(raw_report.decode("utf-8-sig"))
        recorded_input = entry.get("input_sha256")
        if (report.base_commit_sha, report.head_commit_sha) != (
            case.base_commit_sha,
            case.head_commit_sha,
        ):
            fresh_replay_required[case.sample_id] = "the report reviewed other commits"
        elif recorded_input is None:
            unverified_inputs.append(case.sample_id)
        elif recorded_input != case.input_sha256:
            fresh_replay_required[case.sample_id] = (
                "the title or the text visible to the reviewer changed"
            )
        else:
            pass
        if case.sample_id in fresh_replay_required or (
            recorded_input is None and not allow_unverified_inputs
        ):
            preserve_report(output_directory / case.sample_id, raw_report)
            unscored_reports.append(
                {
                    name: entry[name]
                    for name in (
                        "sample_id",
                        "input_sha256",
                        "judgements",
                        "latency_seconds",
                        "request_count",
                        "tool_call_count",
                        "token_count",
                        "usage_cost_cents",
                        "incomplete_reason",
                        "execution",
                    )
                    if name in entry
                }
            )
            continue
        else:
            pass
        timing = earlier.get(case.sample_id, entry)
        if timing.get("execution") != "complete":
            timing = entry
        else:
            pass
        judgements = {
            str(key): Judgement.model_validate(value)
            for key, value in dict(entry.get("judgements") or {}).items()
        }
        judged = judged or bool(judgements)
        result = score_report(
            case,
            report,
            scoring,
            require_rule,
            (decisions or {}).get((case.sample_id, case.head_commit_sha)),
        )
        result.latency_seconds = float(str(timing.get("latency_seconds") or 0.0))
        result.request_count = timing.get("request_count")  # type: ignore[assignment]
        result.input_sha256 = (
            recorded_input if isinstance(recorded_input, str) else None
        )
        # Every saved verdict, also on findings that no longer need it, so that
        # scoring this output again equals scoring the run.
        result.judgements = judgements
        write_case_output(
            output_directory / case.sample_id, result, raw_report=raw_report
        )
        results.append(result)
    output_directory.mkdir(parents=True, exist_ok=True)
    settings = dict(baseline.get("model_settings") or {})
    unit = baseline.get("call_cost_cents")
    reviewer_commit = baseline.get("reviewer_commit_sha")
    judge_model_name = baseline.get("judge_model_name")
    run_id = baseline.get("run_id")
    dirty_files = baseline.get("reviewer_dirty_files")
    run = finish_run(
        results,
        output_directory,
        thresholds,
        settings,
        require_rule,
        judged,
        call_cost_cents=unit if isinstance(unit, int) else None,
        dataset=dataset_version(cases_path, cases),
        reviewer_commit=reviewer_commit if isinstance(reviewer_commit, str) else None,
        judge_model_name=(
            judge_model_name if isinstance(judge_model_name, str) else None
        ),
        scoring=scoring,
        run_id=run_id if isinstance(run_id, str) else None,
        scoring_protocol_source=protocol_source,
        reviewer_dirty_files=(
            [str(name) for name in dirty_files]
            if isinstance(dirty_files, list)
            else None
        ),
        match_decisions_sha256=match_decisions_fingerprint(decisions),
        unscored_reports=unscored_reports,
    )
    known = {case.sample_id for case in cases}
    coverage = {
        "rescored_from": str(run_directory),
        "case_count": len(cases),
        "scored_case_count": len(results),
        "without_output": without_output,
        "fresh_replay_required": fresh_replay_required,
        "unverified_inputs": unverified_inputs,
        "unverified_inputs_scored": allow_unverified_inputs,
        "not_in_cases": sorted(set(by_id) - known),
        # Saved verdicts and decisions that name a label the case no longer
        # scores. Their findings stay false positives (a stale decision is
        # asked again in undecided.json) until someone looks again.
        "stale_judgements": [
            entry for result in results for entry in result.stale_judgements()
        ],
        "stale_match_decisions": [
            entry for result in results for entry in result.stale_match_decisions()
        ],
    }
    if replaced_decisions:
        # A later decision replaced a stale one; both are kept so the change can be traced.
        coverage["replaced_decisions"] = [
            replacement.model_dump(mode="json") for replacement in replaced_decisions
        ]
    else:
        pass
    (output_directory / "coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8"
    )
    return run


def checkout_commit_sha() -> str | None:
    """The commit of the code that is running, or None outside a git checkout."""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    else:
        return completed.stdout.strip() or None


# The files whose uncommitted edits change what the reviewer does.
REVIEWER_FILES = (
    "scripts/docs_review/agent.py",
    "scripts/docs_review/audit.py",
    "scripts/docs_review/collect.py",
    "scripts/docs_review/memory.md",
    "scripts/docs_review/models.py",
    "scripts/docs_review/review.py",
    "scripts/docs_review/skill.md",
    "scripts/docs_review/transport.py",
)


def reviewer_dirty_files(repository: Path | None = None) -> list[str] | None:
    """Reviewer files with uncommitted changes in the checkout, or None outside a git checkout.

    repository defaults to the checkout this code runs from, which is the reviewer a replay calls.
    """
    start = repository or Path(__file__).resolve().parent
    top = subprocess.run(
        ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if top.returncode != 0:
        return None
    else:
        status = subprocess.run(
            [
                "git",
                "-C",
                top.stdout.strip(),
                "status",
                "--porcelain",
                "--",
                *REVIEWER_FILES,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if status.returncode != 0:
        return None
    else:
        return sorted(line[3:].strip() for line in status.stdout.splitlines() if line)


def scoring_code_sha256() -> str:
    """A hash of the scoring modules, which a commit id alone misses when they were edited."""
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("evaluate.py", "matching.py", "replay.py"):
        text = (directory / name).read_text(encoding="utf-8")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def match_question(
    case: ReplayCase,
    finding: Finding,
    record: MatchRecord,
    ambiguity: Ambiguity,
    retired_label_id: str,
    stale_reason: str,
) -> MatchQuestion:
    """What a person is asked about one finding: the labels it is a candidate for, then those of the case that replace retired_label_id.

    A replacing label is shown only when the case scores it, a defect or a nit: one now skip needs adjudicating again itself.
    """
    label_by_id = {label.defect_id: label for label in case.labeled_defects}
    candidate_ids = [candidate.defect_id for candidate in record.candidates]
    replacing_ids = [
        defect_id
        for defect_id in label_replacements(case.labeled_defects).get(
            retired_label_id, []
        )
        if defect_id not in candidate_ids
        and label_by_id[defect_id].kind in ("defect", "nit")
    ]
    return MatchQuestion(
        sample_id=case.sample_id,
        head_commit_sha=case.head_commit_sha,
        finding_id=record.finding_id,
        rule_id=finding.rule_id,
        file_path=finding.file_path,
        line_start=finding.line_start,
        line_end=finding.line_end,
        quote=finding.quote,
        claim=finding.claim,
        ambiguity=ambiguity,
        labels=[label_by_id[defect_id] for defect_id in candidate_ids + replacing_ids],
        stale_decision=record.stale_decision or "",
        stale_reason=stale_reason,
    )


def write_match_files(results: list[CaseResult], output_directory: Path) -> None:
    """matches.json says what became of every finding; undecided.json asks a person about the rest."""
    records = {
        result.case.sample_id: [
            record.model_dump(mode="json") for record in result.match_records
        ]
        for result in results
    }
    questions: list[dict[str, object]] = []
    for result in results:
        finding_by_id = {finding_key(f): f for f in result.undecided}
        for record in result.match_records:
            if record.ambiguity is None:
                continue
            else:
                question = match_question(
                    result.case,
                    finding_by_id[record.finding_id],
                    record,
                    record.ambiguity,
                    retired_label_id=record.stale_decision or "",
                    stale_reason=record.stale_reason or "",
                )
            questions.append(question.model_dump(mode="json"))
    for name, content in (("matches.json", records), ("undecided.json", questions)):
        (output_directory / name).write_text(
            json.dumps(content, indent=2) + "\n", encoding="utf-8"
        )


def model_config_fingerprint(settings: dict[str, object]) -> str:
    """A hash of the model settings without the endpoint and the key variable."""
    kept = {
        key: value
        for key, value in settings.items()
        if key not in ("endpoint_url", "api_key_environment_variable")
    }
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def write_case_output(
    directory: Path, result: CaseResult, *, raw_report: bytes | None = None
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "report.json"
    if raw_report is None:
        report_path.write_text(
            result.report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    else:
        preserve_report(directory, raw_report)
    (directory / "report.md").write_text(
        render_markdown(result.report), encoding="utf-8"
    )


def describe_baseline(
    results: list[CaseResult], model_settings: ModelSettings | dict[str, object] | None
) -> dict[str, object]:
    """Name what produced the figures, so two runs can be told apart.

    The API key is read from the environment and never recorded.
    """
    if isinstance(model_settings, ModelSettings):
        settings: dict[str, object] = model_settings.model_dump(mode="json")
    else:
        settings = dict(model_settings or {})
    settings.pop("api_key_environment_variable", None)
    complete = [result for result in results if result.complete]
    if complete:
        mean_latency: float | None = round(
            sum(r.latency_seconds for r in complete) / len(complete), 3
        )
    else:
        mean_latency = None
    return {
        "model_name": settings.get("model_name"),
        "endpoint_url": settings.get("endpoint_url"),
        "max_output_tokens": settings.get("max_output_tokens"),
        "reasoning_effort": settings.get("reasoning_effort"),
        "model_settings": settings,
        "prompt_versions": sorted(
            {r.report.prompt_version for r in results if r.report.prompt_version}
        ),
        "policy_versions": sorted(
            {r.report.policy_version for r in results if r.report.policy_version}
        ),
        "case_count": len(results),
        "complete_case_count": len(complete),
        "total_cost_cents": sum(r.report.usage_cost_cents for r in results),
        "total_latency_seconds": round(sum(r.latency_seconds for r in results), 3),
        "mean_latency_seconds": mean_latency,
    }


MAIN_SETTING_KEYS = {
    "model_name",
    "endpoint_url",
    "max_output_tokens",
    "reasoning_effort",
}


def render_baseline(baseline: dict[str, object]) -> list[str]:
    if baseline["model_name"] is None:
        model = "No model configured; every replay is incomplete."
    else:
        model = (
            f"Model `{baseline['model_name']}` at `{baseline['endpoint_url']}`, "
            f"{baseline['max_output_tokens']} output tokens at most"
        )
        if baseline["reasoning_effort"] is not None:
            model += f", reasoning effort `{baseline['reasoning_effort']}`"
        else:
            pass
        settings = baseline.get("model_settings")
        if isinstance(settings, dict):
            extras = {k: v for k, v in settings.items() if k not in MAIN_SETTING_KEYS}
            for key, value in sorted(extras.items()):
                model += f", {key} `{value}`"
        else:
            pass
        model += "."
    versions = []
    for label, key in (("Prompt", "prompt_versions"), ("Policy", "policy_versions")):
        values = baseline[key]
        assert isinstance(values, list)
        rendered = ", ".join(f"`{value}`" for value in values) or "-"
        versions.append(f"{label}: {rendered}")
    unit = baseline.get("call_cost_cents")
    if unit == 1:
        spent = f"{baseline['total_cost_cents']} model requests"
    else:
        spent = f"cost {baseline['total_cost_cents']} estimated cents"
    cost = (
        f"Spent {spent}, "
        f"wall time {baseline['total_latency_seconds']} s over "
        f"{baseline['case_count']} cases"
    )
    if baseline["mean_latency_seconds"] is not None:
        cost += f", {baseline['mean_latency_seconds']} s per complete case"
    else:
        pass
    dataset = baseline.get("dataset")
    if isinstance(dataset, dict):
        sha = str(dataset.get("cases_sha256", ""))[:12]
        versions.append(f"Dataset: `{dataset.get('version')}` ({sha})")
    else:
        pass
    return ["## Baseline", "", model, "", *versions, "", cost + "."]


def figures_row(label: str, evaluation: EvaluationReport) -> str:
    return (
        f"| {label} | {evaluation.sample_count} | {evaluation.labeled_defect_count} "
        f"| {evaluation.precision:.2f} ({evaluation.precision_low:.2f} to "
        f"{evaluation.precision_high:.2f}) | {evaluation.recall:.2f} "
        f"({evaluation.recall_low:.2f} to {evaluation.recall_high:.2f}) "
        f"| {evaluation.false_positives_per_pull_request:.2f} |"
    )


FIGURES_HEADER = (
    "| Split | Samples | Defects | Precision (95% interval) "
    "| Recall (95% interval) | False positives per case |"
)


def render_replay(
    results: list[CaseResult],
    evaluation: EvaluationReport,
    by_split: dict[str, EvaluationReport],
    baseline: dict[str, object],
    judged_evaluation: EvaluationReport | None = None,
    judged_by_split: dict[str, EvaluationReport] | None = None,
) -> str:
    lines = ["# Documentation review replay", ""]
    lines.extend(render_baseline(baseline))
    lines.append("")
    complete = [result for result in results if result.complete]
    incomplete = [result for result in results if not result.complete]
    lines.append(
        f"{len(complete)} of {len(results)} replays completed; "
        f"{len(incomplete)} incomplete and left out of the figures."
    )
    lines.append("")
    lines.append(
        f"Precision {evaluation.precision:.2f} "
        f"({evaluation.precision_low:.2f} to {evaluation.precision_high:.2f}), "
        f"recall {evaluation.recall:.2f} "
        f"({evaluation.recall_low:.2f} to {evaluation.recall_high:.2f}), "
        f"{evaluation.false_positives_per_pull_request:.2f} false positives per case "
        f"over {evaluation.labeled_defect_count} labeled defects."
    )
    lines.append("")
    caught = sum(len(r.matched) for r in complete)
    agreed = sum(len(r.rule_agreed) for r in complete)
    lines.append(
        f"Matching: {baseline.get('matching', 'file and lines')}. "
        f"Rule agreement: {agreed} of {caught} caught defects were reported "
        "under the labeled rule or an accepted alternative."
    )
    lines.append("")
    undecided_count = sum(len(r.undecided) for r in complete)
    if undecided_count:
        matched_count = sum(r.matched_if_credited_count for r in complete)
        extra_count = sum(r.extra_if_credited_count for r in complete)
        lines.append(
            f"{undecided_count} findings are undecided: the matching rules cannot tell "
            "which label they report, if any. They earn no credit here and count as "
            f"false positives. If all went the reviewer's way, {matched_count} defects "
            f"would be caught instead of {caught}, with {extra_count} false positives "
            f"instead of {evaluation.false_positive_count}. A person decides them in "
            "`undecided.json`."
        )
        lines.append("")
    else:
        pass
    stale_decisions = [entry for r in complete for entry in r.stale_match_decisions()]
    if stale_decisions:
        lines.append(
            f"{len(stale_decisions)} of the undecided findings carry a person's "
            "decision that names a label the case no longer scores. They count as "
            "false positives here and in the judged figures, and are asked again in "
            "`undecided.json`:"
        )
        lines.append("")
        lines.extend(
            f"- Stale decision: {entry['sample_id']} {entry['finding_id']}: "
            f"{entry['decision']}, {entry['stale_reason']}"
            for entry in stale_decisions
        )
        lines.append("")
    else:
        pass
    lines.append(evaluation.limitation)
    lines.append("")
    lines.append("## Figures by split")
    lines.append("")
    lines.append(FIGURES_HEADER)
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for split in SPLITS:
        lines.append(figures_row(split, by_split[split]))
    lines.append(figures_row("total", evaluation))
    lines.append("")
    lines.append(
        "Quote the held-out split. The calibration split is the one a reviewer's "
        "prompt or skill may have been tuned on."
    )
    lines.append("")
    if judged_evaluation is not None and judged_by_split:
        held = sum(
            1
            for r in complete
            for j in r.scoring_judgements().values()
            if j.verdict == "real_defect"
        )
        set_aside = sum(
            entry["reason_code"] == SUSPENDED_BY_DECISION
            for r in complete
            for entry in r.stale_judgements()
        )
        unjudged = sum(
            finding_key(f) not in r.judgements
            or r.judgements[finding_key(f)].verdict == "unjudged"
            for r in complete
            for f in r.extra
        )
        judge_model_name = baseline.get("judge_model_name")
        lines.append("## Figures with the judge")
        lines.append("")
        if judge_model_name is None:
            lines.append("The judge model was not recorded.")
        elif judge_model_name == baseline["model_name"]:
            lines.append(
                f"Judge model `{judge_model_name}`, the reviewer's own model, so its "
                "verdicts are not independent."
            )
        else:
            lines.append(f"Judge model `{judge_model_name}`.")
        judged_count = sum(len(r.extra) for r in complete) - unjudged
        lines.append("")
        lines.append(
            f"The judge reached a verdict on {judged_count} of "
            f"{judged_count + unjudged} unmatched findings."
        )
        for r in complete:
            for f in r.extra:
                judgement = r.judgements.get(finding_key(f))
                if judgement is None:
                    reason = "the judge was not asked about it"
                elif judgement.verdict == "unjudged":
                    reason = judgement.reason
                else:
                    continue
                lines.append(
                    f"- Unjudged: {r.case.sample_id} {finding_key(f)}: {reason}"
                )
        for r in complete:
            for entry in r.stale_judgements():
                if entry["reason_code"] == SUSPENDED_BY_DECISION:
                    lines.append(
                        f"- Verdict set aside: {entry['sample_id']} "
                        f"{entry['finding_id']}: {entry['stale_reason']}"
                    )
                else:
                    lines.append(
                        f"- Stale verdict: {entry['sample_id']} {entry['finding_id']}: "
                        f"{entry['stale_reason']}; it stays a false positive"
                    )
        lines.append("")
        lines.append(FIGURES_HEADER)
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for split in SPLITS:
            lines.append(figures_row(split, judged_by_split[split]))
        lines.append(figures_row("total", judged_evaluation))
        lines.append("")
        lines.append(
            "A finding the judge matched to a labeled defect counts as caught; "
            f"{held} findings the judge called real unlabeled defects are held for "
            "human review (`findings` command) and count neither way. "
            f"{unjudged} findings have no verdict because the judge failed or never saw "
            "them; they stay false positives. The strict "
            "figures above remain the reference until a person confirms."
            + (
                f" {set_aside} verdicts are set aside because a person decided their "
                "findings: the person's decision scores them, also while it is stale."
                if set_aside
                else ""
            )
        )
        lines.append("")
    else:
        pass
    lines.append("## Cases")
    lines.append("")
    lines.append(
        "| Sample | PR | Split | Execution | Matched | Missed | Extra | Neutral "
        "| Ignored | Cost (cents) | Seconds | Requests |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for result in results:
        requests = "-" if result.request_count is None else str(result.request_count)
        lines.append(
            f"| {result.case.sample_id} | #{result.case.pull_request_number} "
            f"| {result.case.split} | {result.report.execution} "
            f"| {', '.join(result.matched) or '-'} "
            f"| {', '.join(result.missed) or '-'} | {len(result.extra)} "
            f"| {len(result.neutral)} | {len(result.ignored)} "
            f"| {result.report.usage_cost_cents} | {result.latency_seconds:.1f} "
            f"| {requests} |"
        )
    for result in results:
        if result.extra or not result.complete:
            lines.append("")
            lines.append(f"## {result.case.sample_id}")
            lines.append("")
            if not result.complete:
                lines.append(f"Incomplete: {result.report.incomplete_reason}")
                lines.append("")
            else:
                pass
            for finding in result.extra:
                lines.append(
                    f"- Extra {finding.rule_id} at {finding.file_path}:"
                    f"{finding.line_start}-{finding.line_end}: {finding.claim}"
                )
        else:
            pass
    lines.append("")
    return "\n".join(lines)


@dataclass(kw_only=True)
class RunRecord:
    """The files one replay run wrote, read back for a comparison."""

    name: str
    baseline: dict[str, object]
    evaluation: dict[str, object]
    cases: list[dict[str, object]]


def load_run(directory: Path) -> RunRecord:
    def read(name: str) -> object:
        return json.loads((directory / name).read_text(encoding="utf-8"))

    baseline = read("baseline.json")
    evaluation = read("evaluation.json")
    cases = read("cases.json")
    if (
        not isinstance(baseline, dict)
        or not isinstance(evaluation, dict)
        or not isinstance(cases, list)
    ):
        raise ValueError(f"{directory}: not a replay output directory")
    else:
        return RunRecord(
            name=directory.name, baseline=baseline, evaluation=evaluation, cases=cases
        )


def compare_runs(runs: list[RunRecord]) -> str:
    """Set the figures of several replay runs of the same cases side by side.

    Figures come from each run's own complete cases. The per-defect table
    covers the cases every run has, so runs on different case files are
    still comparable where they overlap.
    """
    if not runs:
        raise ValueError("nothing to compare")
    else:
        pass
    shared = set.intersection(
        *(set(str(case["sample_id"]) for case in run.cases) for run in runs)
    )
    lines = ["# Replay comparison", ""]
    lines.append(
        f"{len(runs)} runs; {len(shared)} cases in every run. "
        "Figures come from each run's own complete cases; the per-defect table "
        "covers the shared cases."
    )
    lines.append("")
    lines.append("| Run | Model | Prompt | Reasoning | Cases complete |")
    lines.append("| --- | --- | --- | --- | --- |")
    for run in runs:
        prompts = run.baseline.get("prompt_versions")
        if isinstance(prompts, list):
            prompt = ", ".join(str(p)[:12] for p in prompts)
        else:
            prompt = ""
        lines.append(
            f"| {run.name} | {run.baseline.get('model_name') or '-'} | {prompt or '-'} "
            f"| {run.baseline.get('reasoning_effort') or '-'} "
            f"| {run.baseline.get('complete_case_count')} of "
            f"{run.baseline.get('case_count')} |"
        )
    lines.append("")
    lines.append(
        "| Run | Split | Samples | Defects | Precision (95% interval) "
        "| Recall (95% interval) | False positives per case | Spend (budget units) | Seconds |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for run in runs:
        splits = run.evaluation.get("splits")
        assert isinstance(splits, dict)
        for split in (*SPLITS, "total"):
            report = run.evaluation["total"] if split == "total" else splits[split]
            assert isinstance(report, dict)
            cost, seconds = split_totals(run, split)
            lines.append(
                f"| {run.name} | {split} | {report['sample_count']} "
                f"| {report['labeled_defect_count']} "
                f"| {report['precision']:.2f} ({report['precision_low']:.2f} to "
                f"{report['precision_high']:.2f}) "
                f"| {report['recall']:.2f} ({report['recall_low']:.2f} to "
                f"{report['recall_high']:.2f}) "
                f"| {report['false_positives_per_pull_request']:.2f} "
                f"| {cost} | {seconds:.1f} |"
            )
    lines.append("")
    lines.append("## Labeled defects caught, by run")
    lines.append("")
    lines.append("| Sample | Defect | " + " | ".join(run.name for run in runs) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in runs) + " |")
    by_run = {
        run.name: {str(case["sample_id"]): case for case in run.cases} for run in runs
    }
    for sample_id in sorted(shared):
        labeled = by_run[runs[0].name][sample_id]["labeled"]
        assert isinstance(labeled, list)
        for defect_id in labeled:
            marks = []
            for run in runs:
                case = by_run[run.name][sample_id]
                matched = case["matched"]
                assert isinstance(matched, list)
                if case["execution"] != "complete":
                    marks.append("incomplete")
                elif defect_id in matched:
                    marks.append("caught")
                else:
                    marks.append("missed")
            lines.append(f"| {sample_id} | {defect_id} | " + " | ".join(marks) + " |")
    lines.append("")
    return "\n".join(lines)


def split_totals(run: RunRecord, split: str) -> tuple[int, float]:
    cost = 0
    seconds = 0.0
    for case in run.cases:
        if split == "total" or case["split"] == split:
            cost += int(str(case["usage_cost_cents"]))
            seconds += float(str(case["latency_seconds"]))
        else:
            pass
    return cost, seconds
