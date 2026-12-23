# SPDX-License-Identifier: Apache-2.0
"""Labels for the deterministic audit's own rules, and how the audit scores against them.

The technical labels judge documentation; they cannot say whether the audit
was right to ask for a checklist or for performance evidence. An audit
label answers, for one case revision and one audit rule, whether the rule
applied and whether it should have fired:

- should_trigger: the rule applied and the pull request fell short of it;
- should_not_trigger: the rule applied and the pull request met it;
- not_applicable: the rule did not apply to this revision (for example the
  checklist did not exist yet); such a case is left out of the
  denominators and listed, also when the audit fired;
- pending: not decided.

A case scores per rule: the audit fired (any finding under the rule) or did
not. Only labels whose status is final count. If any label of the declared
sample is not final, every metric is not computable unless partial results
are asked for, and then the result says so.

Which rule version applies is decided from the revision, not from the
pull request's creation date: a rule applies when its commit is in the
merge base, does not apply when it is in neither the merge base nor the
head and the review cutoff precedes it, and is transitional otherwise.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scripts.docs_review.provenance import LabelSource, later_than
from scripts.docs_review.replay import ReplayCase

AuditRule = Literal["CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE"]
Expectation = Literal[
    "should_trigger", "should_not_trigger", "not_applicable", "pending"
]
Applicability = Literal["applies", "does_not_apply", "transitional"]
AUDIT_LABELS_SCHEMA = "audit-labels/1"


class PolicyRule(BaseModel):
    """A version of the contributor rules, by the commit that introduced it."""

    name: str
    commit_sha: str = Field(min_length=7)
    introduced_at: datetime
    pull_request_number: int | None = None


class AuditLabel(BaseModel):
    sample_id: str
    head_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    rule_id: AuditRule
    expectation: Expectation
    policy_version: str = Field(
        min_length=1, description="The rule version the expectation is judged under."
    )
    status: Literal["final", "proposed"] = "proposed"
    sources: list[LabelSource] = Field(default_factory=list)
    note: str = ""


class AuditLabelSet(BaseModel):
    """audit_labels.json: a declared sample and its labels."""

    schema_version: Literal["audit-labels/1"] = AUDIT_LABELS_SCHEMA
    # How the sample was drawn; an oversampled pilot is not the audit's overall rate.
    sampling: str = Field(min_length=1)
    sample: list[tuple[str, str]] = Field(
        default_factory=list,
        description="(sample_id, head_commit_sha) of every sampled case.",
    )
    labels: list[AuditLabel] = Field(default_factory=list)


class AuditMetric(BaseModel):
    value: float | Literal["not_computable"]
    reason: str = ""


class AuditScore(BaseModel):
    rule_id: AuditRule | Literal["all"]
    sampling: str
    sampled_case_count: int
    final_label_count: int
    expected_label_count: int
    complete_coverage: bool
    partial: bool
    true_positive_count: int | None
    false_positive_count: int | None
    false_negative_count: int | None
    true_negative_count: int | None
    not_applicable_count: int
    fired_where_not_applicable: list[str]
    precision: AuditMetric
    recall: AuditMetric
    f1: AuditMetric
    missing_labels: list[str]


def git_contains(repository: Path, commit: str, revision: str) -> bool:
    """Whether commit is an ancestor of revision; a git failure is an error, never a no."""
    completed = subprocess.run(
        ["git", "-C", str(repository), "merge-base", "--is-ancestor", commit, revision],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 0:
        return True
    elif completed.returncode == 1:
        return False
    else:
        raise ValueError(
            f"{repository}: git cannot tell whether {commit} is in {revision} "
            f"(exit {completed.returncode}): {completed.stderr.strip()}; fetch the "
            "missing commit first"
        )


def merge_base_of(repository: Path, base: str, head: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), "merge-base", base, head],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def rule_applicability(
    case: ReplayCase, rule: PolicyRule, repository: Path
) -> Applicability:
    merge_base = merge_base_of(repository, case.base_commit_sha, case.head_commit_sha)
    if git_contains(repository, rule.commit_sha, merge_base):
        return "applies"
    elif not git_contains(
        repository, rule.commit_sha, case.head_commit_sha
    ) and later_than(
        rule.introduced_at,
        case.review_cutoff_time,
        f"{case.sample_id} cutoff and rule {rule.name}",
    ):
        return "does_not_apply"
    else:
        return "transitional"


def load_audit_labels(path: Path) -> AuditLabelSet:
    # utf-8-sig: a file saved by Notepad or Excel starts with a byte order mark.
    label_set = AuditLabelSet.model_validate_json(path.read_text(encoding="utf-8-sig"))
    seen: set[tuple[str, str, str]] = set()
    sampled = set(label_set.sample)
    if len(sampled) != len(label_set.sample):
        repeated = sorted(
            {
                sample_id
                for sample_id, head in label_set.sample
                if label_set.sample.count((sample_id, head)) > 1
            }
        )
        raise ValueError(f"{path}: the sample lists {', '.join(repeated)} twice")
    else:
        pass
    for label in label_set.labels:
        key = (label.sample_id, label.head_commit_sha, label.rule_id)
        if key in seen:
            raise ValueError(
                f"{path}: {label.sample_id} {label.rule_id} is labeled twice"
            )
        elif (label.sample_id, label.head_commit_sha) not in sampled:
            raise ValueError(
                f"{path}: {label.sample_id} is labeled but not in the sample"
            )
        elif label.status == "final" and not any(
            s.adjudication_status == "final" and s.decided_by for s in label.sources
        ):
            raise ValueError(
                f"{path}: {label.sample_id} {label.rule_id} is final without a final "
                "source that names who decided it"
            )
        else:
            seen.add(key)
    return label_set


def ratio(numerator: int, denominator: int, what: str) -> AuditMetric:
    if denominator == 0:
        return AuditMetric(value="not_computable", reason=f"no {what}")
    else:
        return AuditMetric(value=round(numerator / denominator, 6))


def score_audit(
    label_set: AuditLabelSet,
    fired: dict[tuple[str, str], set[str]],
    rule_id: AuditRule | Literal["all"] = "all",
    allow_partial: bool = False,
) -> AuditScore:
    """The audit against its labels; fired maps a sampled case to the rules the audit reported on it."""
    rules: list[AuditRule] = (
        ["CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE"]
        if rule_id == "all"
        else [rule_id]
    )
    by_key = {(l.sample_id, l.head_commit_sha, l.rule_id): l for l in label_set.labels}
    missing: list[str] = []
    tp = fp = fn = tn = not_applicable = final_count = 0
    fired_not_applicable: list[str] = []
    for sample_id, head in label_set.sample:
        if (sample_id, head) not in fired:
            missing.append(f"{sample_id}: no complete review in the run")
            continue
        else:
            pass
        for rule in rules:
            label = by_key.get((sample_id, head, rule))
            if (
                label is None
                or label.status != "final"
                or label.expectation == "pending"
            ):
                missing.append(f"{sample_id} {rule}")
                continue
            else:
                final_count += 1
            did_fire = rule in fired[(sample_id, head)]
            if label.expectation == "not_applicable":
                not_applicable += 1
                if did_fire:
                    fired_not_applicable.append(f"{sample_id} {rule}")
                else:
                    pass
            elif label.expectation == "should_trigger":
                tp, fn = (tp + 1, fn) if did_fire else (tp, fn + 1)
            else:
                fp, tn = (fp + 1, tn) if did_fire else (fp, tn + 1)
    expected = len(label_set.sample) * len(rules)
    complete = not missing
    if not complete and not allow_partial:
        blocked = AuditMetric(
            value="not_computable",
            reason=f"{len(missing)} of {expected} sampled case-rule labels are not final",
        )
        return AuditScore(
            rule_id=rule_id,
            sampling=label_set.sampling,
            sampled_case_count=len(label_set.sample),
            final_label_count=final_count,
            expected_label_count=expected,
            complete_coverage=False,
            partial=False,
            true_positive_count=None,
            false_positive_count=None,
            false_negative_count=None,
            true_negative_count=None,
            not_applicable_count=not_applicable,
            fired_where_not_applicable=fired_not_applicable,
            precision=blocked,
            recall=blocked,
            f1=blocked,
            missing_labels=missing,
        )
    else:
        pass
    precision = ratio(tp, tp + fp, "case where the audit fired on an applicable rule")
    recall = ratio(tp, tp + fn, "case that should have fired")
    if isinstance(precision.value, float) and isinstance(recall.value, float):
        total = precision.value + recall.value
        f1 = AuditMetric(
            value=round(2 * precision.value * recall.value / total, 6) if total else 0.0
        )
    else:
        f1 = AuditMetric(
            value="not_computable", reason="precision or recall is not computable"
        )
    return AuditScore(
        rule_id=rule_id,
        sampling=label_set.sampling,
        sampled_case_count=len(label_set.sample),
        final_label_count=final_count,
        expected_label_count=expected,
        complete_coverage=complete,
        partial=not complete,
        true_positive_count=tp,
        false_positive_count=fp,
        false_negative_count=fn,
        true_negative_count=tn,
        not_applicable_count=not_applicable,
        fired_where_not_applicable=fired_not_applicable,
        precision=precision,
        recall=recall,
        f1=f1,
        missing_labels=missing,
    )


def fired_rules_of_run(
    run_directory: Path,
    sample: list[tuple[str, str]],
    audit_findings: dict[str, list[tuple[str, str]]],
) -> dict[tuple[str, str], set[str]]:
    """The audit rules that fired on each sampled case with a complete report.

    audit_findings maps a sample id to its findings as (rule_id, finding
    source); only deterministic_audit findings count.
    """
    fired: dict[tuple[str, str], set[str]] = {}
    for sample_id, head in sample:
        report_path = run_directory / sample_id / "report.json"
        if not report_path.exists():
            continue
        else:
            raw: object = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("execution") != "complete":
            continue
        elif raw.get("head_commit_sha") != head:
            continue
        else:
            fired[(sample_id, head)] = {
                rule
                for rule, source in audit_findings.get(sample_id, [])
                if source == "deterministic_audit"
            }
    return fired


def blank_audit_labels(
    cases: list[ReplayCase], sampling: str, policy_version: str
) -> AuditLabelSet:
    """A label set with every sampled case and rule pending, for people to fill in."""
    return AuditLabelSet(
        sampling=sampling,
        sample=[(c.sample_id, c.head_commit_sha) for c in cases],
        labels=[
            AuditLabel(
                sample_id=c.sample_id,
                head_commit_sha=c.head_commit_sha,
                rule_id=rule,
                expectation="pending",
                policy_version=policy_version,
            )
            for c in cases
            for rule in ("CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE")
        ],
    )
