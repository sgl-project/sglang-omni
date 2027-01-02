# SPDX-License-Identifier: Apache-2.0
"""Data passed between the steps of a memory update."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Action = Literal["add", "delete"]
Reason = Literal[
    "new_convention", "convention_changed", "covered_by_tool", "agent_already_catches"
]
EvidenceKind = Literal["comment", "diff"]
Status = Literal["applied", "rejected", "blocked"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Comment(Frozen):
    """Written by a maintainer who is not the author of the pull request."""

    author: str
    path: str | None
    body: str


class PullRequest(Frozen):
    number: int
    title: str
    author: str
    merged_at: str
    changed_paths: tuple[str, ...]
    diff: str
    comments: tuple[Comment, ...]


class Evidence(Frozen):
    pull_request: int
    kind: EvidenceKind
    quote: str = Field(min_length=1)
    author: str | None = None
    """Who wrote the quoted comment. One item supports one maintainer."""


class ProposedChange(Frozen):
    action: Action
    reason: Reason
    detail: str = Field(min_length=1)
    rule_id: str | None = None
    title: str | None = None
    body: str | None = None
    evidence: tuple[Evidence, ...] = ()


class ProposedChanges(Frozen):
    changes: tuple[ProposedChange, ...]


class CheckedChange(Frozen):
    """A proposal with only its verified evidence. rejected_because is None when it applies."""

    change: ProposedChange
    evidence: tuple[Evidence, ...]
    maintainers: tuple[str, ...] = ()
    rejected_because: str | None = None


class EvidenceRecord(TypedDict):
    pull_request: int
    kind: EvidenceKind
    quote: str
    author: str | None


class ChangeRecord(TypedDict):
    """One proposal in the trace."""

    action: Action
    status: Status
    rejected_because: str | None
    rule_id: str | None
    reason: Reason
    detail: str
    old_text: str | None
    new_text: str | None
    maintainers: list[str]
    evidence: list[EvidenceRecord]
    unverified_evidence: list[EvidenceRecord]


class LabeledComment(TypedDict):
    """A maintainer comment as the mine command writes it. The note starts with its author."""

    file_path: str
    line_start: int
    line_end: int
    note: str


class ReviewCase(TypedDict):
    """The fields of a mined review round that the update reads."""

    sample_id: str
    pull_request_number: int
    head_commit_sha: str
    labeled_defects: list[LabeledComment]
    ignored_rule_ids: NotRequired[list[str]]


class Finding(TypedDict):
    """The fields of a reviewer finding that the update reads."""

    file_path: str
    line_start: int
    line_end: int
    rule_id: str
    quote: str
    claim: str


class NewFinding(TypedDict):
    """A finding that only the proposed memory reports. new_rule_id is the added rule it applies."""

    pull_request: int
    commit: str
    file_path: str
    line_start: int
    quote: str
    claim: str
    new_rule_id: str | None


class RunCount(TypedDict):
    caught: int
    findings: int


class RulePractice(TypedDict):
    """The merged pull requests that break a rule, and those where a maintainer asked for it."""

    rule_id: str
    not_followed: list[int]
    asked_for: list[int]
    dropped: bool


class ValidationResult(TypedDict):
    """error is set when the validation did not finish, case_count is 0 when there was nothing.

    practice_only lists pull requests without a comment to find. They count only in new_findings and practice.
    """

    passed: bool
    error: NotRequired[str]
    case_count: NotRequired[int]
    pull_requests: NotRequired[list[int]]
    practice_only: NotRequired[list[int]]
    comment_count: NotRequired[int]
    before: NotRequired[list[RunCount]]
    after: NotRequired[list[RunCount]]
    new_findings: NotRequired[list[NewFinding]]
    practice: NotRequired[list[RulePractice]]
    earlier_rounds: NotRequired[list[ValidationResult]]


class RunRecord(TypedDict):
    """The first trace line of a run."""

    event: Literal["run"]
    run_id: str
    started_at: str
    model: str
    reasoning_effort: str | None
    prompt_sha256: str
    prs_merged_from: str
    prs_merged_until: str
    pull_requests: list[int]
    merged_count: int
    documentation_count: int
    not_approved: list[int]
    excluded_count: int
    cut: list[int]
    validation: ValidationResult | None
    applied: int
    rejected: int
    blocked: int
    memory_sha256_before: str
    memory_sha256_after: str


@dataclass(frozen=True)
class UpdateTrace:
    run: RunRecord
    changes: list[ChangeRecord]
