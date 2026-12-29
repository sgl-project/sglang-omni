# SPDX-License-Identifier: Apache-2.0
"""Data passed between the steps of a memory update."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Action = Literal["add", "modify", "delete"]
Reason = Literal[
    "new_convention", "convention_changed", "covered_by_tool", "agent_already_catches"
]
EvidenceKind = Literal["comment", "diff"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Comment(Frozen):
    author: str
    is_maintainer: bool
    body: str


class PullRequest(Frozen):
    number: int
    title: str
    author: str
    merged_at: str
    uses_memory: bool
    """Written with a skill that reads the memory, so its diff cannot support a rule."""
    changed_paths: tuple[str, ...]
    documentation_diff: str
    comments: tuple[Comment, ...]


class Evidence(Frozen):
    pull_request: int
    kind: EvidenceKind
    quote: str = Field(min_length=1)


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
    rejected_because: str | None = None
