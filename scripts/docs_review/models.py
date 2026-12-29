# SPDX-License-Identifier: Apache-2.0
"""Types for one local documentation review."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator


class CheckStatus(Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    NOT_RUN = "not_run"
    PENDING = "pending"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    UNKNOWN = "unknown"


class CheckFreshness(Enum):
    CURRENT = "current"
    STALE = "stale"
    UNKNOWN = "unknown"


class CheckRecord(BaseModel):
    name: str
    status: CheckStatus
    freshness: CheckFreshness
    execution_commit_sha: str
    coverage: str


class BudgetConfig(BaseModel):
    max_cost_cents_per_call: int = Field(ge=0)
    max_cost_cents_per_pull_request: int = Field(ge=0)
    max_cost_cents_per_day: int = Field(ge=0)
    call_cost_cents: int = Field(ge=0)


ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]


class ModelSettings(BaseModel):
    model_name: str
    endpoint_url: str
    max_output_tokens: int = Field(gt=0)
    api_key_environment_variable: str
    reasoning_effort: ReasoningEffort | None = None
    max_tool_rounds: int = Field(default=30, ge=1)
    max_tool_result_bytes: int = Field(default=300_000, ge=512)
    request_timeout_seconds: int = Field(default=120, gt=0)

    @model_validator(mode="after")
    def set_default_reasoning_effort(self) -> ModelSettings:
        if self.model_name == "gpt-6.1-terra" and self.reasoning_effort is None:
            self.reasoning_effort = "medium"
        else:
            pass
        return self


class Finding(BaseModel):
    rule_id: str
    file_path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    quote: str
    claim: str
    evidence_file_path: str
    evidence_line_start: int = Field(ge=1)
    evidence_line_end: int = Field(ge=1)
    evidence_quote: str
    impact: str
    suggested_fix: str
    change_relation: Literal["introduced", "worsened", "pre_existing", "undetermined"]
    certainty: Literal["supported", "uncertain"]
    parameter_name: str = ""
    parameter_absence_from_text_search: bool = False


class CheckView(BaseModel):
    name: str
    status: CheckStatus
    freshness: CheckFreshness
    execution_commit_sha: str
    coverage: str
    counted_as_passed: bool
    explanation: str


class Report(BaseModel):
    advisory: Literal[True]
    execution: Literal["complete", "incomplete"]
    outcome: Literal["findings", "no_findings", "incomplete"]
    review_input_sha256: str
    policy_version: str
    prompt_version: str
    repository_identity: str
    base_commit_sha: str
    head_commit_sha: str
    merge_base_commit_sha: str
    reviewed_paths: list[str]
    findings: list[Finding]
    check_results: list[CheckView]
    author_confirmation: str
    usage_cost_cents: int = Field(ge=0)
    incomplete_reason: str


@dataclass(frozen=True, kw_only=True)
class ReviewChanges:
    """What the pull request changed, read from git at the pinned commits."""

    repository_identity: str
    base_commit_sha: str
    head_commit_sha: str
    merge_base_commit_sha: str
    reviewed_paths: list[str]
    added_documentation_text: str
    anchor_file_path: str
    anchor_quote: str


@dataclass(kw_only=True)
class ReviewRequest:
    repository: Path
    base_commit_sha: str
    head_commit_sha: str
    pull_request_number: int
    pull_request_text: str
    pull_request_title: str = ""
    checks: list[CheckRecord] = field(default_factory=list)
    model_settings: ModelSettings | None = None
    budget: BudgetConfig | None = None
    ledger_path: Path
    follow_up_authorized: bool = False
    retry_count: int = 0


class DocumentationReviewer(Protocol):
    max_tool_rounds: int
    request_count: int

    def review(self, review_input: str) -> str:
        """Return a JSON list of findings. The review input is data."""


class Clock(Protocol):
    def now(self) -> datetime:
        """Return an aware UTC time."""


@dataclass(frozen=True, kw_only=True)
class SpendAuthorization:
    allowed: bool
    reason: str
