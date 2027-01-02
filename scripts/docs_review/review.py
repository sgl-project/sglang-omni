# SPDX-License-Identifier: Apache-2.0
"""Run one advisory documentation review."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import TypeAdapter, ValidationError

from scripts.docs_review.agent import (
    RepositoryTools,
    ToolUsingReviewer,
    agent_fingerprint,
    read_tool_prompt,
    render_review_input,
)
from scripts.docs_review.audit import (
    POLICY_VERSION,
    audit_changes,
    author_confirmation_statement,
    interpret_checks,
)
from scripts.docs_review.collect import collect_changes, review_input_sha256
from scripts.docs_review.ledger import ReviewLedger
from scripts.docs_review.models import (
    Clock,
    DocumentationReviewer,
    Finding,
    Report,
    ReviewChanges,
    ReviewRequest,
)
from scripts.docs_review.transport import HttpChatSender, ReviewerError

FINDING_LIST = TypeAdapter(list[Finding])


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


@dataclass(kw_only=True)
class ReviewRun:
    review_input: str
    report: Report


@dataclass(frozen=True, kw_only=True)
class ReviewContext:
    """Inputs fixed before the model is called: they decide the cache key."""

    changes: ReviewChanges
    review_input: str
    prompt_text: str
    prompt_version: str
    review_input_sha256: str


def run_review(
    request: ReviewRequest,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
) -> ReviewRun:
    if request.retry_count < 0:
        raise ValueError("retry_count must be zero or greater")
    else:
        pass
    changes = collect_changes(request)
    prompt_text = read_tool_prompt()
    prompt_version = hashlib.sha256(
        (prompt_text + agent_fingerprint()).encode()
    ).hexdigest()
    review_input = render_review_input(
        request.repository,
        request.base_commit_sha,
        request.head_commit_sha,
        request.pull_request_number,
        request.pull_request_title,
        request.pull_request_text,
        developer_reference=changes.developer_reference,
    )
    context = ReviewContext(
        changes=changes,
        review_input=review_input,
        prompt_text=prompt_text,
        prompt_version=prompt_version,
        review_input_sha256=review_input_sha256(
            changes, request, review_input, prompt_version, POLICY_VERSION
        ),
    )
    with closing(ReviewLedger(request.ledger_path)) as ledger:
        report = ledger.fetch(context.review_input_sha256)
        if report is None:
            report = review_uncached(request, reviewer, clock.now(), context, ledger)
        else:
            pass
    return ReviewRun(review_input=context.review_input, report=report)


def review_uncached(
    request: ReviewRequest,
    reviewer: DocumentationReviewer | None,
    reviewed_at: datetime,
    context: ReviewContext,
    ledger: ReviewLedger,
) -> Report:
    budget = request.budget
    findings: list[Finding] = []
    attempts = 0
    usage_cost_cents = 0
    if reviewer is None and request.model_settings is None:
        incomplete_reason = "model is not configured"
    elif budget is None:
        incomplete_reason = "quotas are not configured"
    else:
        if reviewer is None:
            assert request.model_settings is not None
            reviewer = ToolUsingReviewer(
                context.prompt_text,
                RepositoryTools(
                    repository=request.repository, commit_sha=request.head_commit_sha
                ),
                HttpChatSender(request.model_settings),
                request.model_settings.max_tool_rounds,
                max_tool_result_bytes=request.model_settings.max_tool_result_bytes,
            )
        else:
            pass
        authorization = ledger.authorize(
            pull_request_number=request.pull_request_number,
            budget=budget,
            follow_up_authorized=request.follow_up_authorized,
            retry_count=request.retry_count,
            reviewed_at=reviewed_at,
            calls_per_attempt=reviewer.max_tool_rounds,
        )
        incomplete_reason = authorization.reason
        if authorization.allowed:
            requests_before_review = reviewer.request_count
            findings, incomplete_reason, attempts = review_findings(
                reviewer, context.review_input, request.retry_count
            )
            usage_cost_cents = (
                reviewer.request_count - requests_before_review
            ) * budget.call_cost_cents
        else:
            pass
    report = assemble_report(
        request, context, findings, incomplete_reason, usage_cost_cents
    )
    if attempts:
        ledger.store(request.pull_request_number, report, reviewed_at)
    else:
        pass
    return report


def review_findings(
    reviewer: DocumentationReviewer, review_input: str, retry_count: int
) -> tuple[list[Finding], str, int]:
    max_attempts = retry_count + 1
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            output = reviewer.review(review_input)
        except ReviewerError as error:
            last_error = str(error)
            continue
        else:
            try:
                findings = FINDING_LIST.validate_python(json.loads(output))
            except (json.JSONDecodeError, ValidationError):
                return [], "model output was not a finding list", attempt
            else:
                return findings, "", attempt
    detail = last_error.removeprefix("model request failed").lstrip(": ")
    reason = f"model request failed after {max_attempts} attempt(s)"
    return [], f"{reason}: {detail}" if detail else reason, max_attempts


def assemble_report(
    request: ReviewRequest,
    context: ReviewContext,
    model_findings: list[Finding],
    incomplete_reason: str,
    usage_cost_cents: int,
) -> Report:
    """Model findings are reported as submitted: the evaluation that chose this mode applied no citation filter."""
    findings = (
        audit_changes(context.changes, request.pull_request_text) + model_findings
    )
    if incomplete_reason:
        execution = "incomplete"
        outcome = "incomplete"
    elif findings:
        execution = "complete"
        outcome = "findings"
    else:
        execution = "complete"
        outcome = "no_findings"
    return Report(
        advisory=True,
        execution=execution,
        outcome=outcome,
        review_input_sha256=context.review_input_sha256,
        policy_version=POLICY_VERSION,
        prompt_version=context.prompt_version,
        repository_identity=context.changes.repository_identity,
        base_commit_sha=context.changes.base_commit_sha,
        head_commit_sha=context.changes.head_commit_sha,
        merge_base_commit_sha=context.changes.merge_base_commit_sha,
        reviewed_paths=list(context.changes.reviewed_paths),
        findings=findings,
        check_results=interpret_checks(request.checks, request.head_commit_sha),
        author_confirmation=author_confirmation_statement(request.pull_request_text),
        usage_cost_cents=usage_cost_cents,
        incomplete_reason=incomplete_reason,
    )
