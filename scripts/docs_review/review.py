# SPDX-License-Identifier: Apache-2.0
"""Run one advisory documentation review and validate its citations."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from scripts.docs_review.audit import (
    audit_bundle,
    author_confirmation_statement,
    interpret_checks,
)
from scripts.docs_review.collect import (
    bundle_payload,
    collect_review_bundle,
    review_input_sha256,
)
from scripts.docs_review.context import is_documentation
from scripts.docs_review.ledger import ReviewLedger
from scripts.docs_review.models import (
    BundlePayload,
    Clock,
    DocumentationReviewer,
    Finding,
    Report,
    ReviewBundle,
    ReviewRequest,
)
from scripts.docs_review.policy import (
    CONTRIBUTOR_CHECKLIST,
    DOCS_GUIDE,
    NO_DUPLICATED_SHARED_CONTENT,
    TOOL_USE_INSTRUCTIONS,
    cites_base_rule,
    read_prompt,
)
from scripts.docs_review.reporting import render_bundle
from scripts.docs_review.tools import GitReadOnlyToolbox
from scripts.docs_review.transport import (
    OpenAICompatibleReviewer,
    ReviewerConfigurationError,
    ReviewerError,
)

FINDING_LIST = TypeAdapter(list[Finding])


class BudgetExhausted(RuntimeError):
    """Stop the review before dispatching an unaffordable model request."""


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


@dataclass(kw_only=True)
class ReviewRun:
    bundle: ReviewBundle
    payload: BundlePayload
    report: Report


@dataclass(frozen=True, kw_only=True)
class PreparedReview:
    bundle: ReviewBundle
    prompt_text: str
    prompt_version: str
    input_hash: str


def prepare_review(request: ReviewRequest) -> PreparedReview:
    bundle = collect_review_bundle(request)
    prompt_text = read_prompt()
    if request.model_settings is not None and request.model_settings.max_tool_rounds:
        prompt_text += "\n" + TOOL_USE_INSTRUCTIONS
    else:
        pass
    prompt_version = hashlib.sha256(prompt_text.encode()).hexdigest()
    return PreparedReview(
        bundle=bundle,
        prompt_text=prompt_text,
        prompt_version=prompt_version,
        input_hash=review_input_sha256(bundle, request.model_settings, prompt_version),
    )


def run_review(
    request: ReviewRequest,
    reviewer: DocumentationReviewer | None,
    clock: Clock,
    *,
    prepared: PreparedReview | None = None,
) -> ReviewRun:
    if request.retry_count < 0:
        raise ValueError("retry_count must be zero or greater")
    else:
        pass
    prepared_review = prepared if prepared is not None else prepare_review(request)
    bundle = prepared_review.bundle
    payload = bundle_payload(
        bundle,
        prepared_review.prompt_version,
        prepared_review.input_hash,
        request.model_settings,
    )
    with closing(ReviewLedger(request.ledger_path)) as ledger:
        report = ledger.fetch(prepared_review.input_hash)
        if report is None:
            report = review_uncached(
                request,
                reviewer,
                clock.now(),
                bundle,
                payload,
                prepared_review.prompt_text,
                ledger,
            )
        else:
            report = report.model_copy(
                update={
                    "base_commit_sha": bundle.base_commit_sha,
                    "head_commit_sha": bundle.head_commit_sha,
                    "merge_base_commit_sha": bundle.merge_base_commit_sha,
                    "check_results": interpret_checks(
                        bundle.checks, bundle.head_commit_sha
                    ),
                }
            )
    return ReviewRun(bundle=bundle, payload=payload, report=report)


def review_uncached(
    request: ReviewRequest,
    reviewer: DocumentationReviewer | None,
    reviewed_at: datetime,
    bundle: ReviewBundle,
    payload: BundlePayload,
    prompt_text: str,
    ledger: ReviewLedger,
) -> Report:
    budget = request.budget
    findings: list[Finding] = []
    toolbox: GitReadOnlyToolbox | None = None
    attempts = 0
    reservation_id = uuid4().hex
    call_cost_cents = budget.call_cost_cents if budget is not None else None
    if reviewer is None and request.model_settings is None:
        incomplete_reason = "model is not configured"
    elif budget is None:
        incomplete_reason = "quotas are not configured"
    else:
        try:
            if reviewer is None:
                assert request.model_settings is not None
                if request.model_settings.max_tool_rounds:
                    toolbox = GitReadOnlyToolbox(
                        request.repository.resolve(), bundle.head_commit_sha, bundle
                    )
                else:
                    pass
                reviewer = OpenAICompatibleReviewer(
                    request.model_settings, prompt_text, toolbox=toolbox
                )
            else:
                pass
        except ReviewerConfigurationError as error:
            incomplete_reason = str(error)
        else:
            findings, incomplete_reason, attempts = review_findings(
                reviewer,
                render_bundle(bundle),
                request,
                ledger,
                reservation_id,
                reviewed_at,
            )
    report = assemble_report(
        bundle,
        payload,
        findings,
        incomplete_reason,
        attempts * (call_cost_cents or 0),
        call_cost_cents,
        toolbox.calls_used() if toolbox is not None else 0,
        toolbox.files_read() if toolbox is not None else [],
    )
    if attempts:
        ledger.store(reservation_id, report)
    else:
        pass
    return report


def review_findings(
    reviewer: DocumentationReviewer,
    bundle_text: str,
    request: ReviewRequest,
    ledger: ReviewLedger,
    reservation_id: str,
    reviewed_at: datetime,
) -> tuple[list[Finding], str, int]:
    budget = request.budget
    assert budget is not None
    dispatched = 0

    def reserve_request() -> None:
        nonlocal dispatched
        authorization = ledger.reserve_attempt(
            reservation_id,
            dispatched == 0,
            request.pull_request_number,
            budget,
            request.follow_up_authorized,
            remaining_retries,
            reviewed_at,
        )
        if not authorization.allowed:
            raise BudgetExhausted(authorization.reason)
        else:
            dispatched += 1

    for remaining_retries in range(request.retry_count, -1, -1):
        try:
            if isinstance(reviewer, OpenAICompatibleReviewer):
                output = reviewer.review(bundle_text, before_request=reserve_request)
            else:
                reserve_request()
                output = reviewer.review(bundle_text)
        except BudgetExhausted as error:
            return [], str(error), dispatched
        except ReviewerError:
            continue
        else:
            try:
                findings = FINDING_LIST.validate_python(json.loads(output))
            except (json.JSONDecodeError, ValidationError):
                return [], "model output was not a finding list", dispatched
            else:
                return findings, "", dispatched
    return [], "model request failed", dispatched


def assemble_report(
    bundle: ReviewBundle,
    payload: BundlePayload,
    model_findings: list[Finding],
    incomplete_reason: str,
    usage_cost_cents: int,
    call_cost_cents: int | None,
    tool_calls_used: int,
    tool_files_read: list[str],
) -> Report:
    kept, pre_existing, dropped_citations, dropped_absence = validate_findings(
        model_findings, bundle
    )
    kept = audit_bundle(bundle) + kept
    check_results = interpret_checks(bundle.checks, bundle.head_commit_sha)
    coverage_limitations = [
        f"{collected.file_path}: {'missing' if collected.missing else 'truncated'}"
        for collected in bundle.files
        if collected.missing or collected.truncated
    ]
    if coverage_limitations:
        incomplete_reason = "; ".join(
            filter(None, [incomplete_reason, *coverage_limitations])
        )
    else:
        pass
    if incomplete_reason:
        execution = "incomplete"
        outcome = "incomplete"
    elif kept or pre_existing:
        execution = "complete"
        outcome = "findings"
    else:
        execution = "complete"
        outcome = "no_findings"
    return Report(
        advisory=True,
        tool_calls_used=tool_calls_used,
        tool_files_read=tool_files_read,
        model_configuration=payload.model_configuration,
        estimated_call_cost_cents=call_cost_cents,
        execution=execution,
        outcome=outcome,
        review_input_sha256=payload.review_input_sha256,
        policy_version=bundle.policy_version,
        prompt_version=payload.prompt_version,
        repository_identity=bundle.repository_identity,
        base_commit_sha=bundle.base_commit_sha,
        head_commit_sha=bundle.head_commit_sha,
        merge_base_commit_sha=bundle.merge_base_commit_sha,
        reviewed_paths=list(bundle.reviewed_paths),
        style_guide_limitation=bundle.style_guide_limitation,
        findings=kept,
        pre_existing_findings=pre_existing,
        check_results=check_results,
        author_confirmation=author_confirmation_statement(bundle.pull_request_text),
        usage_cost_cents=usage_cost_cents,
        incomplete_reason=incomplete_reason,
        dropped_citation_count=dropped_citations,
        dropped_unsupported_absence_count=dropped_absence,
        document_scopes=list(bundle.document_scopes),
        coverage_limitations=coverage_limitations,
    )


def validate_findings(
    findings: list[Finding], bundle: ReviewBundle
) -> tuple[list[Finding], list[Finding], int, int]:
    kept: list[Finding] = []
    pre_existing: list[Finding] = []
    dropped_citations = 0
    dropped_absence = 0
    rules_by_path = {
        scope.file_path: scope.rule_ids for scope in bundle.document_scopes
    }
    for finding in findings:
        if (
            finding.rule_id == CONTRIBUTOR_CHECKLIST
            and bundle.pull_request_text is None
        ):
            continue
        elif (
            finding.rule_id not in rules_by_path.get(finding.file_path, [])
            or finding.evidence_file_path == "scope.txt"
        ):
            dropped_citations += 1
        elif finding.rule_id == DOCS_GUIDE and not cites_base_rule(finding):
            dropped_citations += 1
        elif finding.rule_id == NO_DUPLICATED_SHARED_CONTENT and (
            finding.evidence_file_path == finding.file_path
            or not is_documentation(finding.evidence_file_path)
        ):
            dropped_citations += 1
        elif not citation_matches(
            bundle,
            finding.file_path,
            finding.line_start,
            finding.line_end,
            finding.quote,
        ):
            dropped_citations += 1
        elif not citation_matches(
            bundle,
            finding.evidence_file_path,
            finding.evidence_line_start,
            finding.evidence_line_end,
            finding.evidence_quote,
            trusted_base=cites_base_rule(finding),
        ):
            dropped_citations += 1
        elif finding.parameter_absence_from_text_search and parameter_defined(
            bundle, finding.parameter_name
        ):
            dropped_absence += 1
        else:
            accepted = finding
            if finding.parameter_absence_from_text_search:
                accepted = finding.model_copy(update={"certainty": "uncertain"})
            else:
                pass
            if accepted.change_relation == "pre_existing":
                pre_existing.append(accepted)
            else:
                kept.append(accepted)
    return kept, pre_existing, dropped_citations, dropped_absence


def citation_matches(
    bundle: ReviewBundle,
    file_path: str,
    line_start: int,
    line_end: int,
    quote: str,
    *,
    trusted_base: bool = False,
) -> bool:
    if not quote.strip() or line_start < 1 or line_end < line_start:
        return False
    else:
        pass
    for collected in bundle.files:
        if (
            collected.file_path == file_path
            and (collected.change == "trusted_base") == trusted_base
        ):
            if collected.excerpts:
                for excerpt in collected.excerpts:
                    if (
                        excerpt.line_start <= line_start
                        and line_end <= excerpt.line_end
                    ):
                        lines = excerpt.content.splitlines()
                        start_offset = line_start - excerpt.line_start
                        end_offset = line_end - excerpt.line_start + 1
                        return quote in "\n".join(lines[start_offset:end_offset])
                    else:
                        pass
                return False
            else:
                lines = collected.content.splitlines()
                if line_end > len(lines):
                    return False
                else:
                    return quote in "\n".join(lines[line_start - 1 : line_end])
        else:
            pass
    return False


def parameter_defined(bundle: ReviewBundle, parameter_name: str) -> bool:
    if parameter_name == "":
        return False
    else:
        pattern = re.compile(rf"\b{re.escape(parameter_name)}\b")
        for collected in bundle.files:
            suffix_is_code = collected.file_path.endswith(
                (".py", ".yaml", ".yml", ".toml", ".json")
            )
            if (
                suffix_is_code
                and collected.change != "review_input"
                and pattern.search(collected.content)
            ):
                return True
            else:
                pass
        return False
