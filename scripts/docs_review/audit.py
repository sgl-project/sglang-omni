# SPDX-License-Identifier: Apache-2.0
"""Deterministic checklist and check-status audit.

These checks report missing evidence. They do not reject a pull request.
"""

from __future__ import annotations

import re

from scripts.docs_review.developer_reference import strip_doc_suffix
from scripts.docs_review.models import (
    CheckFreshness,
    CheckRecord,
    CheckStatus,
    CheckView,
    Finding,
    ReviewChanges,
)

POLICY_VERSION = "2026-12-15.1"
CONTRIBUTOR_CHECKLIST = "CONTRIBUTOR_CHECKLIST"
PERFORMANCE_EVIDENCE = "PERFORMANCE_EVIDENCE"
DEVELOPER_REFERENCE_H2_SCOPE = "DEVELOPER_REFERENCE_H2_SCOPE"
DEVELOPER_REFERENCE_CONCISENESS = "DEVELOPER_REFERENCE_CONCISENESS"
DEVELOPER_REFERENCE_NECESSITY_FIELD = "Developer Reference necessity"

CHECKLIST_HEADING = "## Contributor checklist"
PERFORMANCE_CLAIM = re.compile(
    r"(faster|speedup|speed-up|\d+(?:\.\d+)?\s*x|\d+(?:\.\d+)?\s*%)",
    re.IGNORECASE,
)
SPEECH_WORKLOAD = re.compile(r"\b(tts|asr|speech|seedtts)\b", re.IGNORECASE)
REQUIRED_CHECKLIST_FIELDS = (
    "Purpose",
    "Reviewed the final diff",
    "Checks",
    "Untested",
    "Performance",
)
PERFORMANCE_DETAIL_FIELDS = (
    "Baseline commit",
    "Head commit",
    "Before",
    "After",
    "Unit",
    "Command",
    "Hardware",
    "Software",
    "Model",
    "Dataset",
    "Config",
    "Load",
    "Repeats",
    "Raw results",
    "Quality",
)


def audit_changes(changes: ReviewChanges, pull_request_text: str) -> list[Finding]:
    findings: list[Finding] = []
    if changes.reviewed_paths:
        findings.extend(audit_checklist(changes, pull_request_text))
        findings.extend(audit_developer_reference(changes, pull_request_text))
    else:
        pass
    return findings


def audit_developer_reference(
    changes: ReviewChanges, pull_request_text: str
) -> list[Finding]:
    """Flag ungrouped or unjustified Developer Reference H2 sidebar and document additions."""
    dev_ref = changes.developer_reference
    findings: list[Finding] = []
    fields = parse_checklist(pull_request_text) or {}
    has_necessity_rationale = bool(
        fields.get(DEVELOPER_REFERENCE_NECESSITY_FIELD, "").strip()
    )
    covered_targets: set[str] = set()

    for entry in dev_ref.direct_leaf_index_entries_when_grouped():
        covered_targets.add(entry.target_path)
        findings.append(
            developer_reference_finding(
                file_path=entry.file_path,
                line_number=entry.line_number,
                quote=entry.raw_entry,
                claim=(
                    f"Adds a direct top-level Developer Reference entry ({entry.raw_entry!r}) "
                    f"in {entry.file_path} while Developer Reference uses grouped H2 sections. "
                    "Should this page live under an existing docs/developer_reference/sections/*.md "
                    "H2 section instead?"
                ),
                impact=(
                    "Direct entries bypass the Developer Reference H2 section groups and "
                    "clutter the top-level sidebar."
                ),
                suggested_fix=(
                    "Move this entry into an existing docs/developer_reference/sections/*.md "
                    "toctree, or explain why a new top-level Developer Reference H2 section is "
                    "required in '- Developer Reference necessity: ...'. This is a follow-up, not a rejection."
                ),
            )
        )

    if has_necessity_rationale:
        return findings
    else:
        pass

    for entry in dev_ref.expanding_index_entries():
        if entry.target_path in covered_targets:
            continue
        else:
            covered_targets.add(entry.target_path)
        findings.append(
            developer_reference_finding(
                file_path=entry.file_path,
                line_number=entry.line_number,
                quote=entry.raw_entry,
                claim=(
                    f"Adds a new Developer Reference H2 sidebar entry ({entry.raw_entry!r}) "
                    "without stating its purpose and necessity. Clarify: (1) what concrete "
                    "developer task requires this addition, (2) why an existing Developer "
                    "Reference section or page cannot cover it, and (3) whether the added "
                    "content is concise rather than redundant or AI-generated boilerplate."
                ),
                impact=(
                    "Unbounded additions under Developer Reference expand the sidebar and "
                    "accumulate redundant or low-signal documentation."
                ),
                suggested_fix=(
                    "Add '- Developer Reference necessity: <reason>' to the Contributor checklist "
                    "explaining the purpose, why an existing page/section is insufficient, and "
                    "how the content stays concise, or fold the essentials into an existing "
                    "Developer Reference page. This is a follow-up, not a rejection."
                ),
            )
        )

    for entry in dev_ref.added_section_entries:
        if entry.target_path in covered_targets:
            continue
        else:
            covered_targets.add(entry.target_path)
        findings.append(
            developer_reference_finding(
                file_path=entry.file_path,
                line_number=entry.line_number,
                quote=entry.raw_entry,
                claim=(
                    f"Adds a new document ({entry.raw_entry!r}) under Developer Reference H2 "
                    f"section '{entry.section_title}' without stating its purpose and necessity. "
                    "Clarify: (1) what concrete developer task this document enables, (2) why "
                    f"it cannot be added concisely to an existing page in '{entry.section_title}', "
                    "and (3) confirm the text is concise and free of AI-generated filler."
                ),
                impact=(
                    "Adding standalone documents under Developer Reference without clear "
                    "necessity fragments developer docs and increases maintenance drift."
                ),
                suggested_fix=(
                    "Add '- Developer Reference necessity: <reason>' to the Contributor checklist, "
                    "or merge the concise technical details into an existing page under this "
                    "section. This is a follow-up, not a rejection."
                ),
            )
        )

    for document in dev_ref.reviewable_added_documents():
        doc_target = strip_doc_suffix(document.file_path)
        if doc_target in covered_targets:
            continue
        else:
            covered_targets.add(doc_target)
        findings.append(
            developer_reference_finding(
                file_path=document.file_path,
                line_number=1,
                quote=document.title,
                claim=(
                    f"Adds a new Developer Reference document ({document.file_path}, "
                    f"{document.line_count} lines) without stating its purpose and necessity. "
                    "Clarify: (1) what concrete developer task it unblocks, (2) why an existing "
                    "Developer Reference page cannot cover this topic, and (3) confirm the content "
                    "is concise rather than AI-generated boilerplate."
                ),
                impact=(
                    "New standalone Developer Reference pages require clear justification to "
                    "avoid redundant or bloated documentation."
                ),
                suggested_fix=(
                    "Add '- Developer Reference necessity: <reason>' to the Contributor checklist, "
                    "or consolidate the concrete technical details into an existing Developer "
                    "Reference page. This is a follow-up, not a rejection."
                ),
            )
        )
    return findings


def interpret_checks(
    checks: list[CheckRecord], head_commit_sha: str
) -> list[CheckView]:
    return [interpret_check(check, head_commit_sha) for check in checks]


def author_confirmation_statement(pull_request_text: str) -> str:
    fields = parse_checklist(pull_request_text)
    if fields is None or "Reviewed the final diff" not in fields:
        return "not provided"
    else:
        statement = fields["Reviewed the final diff"]
        return f"author_reported: {statement}"


def parse_checklist(pull_request_text: str) -> dict[str, str] | None:
    if CHECKLIST_HEADING not in pull_request_text:
        return None
    else:
        pass
    after = pull_request_text.split(CHECKLIST_HEADING, maxsplit=1)[1]
    fields: dict[str, str] = {}
    for line in after.splitlines():
        if line.startswith("## "):
            break
        elif line.startswith("- ") and ": " in line:
            field_name, value = line[2:].split(": ", maxsplit=1)
            fields[field_name.strip()] = value.strip()
        else:
            pass
    return fields


def audit_checklist(changes: ReviewChanges, pull_request_text: str) -> list[Finding]:
    fields = parse_checklist(pull_request_text)
    findings: list[Finding] = []
    if fields is None:
        findings.append(
            checklist_finding(
                changes,
                "Contributor checklist is missing.",
                "A maintainer cannot see what the author reviewed or ran.",
                "Paste the contributor checklist from CONTRIBUTING.md. This is a follow-up, not a rejection.",
            )
        )
        return findings
    else:
        pass
    missing = [
        field_name
        for field_name in REQUIRED_CHECKLIST_FIELDS
        if field_missing(fields, field_name)
    ]
    if missing:
        findings.append(
            checklist_finding(
                changes,
                f"Contributor checklist is missing {', '.join(missing)}.",
                "A maintainer cannot tell what was reviewed or measured.",
                "Fill in the missing checklist fields. This is a follow-up, not a rejection.",
            )
        )
    else:
        pass
    reviewed = fields.get("Reviewed the final diff", "")
    if reviewed and reviewed.lower() != "yes":
        findings.append(
            checklist_finding(
                changes,
                "The author has not confirmed that they reviewed the final diff.",
                "The confirmation is self-reported, and this one is not yes.",
                "Read the final diff and set Reviewed the final diff to yes. This is not a rejection.",
            )
        )
    else:
        pass
    if performance_details_required(fields, changes.added_documentation_text):
        findings.extend(audit_performance(changes, fields))
    else:
        pass
    return findings


def field_missing(fields: dict[str, str], field_name: str) -> bool:
    if field_name == "Performance" and any(
        fields.get(name) for name in PERFORMANCE_DETAIL_FIELDS
    ):
        return False
    else:
        return field_name not in fields or fields[field_name] == ""


def performance_details_required(fields: dict[str, str], added_text: str) -> bool:
    if PERFORMANCE_CLAIM.search(added_text):
        return True
    elif fields.get("Performance", "").lower() == "not applicable":
        return False
    elif "Performance" not in fields:
        return False
    else:
        return True


def audit_performance(changes: ReviewChanges, fields: dict[str, str]) -> list[Finding]:
    findings: list[Finding] = []
    missing = [
        field_name
        for field_name in PERFORMANCE_DETAIL_FIELDS
        if field_name not in fields or fields[field_name] == ""
    ]
    if missing:
        findings.append(
            performance_finding(
                changes,
                f"Performance claim is missing comparable evidence: {', '.join(missing)}.",
                "A reader cannot tell whether the numbers are comparable.",
                "Add the missing before/after measurements. This is a follow-up, not a rejection.",
            )
        )
    else:
        pass
    comparable = fields.get("Conditions comparable", "yes")
    if comparable.lower() == "no":
        findings.append(
            performance_finding(
                changes,
                "Performance conditions are not comparable.",
                "Before and after numbers from different conditions are not a speedup.",
                "Rerun both sides on the same hardware, model, dataset, and load.",
            )
        )
    else:
        pass
    if SPEECH_WORKLOAD.search(changes.added_documentation_text):
        dataset = fields.get("Dataset", "")
        baseline_choice = fields.get("Baseline choice", "")
        if "seedtts" in dataset.lower() or baseline_choice:
            pass
        else:
            findings.append(
                performance_finding(
                    changes,
                    "Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.",
                    "Speech numbers are not comparable to the repository baseline.",
                    "Use SeedTTS or fill in Baseline choice.",
                )
            )
    else:
        pass
    return findings


def interpret_check(check: CheckRecord, head_commit_sha: str) -> CheckView:
    freshness = check.freshness
    if (
        check.execution_commit_sha != head_commit_sha
        and freshness == CheckFreshness.CURRENT
    ):
        freshness = CheckFreshness.STALE
    else:
        pass
    counted_as_passed = (
        check.status == CheckStatus.PASSED and freshness == CheckFreshness.CURRENT
    )
    if check.coverage == "docs_build" and counted_as_passed:
        explanation = "Docs build passed. This does not validate launch commands or hardware claims."
    elif freshness == CheckFreshness.STALE:
        explanation = "Stale check result is not a current pass."
    elif check.status == CheckStatus.SKIPPED:
        explanation = "Skipped is not a pass."
    elif check.status == CheckStatus.NOT_RUN:
        explanation = "Not run is not a pass."
    elif check.status == CheckStatus.UNKNOWN:
        explanation = "Unknown is not a pass."
    elif counted_as_passed:
        explanation = "Passed for the recorded coverage only."
    else:
        explanation = f"{check.status.value} is not a pass."
    return CheckView(
        name=check.name,
        status=check.status,
        freshness=freshness,
        execution_commit_sha=check.execution_commit_sha,
        coverage=check.coverage,
        counted_as_passed=counted_as_passed,
        explanation=explanation,
    )


def checklist_finding(
    changes: ReviewChanges, claim: str, impact: str, suggested_fix: str
) -> Finding:
    return anchored_finding(
        changes, CONTRIBUTOR_CHECKLIST, claim, impact, suggested_fix
    )


def performance_finding(
    changes: ReviewChanges, claim: str, impact: str, suggested_fix: str
) -> Finding:
    return anchored_finding(changes, PERFORMANCE_EVIDENCE, claim, impact, suggested_fix)


def developer_reference_finding(
    file_path: str,
    line_number: int,
    quote: str,
    claim: str,
    impact: str,
    suggested_fix: str,
) -> Finding:
    safe_line = max(1, line_number)
    return Finding(
        rule_id=DEVELOPER_REFERENCE_H2_SCOPE,
        file_path=file_path,
        line_start=safe_line,
        line_end=safe_line,
        quote=quote,
        claim=claim,
        evidence_file_path=file_path,
        evidence_line_start=safe_line,
        evidence_line_end=safe_line,
        evidence_quote=quote,
        impact=impact,
        suggested_fix=suggested_fix,
        change_relation="introduced",
        certainty="supported",
    )


def anchored_finding(
    changes: ReviewChanges,
    rule_id: str,
    claim: str,
    impact: str,
    suggested_fix: str,
) -> Finding:
    file_path, quote = changes.anchor_file_path, changes.anchor_quote
    return Finding(
        rule_id=rule_id,
        file_path=file_path,
        line_start=1,
        line_end=1,
        quote=quote,
        claim=claim,
        evidence_file_path=file_path,
        evidence_line_start=1,
        evidence_line_end=1,
        evidence_quote=quote,
        impact=impact,
        suggested_fix=suggested_fix,
        change_relation="introduced",
        certainty="supported",
    )
