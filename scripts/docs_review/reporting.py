# SPDX-License-Identifier: Apache-2.0
"""Render advisory review reports."""

from __future__ import annotations

from scripts.docs_review.models import CheckView, Finding, Report


def render_markdown(report: Report) -> str:
    lines = [
        "# Documentation review",
        "",
        "This report is advisory. It does not approve, merge, or close the pull request.",
        "",
        f"Input hash: `{report.review_input_sha256}`",
        f"Policy: `{report.policy_version}`",
        f"Base: `{report.base_commit_sha}`",
        f"Head: `{report.head_commit_sha}`",
        f"Author confirmation: {report.author_confirmation}",
        "",
        "## Reviewed paths",
        "",
    ]
    if report.reviewed_paths:
        for file_path in report.reviewed_paths:
            lines.append(f"- `{file_path}`")
    else:
        lines.append("- None.")
    lines.extend(["", "## Checks", ""])
    if report.check_results:
        for check in report.check_results:
            lines.append(format_check(check))
    else:
        lines.append("No check results were selected. That is not a pass.")
    lines.extend(["", "## Findings", ""])
    if report.execution == "incomplete":
        lines.append(f"This review is incomplete. {report.incomplete_reason}")
        lines.append("")
    else:
        pass
    lines.extend(format_finding_section(report.findings))
    if report.execution == "complete" and not report.findings:
        lines.extend(["", "No findings."])
    else:
        pass
    return "\n".join(lines) + "\n"


def format_check(check: CheckView) -> str:
    passed = "counted as passed" if check.counted_as_passed else "not counted as passed"
    return (
        f"- {check.name}: {check.status.value}, {check.freshness.value}, "
        f"commit {check.execution_commit_sha}, coverage {check.coverage}, {passed}. {check.explanation}"
    )


def format_finding_section(findings: list[Finding]) -> list[str]:
    if not findings:
        return ["None."]
    else:
        lines: list[str] = []
        for finding in findings:
            lines.append(
                f"- `{finding.rule_id}` ({finding.certainty}, {finding.change_relation}) "
                f"`{finding.file_path}`:{finding.line_start}: {finding.claim}"
            )
            lines.append(
                f"  Evidence: `{finding.evidence_file_path}` `{finding.evidence_quote}`"
            )
            lines.append(f"  Impact: {finding.impact}")
            lines.append(f"  Fix: {finding.suggested_fix}")
        return lines
