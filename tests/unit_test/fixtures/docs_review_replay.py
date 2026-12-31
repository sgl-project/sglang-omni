# SPDX-License-Identifier: Apache-2.0
"""Shared cases and findings for the docs review replay tests."""

from __future__ import annotations

from datetime import datetime, timezone

from scripts.docs_review.audit import CONTRIBUTOR_CHECKLIST
from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.models import Finding
from scripts.docs_review.replay import ReplayCase, ReplayMaterial

GUIDE = "docs/cookbook/guide.md"


CUTOFF = datetime(2026, 11, 22, 15, 20, 39, tzinfo=timezone.utc)


COOKBOOK_RECIPE = "COOKBOOK_RECIPE"


DOCS_MATCH_CODE = "DOCS_MATCH_CODE"


def make_finding(rule_id: str, line_start: int, line_end: int, quote: str) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=GUIDE,
        line_start=line_start,
        line_end=line_end,
        quote=quote,
        claim=f"{rule_id} at {line_start}",
        evidence_file_path=GUIDE,
        evidence_line_start=1,
        evidence_line_end=1,
        evidence_quote="# Guide cookbook",
        impact="Readers cannot follow the step.",
        suggested_fix="Explain where the file comes from.",
        change_relation="introduced",
        certainty="supported",
    )


def make_case(
    base: str,
    head: str,
    sample_id: str = "guide",
    defects: list[ReplayDefect] | None = None,
    materials: list[ReplayMaterial] | None = None,
) -> ReplayCase:
    if defects is None:
        labeled = [
            ReplayDefect(
                defect_id="wheel-lacks-yaml",
                rule_id=COOKBOOK_RECIPE,
                accepted_rule_ids=[DOCS_MATCH_CODE],
                file_path=GUIDE,
                line_start=3,
                line_end=7,
            )
        ]
    else:
        labeled = defects
    if materials is None:
        visible = [
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nRewrite the guide.\n",
            )
        ]
    else:
        visible = materials
    return ReplayCase(
        sample_id=sample_id,
        pull_request_number=7,
        base_commit_sha=base,
        head_commit_sha=head,
        review_cutoff_time=CUTOFF,
        labeled_defects=labeled,
        materials=visible,
        ignored_rule_ids=[CONTRIBUTOR_CHECKLIST],
    )
