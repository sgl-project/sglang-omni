# SPDX-License-Identifier: Apache-2.0
"""Labels that need evidence the reviewer cannot read at the pinned head are reported."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.visibility import find_visibility_issues
from tests.unit_test.scripts.test_docs_review_replay import (
    GUIDE,
    commit_all,
    git_command,
    make_case,
    start_repository,
)


def link_label(defect_id: str, kind: str, line: int, note: str) -> ReplayDefect:
    return ReplayDefect(
        defect_id=defect_id,
        file_path=GUIDE,
        line_start=line,
        line_end=line,
        kind=kind,
        note=note,
    )


def test_labels_that_depend_on_the_target_branch_are_reported(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base = start_repository(repo)
    (repo / "docs/old").mkdir(parents=True)
    (repo / "docs/old/install.md").write_text("# Install\n", encoding="utf-8")
    git_command(repo, "checkout", "-q", "-b", "pull")
    (repo / GUIDE).parent.mkdir(parents=True, exist_ok=True)
    (repo / GUIDE).write_text(
        "# Guide\n[moved](../new/install.md)\n[old](../old/install.md)\n[gone](../no.md)\n",
        encoding="utf-8",
    )
    head = commit_all(repo, "pull request")
    git_command(repo, "checkout", "-q", "-B", "target", base)
    (repo / "docs/new").mkdir(parents=True, exist_ok=True)
    (repo / "docs/new/install.md").write_text("# Install\n", encoding="utf-8")
    moved = commit_all(repo, "move the install guide")
    labels = [
        link_label("new-link", "skip", 2, f"Resolves since {moved}."),
        link_label("old-link", "defect", 3, "Breaks after the merge."),
        link_label(
            "dead-link", "defect", 4, "Links to docs/no.md, which never existed."
        ),
        link_label("settled", "nit", 2, "Already counts neither way."),
        link_label("past-the-end", "defect", 99, "No such line."),
        link_label("heading", "defect", 1, "The heading lacks the model name."),
    ]
    case = make_case(base, head, defects=labels).model_copy(
        update={"review_cutoff_time": datetime(2090, 1, 1, tzinfo=timezone.utc)}
    )

    issues = find_visibility_issues([case], repo, "target")

    assert {(issue.defect_id, issue.problem) for issue in issues} == {
        ("new-link", "link_target_differs_on_target_branch"),
        ("new-link", "cited_commit_not_in_head_history"),
        ("old-link", "link_target_differs_on_target_branch"),
        ("past-the-end", "anchor_not_at_head"),
    }
