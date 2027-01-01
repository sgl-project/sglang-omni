# SPDX-License-Identifier: Apache-2.0
"""Find labels that rest on something the reviewer cannot read.

The reviewer reads the repository at the pinned head commit and nothing else. A label whose truth depends on the target branch or on another commit asks for evidence it never had, so finding it or missing it says nothing about the reviewer.
"""

from __future__ import annotations

import posixpath
import re
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from scripts.docs_review.matching import DefectKind, ReplayDefect
from scripts.docs_review.replay import ReplayCase, Split

VisibilityProblem = Literal[
    "anchor_not_at_head",
    "link_target_differs_on_target_branch",
    "cited_path_only_on_target_branch",
    "cited_commit_not_in_head_history",
]
LINK_PATTERN = re.compile(r"\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
CITED_PATH_PATTERN = re.compile(r"\b[\w.-]+(?:/[\w.-]+)+\.\w+\b")
CITED_COMMIT_PATTERN = re.compile(
    r"\b(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{8,40}\b"
)


class VisibilityIssue(BaseModel):
    """A scored label to check, and what it depends on outside the pinned head."""

    sample_id: str
    split: Split
    defect_id: str
    kind: DefectKind
    problem: VisibilityProblem
    detail: str


def git_output(repository: Path, *arguments: str) -> str | None:
    """What the git command printed, or None when it failed."""
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout if completed.returncode == 0 else None


def files_at(repository: Path, commit_sha: str) -> set[str]:
    listed = git_output(repository, "ls-tree", "-r", "-z", "--name-only", commit_sha)
    if listed is None:
        raise RuntimeError(f"cannot read the files of commit {commit_sha}")
    else:
        return set(listed.split("\0"))


def find_visibility_issues(
    cases: list[ReplayCase], repository: Path, target_branch: str
) -> list[VisibilityIssue]:
    """The defect and skip labels that need evidence from outside their pinned head.

    Nits are left out because they count neither way, which is also how an issue found here is resolved. This cannot see dependence on anything outside git, such as a published package.
    """
    issues: list[VisibilityIssue] = []
    for case in cases:
        head_files = files_at(repository, case.head_commit_sha)
        target_commit_sha = (
            git_output(
                repository,
                "rev-list",
                "-1",
                "--first-parent",
                f"--before={case.review_cutoff_time.isoformat()}",
                target_branch,
            )
            or ""
        ).strip()
        if not target_commit_sha:
            raise RuntimeError(
                f"{target_branch} has no commit before the cutoff of {case.sample_id}"
            )
        else:
            target_files = files_at(repository, target_commit_sha)
        for label in case.labeled_defects:
            if label.kind not in ("defect", "skip"):
                continue
            else:
                issues.extend(
                    VisibilityIssue(
                        sample_id=case.sample_id,
                        split=case.split,
                        defect_id=label.defect_id,
                        kind=label.kind,
                        problem=problem,
                        detail=detail,
                    )
                    for problem, detail in label_problems(
                        label, case, repository, head_files, target_files
                    )
                )
    return issues


def label_problems(
    label: ReplayDefect,
    case: ReplayCase,
    repository: Path,
    head_files: set[str],
    target_files: set[str],
) -> list[tuple[VisibilityProblem, str]]:
    problems: list[tuple[VisibilityProblem, str]] = []
    for place in (label, *label.additional_anchors):
        where = f"{place.file_path}:{place.line_start}-{place.line_end}"
        text = git_output(
            repository, "show", f"{case.head_commit_sha}:{place.file_path}"
        )
        lines = (text or "").splitlines()
        if place.line_end > len(lines):
            problems.append(("anchor_not_at_head", where))
            continue
        else:
            pass
        anchored_text = "\n".join(lines[place.line_start - 1 : place.line_end])
        for link in LINK_PATTERN.findall(anchored_text):
            if "://" in link:
                continue
            else:
                target = posixpath.normpath(
                    posixpath.join(posixpath.dirname(place.file_path), link)
                )
            if (target in head_files) != (target in target_files):
                problems.append(
                    ("link_target_differs_on_target_branch", f"{where} -> {target}")
                )
            else:
                pass
    for cited_path in sorted(set(CITED_PATH_PATTERN.findall(label.note))):
        if cited_path in target_files and cited_path not in head_files:
            problems.append(("cited_path_only_on_target_branch", cited_path))
        else:
            pass
    for cited_commit in sorted(set(CITED_COMMIT_PATTERN.findall(label.note))):
        is_commit = git_output(
            repository, "cat-file", "-e", f"{cited_commit}^{{commit}}"
        )
        is_ancestor = git_output(
            repository,
            "merge-base",
            "--is-ancestor",
            cited_commit,
            case.head_commit_sha,
        )
        if is_commit is not None and is_ancestor is None:
            problems.append(("cited_commit_not_in_head_history", cited_commit))
        else:
            pass
    return problems
