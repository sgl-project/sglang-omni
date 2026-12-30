# SPDX-License-Identifier: Apache-2.0
"""Open a pull request with an updated memory.md. A person reviews and merges it."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from statistics import mean
from typing import Literal

from scripts.memory_update.collect import CollectError, run_gh
from scripts.memory_update.models import (
    ChangeRecord,
    NewFinding,
    RunCount,
    UpdateTrace,
    ValidationResult,
)
from scripts.memory_update.validate import MAX_SHOWN_FINDINGS, MIN_RUNS_WITH_FINDING

BRANCH_PREFIX = "memory-update/"
# Without [Docs], so a later update does not learn from its own pull request.
TITLE = "[Tooling] Update the documentation review memory"
GIT_TIMEOUT_SECONDS = 300
MAX_TEXT_CHARACTERS = 300


class PublishError(RuntimeError):
    """The update could not be published."""


def git(root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PublishError(f"git {arguments[0]} could not run: {error}") from error
    if result.returncode != 0:
        raise PublishError(f"git {arguments[0]} failed: {result.stderr.strip()[:300]}")
    else:
        pass
    return result.stdout.strip()


def check_ready(root: Path, repository: str, remote: str) -> None:
    """Run before the model call: everything a later push needs, and no update waiting.

    main is read with gh, because a private repository or an SSH-only machine cannot fetch it over plain HTTPS.
    """
    head_reference(root, remote, repository, "")
    git(root, "var", "GIT_COMMITTER_IDENT")
    if git(root, "status", "--porcelain"):
        raise PublishError("the checkout has local changes")
    else:
        pass
    main = run_gh(["api", f"repos/{repository}/commits/main", "--jq", ".sha"])
    if git(root, "rev-parse", "HEAD") != main.strip():
        raise PublishError(f"check out the current main of {repository} first")
    else:
        pass
    fields = ["--json", "number,headRefName"]
    listed = run_gh(
        ["pr", "list", "-R", repository, "--state", "open", "--limit", "20"]
        + ["--search", f"head:{BRANCH_PREFIX}", *fields]
    )
    waiting = [
        pull_request["number"]
        for pull_request in json.loads(listed)
        if pull_request["headRefName"].startswith(BRANCH_PREFIX)
    ]
    if waiting:
        raise PublishError(f"update #{waiting[0]} is still open; merge or close it")
    else:
        pass


def literal(text: str) -> str:
    """A code span, so text from a model or other people cannot mention, link or close anything."""
    flat = " ".join(text.split()).replace("`", "'")
    return f"`{flat[:MAX_TEXT_CHARACTERS]}`"


def render_change(change: ChangeRecord, source_repository: str) -> str:
    rule = literal(change["rule_id"] or "")
    lines = [f"- **{change['action']}** {rule} ({change['reason']})"]
    lines = [*lines, f"  - Why: {literal(change['detail'])}"]
    if change["action"] == "add" and len(change["maintainers"]) == 1:
        lines = [
            *lines,
            "  - **Only one maintainer asked for this.** Is it a shared convention?",
        ]
    else:
        pass
    quotes = [
        f"  - {source_repository}#{quotation['pull_request']}: {literal(quotation['quote'])}"
        for quotation in change["evidence"]
    ]
    return "\n".join([*lines, *quotes])


def average(runs: list[RunCount], name: Literal["caught", "findings"]) -> str:
    return f"{mean(run[name] for run in runs):.1f}"


def render_findings(findings: list[NewFinding], source_repository: str) -> list[str]:
    return [
        f"- {source_repository}#{finding['pull_request']} {literal(finding['file_path'])} "
        f"line {finding['line_start']}: {literal(finding['claim'])}"
        for finding in findings[:MAX_SHOWN_FINDINGS]
    ] + (
        [f"- {len(findings) - MAX_SHOWN_FINDINGS} more are in the trace."]
        if len(findings) > MAX_SHOWN_FINDINGS
        else []
    )


def render_validation(
    result: ValidationResult, added_rule_ids: list[str], source_repository: str
) -> list[str]:
    """Findings are grouped by the added rule they apply, so a person can judge each rule."""
    old, new = result["before"], result["after"]
    lines = [
        f"The agent reviewed {len(result['pull_requests'])} newer pull requests with each memory, "
        f"{len(new)} times each. The rules were not learned from them. It also reviewed the merged "
        f"version of {len(result['practice_only'])} without such comments, only to see whether they "
        "follow the new rules. The table leaves these out.",
        "",
        "| Average per run | Current memory | Proposed memory |",
        "| --- | --- | --- |",
        f"| Maintainer comments also found, of {result['comment_count']} "
        f"| {average(old, 'caught')} | {average(new, 'caught')} |",
        f"| All findings | {average(old, 'findings')} | {average(new, 'findings')} |",
        "",
        "This shows no clear loss, not that the rules help.",
        "",
        "**New findings to judge.** Only the proposed memory reports these, in at least "
        f"{MIN_RUNS_WITH_FINDING} runs. Are they real problems?",
    ]
    for rule_id in added_rule_ids:
        found = [
            finding
            for finding in result["new_findings"]
            if finding["new_rule_id"] == rule_id
        ]
        shown = render_findings(found, source_repository) or [
            "- None repeated, so no clear effect here."
        ]
        lines = [*lines, "", f"From {literal(rule_id)}:", "", *shown]
    others = [
        finding
        for finding in result["new_findings"]
        if finding["new_rule_id"] not in added_rule_ids
    ]
    if not others:
        return lines
    else:
        pass
    return [
        *lines,
        "",
        "Not from an added rule. Runs differ, so these may be chance:",
        "",
        *render_findings(others, source_repository),
    ]


def render_body(trace: UpdateTrace, source_repository: str) -> str:
    """Describe the applied changes. The model name and rejected proposals stay in the trace.

    References name their repository, because the update may be opened in another one.
    """
    applied = [change for change in trace.changes if change["status"] == "applied"]
    added_rule_ids = [
        change["rule_id"] or "" for change in applied if change["action"] == "add"
    ]
    return "\n".join(
        [
            "## Motivation",
            "",
            "Keep the documentation review conventions in line with recent reviews. Learned from "
            f"{len(trace.run['pull_requests'])} pull requests merged from {trace.run['prs_merged_from']} "
            f"through {trace.run['prs_merged_until']}.",
            "",
            "## Modifications",
            "",
            *[render_change(change, source_repository) for change in applied],
            "",
            "## Accuracy Test",
            "",
            *render_validation(
                trace.run["validation"], added_rule_ids, source_repository
            ),
            "",
            "Generated by `scripts/memory_update`. Code checked that each quote exists. Please check "
            "that the quotes support the rule before merging.",
            "",
        ]
    )


def head_reference(root: Path, remote: str, repository: str, branch: str) -> str:
    url = git(root, "remote", "get-url", "--push", remote)
    match = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if match is None:
        raise PublishError(f"remote {remote} is not a GitHub repository")
    else:
        pass
    same = f"{match[1]}/{match[2]}".lower() == repository.lower()
    return branch if same else f"{match[1]}:{branch}"


def roll_back(root: Path, memory_path: Path, start: list[str], branch: str) -> None:
    """A changed file would stop every later run in this checkout, and a branch would stay behind."""
    git(root, "restore", "--staged", "--worktree", "--", str(memory_path))
    git(root, "switch", "--quiet", *start)
    if git(root, "branch", "--list", branch):
        git(root, "branch", "--quiet", "-D", branch)
    else:
        pass


def publish(
    root: Path,
    memory_path: Path,
    repository: str,
    source_repository: str,
    remote: str,
    trace: UpdateTrace,
) -> str:
    """Commit memory.md alone on a new branch, push it, and return the pull request's URL."""
    branch = f"{BRANCH_PREFIX}{trace.run['run_id']}"
    name = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    detached = ["--detach", git(root, "rev-parse", "HEAD")]
    start = detached if name == "HEAD" else [name]
    try:
        head = head_reference(root, remote, repository, branch)
        git(root, "switch", "--quiet", "-c", branch)
        git(root, "commit", "--quiet", "-m", TITLE, "--", str(memory_path))
        git(root, "push", "--quiet", remote, f"HEAD:refs/heads/{branch}")
    except PublishError:
        roll_back(root, memory_path, start, branch)
        raise
    try:
        return run_gh(
            ["pr", "create", "-R", repository, "--base", "main", "--head", head]
            + ["--title", TITLE, "--body", render_body(trace, source_repository)]
        ).strip()
    except CollectError as error:
        raise PublishError(f"pushed {branch}, but {error}") from error
