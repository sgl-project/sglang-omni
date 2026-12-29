# SPDX-License-Identifier: Apache-2.0
"""Open a pull request with an updated memory.md. A person reviews and merges it."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from statistics import mean

from scripts.memory_update.collect import CollectError, run_gh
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
    return result.stdout.strip()


def check_ready(root: Path, repository: str, remote: str) -> None:
    """Run before the model call: everything a later push needs, and no update waiting."""
    head_reference(root, remote, repository, "")
    git(root, "var", "GIT_COMMITTER_IDENT")
    if git(root, "status", "--porcelain"):
        raise PublishError("the checkout has local changes")
    git(root, "fetch", "--quiet", f"https://github.com/{repository}.git", "main")
    if git(root, "rev-parse", "HEAD") != git(root, "rev-parse", "FETCH_HEAD"):
        raise PublishError(f"check out the current main of {repository} first")
    fields = ["--json", "number,headRefName"]
    listed = run_gh(
        ["pr", "list", "-R", repository, "--state", "open", "--limit", "20"]
        + ["--search", f'"{TITLE}" in:title', *fields]
    )
    waiting = [
        pr["number"]
        for pr in json.loads(listed)
        if pr["headRefName"].startswith(BRANCH_PREFIX)
    ]
    if waiting:
        raise PublishError(f"update #{waiting[0]} is still open; merge or close it")


def literal(text: str) -> str:
    """A code span, so text from a model or other people cannot mention, link or close anything."""
    flat = " ".join(text.split()).replace("`", "'")
    return f"`{flat[:MAX_TEXT_CHARACTERS]}`"


def render_change(change: dict) -> str:
    rule = literal(change["rule_id"])
    lines = [f"- **{change['action']}** {rule} ({change['reason']})"]
    lines = [*lines, f"  - Why: {literal(change['detail'])}"]
    if change["action"] == "add" and len(change["maintainers"]) == 1:
        lines = [
            *lines,
            "  - **Only one maintainer asked for this.** Is it a shared convention?",
        ]
    quotes = [
        f"  - #{item['pull_request']}: {literal(item['quote'])}"
        for item in change["evidence"]
    ]
    return "\n".join([*lines, *quotes])


def average(runs: list[dict], name: str) -> str:
    return f"{mean(run[name] for run in runs):.1f}"


def render_validation(result: dict) -> list[str]:
    old, new = result["before"], result["after"]
    shown = result["new_findings"][:MAX_SHOWN_FINDINGS]
    lines = [
        f"The agent reviewed {len(result['pull_requests'])} newer pull requests with each memory, "
        f"{len(new)} times each. The rules were not learned from them.",
        "",
        "| Average per run | Current memory | Proposed memory |",
        "| --- | --- | --- |",
        f"| Maintainer comments also found, of {result['comment_count']} "
        f"| {average(old, 'caught')} | {average(new, 'caught')} |",
        f"| All findings | {average(old, 'findings')} | {average(new, 'findings')} |",
        "",
        "This shows no clear loss, not that the rules help.",
        "",
    ]
    if not shown:
        return [
            *lines,
            "No new finding was repeated, so the rules show no effect here.",
        ]
    return [
        *lines,
        "**New findings to judge.** Only the proposed memory reports these, in at least "
        f"{MIN_RUNS_WITH_FINDING} runs. Are they real problems?",
        "",
        *[
            f"- #{f['pull_request']} {literal(f['file_path'])} line {f['line_start']}: "
            f"{literal(f['claim'])}"
            for f in shown
        ],
        *(
            [f"- {len(result['new_findings']) - len(shown)} more are in the trace."]
            if len(result["new_findings"]) > len(shown)
            else []
        ),
    ]


def render_body(lines: list[dict]) -> str:
    """Describe the applied changes. The model name and rejected proposals stay in the trace."""
    run, *changes = lines
    applied = [change for change in changes if change["status"] == "applied"]
    return "\n".join(
        [
            "## Motivation",
            "",
            "Keep the documentation review conventions in line with recent reviews. Learned from "
            f"{len(run['pull_requests'])} pull requests merged from {run['prs_merged_from']} "
            f"through {run['prs_merged_until']}.",
            "",
            "## Modifications",
            "",
            *[render_change(change) for change in applied],
            "",
            "## Accuracy Test",
            "",
            *render_validation(run["validation"]),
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
    same = f"{match[1]}/{match[2]}".lower() == repository.lower()
    return branch if same else f"{match[1]}:{branch}"


def publish(
    root: Path, memory_path: Path, repository: str, remote: str, lines: list[dict]
) -> str:
    """Commit memory.md alone on a new branch, push it, and return the pull request's URL."""
    branch = f"{BRANCH_PREFIX}{lines[0]['run_id']}"
    head = head_reference(root, remote, repository, branch)
    try:
        git(root, "switch", "--quiet", "-c", branch)
        git(root, "commit", "--quiet", "-m", TITLE, "--", str(memory_path))
    except PublishError:
        # A changed file would stop every later run in this checkout.
        git(root, "restore", "--staged", "--worktree", "--", str(memory_path))
        raise
    git(root, "push", "--quiet", remote, f"HEAD:refs/heads/{branch}")
    try:
        return run_gh(
            ["pr", "create", "-R", repository, "--base", "main", "--head", head]
            + ["--title", TITLE, "--body", render_body(lines)]
        ).strip()
    except CollectError as error:
        raise PublishError(f"pushed {branch}, but {error}") from error
