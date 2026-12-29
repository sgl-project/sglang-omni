# SPDX-License-Identifier: Apache-2.0
"""Read merged documentation pull requests with the GitHub CLI. Read-only."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import PurePosixPath

from scripts.docs_review.collect import DOCUMENTATION_SUFFIXES
from scripts.memory_update.models import Comment, PullRequest

MAINTAINERS = {"OWNER", "MEMBER", "COLLABORATOR"}
BOTS = {"github-actions", "copilot-pull-request-reviewer", "copilot"}
# The Cookbook skill reads the memory. Its checker and name show in some descriptions, and D8/D11
# is the refactor batch it was written for. A match may be wrong; that only drops a diff as evidence.
MEMORY_USER_MARKS = re.compile(
    r"check_cookbook_refactor|sglang-omni-cookbook|\bD8/D11\b"
)
SEARCH_LIMIT = 500
GH_TIMEOUT_SECONDS = 120


class CollectError(RuntimeError):
    """GitHub could not be read."""


def run_gh(arguments: list[str]) -> str:
    try:
        result = subprocess.run(
            ["gh", *arguments],
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CollectError(f"gh could not run: {error}") from error
    if result.returncode != 0:
        raise CollectError(f"gh {arguments[0]} failed: {result.stderr.strip()[:300]}")
    return result.stdout


def get_all(path: str) -> list[dict]:
    pages = json.loads(run_gh(["api", "--paginate", "--slurp", path]))
    return [item for page in pages for item in page]


def find_merged(repository: str, since: str, until: str) -> list[int]:
    """Numbers of PRs titled [Docs] and merged from since through until, both included."""
    query = f'merged:{since}..{until} "[Docs]" in:title'
    found = json.loads(
        run_gh(
            ["pr", "list", "-R", repository, "--state", "merged", "--search", query]
            + ["--limit", str(SEARCH_LIMIT), "--json", "number,title"]
        )
    )
    if len(found) >= SEARCH_LIMIT:
        raise CollectError("too many pull requests; use a shorter period")
    # GitHub search ignores the brackets, so "docs" anywhere in a title matches.
    return sorted(pr["number"] for pr in found if "[docs]" in pr["title"].lower())


def is_documentation(path: str) -> bool:
    return PurePosixPath(path).suffix in DOCUMENTATION_SUFFIXES


def is_bot(user: dict) -> bool:
    login = user["login"].lower()
    return user.get("type") == "Bot" or login.removesuffix("[bot]") in BOTS


def make_comments(items: list[dict]) -> tuple[Comment, ...]:
    return tuple(
        Comment(
            author=item["user"]["login"],
            is_maintainer=item.get("author_association") in MAINTAINERS,
            body=item["body"],
        )
        for item in items
        if item.get("user") and item.get("body") and not is_bot(item["user"])
    )


def fetch(repository: str, number: int) -> PullRequest:
    root = f"repos/{repository}"
    pr = json.loads(run_gh(["api", f"{root}/pulls/{number}"]))
    if not pr["merged_at"]:
        raise CollectError(f"#{number} is not merged")
    files = get_all(f"{root}/pulls/{number}/files?per_page=100")
    comments = [
        *get_all(f"{root}/pulls/{number}/reviews?per_page=100"),
        *get_all(f"{root}/pulls/{number}/comments?per_page=100"),
        *get_all(f"{root}/issues/{number}/comments?per_page=100"),
    ]
    diff = "\n".join(
        f"=== {file['filename']}\n{file.get('patch', '')}"
        for file in files
        if is_documentation(file["filename"])
    )
    return PullRequest(
        number=number,
        title=pr["title"],
        author=pr["user"]["login"],
        merged_at=pr["merged_at"],
        uses_memory=bool(
            MEMORY_USER_MARKS.search(f"{pr['title']}\n{pr['body'] or ''}")
        ),
        changed_paths=tuple(file["filename"] for file in files),
        documentation_diff=diff,
        comments=make_comments(comments),
    )
