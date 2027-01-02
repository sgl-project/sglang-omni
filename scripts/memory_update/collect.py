# SPDX-License-Identifier: Apache-2.0
"""Read what maintainers said about documentation in approved, merged pull requests. Read-only."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import PurePosixPath

from scripts.docs_review.collect import DOCUMENTATION_SUFFIXES
from scripts.memory_update.check import TOOL_PATHS
from scripts.memory_update.github_types import (
    GitHubComment,
    GitHubFile,
    GitHubPullRequest,
    GitHubReply,
)
from scripts.memory_update.models import Comment, PullRequest

MAINTAINERS = {"OWNER", "MEMBER", "COLLABORATOR"}
BOTS = {
    "github-actions",
    "copilot-pull-request-reviewer",
    "copilot",
    "gemini-code-assist",
}
# The review bot posts from the account of a maintainer, who also writes comments there.
BOT_COMMENT_PREFIX = "[review-bot]"
GH_TIMEOUT_SECONDS = 120
GH_ATTEMPTS = 3
PARALLEL_REQUESTS = 6
SEARCH_RESULT_LIMIT = 1000

SAID = "author{login __typename} authorAssociation body"


def pull_request_fields(items: int, replies: int) -> str:
    return f"""
number title mergedAt author{{login}}
files(first:100){{totalCount nodes{{path}}}}
comments(first:{items}){{totalCount nodes{{{SAID}}}}}
reviews(first:{items}){{totalCount nodes{{state {SAID}}}}}
reviewThreads(first:{items}){{totalCount nodes{{path
comments(first:{replies}){{totalCount nodes{{{SAID}}}}}}}}}
"""


SEARCH_QUERY = f"""query($search:String!,$after:String){{
search(query:$search,type:ISSUE,first:25,after:$after){{
issueCount pageInfo{{hasNextPage endCursor}}
nodes{{... on PullRequest{{{pull_request_fields(50, 10)}}}}}}}}}"""
ONE_QUERY = f"""query($owner:String!,$name:String!,$number:Int!){{
repository(owner:$owner,name:$name){{pullRequest(number:$number){{{pull_request_fields(100, 50)}}}}}}}"""


class CollectError(RuntimeError):
    """GitHub could not be read."""


@dataclass(frozen=True)
class Collected:
    pull_requests: tuple[PullRequest, ...]
    """Approved pull requests in which a maintainer commented on documentation."""
    merged_count: int
    documentation_count: int
    not_approved: tuple[int, ...]
    excluded_count: int
    cut: tuple[int, ...] = ()
    """Pull requests with more reviews or comments than were read."""
    without_comments: tuple[PullRequest, ...] = ()
    """The other approved ones, with neither files nor diff."""


def run_gh(arguments: list[str], attempts: int = 1) -> str:
    failure = ""
    for _ in range(attempts):
        try:
            result = subprocess.run(
                ["gh", *arguments],
                capture_output=True,
                text=True,
                timeout=GH_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            failure = f"gh could not run: {error}"
            continue
        if result.returncode == 0:
            return result.stdout
        else:
            pass
        failure = f"gh {arguments[0]} failed: {result.stderr.strip()[:300]}"
    raise CollectError(failure)


def query(text: str, **variables: str | int) -> GitHubReply:
    fields = [
        part
        for name, value in variables.items()
        for part in ("-F" if isinstance(value, int) else "-f", f"{name}={value}")
    ]
    reply = run_gh(["api", "graphql", "-f", f"query={text}", *fields], GH_ATTEMPTS)
    return json.loads(reply)["data"]


def merged_on(repository: str, day: date) -> list[GitHubPullRequest]:
    search = f"repo:{repository} is:pr is:merged merged:{day}"
    nodes: list[GitHubPullRequest] = []
    after: dict[str, str] = {}
    while True:
        page = query(SEARCH_QUERY, search=search, **after)["search"]
        if page["issueCount"] > SEARCH_RESULT_LIMIT:
            raise CollectError(f"too many pull requests merged on {day}")
        else:
            pass
        nodes = [*nodes, *page["nodes"]]
        if not page["pageInfo"]["hasNextPage"]:
            return nodes
        else:
            pass
        after = {"after": page["pageInfo"]["endCursor"]}


def read_files(repository: str, number: int) -> list[GitHubFile]:
    path = f"repos/{repository}/pulls/{number}/files?per_page=100"
    pages = json.loads(run_gh(["api", "--paginate", "--slurp", path], GH_ATTEMPTS))
    return [file for page in pages for file in page]


def is_documentation(path: str) -> bool:
    return (
        path.startswith("docs/")
        and PurePosixPath(path).suffix in DOCUMENTATION_SUFFIXES
    )


def login(comment: GitHubComment | GitHubPullRequest) -> str:
    return (comment["author"] or {}).get("login", "")


def is_bot_comment(body: str) -> bool:
    return body.lstrip().startswith(BOT_COMMENT_PREFIX)


def is_reviewer(comment: GitHubComment, pull_request: GitHubPullRequest) -> bool:
    """A maintainer, not a bot, and not the author of the pull request."""
    name = login(comment)
    return (
        name not in ("", login(pull_request))
        and name.lower().removesuffix("[bot]") not in BOTS
        and comment["author"].get("__typename") != "Bot"
        and comment["authorAssociation"] in MAINTAINERS
        and not is_bot_comment(comment["body"])
    )


def is_approved(pull_request: GitHubPullRequest) -> bool:
    return any(
        review["state"] == "APPROVED" and is_reviewer(review, pull_request)
        for review in pull_request["reviews"]["nodes"]
    )


def documentation_comments(
    node: GitHubPullRequest, every_comment: bool
) -> tuple[Comment, ...]:
    """Reviewer comments on documentation lines, and general ones when every_comment is set."""
    inline = [
        (thread["path"], comment)
        for thread in node["reviewThreads"]["nodes"]
        if every_comment or is_documentation(thread["path"])
        for comment in thread["comments"]["nodes"]
    ]
    general = [
        (None, comment)
        for comment in [*node["reviews"]["nodes"], *node["comments"]["nodes"]]
    ]
    return tuple(
        Comment(author=login(comment), path=path, body=comment["body"])
        for path, comment in [*inline, *(general if every_comment else [])]
        if comment["body"].strip() and is_reviewer(comment, node)
    )


def is_cut(node: GitHubPullRequest) -> bool:
    """GitHub returned only the first part of the reviews or comments."""
    threads = node["reviewThreads"]
    lists = [node["comments"], node["reviews"], threads]
    lists = [*lists, *(thread["comments"] for thread in threads["nodes"])]
    return any(found["totalCount"] > len(found["nodes"]) for found in lists)


def fetch_node(repository: str, number: int) -> GitHubPullRequest:
    owner, name = repository.split("/")
    found = query(ONE_QUERY, owner=owner, name=name, number=number)
    return found["repository"]["pullRequest"]


def make_pull_request(
    repository: str, node: GitHubPullRequest, every_file: bool
) -> PullRequest:
    """every_file adds the diff of code files. Comments on code lines never count."""
    # Checks come first, because propose.py cuts a long diff at the end.
    files = sorted(
        read_files(repository, node["number"]),
        key=lambda file: not file["filename"].startswith(TOOL_PATHS),
    )
    paths = tuple(file["filename"] for file in files)
    only_documentation = all(is_documentation(path) for path in paths)
    diff = "\n".join(
        f"=== {file['filename']}\n{file.get('patch', '')}"
        for file in files
        if every_file or is_documentation(file["filename"])
    )
    return PullRequest(
        number=node["number"],
        title=node["title"],
        author=login(node),
        merged_at=node["mergedAt"],
        changed_paths=paths,
        diff=diff,
        comments=documentation_comments(node, only_documentation),
    )


def may_change_documentation(node: GitHubPullRequest) -> bool:
    """True also when GitHub cut the file list, so the full list is read later."""
    files = node["files"]
    cut = files["totalCount"] > len(files["nodes"])
    return cut or any(is_documentation(file["path"]) for file in files["nodes"])


def fetch_one(repository: str, number: int) -> PullRequest:
    node = fetch_node(repository, number)
    if not node["mergedAt"] or not is_approved(node):
        raise CollectError(f"#{number} is not merged and approved by a maintainer")
    else:
        pass
    return make_pull_request(repository, node, every_file=True)


def collect(
    repository: str,
    since: date,
    until: date,
    included: list[int],
    excluded: set[int],
) -> Collected:
    included = list(dict.fromkeys(included))
    if excluded.intersection(included):
        raise CollectError("an included pull request is also excluded")
    else:
        pass
    days = [
        since + timedelta(days=offset) for offset in range((until - since).days + 1)
    ]
    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        by_day = list(pool.map(lambda day: merged_on(repository, day), days))
        merged = {node["number"]: node for nodes in by_day for node in nodes}
        candidates = [
            node for node in merged.values() if may_change_documentation(node)
        ]
        listed = [node for node in candidates if node["number"] not in excluded]
        allowed = list(
            pool.map(
                lambda node: (
                    fetch_node(repository, node["number"]) if is_cut(node) else node
                ),
                listed,
            )
        )
        approved = [
            node
            for node in allowed
            if node["number"] not in included and is_approved(node)
        ]
        commented = [node for node in approved if documentation_comments(node, True)]
        read = list(
            pool.map(lambda node: make_pull_request(repository, node, False), commented)
        )
        extra = list(pool.map(lambda number: fetch_one(repository, number), included))
    useful = [pull_request for pull_request in read if pull_request.comments]
    useful_numbers = {pull_request.number for pull_request in useful}
    return Collected(
        pull_requests=tuple(
            sorted([*useful, *extra], key=lambda pull_request: pull_request.number)
        ),
        without_comments=tuple(
            PullRequest(
                number=node["number"],
                title=node["title"],
                author=login(node),
                merged_at=node["mergedAt"],
                changed_paths=(),
                diff="",
                comments=(),
            )
            for node in approved
            if node["number"] not in useful_numbers
        ),
        merged_count=len(merged),
        documentation_count=len(candidates),
        not_approved=tuple(
            sorted(node["number"] for node in allowed if not is_approved(node))
        ),
        excluded_count=len(candidates) - len(allowed),
        cut=tuple(sorted(node["number"] for node in allowed if is_cut(node))),
    )
