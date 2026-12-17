# SPDX-License-Identifier: Apache-2.0
"""Build replay cases from the review history of merged pull requests.

A merged pull request whose documentation files (the ones the reviewer
reads, under ``docs/``) drew inline review comments from a person other
than its author is a labeled sample: the
commit those comments were left on is the revision a human reviewed,
the time of the first comment is the review cutoff, and each top-level
comment is a candidate defect anchored to a file and lines. One pull
request yields one case per reviewed commit, so a second review round
that raised new points is a second case.

The pull request description is taken as it stood at the cutoff, from
its edit history, because the merged description often describes the
fixes. Issue comments and earlier review rounds before the cutoff are
the other materials; the comments of the round being scored are labels,
never materials.

Every candidate starts ``unadjudicated``. A person reads each comment
and marks it ``defect``, ``nit`` or ``skip`` and names the rule a finding
should cite; the replay refuses cases that still carry unadjudicated
comments. Re-mining a pull request keeps the adjudications already made.

GitHub is read through the ``gh`` command line, which carries the
authentication; nothing is written to GitHub.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from scripts.docs_review.collect import is_documentation
from scripts.docs_review.replay import (
    ReplayCase,
    ReplayDefect,
    ReplayMaterial,
    Split,
    commit_is_present,
    fetch_ref,
)

NOTE_LIMIT = 600
BOT_LOGINS = frozenset(
    {"github-actions", "copilot-pull-request-reviewer", "gemini-code-assist"}
)
DISCOVERY_QUERY = """
query($search: String!, $after: String) {
  search(query: $search, type: ISSUE, first: 100, after: $after) {
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        number
        author { login }
        reviewThreads(first: 100) {
          nodes {
            path
            comments(first: 1) { nodes { author { login } } }
          }
        }
      }
    }
  }
}
"""
CLEAN_DISCOVERY_QUERY = """
query($search: String!, $after: String) {
  search(query: $search, type: ISSUE, first: 50, after: $after) {
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        number
        author { login }
        files(first: 100) { nodes { path } }
        reviewThreads(first: 100) {
          nodes {
            path
            comments(first: 1) { nodes { author { login } } }
          }
        }
      }
    }
  }
}
"""
EDITS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      title
      body
      createdAt
      mergedAt
      baseRefName
      author { login }
      userContentEdits(first: 100) { nodes { editedAt diff } }
    }
  }
}
"""


class GitHubClient(Protocol):
    def rest(self, path: str) -> list[dict[str, object]]:
        """Return every page of a REST list endpoint."""

    def graphql(self, query: str, variables: dict[str, object]) -> dict[str, object]:
        """Return the ``data`` object of a GraphQL query."""


class GhClient:
    """GitHub through the ``gh`` command, which holds the credentials."""

    def rest(self, path: str) -> list[dict[str, object]]:
        output = self.run("api", "--paginate", "--slurp", path)
        pages: object = json.loads(output)
        if not isinstance(pages, list):
            raise RuntimeError(f"{path}: unexpected response")
        else:
            items: list[dict[str, object]] = []
            for page in pages:
                if isinstance(page, list):
                    items.extend(entry for entry in page if isinstance(entry, dict))
                else:
                    pass
            return items

    def graphql(self, query: str, variables: dict[str, object]) -> dict[str, object]:
        arguments = ["api", "graphql", "-f", f"query={query}"]
        for key, value in variables.items():
            if value is None:
                continue
            elif isinstance(value, int):
                arguments.extend(["-F", f"{key}={value}"])
            else:
                arguments.extend(["-f", f"{key}={value}"])
        response: object = json.loads(self.run(*arguments))
        if not isinstance(response, dict) or not isinstance(response.get("data"), dict):
            raise RuntimeError("graphql: unexpected response")
        else:
            data = response["data"]
            assert isinstance(data, dict)
            return data

    @staticmethod
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ["gh", *arguments], check=False, capture_output=True, text=True
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "gh failed")
        else:
            return completed.stdout


@dataclass(kw_only=True)
class ReviewComment:
    comment_id: int
    author: str
    created_at: datetime
    commit_sha: str
    path: str
    line_start: int | None
    line_end: int | None
    body: str
    url: str
    side: str = "RIGHT"


@dataclass(kw_only=True)
class IssueComment:
    author: str
    created_at: datetime
    body: str


@dataclass(kw_only=True)
class PullRequestRecord:
    repo: str
    number: int
    title: str
    author: str
    created_at: datetime
    merged_at: datetime | None
    base_ref: str
    current_body: str
    body_edits: list[tuple[datetime, str]]
    review_comments: list[ReviewComment] = field(default_factory=list)
    issue_comments: list[IssueComment] = field(default_factory=list)

    def body_at(self, cutoff: datetime) -> str:
        """The description as it stood at the cutoff.

        The oldest edit is the text at creation. Without an edit history
        the current text is all there is.
        """
        edits = sorted(self.body_edits)
        if not edits:
            return self.current_body
        else:
            pass
        body = edits[0][1]
        for edited_at, text in edits:
            if edited_at <= cutoff:
                body = text
            else:
                break
        return body


@dataclass(kw_only=True)
class ReviewRound:
    commit_sha: str
    cutoff: datetime
    comments: list[ReviewComment]


def parse_time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"not a timestamp: {value!r}")
    else:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )


def is_bot(login: str, user_type: object = "User") -> bool:
    return user_type == "Bot" or login.endswith("[bot]") or login in BOT_LOGINS


def login_of(user: object) -> tuple[str, object]:
    if isinstance(user, dict):
        return str(user.get("login", "")), user.get("type", "User")
    else:
        return "", "User"


def fetch_record(client: GitHubClient, repo: str, number: int) -> PullRequestRecord:
    owner, name = repo.split("/", 1)
    data = client.graphql(EDITS_QUERY, {"owner": owner, "name": name, "number": number})
    repository = data.get("repository")
    pull = repository.get("pullRequest") if isinstance(repository, dict) else None
    if not isinstance(pull, dict):
        raise RuntimeError(f"{repo}#{number}: not found")
    else:
        pass
    edits_node = pull.get("userContentEdits")
    edit_nodes = edits_node.get("nodes", []) if isinstance(edits_node, dict) else []
    body_edits = [
        (parse_time(edit["editedAt"]), str(edit.get("diff") or ""))
        for edit in edit_nodes
        if isinstance(edit, dict) and edit.get("editedAt")
    ]
    author, _ = login_of(pull.get("author"))
    record = PullRequestRecord(
        repo=repo,
        number=number,
        title=str(pull.get("title") or ""),
        author=author,
        created_at=parse_time(pull["createdAt"]),
        merged_at=parse_time(pull["mergedAt"]) if pull.get("mergedAt") else None,
        base_ref=str(pull.get("baseRefName") or "main"),
        current_body=str(pull.get("body") or ""),
        body_edits=body_edits,
    )
    for raw in client.rest(f"repos/{repo}/pulls/{number}/comments?per_page=100"):
        login, user_type = login_of(raw.get("user"))
        path = str(raw.get("path") or "")
        if raw.get("in_reply_to_id") is not None or not is_documentation(path):
            continue
        elif login == record.author or is_bot(login, user_type):
            continue
        else:
            pass
        line_end = raw.get("original_line")
        line_start = raw.get("original_start_line") or line_end
        record.review_comments.append(
            ReviewComment(
                comment_id=int(str(raw["id"])),
                author=login,
                created_at=parse_time(raw["created_at"]),
                commit_sha=str(raw["original_commit_id"]),
                path=path,
                line_start=int(str(line_start)) if line_start is not None else None,
                line_end=int(str(line_end)) if line_end is not None else None,
                body=str(raw.get("body") or ""),
                url=str(raw.get("html_url") or ""),
                side=str(raw.get("side") or "RIGHT"),
            )
        )
    for raw in client.rest(f"repos/{repo}/issues/{number}/comments?per_page=100"):
        login, user_type = login_of(raw.get("user"))
        if is_bot(login, user_type):
            continue
        else:
            record.issue_comments.append(
                IssueComment(
                    author=login,
                    created_at=parse_time(raw["created_at"]),
                    body=str(raw.get("body") or ""),
                )
            )
    return record


def review_rounds(record: PullRequestRecord) -> list[ReviewRound]:
    """Group the review comments by the commit they were left on."""
    by_commit: dict[str, list[ReviewComment]] = {}
    for comment in record.review_comments:
        by_commit.setdefault(comment.commit_sha, []).append(comment)
    rounds = [
        ReviewRound(
            commit_sha=commit,
            cutoff=min(comment.created_at for comment in comments),
            comments=sorted(comments, key=lambda c: (c.created_at, c.comment_id)),
        )
        for commit, comments in by_commit.items()
    ]
    return sorted(rounds, key=lambda r: r.cutoff)


def git(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip())
    else:
        return completed.stdout.strip()


def ensure_commit(repository: Path, remote: str, number: int, commit_sha: str) -> None:
    if commit_is_present(repository, commit_sha):
        return
    else:
        fetch_ref(repository, remote, f"refs/pull/{number}/head")
    if not commit_is_present(repository, commit_sha):
        fetch_ref(repository, remote, commit_sha)
    else:
        pass
    if not commit_is_present(repository, commit_sha):
        raise RuntimeError(f"#{number}: commit {commit_sha} is not fetchable")
    else:
        pass


def merge_base(repository: Path, remote: str, base_ref: str, commit_sha: str) -> str:
    try:
        git(repository, "rev-parse", "--verify", "--quiet", f"{remote}/{base_ref}")
    except RuntimeError:
        fetch_ref(repository, remote, base_ref)
    return git(repository, "merge-base", f"{remote}/{base_ref}", commit_sha)


def pull_request_head(repository: Path, remote: str, number: int) -> str | None:
    """The final head of the pull request, fetched from the remote."""
    if fetch_ref(repository, remote, f"refs/pull/{number}/head"):
        return git(repository, "rev-parse", "FETCH_HEAD")
    else:
        return None


def path_at(repository: Path, commit_sha: str, final_sha: str | None, path: str) -> str:
    """The path a review comment names, as it was at the reviewed commit.

    GitHub reports a comment's path under the file's final name, so a file
    renamed after the review is looked up in the renames between the
    reviewed commit and the final head.
    """
    if commit_is_present(repository, commit_sha) and path_exists(
        repository, commit_sha, path
    ):
        return path
    elif final_sha is None:
        return path
    else:
        pass
    renames = git(
        repository, "diff", "--name-status", "-M", commit_sha, final_sha
    ).splitlines()
    for line in renames:
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].startswith("R") and parts[2] == path:
            return parts[1]
        else:
            pass
    return path


def path_exists(repository: Path, commit_sha: str, path: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", f"{commit_sha}:{path}"],
        check=False,
        capture_output=True,
    )
    return completed.returncode == 0


def changed_documentation(repository: Path, base: str, head: str) -> list[str]:
    output = git(repository, "diff", "--name-only", base, head)
    return [path for path in output.splitlines() if is_documentation(path)]


def comment_material(comment: ReviewComment) -> ReplayMaterial:
    where = comment.path
    if comment.line_end is not None:
        where += f":{comment.line_end}"
    else:
        pass
    return ReplayMaterial(
        kind="comment",
        available_at=comment.created_at,
        body=f"{comment.author} commented on {where}:\n\n{comment.body}",
    )


def candidate(comment: ReviewComment, path: str) -> ReplayDefect:
    note = comment.body.strip()
    if len(note) > NOTE_LIMIT:
        note = note[: NOTE_LIMIT - 1] + "…"
    else:
        pass
    if comment.side == "LEFT":
        # The lines are in the base file; the adjudicator re-anchors the
        # label to the head lines the comment is about.
        note = "[on removed lines] " + note
    else:
        pass
    return ReplayDefect(
        defect_id=f"c{comment.comment_id}",
        rule_id=None,
        file_path=path,
        line_start=comment.line_start or 1,
        line_end=comment.line_end or comment.line_start or 1,
        kind="unadjudicated",
        note=f"{comment.author}: {note}",
        source=comment.url,
    )


def split_for(merged_at: datetime | None, split_date: datetime) -> Split:
    if merged_at is not None and merged_at < split_date:
        return "calibration"
    else:
        return "held_out"


def draft_cases(
    record: PullRequestRecord,
    repository: Path,
    remote: str,
    split_date: datetime,
    ignored_rule_ids: list[str],
    warn: "callable[[str], None]" = print,
) -> list[ReplayCase]:
    """One case per reviewed commit that changed documentation."""
    cases: list[ReplayCase] = []
    rounds = review_rounds(record)
    final_sha = pull_request_head(repository, remote, record.number) if rounds else None
    for index, round_ in enumerate(rounds, start=1):
        sample_id = f"pr{record.number}-r{index}"
        try:
            ensure_commit(repository, remote, record.number, round_.commit_sha)
            base = merge_base(repository, remote, record.base_ref, round_.commit_sha)
            changed = changed_documentation(repository, base, round_.commit_sha)
        except RuntimeError as error:
            warn(f"{sample_id}: skipped, {error}")
            continue
        if not changed:
            warn(
                f"{sample_id}: skipped, no documentation changed at the reviewed commit"
            )
            continue
        else:
            pass
        materials = [
            ReplayMaterial(
                kind="pull_request",
                available_at=record.created_at,
                body=record.body_at(round_.cutoff),
            )
        ]
        materials.extend(
            ReplayMaterial(
                kind="comment",
                available_at=c.created_at,
                body=f"{c.author} commented:\n\n{c.body}",
            )
            for c in record.issue_comments
            if c.created_at < round_.cutoff
        )
        for earlier in rounds[: index - 1]:
            materials.extend(
                comment_material(c)
                for c in earlier.comments
                if c.created_at < round_.cutoff
            )
        materials.sort(key=lambda m: m.available_at)
        cases.append(
            ReplayCase(
                sample_id=sample_id,
                pull_request_number=record.number,
                base_commit_sha=base,
                head_commit_sha=round_.commit_sha,
                review_cutoff_time=round_.cutoff,
                split=split_for(record.merged_at, split_date),
                title=record.title,
                merged_at=record.merged_at,
                labeled_defects=[
                    candidate(
                        c, path_at(repository, round_.commit_sha, final_sha, c.path)
                    )
                    for c in round_.comments
                ],
                materials=materials,
                ignored_rule_ids=list(ignored_rule_ids),
                source=round_.comments[0].url,
            )
        )
    return cases


def merge_cases(
    existing: list[ReplayCase], drafts: list[ReplayCase]
) -> list[ReplayCase]:
    """Add new cases and new comments; keep every adjudication already made.

    A case already in the file keeps its own defects (their kind, rule and
    lines are the adjudication) and gains only comments it did not have.
    Its materials and revisions are refreshed from the draft.
    """
    by_id = {case.sample_id: case for case in existing}
    merged = list(existing)
    for draft in drafts:
        current = by_id.get(draft.sample_id)
        if current is None:
            merged.append(draft)
            by_id[draft.sample_id] = draft
        else:
            known = {defect.defect_id for defect in current.labeled_defects}
            defects = list(current.labeled_defects) + [
                defect
                for defect in draft.labeled_defects
                if defect.defect_id not in known
            ]
            refreshed = draft.model_copy(
                update={
                    "labeled_defects": defects,
                    "ignored_rule_ids": current.ignored_rule_ids,
                    "include_paths": current.include_paths,
                    "split": current.split,
                }
            )
            merged[merged.index(current)] = refreshed
            by_id[draft.sample_id] = refreshed
    return sorted(merged, key=lambda c: (c.pull_request_number, c.sample_id))


def discover_pull_requests(
    client: GitHubClient, repo: str, merged_since: datetime
) -> list[int]:
    """Pull requests merged since the date with inline review comments on
    documentation from someone other than the author.

    Searching by merge date, not creation date, also finds a pull request
    that was opened long before it merged.
    """
    search = f"repo:{repo} is:pr is:merged merged:>={merged_since.date().isoformat()}"
    numbers: list[int] = []
    after: str | None = None
    while True:
        data = client.graphql(DISCOVERY_QUERY, {"search": search, "after": after})
        page = data.get("search")
        if not isinstance(page, dict):
            break
        else:
            pass
        for pull in page.get("nodes", []):
            if not isinstance(pull, dict) or "number" not in pull:
                continue
            else:
                pass
            author, _ = login_of(pull.get("author"))
            threads = pull.get("reviewThreads", {}).get("nodes", [])
            for thread in threads:
                if not is_documentation(str(thread.get("path") or "")):
                    continue
                else:
                    pass
                comments = thread.get("comments", {}).get("nodes", [])
                login, _ = login_of(comments[0].get("author") if comments else None)
                if login and login != author and not is_bot(login):
                    numbers.append(int(pull["number"]))
                    break
                else:
                    pass
        info = page.get("pageInfo", {})
        if not info.get("hasNextPage"):
            break
        else:
            after = str(info.get("endCursor"))
    return sorted(set(numbers))


def discover_clean_pull_requests(
    client: GitHubClient, repo: str, merged_since: datetime
) -> list[int]:
    """Pull requests merged since the date that changed documentation and
    drew no documentation review comment from anyone but the author."""
    search = f"repo:{repo} is:pr is:merged merged:>={merged_since.date().isoformat()}"
    numbers: list[int] = []
    after: str | None = None
    while True:
        data = client.graphql(CLEAN_DISCOVERY_QUERY, {"search": search, "after": after})
        page = data.get("search")
        if not isinstance(page, dict):
            break
        else:
            pass
        for pull in page.get("nodes", []):
            if not isinstance(pull, dict) or "number" not in pull:
                continue
            else:
                pass
            files = [
                str(f.get("path") or "") for f in pull.get("files", {}).get("nodes", [])
            ]
            if not any(is_documentation(path) for path in files):
                continue
            else:
                pass
            author, _ = login_of(pull.get("author"))
            reviewed = False
            for thread in pull.get("reviewThreads", {}).get("nodes", []):
                if not is_documentation(str(thread.get("path") or "")):
                    continue
                else:
                    pass
                comments = thread.get("comments", {}).get("nodes", [])
                login, _ = login_of(comments[0].get("author") if comments else None)
                if login and login != author and not is_bot(login):
                    reviewed = True
                    break
                else:
                    pass
            if not reviewed:
                numbers.append(int(pull["number"]))
            else:
                pass
        info = page.get("pageInfo", {})
        if not info.get("hasNextPage"):
            break
        else:
            after = str(info.get("endCursor"))
    return sorted(set(numbers))


def clean_case(
    record: PullRequestRecord,
    repository: Path,
    remote: str,
    split_date: datetime,
    ignored_rule_ids: list[str],
    warn: "callable[[str], None]" = print,
) -> ReplayCase | None:
    """A merged pull request whose documentation drew no review comment.

    Its final head at the merge time is the reviewed revision and it has
    no labeled defect, so every finding on it is a false positive. Such
    cases measure the false positive rate on ordinary pull requests.
    """
    sample_id = f"pr{record.number}-clean"
    if record.review_comments:
        warn(
            f"{sample_id}: skipped, the pull request has documentation review comments"
        )
        return None
    elif record.merged_at is None:
        warn(f"{sample_id}: skipped, not merged")
        return None
    else:
        pass
    head = pull_request_head(repository, remote, record.number)
    if head is None:
        warn(f"{sample_id}: skipped, could not fetch refs/pull/{record.number}/head")
        return None
    else:
        pass
    try:
        base = merge_base(repository, remote, record.base_ref, head)
        changed = changed_documentation(repository, base, head)
    except RuntimeError as error:
        warn(f"{sample_id}: skipped, {error}")
        return None
    if not changed:
        warn(f"{sample_id}: skipped, no documentation changed")
        return None
    else:
        pass
    cutoff = record.merged_at
    materials = [
        ReplayMaterial(
            kind="pull_request",
            available_at=record.created_at,
            body=record.body_at(cutoff),
        )
    ]
    materials.extend(
        ReplayMaterial(
            kind="comment",
            available_at=c.created_at,
            body=f"{c.author} commented:\n\n{c.body}",
        )
        for c in record.issue_comments
        if c.created_at < cutoff
    )
    materials.sort(key=lambda m: m.available_at)
    return ReplayCase(
        sample_id=sample_id,
        pull_request_number=record.number,
        base_commit_sha=base,
        head_commit_sha=head,
        review_cutoff_time=cutoff,
        split=split_for(record.merged_at, split_date),
        title=record.title,
        merged_at=record.merged_at,
        labeled_defects=[],
        materials=materials,
        ignored_rule_ids=list(ignored_rule_ids),
        source=f"https://github.com/{record.repo}/pull/{record.number}",
    )


def write_cases(path: Path, cases: list[ReplayCase]) -> None:
    """Write one JSON list, or one ``pr<number>.json`` per pull request in a directory.

    A directory keeps every file small enough for the repository's large-file
    hook and makes a pull request's cases easy to find and review.
    """
    if path.suffix == ".json" and not path.is_dir():
        path.write_text(dump_cases(cases), encoding="utf-8")
    else:
        path.mkdir(parents=True, exist_ok=True)
        by_number: dict[int, list[ReplayCase]] = {}
        for case in cases:
            by_number.setdefault(case.pull_request_number, []).append(case)
        for number, group in by_number.items():
            (path / f"pr{number}.json").write_text(dump_cases(group), encoding="utf-8")


def dump_cases(cases: list[ReplayCase]) -> str:
    return json.dumps([case.model_dump(mode="json") for case in cases], indent=2) + "\n"
