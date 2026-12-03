# SPDX-License-Identifier: Apache-2.0
"""Verify per-commit CI approval before running self-hosted PR jobs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APPROVAL_CONTEXT = "ci/run-ci-approved"
APPROVAL_CREATOR = "github-actions[bot]"
APPROVER_REPO_PERMISSIONS = frozenset({"write", "maintain", "admin"})
PULL_REQUEST_EVENTS = frozenset({"pull_request", "pull_request_target"})
NON_PR_AUTO_APPROVE_EVENTS = frozenset({"workflow_dispatch"})
SKIP_UNAPPROVED_STEP_NAME = "Skip unapproved PR"
PERMISSIONS_FILE_PATH = Path(".github/CI_PERMISSIONS.json")
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def is_pull_request_event(event_name: str | None) -> bool:
    return event_name in PULL_REQUEST_EVENTS


def is_full_commit_sha(value: object) -> bool:
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def user_can_approve(
    collaborator_permission: str | None,
    permissions_entry: Mapping[str, object] | None,
) -> bool:
    if collaborator_permission in APPROVER_REPO_PERMISSIONS:
        return True
    elif permissions_entry is not None:
        return bool(permissions_entry.get("can_tag_run_ci_label", False))
    else:
        return False


def has_valid_approval_status(statuses: list[Mapping[str, object]]) -> bool:
    for status in statuses:
        creator = status.get("creator")
        if (
            status.get("context") == APPROVAL_CONTEXT
            and isinstance(creator, Mapping)
            and creator.get("login") == APPROVAL_CREATOR
        ):
            # note (0xtoward): GitHub returns commit statuses newest-first, so the latest trusted status controls approval.
            return status.get("state") == "success"
        else:
            pass
    return False


def append_github_outputs(output_path: Path, values: Mapping[str, str]) -> None:
    with output_path.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def load_permissions_entry(
    permissions_path: Path, username: str
) -> Mapping[str, object] | None:
    if not permissions_path.is_file():
        return None
    else:
        pass
    raw_permissions: object = json.loads(permissions_path.read_text(encoding="utf-8"))
    if not isinstance(raw_permissions, Mapping):
        raise RuntimeError(f"Expected JSON object in {permissions_path}.")
    else:
        pass
    entry = raw_permissions.get(username)
    if isinstance(entry, Mapping):
        return entry
    else:
        return None


def github_api_json(
    token: str,
    repository: str,
    path: str,
    query: dict[str, str] | None = None,
) -> object:
    url = f"https://api.github.com/repos/{repository}{path}"
    if query is not None:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    else:
        pass
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_collaborator_permission(
    token: str, repository: str, username: str
) -> str | None:
    quoted_user = urllib.parse.quote(username, safe="")
    try:
        response = github_api_json(
            token, repository, f"/collaborators/{quoted_user}/permission"
        )
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            return None
        else:
            raise
    if isinstance(response, Mapping):
        permission = response.get("permission")
        if isinstance(permission, str):
            return permission
        else:
            return None
    else:
        return None


def fetch_commit_statuses(
    token: str, repository: str, commit_sha: str
) -> list[Mapping[str, object]]:
    statuses: list[Mapping[str, object]] = []
    page = 1
    while True:
        payload = github_api_json(
            token,
            repository,
            f"/commits/{commit_sha}/statuses",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(payload, list) or not payload:
            break
        else:
            pass
        for entry in payload:
            if isinstance(entry, Mapping):
                statuses.append(entry)
            else:
                pass
        if len(payload) < 100:
            break
        else:
            page += 1
    return statuses


def load_event_payload() -> Mapping[str, object]:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise RuntimeError("GITHUB_EVENT_PATH is not set.")
    else:
        pass
    payload: object = json.loads(Path(event_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RuntimeError("GITHUB_EVENT_PATH must contain a JSON object.")
    else:
        pass
    return payload


@dataclass(frozen=True, kw_only=True)
class PullRequestEventMetadata:
    pull_number: int
    head_sha: str
    author_login: str
    head_repo_full_name: str | None


def extract_pull_request_metadata(
    event_payload: Mapping[str, object],
) -> PullRequestEventMetadata:
    pull_request = event_payload.get("pull_request")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError("Event payload does not contain pull_request.")
    else:
        pass
    number = pull_request.get("number")
    head = pull_request.get("head")
    user = pull_request.get("user")
    if (
        not isinstance(number, int)
        or not isinstance(head, Mapping)
        or not isinstance(user, Mapping)
    ):
        raise RuntimeError("PR payload is missing number, head, or user.")
    else:
        pass
    head_sha = head.get("sha")
    author_login = user.get("login")
    if not is_full_commit_sha(head_sha) or not isinstance(author_login, str):
        raise RuntimeError("PR payload has invalid head.sha or user.login.")
    else:
        pass
    assert isinstance(head_sha, str)
    head_repo = head.get("repo")
    head_repo_full_name: str | None = None
    if isinstance(head_repo, Mapping):
        raw_full_name = head_repo.get("full_name")
        if isinstance(raw_full_name, str):
            head_repo_full_name = raw_full_name
        else:
            pass
    else:
        pass
    return PullRequestEventMetadata(
        pull_number=number,
        head_sha=head_sha,
        author_login=author_login,
        head_repo_full_name=head_repo_full_name,
    )


def can_auto_approve_source(
    repository: str,
    head_repo_full_name: str | None,
    author_can_approve: bool,
) -> bool:
    return author_can_approve and head_repo_full_name == repository


def check_login_can_approve(token: str, repository: str, username: str) -> bool:
    collaborator_permission = fetch_collaborator_permission(token, repository, username)
    permissions_entry = load_permissions_entry(PERMISSIONS_FILE_PATH, username)
    return user_can_approve(collaborator_permission, permissions_entry)


def run_check_approval(output_path: Path) -> int:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    if not is_pull_request_event(event_name):
        commit_sha = os.environ.get("GITHUB_SHA", "")
        if event_name in NON_PR_AUTO_APPROVE_EVENTS:
            append_github_outputs(
                output_path, {"approved": "true", "head_sha": commit_sha}
            )
            print(f"{event_name} event is pre-approved ({commit_sha}).")
        else:
            append_github_outputs(
                output_path, {"approved": "false", "head_sha": commit_sha}
            )
            print(f"Unsupported event {event_name or '<empty>'} is not approved.")
        return 0
    else:
        pass

    event_payload = load_event_payload()
    metadata = extract_pull_request_metadata(event_payload)

    if event_name == "pull_request":
        # note (0xtoward): all self-hosted PR workflows now trigger on pull_request_target; fail closed if pull_request still runs.
        append_github_outputs(
            output_path, {"approved": "false", "head_sha": metadata.head_sha}
        )
        print(
            f"pull_request event for PR #{metadata.pull_number} "
            f"({metadata.head_sha[:12]}) is not approved; use pull_request_target."
        )
        return 0
    else:
        pass

    token = os.environ.get("GITHUB_TOKEN", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not token or not repository:
        raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY must be set.")
    else:
        pass

    author_can_approve = check_login_can_approve(
        token, repository, metadata.author_login
    )
    if can_auto_approve_source(
        repository=repository,
        head_repo_full_name=metadata.head_repo_full_name,
        author_can_approve=author_can_approve,
    ):
        is_approved = True
        reason = f"same-repo PR owned by {metadata.author_login}"
    else:
        statuses = fetch_commit_statuses(token, repository, metadata.head_sha)
        is_approved = has_valid_approval_status(statuses)
        if is_approved:
            reason = f"commit {metadata.head_sha[:12]} carries {APPROVAL_CONTEXT}"
        else:
            reason = f"commit {metadata.head_sha[:12]} has no {APPROVAL_CONTEXT} status"

    append_github_outputs(
        output_path,
        {
            "approved": "true" if is_approved else "false",
            "head_sha": metadata.head_sha,
        },
    )
    print(
        f"PR #{metadata.pull_number} approval check: "
        f"approved={is_approved} ({reason})."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check-approval",
        help="Check whether the PR head commit is approved for self-hosted CI.",
    )
    check_parser.add_argument("--github-output", type=Path, required=True)

    arguments = parser.parse_args()
    return run_check_approval(arguments.github_output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"PR CI approval failed: {error}", file=sys.stderr)
        raise SystemExit(1)
