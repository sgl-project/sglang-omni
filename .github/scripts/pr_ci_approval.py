# SPDX-License-Identifier: Apache-2.0
"""Verify per-PR CI approval before running self-hosted PR jobs."""

from __future__ import annotations

import argparse
import base64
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

APPROVAL_LABEL = "ci-approved"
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


def append_github_outputs(output_path: Path, values: Mapping[str, str]) -> None:
    with output_path.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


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


def has_authorized_approval_label(
    token: str, repository: str, pull_number: int, head_sha: str
) -> bool:
    """Require a live approval label from an authorized actor on the current PR head."""
    pull_request = github_api_json(token, repository, f"/pulls/{pull_number}")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError(f"Expected PR metadata for #{pull_number}.")
    else:
        pass
    head = pull_request.get("head")
    labels = pull_request.get("labels")
    if (
        pull_request.get("state") != "open"
        or not isinstance(head, Mapping)
        or head.get("sha") != head_sha
        or not isinstance(labels, list)
        or not any(
            isinstance(label, Mapping) and label.get("name") == APPROVAL_LABEL
            for label in labels
        )
    ):
        return False
    else:
        pass

    actor_login: str | None = None
    page = 1
    while True:
        events = github_api_json(
            token,
            repository,
            f"/issues/{pull_number}/events",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(events, list):
            raise RuntimeError(f"Expected issue events for #{pull_number}.")
        else:
            pass
        for event in events:
            if not isinstance(event, Mapping):
                continue
            else:
                pass
            label = event.get("label")
            if not isinstance(label, Mapping) or label.get("name") != APPROVAL_LABEL:
                continue
            elif event.get("event") == "unlabeled":
                actor_login = None
            elif event.get("event") == "labeled":
                actor = event.get("actor")
                login = actor.get("login") if isinstance(actor, Mapping) else None
                actor_login = login if isinstance(login, str) else None
            else:
                pass
        if len(events) < 100:
            break
        else:
            page += 1
    if not actor_login:
        return False
    elif actor_login == APPROVAL_CREATOR:
        return True
    else:
        return check_login_can_approve(token, repository, actor_login)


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
    if collaborator_permission in APPROVER_REPO_PERMISSIONS:
        return True
    else:
        pass
    # note (fengxiaohu): reruns must observe permission revocations on the default branch.
    try:
        payload = github_api_json(
            token, repository, f"/contents/{PERMISSIONS_FILE_PATH.as_posix()}"
        )
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        else:
            raise
    if (
        not isinstance(payload, Mapping)
        or payload.get("encoding") != "base64"
        or not isinstance(payload.get("content"), str)
    ):
        raise RuntimeError(f"Expected base64 content for {PERMISSIONS_FILE_PATH}.")
    else:
        pass
    permissions: object = json.loads(base64.b64decode(payload["content"]))
    if not isinstance(permissions, Mapping):
        raise RuntimeError(f"Expected permissions mapping for {PERMISSIONS_FILE_PATH}.")
    else:
        entry = permissions.get(username)
        return user_can_approve(
            collaborator_permission, entry if isinstance(entry, Mapping) else None
        )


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
        is_approved = has_authorized_approval_label(
            token, repository, metadata.pull_number, metadata.head_sha
        )
        reason = f"authorized {APPROVAL_LABEL} label on current PR head: {is_approved}"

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


def run_check_label(pull_number: int, head_sha: str, output_path: Path) -> int:
    """Report whether an authorized approval label is live on this PR head, for workflows without a PR event."""
    if not is_full_commit_sha(head_sha):
        raise RuntimeError("--head-sha must be a full 40-character commit SHA.")
    else:
        pass
    token = os.environ.get("GITHUB_TOKEN", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not token or not repository:
        raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY must be set.")
    else:
        pass
    is_approved = has_authorized_approval_label(
        token, repository, pull_number, head_sha
    )
    append_github_outputs(output_path, {"approved": "true" if is_approved else "false"})
    print(
        f"PR #{pull_number} authorized {APPROVAL_LABEL} label on "
        f"{head_sha[:12]}: {is_approved}."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check-approval",
        help="Check whether the PR is approved for self-hosted CI.",
    )
    check_parser.add_argument("--github-output", type=Path, required=True)

    label_parser = subparsers.add_parser(
        "check-label",
        help="Check whether an authorized ci-approved label is live on a PR head.",
    )
    label_parser.add_argument("--pull-number", type=int, required=True)
    label_parser.add_argument("--head-sha", required=True)
    label_parser.add_argument("--github-output", type=Path, required=True)

    arguments = parser.parse_args()
    if arguments.command == "check-label":
        return run_check_label(
            arguments.pull_number, arguments.head_sha, arguments.github_output
        )
    else:
        return run_check_approval(arguments.github_output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"PR CI approval failed: {error}", file=sys.stderr)
        raise SystemExit(1)
