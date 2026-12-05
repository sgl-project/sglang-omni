# SPDX-License-Identifier: Apache-2.0
"""Verify PR and commit CI approval before running self-hosted PR jobs."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APPROVAL_CONTEXT = "ci/run-ci-approved"
APPROVAL_CREATOR = "github-actions[bot]"
APPROVAL_LABEL = "ci-approved"
SECBOT_CONTEXT = "sec-bot/ci-agent"
STRICT_APPROVAL_MODE = "commit"
VALID_APPROVAL_MODES = frozenset({"pr", "commit"})
TERMINAL_SECBOT_FAILURE_STATES = frozenset({"failure", "error"})
DEFAULT_SECBOT_WAIT_TIMEOUT_SECONDS = 120
MAX_SECBOT_WAIT_TIMEOUT_SECONDS = 300
DEFAULT_SECBOT_POLL_INTERVAL_SECONDS = 10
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


def parse_approval_mode(raw_mode: str | None) -> str:
    """Return pr or commit, failing closed to commit on missing or unknown input."""
    normalized = (raw_mode or "").strip().lower()
    if normalized in VALID_APPROVAL_MODES:
        return normalized
    elif normalized:
        print(
            f"Unknown CI_APPROVAL_MODE {raw_mode!r}; falling back to {STRICT_APPROVAL_MODE}."
        )
        return STRICT_APPROVAL_MODE
    else:
        return STRICT_APPROVAL_MODE


def parse_allowed_logins(raw_logins: str | None) -> frozenset[str]:
    if not raw_logins:
        return frozenset()
    else:
        return frozenset(
            login.strip().lower() for login in raw_logins.split(",") if login.strip()
        )


def parse_wait_seconds(raw_value: str | None, *, default: int, maximum: int) -> int:
    if raw_value is None or not raw_value.strip():
        return default
    else:
        pass
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        print(f"Invalid wait duration {raw_value!r}; disabling wait.")
        return 0
    if parsed < 0:
        print(f"Negative wait duration {raw_value!r}; disabling wait.")
        return 0
    else:
        return min(parsed, maximum)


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


def latest_trusted_status_state(
    statuses: list[Mapping[str, object]],
    *,
    context: str,
    allowed_creators: frozenset[str],
) -> str | None:
    if not allowed_creators:
        return None
    else:
        pass
    for status in statuses:
        creator = status.get("creator")
        status_context = status.get("context")
        if (
            not isinstance(status_context, str)
            or status_context.lower() != context.lower()
            or not isinstance(creator, Mapping)
        ):
            continue
        else:
            pass
        creator_login = creator.get("login")
        if isinstance(creator_login, str) and creator_login.lower() in allowed_creators:
            # note (0xtoward): GitHub returns commit statuses newest-first, so the latest trusted status controls approval.
            state = status.get("state")
            if isinstance(state, str):
                return state.lower()
            else:
                return None
        else:
            pass
    return None


def has_valid_status(
    statuses: list[Mapping[str, object]],
    *,
    context: str,
    allowed_creators: frozenset[str],
) -> bool:
    return (
        latest_trusted_status_state(
            statuses, context=context, allowed_creators=allowed_creators
        )
        == "success"
    )


def has_valid_approval_status(statuses: list[Mapping[str, object]]) -> bool:
    return has_valid_status(
        statuses,
        context=APPROVAL_CONTEXT,
        allowed_creators=frozenset({APPROVAL_CREATOR.lower()}),
    )


def latest_secbot_status_state(
    statuses: list[Mapping[str, object]],
    allowed_creators: frozenset[str],
) -> str | None:
    return latest_trusted_status_state(
        statuses,
        context=SECBOT_CONTEXT,
        allowed_creators=allowed_creators,
    )


def has_valid_secbot_status(
    statuses: list[Mapping[str, object]],
    allowed_creators: frozenset[str],
) -> bool:
    return latest_secbot_status_state(statuses, allowed_creators) == "success"


def find_latest_label_actor(
    events: list[Mapping[str, object]],
    label_name: str,
) -> str | None:
    """Return the actor who most recently applied label_name, or None if removed or absent."""
    for event in reversed(events):
        event_type = event.get("event")
        if event_type not in {"labeled", "unlabeled"}:
            continue
        else:
            pass
        label = event.get("label")
        if not isinstance(label, Mapping) or label.get("name") != label_name:
            continue
        else:
            pass
        if event_type == "unlabeled":
            return None
        else:
            pass
        actor = event.get("actor")
        if isinstance(actor, Mapping):
            login = actor.get("login")
            if isinstance(login, str) and login:
                return login
            else:
                return None
        else:
            return None
    return None


def evaluate_approval(
    *,
    approval_mode: str,
    human_pr_approved: bool,
    human_commit_approved: bool,
    bot_commit_approved: bool,
    bot_status_state: str | None = None,
) -> tuple[bool, str]:
    if approval_mode == "pr":
        if human_commit_approved:
            return True, f"mode=pr: commit carries {APPROVAL_CONTEXT}"
        elif human_pr_approved:
            return True, f"mode=pr: PR carries authorized {APPROVAL_LABEL} label"
        else:
            return (
                False,
                f"mode=pr: PR lacks authorized {APPROVAL_LABEL} label and commit has no {APPROVAL_CONTEXT} status",
            )
    else:
        if human_commit_approved:
            return True, f"mode=commit: commit carries human {APPROVAL_CONTEXT}"
        elif human_pr_approved and bot_commit_approved:
            return (
                True,
                f"mode=commit: PR carries authorized {APPROVAL_LABEL} label and commit carries {SECBOT_CONTEXT}",
            )
        elif not human_pr_approved:
            return (
                False,
                f"mode=commit: PR lacks authorized {APPROVAL_LABEL} label and commit has no {APPROVAL_CONTEXT} status",
            )
        elif bot_status_state in TERMINAL_SECBOT_FAILURE_STATES:
            return (
                False,
                f"mode=commit: {SECBOT_CONTEXT} reported {bot_status_state}; requires human {APPROVAL_CONTEXT} override",
            )
        else:
            return (
                False,
                f"mode=commit: commit lacks {SECBOT_CONTEXT} or {APPROVAL_CONTEXT} status",
            )


def poll_for_commit_approval(
    *,
    token: str,
    repository: str,
    pull_number: int,
    head_sha: str,
    secbot_logins: frozenset[str],
    initial_secbot_state: str | None,
    wait_timeout_seconds: int,
    poll_interval_seconds: int,
) -> tuple[bool, bool, str | None]:
    deadline = time.monotonic() + wait_timeout_seconds
    secbot_state = initial_secbot_state
    print(
        f"PR #{pull_number} ({head_sha[:12]}) awaits {SECBOT_CONTEXT}; "
        f"polling up to {wait_timeout_seconds}s every {poll_interval_seconds}s."
    )
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, True, secbot_state
        else:
            pass
        time.sleep(min(poll_interval_seconds, remaining))
        statuses = fetch_commit_statuses(token, repository, head_sha)
        if has_valid_approval_status(statuses):
            return True, True, latest_secbot_status_state(statuses, secbot_logins)
        else:
            pass
        secbot_state = latest_secbot_status_state(statuses, secbot_logins)
        if secbot_state == "success":
            still_pr_approved = has_authorized_approval_label(
                token, repository, pull_number, head_sha
            )
            return False, still_pr_approved, secbot_state
        elif secbot_state in TERMINAL_SECBOT_FAILURE_STATES:
            return False, True, secbot_state
        else:
            pass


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


def fetch_paginated_list(
    token: str,
    repository: str,
    path: str,
) -> list[Mapping[str, object]]:
    items: list[Mapping[str, object]] = []
    page = 1
    while True:
        payload = github_api_json(
            token,
            repository,
            path,
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(payload, list) or not payload:
            break
        else:
            pass
        for entry in payload:
            if isinstance(entry, Mapping):
                items.append(entry)
            else:
                pass
        if len(payload) < 100:
            break
        else:
            page += 1
    return items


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


def fetch_permissions_entry(
    token: str, repository: str, username: str
) -> Mapping[str, object] | None:
    """Fetch a user's entry from the repository default branch permissions file."""
    # note (0xtoward): query Contents API without a ref so reruns of older workflow commits never read a stale permissions table.
    try:
        payload = github_api_json(
            token, repository, f"/contents/{PERMISSIONS_FILE_PATH.as_posix()}"
        )
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        else:
            raise
    if (
        not isinstance(payload, Mapping)
        or payload.get("encoding") != "base64"
        or not isinstance(payload.get("content"), str)
    ):
        raise RuntimeError(f"Expected base64 file payload for {PERMISSIONS_FILE_PATH}.")
    else:
        pass
    raw_content = payload["content"]
    raw_permissions: object = json.loads(base64.b64decode(raw_content).decode("utf-8"))
    if not isinstance(raw_permissions, Mapping):
        raise RuntimeError(f"Expected JSON object in {PERMISSIONS_FILE_PATH}.")
    else:
        pass
    entry = raw_permissions.get(username)
    if isinstance(entry, Mapping):
        return entry
    else:
        return None


def fetch_commit_statuses(
    token: str, repository: str, commit_sha: str
) -> list[Mapping[str, object]]:
    return fetch_paginated_list(token, repository, f"/commits/{commit_sha}/statuses")


@dataclass(frozen=True, kw_only=True)
class LivePullRequestState:
    is_open: bool
    labels: frozenset[str]
    head_sha: str | None


def fetch_pull_request_state(
    token: str, repository: str, pull_number: int
) -> LivePullRequestState:
    """Return live PR open state, label names, and head SHA from one API lookup."""
    payload = github_api_json(token, repository, f"/pulls/{pull_number}")
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"Expected JSON object for PR #{pull_number}.")
    else:
        pass
    is_open = payload.get("state") == "open"
    head = payload.get("head")
    live_head_sha: str | None = None
    if isinstance(head, Mapping):
        raw_head_sha = head.get("sha")
        if is_full_commit_sha(raw_head_sha):
            assert isinstance(raw_head_sha, str)
            live_head_sha = raw_head_sha
        else:
            pass
    else:
        pass
    raw_labels = payload.get("labels")
    if not isinstance(raw_labels, list):
        return LivePullRequestState(
            is_open=is_open, labels=frozenset(), head_sha=live_head_sha
        )
    else:
        label_names: set[str] = set()
        for entry in raw_labels:
            if isinstance(entry, Mapping):
                name = entry.get("name")
                if isinstance(name, str):
                    label_names.add(name)
                else:
                    pass
            else:
                pass
        return LivePullRequestState(
            is_open=is_open,
            labels=frozenset(label_names),
            head_sha=live_head_sha,
        )


def fetch_issue_events(
    token: str, repository: str, pull_number: int
) -> list[Mapping[str, object]]:
    return fetch_paginated_list(token, repository, f"/issues/{pull_number}/events")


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
        permissions_entry = fetch_permissions_entry(token, repository, username)
        return user_can_approve(collaborator_permission, permissions_entry)


def has_authorized_approval_label(
    token: str,
    repository: str,
    pull_number: int,
    expected_head_sha: str,
) -> bool:
    """Confirm APPROVAL_LABEL is present live on an open PR head and applied by an authorized actor."""
    # note (0xtoward): read live state, labels, and head SHA rather than the event payload so reruns of superseded commits or closed PRs cannot reuse approval.
    live_state = fetch_pull_request_state(token, repository, pull_number)
    if (
        not live_state.is_open
        or live_state.head_sha is None
        or live_state.head_sha.lower() != expected_head_sha.lower()
        or APPROVAL_LABEL not in live_state.labels
    ):
        return False
    else:
        pass
    events = fetch_issue_events(token, repository, pull_number)
    actor_login = find_latest_label_actor(events, APPROVAL_LABEL)
    if actor_login is None:
        return False
    elif actor_login.lower() == APPROVAL_CREATOR.lower():
        return True
    else:
        return check_login_can_approve(token, repository, actor_login)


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

    approval_mode = parse_approval_mode(os.environ.get("CI_APPROVAL_MODE"))
    secbot_logins = parse_allowed_logins(os.environ.get("SECBOT_AGENT_LOGINS"))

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
        human_commit_approved = has_valid_approval_status(statuses)
        secbot_state = (
            latest_secbot_status_state(statuses, secbot_logins)
            if approval_mode == "commit"
            else None
        )
        if not human_commit_approved and (approval_mode == "pr" or bool(secbot_logins)):
            human_pr_approved = has_authorized_approval_label(
                token, repository, metadata.pull_number, metadata.head_sha
            )
        else:
            human_pr_approved = False
        if (
            approval_mode == "commit"
            and not human_commit_approved
            and human_pr_approved
            and bool(secbot_logins)
            and secbot_state not in ({"success"} | TERMINAL_SECBOT_FAILURE_STATES)
        ):
            wait_timeout = parse_wait_seconds(
                os.environ.get("SECBOT_WAIT_TIMEOUT_SECONDS"),
                default=DEFAULT_SECBOT_WAIT_TIMEOUT_SECONDS,
                maximum=MAX_SECBOT_WAIT_TIMEOUT_SECONDS,
            )
            poll_interval = max(
                1,
                parse_wait_seconds(
                    os.environ.get("SECBOT_POLL_INTERVAL_SECONDS"),
                    default=DEFAULT_SECBOT_POLL_INTERVAL_SECONDS,
                    maximum=MAX_SECBOT_WAIT_TIMEOUT_SECONDS,
                ),
            )
            if wait_timeout > 0:
                human_commit_approved, human_pr_approved, secbot_state = (
                    poll_for_commit_approval(
                        token=token,
                        repository=repository,
                        pull_number=metadata.pull_number,
                        head_sha=metadata.head_sha,
                        secbot_logins=secbot_logins,
                        initial_secbot_state=secbot_state,
                        wait_timeout_seconds=wait_timeout,
                        poll_interval_seconds=poll_interval,
                    )
                )
            else:
                pass
        else:
            pass
        is_approved, reason = evaluate_approval(
            approval_mode=approval_mode,
            human_pr_approved=human_pr_approved,
            human_commit_approved=human_commit_approved,
            bot_commit_approved=(secbot_state == "success"),
            bot_status_state=secbot_state,
        )

    append_github_outputs(
        output_path,
        {
            "approved": "true" if is_approved else "false",
            "head_sha": metadata.head_sha,
            "approval_mode": approval_mode,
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
        help="Check whether the PR or head commit is approved for self-hosted CI.",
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
