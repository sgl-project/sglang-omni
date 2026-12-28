# SPDX-License-Identifier: Apache-2.0
"""Verify per-PR CI approval and per-commit Sec-Bot authorization before self-hosted jobs."""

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

from resolve_ci_labels import is_lint_only_selection

APPROVAL_LABEL = "approved-to-run-ci"
APPROVAL_CONTEXT = "ci/run-ci-approved"
DEFAULT_APPROVAL_MODE = "pr"
STRICT_APPROVAL_MODE = "commit"
VALID_APPROVAL_MODES = frozenset({DEFAULT_APPROVAL_MODE, STRICT_APPROVAL_MODE})
APPROVAL_CREATOR = "github-actions[bot]"
APPROVER_REPO_PERMISSIONS = frozenset({"write", "maintain", "admin"})
CI_SECURITY_SENSITIVE_PREFIXES = (
    ".github/workflows/",
    ".github/actions/",
    ".github/scripts/",
)
CI_SECURITY_SENSITIVE_EXACT_PATHS = frozenset(
    {
        ".github/workflow-policy.yaml",
        ".github/CI_PERMISSIONS.json",
    }
)
MAX_LISTABLE_PULL_FILES = 3000
PULL_REQUEST_EVENTS = frozenset({"pull_request", "pull_request_target"})
NON_PR_AUTO_APPROVE_EVENTS = frozenset({"workflow_dispatch"})
SKIP_UNAPPROVED_STEP_NAME = "Skip unapproved PR"
ENFORCE_CI_SECURITY_STEP_NAME = "Enforce CI security audit for workflow changes"
PERMISSIONS_FILE_PATH = Path(".github/CI_PERMISSIONS.json")
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def is_pull_request_event(event_name: str | None) -> bool:
    return event_name in PULL_REQUEST_EVENTS


def is_ci_security_sensitive_path(path: str) -> bool:
    """Return whether a repository-relative path modifies CI workflows, actions, scripts, or permissions."""
    if not path:
        return False
    elif path in CI_SECURITY_SENSITIVE_EXACT_PATHS:
        return True
    else:
        return any(path.startswith(prefix) for prefix in CI_SECURITY_SENSITIVE_PREFIXES)


def fetch_pull_ci_security_state(
    token: str,
    repository: str,
    pull_number: int,
    head_sha: str,
) -> tuple[bool, str, bool]:
    """Return (is_open_non_draft, live_base_sha, touches_ci_security_files) for one PR."""
    pull_request = github_api_json(token, repository, f"/pulls/{pull_number}")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError(f"Expected PR mapping for #{pull_number}.")
    else:
        base = pull_request.get("base")
        head = pull_request.get("head")
    live_base_sha = base.get("sha") if isinstance(base, Mapping) else ""
    if not isinstance(live_base_sha, str):
        live_base_sha = ""
    else:
        pass
    is_open_non_draft = (
        pull_request.get("state") == "open"
        and not bool(pull_request.get("draft", False))
        and isinstance(head, Mapping)
        and head.get("sha") == head_sha
    )
    if not is_open_non_draft:
        return False, live_base_sha, False
    else:
        reported_raw = pull_request.get("changed_files")
        reported_count = reported_raw if isinstance(reported_raw, int) else 0

    fetched_count = 0
    page = 1
    while page <= 30:
        files_page = github_api_json(
            token,
            repository,
            f"/pulls/{pull_number}/files",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(files_page, list):
            raise RuntimeError(f"Expected PR file list for #{pull_number}.")
        else:
            pass
        for entry in files_page:
            if not isinstance(entry, Mapping):
                continue
            else:
                fetched_count += 1
            filename = entry.get("filename")
            previous_filename = entry.get("previous_filename")
            if (
                isinstance(filename, str) and is_ci_security_sensitive_path(filename)
            ) or (
                isinstance(previous_filename, str)
                and is_ci_security_sensitive_path(previous_filename)
            ):
                return True, live_base_sha, True
            else:
                pass
        if len(files_page) < 100:
            break
        else:
            page += 1
    # note (0xtoward): fail closed to requiring CI security audit when GitHub truncates huge PR file lists.
    is_truncated = reported_count >= MAX_LISTABLE_PULL_FILES or (
        reported_count > 0 and fetched_count < reported_count
    )
    return True, live_base_sha, is_truncated


def is_full_commit_sha(value: object) -> bool:
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def build_force_override_context(pull_number: int, base_sha: str) -> str:
    """Bind a human --force override status strictly to (pull_number, base_sha)."""
    if pull_number <= 0 or not is_full_commit_sha(base_sha):
        raise ValueError(
            f"Expected positive pull_number and 40-char base_sha, got ({pull_number}, {base_sha!r})."
        )
    else:
        return f"{APPROVAL_CONTEXT}/pr-{pull_number}/{base_sha.lower()}"


def parse_approval_mode(configured_mode: str | None) -> str:
    """Resolve CI_APPROVAL_MODE, defaulting unset to pr and unknown values to commit."""
    if configured_mode is None or not configured_mode.strip():
        return DEFAULT_APPROVAL_MODE
    else:
        pass
    normalized = configured_mode.strip().lower()
    if normalized in VALID_APPROVAL_MODES:
        return normalized
    else:
        print(
            f"Warning: unknown CI_APPROVAL_MODE {configured_mode!r}; failing closed to {STRICT_APPROVAL_MODE}."
        )
        return STRICT_APPROVAL_MODE


def parse_bool_flag(raw_value: str | None) -> bool:
    if raw_value is None:
        return False
    else:
        return raw_value.strip().lower() in {"1", "true", "yes"}


def user_can_approve(
    collaborator_permission: str | None,
    permissions_entry: Mapping[str, object] | None,
) -> bool:
    if collaborator_permission in APPROVER_REPO_PERMISSIONS:
        return True
    elif permissions_entry is not None:
        return bool(permissions_entry.get("can_approve_ci", False))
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


def fetch_commit_statuses(
    token: str, repository: str, commit_sha: str
) -> list[Mapping[str, object]]:
    """Fetch paginated commit statuses in newest-first GitHub API order."""
    statuses: list[Mapping[str, object]] = []
    page = 1
    while True:
        payload = github_api_json(
            token,
            repository,
            f"/commits/{commit_sha}/statuses",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(payload, list):
            raise RuntimeError(f"Expected commit statuses for {commit_sha[:12]}.")
        else:
            pass
        statuses.extend(item for item in payload if isinstance(item, Mapping))
        if len(payload) < 100:
            break
        else:
            page += 1
    return statuses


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
    target_context = context.lower()
    for status in statuses:
        status_context = status.get("context")
        creator = status.get("creator")
        creator_login = creator.get("login") if isinstance(creator, Mapping) else None
        state = status.get("state")
        if (
            isinstance(status_context, str)
            and status_context.lower() == target_context
            and isinstance(creator_login, str)
            and creator_login.lower() in allowed_creators
            and isinstance(state, str)
        ):
            return state.lower()
        else:
            pass
    return None


def has_force_override(
    token: str,
    repository: str,
    pull_number: int,
    base_sha: str,
    head_sha: str,
    *,
    statuses: list[Mapping[str, object]] | None = None,
) -> bool:
    """Check for a trusted human --force override bound to (repo, PR, base_sha, head_sha)."""
    if (
        pull_number <= 0
        or not is_full_commit_sha(base_sha)
        or not is_full_commit_sha(head_sha)
    ):
        return False
    else:
        pass
    active_statuses = (
        statuses
        if statuses is not None
        else fetch_commit_statuses(token, repository, head_sha)
    )
    scoped_context = build_force_override_context(pull_number, base_sha)
    return (
        latest_trusted_status_state(
            active_statuses,
            context=scoped_context,
            allowed_creators=frozenset({APPROVAL_CREATOR.lower()}),
        )
        == "success"
    )


def resolve_live_labels(raw_labels: object) -> frozenset[str]:
    if not isinstance(raw_labels, list):
        return frozenset()
    else:
        return frozenset(
            label.get("name")
            for label in raw_labels
            if isinstance(label, Mapping) and isinstance(label.get("name"), str)
        )


def resolve_authorized_approval_label_state(
    token: str, repository: str, pull_number: int, head_sha: str
) -> tuple[bool, str, frozenset[str]]:
    """Verify the live approval label on the current PR head and return its state."""
    pull_request = github_api_json(token, repository, f"/pulls/{pull_number}")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError(f"Expected PR metadata for #{pull_number}.")
    else:
        pass
    head = pull_request.get("head")
    base = pull_request.get("base")
    labels = resolve_live_labels(pull_request.get("labels"))
    live_base_sha = base.get("sha") if isinstance(base, Mapping) else ""
    if not isinstance(live_base_sha, str):
        live_base_sha = ""
    else:
        pass
    if (
        pull_request.get("state") != "open"
        or not isinstance(head, Mapping)
        or head.get("sha") != head_sha
        or APPROVAL_LABEL not in labels
    ):
        return False, live_base_sha, labels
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
        return False, live_base_sha, labels
    elif actor_login == APPROVAL_CREATOR:
        return True, live_base_sha, labels
    else:
        return (
            check_login_can_approve(token, repository, actor_login),
            live_base_sha,
            labels,
        )


def has_authorized_approval_label(
    token: str, repository: str, pull_number: int, head_sha: str
) -> bool:
    """Require a live approval label from an authorized actor on the current PR head."""
    authorized, _, _ = resolve_authorized_approval_label_state(
        token, repository, pull_number, head_sha
    )
    return authorized


def evaluate_mode_approval(
    token: str,
    repository: str,
    pull_number: int,
    head_sha: str,
    *,
    approval_mode: str,
    base_sha: str = "",
    secbot_verdict_state: str | None = None,
    audited_base_sha: str | None = None,
    audited_head_sha: str | None = None,
    shadow_audit: bool = False,
) -> tuple[bool, bool, str, str]:
    """Evaluate PR authorization returning (approved, needs_secbot, reason, effective_base_sha)."""
    label_approved, live_base_sha, live_labels = (
        resolve_authorized_approval_label_state(
            token, repository, pull_number, head_sha
        )
    )
    is_lint_only = is_lint_only_selection(live_labels)
    # note (0xtoward): commit mode requires a live PR base SHA so stale event payloads never unlock an old override after base retargets.
    if approval_mode == DEFAULT_APPROVAL_MODE:
        effective_base_sha = (
            live_base_sha if is_full_commit_sha(live_base_sha) else base_sha
        )
        needs_shadow = (
            label_approved
            and shadow_audit
            and not secbot_verdict_state
            and not is_lint_only
        )
        return (
            label_approved,
            needs_shadow,
            f"mode=pr: authorized {APPROVAL_LABEL} label on current PR head: {label_approved}",
            effective_base_sha,
        )
    else:
        effective_base_sha = live_base_sha if is_full_commit_sha(live_base_sha) else ""

    if is_lint_only:
        return (
            False,
            False,
            "mode=commit: lint-only selection does not authorize a protected stage",
            effective_base_sha,
        )
    elif not label_approved:
        return (
            False,
            False,
            f"mode=commit: PR lacks authorized {APPROVAL_LABEL} label",
            effective_base_sha,
        )
    else:
        pass

    if not is_full_commit_sha(effective_base_sha):
        return (
            False,
            False,
            "mode=commit: missing valid PR base SHA; refusing unscoped approval",
            effective_base_sha,
        )
    else:
        pass

    if has_force_override(token, repository, pull_number, effective_base_sha, head_sha):
        return (
            True,
            False,
            f"mode=commit: commit carries human 4-tuple {APPROVAL_CONTEXT} override",
            effective_base_sha,
        )
    else:
        pass

    normalized_state = (secbot_verdict_state or "").strip().lower()
    if normalized_state == "success":
        normalized_audited_base = (audited_base_sha or "").strip().lower()
        normalized_audited_head = (audited_head_sha or "").strip().lower()
        if (
            not is_full_commit_sha(normalized_audited_base)
            or normalized_audited_base != effective_base_sha.lower()
        ):
            return (
                False,
                False,
                "mode=commit: audited base SHA no longer matches live PR base; rerun required",
                effective_base_sha,
            )
        elif (
            not is_full_commit_sha(normalized_audited_head)
            or normalized_audited_head != head_sha.lower()
        ):
            return (
                False,
                False,
                "mode=commit: audited head SHA does not match PR head; rerun required",
                effective_base_sha,
            )
        else:
            return (
                True,
                False,
                f"mode=commit: {APPROVAL_LABEL} label + commit gate passed",
                effective_base_sha,
            )
    elif normalized_state:
        return (
            False,
            False,
            f"mode=commit: commit gate reported {normalized_state}; requires /approve-ci {head_sha} --force",
            effective_base_sha,
        )
    else:
        return (
            False,
            True,
            f"mode=commit: awaiting synchronous commit gate for {head_sha[:12]}",
            effective_base_sha,
        )


def has_mode_approval(
    token: str,
    repository: str,
    pull_number: int,
    head_sha: str,
    *,
    approval_mode: str,
    base_sha: str = "",
    secbot_verdict_state: str | None = None,
    audited_base_sha: str | None = None,
    audited_head_sha: str | None = None,
) -> tuple[bool, str]:
    """Evaluate PR authorization under pr (label) or commit (label plus commit gate) mode."""
    approved, _, reason, _ = evaluate_mode_approval(
        token,
        repository,
        pull_number,
        head_sha,
        approval_mode=approval_mode,
        base_sha=base_sha,
        secbot_verdict_state=secbot_verdict_state,
        audited_base_sha=audited_base_sha,
        audited_head_sha=audited_head_sha,
    )
    return approved, reason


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
    base_sha: str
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
    base = pull_request.get("base")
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
    raw_base_sha = base.get("sha") if isinstance(base, Mapping) else None
    base_sha = raw_base_sha if is_full_commit_sha(raw_base_sha) else ""
    assert isinstance(base_sha, str)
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
        base_sha=base_sha,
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


def run_check_approval(
    output_path: Path,
    *,
    audit_ci_paths: bool = False,
) -> int:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    approval_mode = parse_approval_mode(os.environ.get("CI_APPROVAL_MODE"))
    if not is_pull_request_event(event_name):
        commit_sha = os.environ.get("GITHUB_SHA", "")
        if event_name in NON_PR_AUTO_APPROVE_EVENTS:
            append_github_outputs(
                output_path,
                {
                    "approved": "true",
                    "needs_secbot": "false",
                    "author_can_write": "false",
                    "author_login": "",
                    "ci_security_required": "false",
                    "ci_security_passed": "true",
                    "hardware_approved_if_clean": "true",
                    "head_sha": commit_sha,
                    "base_sha": "",
                    "pr_number": "0",
                    "approval_mode": approval_mode,
                    "reason": f"{event_name} pre-approved",
                },
            )
            print(f"{event_name} event is pre-approved ({commit_sha}).")
        else:
            append_github_outputs(
                output_path,
                {
                    "approved": "false",
                    "needs_secbot": "false",
                    "author_can_write": "false",
                    "author_login": "",
                    "ci_security_required": "false",
                    "ci_security_passed": "true",
                    "hardware_approved_if_clean": "false",
                    "head_sha": commit_sha,
                    "base_sha": "",
                    "pr_number": "0",
                    "approval_mode": approval_mode,
                    "reason": f"unsupported event {event_name or 'empty'}",
                },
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
            output_path,
            {
                "approved": "false",
                "needs_secbot": "false",
                "author_can_write": "false",
                "author_login": metadata.author_login,
                "ci_security_required": "false",
                "ci_security_passed": "true",
                "hardware_approved_if_clean": "false",
                "head_sha": metadata.head_sha,
                "base_sha": metadata.base_sha,
                "pr_number": str(metadata.pull_number),
                "approval_mode": approval_mode,
                "reason": "pull_request event is not approved; use pull_request_target",
            },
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

    author_permission = fetch_collaborator_permission(
        token, repository, metadata.author_login
    )
    author_can_write = author_permission in APPROVER_REPO_PERMISSIONS
    if author_can_write:
        author_can_approve = True
    else:
        author_can_approve = check_login_can_approve(
            token, repository, metadata.author_login
        )
    effective_base_sha = metadata.base_sha
    if can_auto_approve_source(
        repository=repository,
        head_repo_full_name=metadata.head_repo_full_name,
        author_can_approve=author_can_approve,
    ):
        is_approved = True
        needs_secbot = False
        hardware_approved_if_clean = True
        reason = f"same-repo PR owned by {metadata.author_login}"
    else:
        secbot_verdict_state = os.environ.get("SECBOT_VERDICT_STATE", "").strip()
        audited_base_sha = (
            os.environ.get("SECBOT_AUDITED_BASE_SHA", "").strip()
            if secbot_verdict_state
            else None
        )
        audited_head_sha = (
            os.environ.get("SECBOT_AUDITED_HEAD_SHA", "").strip()
            if secbot_verdict_state
            else None
        )
        shadow_audit = parse_bool_flag(os.environ.get("SECBOT_SHADOW"))
        is_approved, needs_secbot, reason, effective_base_sha = evaluate_mode_approval(
            token,
            repository,
            metadata.pull_number,
            metadata.head_sha,
            approval_mode=approval_mode,
            base_sha=metadata.base_sha,
            secbot_verdict_state=secbot_verdict_state or None,
            audited_base_sha=audited_base_sha,
            audited_head_sha=audited_head_sha,
            shadow_audit=shadow_audit,
        )
        hardware_approved_if_clean = is_approved or needs_secbot

    ci_security_required = False
    ci_security_passed = True
    if audit_ci_paths:
        is_open_non_draft, live_base_sha, touches_ci_security_files = (
            fetch_pull_ci_security_state(
                token, repository, metadata.pull_number, metadata.head_sha
            )
        )
        if is_full_commit_sha(live_base_sha):
            effective_base_sha = live_base_sha
        else:
            pass
        if is_open_non_draft and touches_ci_security_files:
            ci_security_required = True
            if is_full_commit_sha(effective_base_sha) and has_force_override(
                token,
                repository,
                metadata.pull_number,
                effective_base_sha,
                metadata.head_sha,
            ):
                ci_security_passed = True
            else:
                ci_security_passed = False
                needs_secbot = True
                is_approved = False
                reason = (
                    f"workflow/CI security audit required for {metadata.head_sha[:12]}"
                )
        else:
            pass
    else:
        pass

    single_line_reason = " ".join(reason.splitlines()).strip()
    append_github_outputs(
        output_path,
        {
            "approved": "true" if is_approved else "false",
            "needs_secbot": "true" if needs_secbot else "false",
            "author_can_write": "true" if author_can_write else "false",
            "author_login": metadata.author_login,
            "ci_security_required": "true" if ci_security_required else "false",
            "ci_security_passed": "true" if ci_security_passed else "false",
            "hardware_approved_if_clean": (
                "true" if hardware_approved_if_clean else "false"
            ),
            "pr_number": str(metadata.pull_number),
            "base_sha": effective_base_sha,
            "head_sha": metadata.head_sha,
            "approval_mode": approval_mode,
            "reason": single_line_reason,
        },
    )
    print(
        f"PR #{metadata.pull_number} approval check: "
        f"approved={is_approved} needs_secbot={needs_secbot} "
        f"ci_security_required={ci_security_required} ({reason})."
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
    check_parser.add_argument(
        "--audit-ci-paths",
        action="store_true",
        help="Require a Sec-Bot commit audit whenever the PR modifies CI workflows, actions, scripts, or permissions.",
    )

    label_parser = subparsers.add_parser(
        "check-label",
        help=f"Check whether an authorized {APPROVAL_LABEL} label is live on a PR head.",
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
        return run_check_approval(
            arguments.github_output,
            audit_ci_paths=arguments.audit_ci_paths,
        )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"PR CI approval failed: {error}", file=sys.stderr)
        raise SystemExit(1)
