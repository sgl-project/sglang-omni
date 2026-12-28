# SPDX-License-Identifier: Apache-2.0
"""Auto-merge approved pull requests scoped strictly to SGLive, Voxt, and MLX."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

GITHUB_API_URL = "https://api.github.com"
ALLOWED_PATH_PREFIXES = (
    "Voxt/",
    "examples/sglive/",
    "sglang_omni_mlx/",
    "docs/get_started/voxt-tutorials/",
    "docs/developer_reference/mlx/",
)
ALLOWED_EXACT_PATHS = frozenset(
    {
        "docs/get_started/voxt.md",
        "docs/cookbook/sglive.md",
        "docs/developer_reference/mlx.md",
    }
)
DISALLOWED_PATH_PREFIXES = (
    # note (0xtoward): release and packaging scripts execute under voxt-release
    # signing secrets after merge, so they require manual review and merge.
    "Voxt/scripts/release",
    "Voxt/scripts/build-",
    "Voxt/scripts/sglive/",
)
DISALLOWED_EXACT_PATHS = frozenset(
    {
        "Voxt/scripts/mac-update-feed-e2e.sh",
    }
)
PLAYGROUND_TRIGGER_PREFIXES = (
    "examples/sglive/",
    "Voxt/internal/sglive/testdata/",
)
PLAYGROUND_TRIGGER_EXACT_PATHS = frozenset(
    {
        "Voxt/scripts/sglive/requirements.in",
    }
)
PR_DESCRIPTION_CHECK = "description"
SGLIVE_BROWSER_GUARDS_CHECK = "sglive-browser-guards"
VOXT_GO_SHARD_CHECKS = (
    "go (rest)",
    "go (0)",
    "go (1)",
    "go (2)",
    "go (3)",
)
DOCS_CHECK_NAMES = (
    "build-docs",
    "doc-style-test",
)
MAC_NATIVE_RUNTIME_CHECK = "native runtime (build + protocol)"
MAC_VOXT_HELPER_CHECK = "Voxt helper tests"
MAC_METAL_GATE_CHECK = "mac-metal-ci-gate"
MAC_METAL_SUITE_CHECK = "native MLX Metal (API + golden)"
APPROVER_REPO_PERMISSIONS = frozenset({"write", "maintain", "admin"})
BLOCKING_LABELS = frozenset({"do-not-merge", "hold", "wip"})
RUN_MAC_CI_LABEL = "run-mac-ci"
RUN_MAC_METAL_CI_LABEL = "run-mac-metal-ci"
IGNORED_CHECK_NAMES = frozenset(
    {
        "sglive-voxt-auto-merge",
        "sglive-voxt-auto-merge-review-relay",
    }
)
SKIPPED_CHECK_CONCLUSIONS = frozenset({"skipped", "neutral"})
SKIPPABLE_LABEL_RETRIGGER_CHECKS = frozenset(
    (
        *VOXT_GO_SHARD_CHECKS,
        MAC_VOXT_HELPER_CHECK,
        MAC_NATIVE_RUNTIME_CHECK,
        MAC_METAL_GATE_CHECK,
        MAC_METAL_SUITE_CHECK,
    )
)
PULL_REQUEST_RUN_TITLE_PATTERN = re.compile(
    r"\(PR #(?P<pull_number>\d+) @ (?P<head_sha>[0-9a-f]{40})\)$",
    re.IGNORECASE,
)
MAX_LISTABLE_PULL_FILES = 3000
TARGET_BASE_BRANCH = "main"
REQUEST_TIMEOUT_SECONDS = 30

DecisionStatus = Literal[
    "ready",
    "merged",
    "dry_run",
    "waiting",
    "skipped",
    "blocked",
]


@dataclass(frozen=True, kw_only=True)
class ChangedFile:
    """One file entry returned by the GitHub pull request files API."""

    filename: str
    previous_filename: str | None = None


@dataclass(frozen=True, kw_only=True)
class PullRequestReview:
    """One review entry returned by the GitHub pull request reviews API."""

    review_id: int
    author_login: str
    state: str
    submitted_at: str
    commit_id: str = ""


@dataclass(frozen=True, kw_only=True)
class CheckRunSummary:
    """One check run entry on a commit SHA."""

    check_run_id: int
    name: str
    status: str
    conclusion: str | None


@dataclass(frozen=True, kw_only=True)
class PullRequestSnapshot:
    """Pull request metadata needed to decide whether auto-merge is allowed."""

    pull_number: int
    title: str
    state: str
    is_draft: bool
    base_ref: str
    head_sha: str
    author_login: str
    labels: frozenset[str]
    reported_changed_files: int
    mergeable: bool | None
    mergeable_state: str


@dataclass(frozen=True, kw_only=True)
class AutoMergeDecision:
    """Result of evaluating all auto-merge gates for a pull request."""

    status: DecisionStatus
    reason: str
    pull_number: int
    head_sha: str
    out_of_scope_paths: tuple[str, ...] = ()
    approvers: tuple[str, ...] = ()
    missing_checks: tuple[str, ...] = ()
    pending_checks: tuple[str, ...] = ()
    failed_checks: tuple[str, ...] = ()


class PermissionLookup(Protocol):
    """Resolve a GitHub user's repository collaborator permission."""

    def __call__(self, username: str) -> str: ...


class GitHubApiClient(Protocol):
    """Minimal GitHub REST interface used by the auto-merge runner."""

    def get_pull_request(self, pull_number: int) -> PullRequestSnapshot: ...

    def list_pull_files(self, pull_number: int) -> list[ChangedFile]: ...

    def list_pull_reviews(self, pull_number: int) -> list[PullRequestReview]: ...

    def list_check_runs(self, head_sha: str) -> list[CheckRunSummary]: ...

    def get_collaborator_permission(self, username: str) -> str: ...

    def find_open_pulls_by_head_sha(
        self, head_sha: str, base_branch: str
    ) -> list[int]: ...

    def squash_merge_pull_request(
        self,
        pull_number: int,
        head_sha: str,
        commit_title: str,
    ) -> tuple[bool, str]: ...


def is_safe_relative_path(path: str) -> bool:
    """Reject empty, absolute, or parent-traversing paths."""
    if not path or path.startswith("/") or path.startswith("\\"):
        return False
    else:
        segments = path.split("/")
    return all(segment not in ("", ".", "..") for segment in segments)


def is_allowed_scope_path(path: str) -> bool:
    """Return whether one repository-relative path is inside SGLive/Voxt/MLX scope."""
    if not is_safe_relative_path(path):
        return False
    elif path in DISALLOWED_EXACT_PATHS or any(
        path.startswith(prefix) for prefix in DISALLOWED_PATH_PREFIXES
    ):
        return False
    elif path in ALLOWED_EXACT_PATHS:
        return True
    else:
        return any(path.startswith(prefix) for prefix in ALLOWED_PATH_PREFIXES)


def find_out_of_scope_paths(changed_files: Sequence[ChangedFile]) -> tuple[str, ...]:
    """Return sorted paths outside the SGLive/Voxt/MLX allowlist, checking rename sources."""
    out_of_scope: set[str] = set()
    for changed_file in changed_files:
        if not is_allowed_scope_path(changed_file.filename):
            out_of_scope.add(changed_file.filename)
        else:
            pass
        if changed_file.previous_filename is not None and not is_allowed_scope_path(
            changed_file.previous_filename
        ):
            out_of_scope.add(changed_file.previous_filename)
        else:
            pass
    return tuple(sorted(out_of_scope))


def evaluate_reviews(
    reviews: Sequence[PullRequestReview],
    pull_author_login: str,
    head_sha: str,
    permission_lookup: PermissionLookup,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return sorted head approvers, active change-requesters, and stale approvers."""
    ordered_reviews = sorted(
        reviews, key=lambda review: (review.submitted_at, review.review_id)
    )
    latest_state_by_reviewer: dict[str, tuple[str, str, str]] = {}
    author_lower = pull_author_login.lower()
    for review in ordered_reviews:
        reviewer_lower = review.author_login.lower()
        if not reviewer_lower or reviewer_lower == author_lower:
            continue
        else:
            pass
        upper_state = review.state.upper()
        if upper_state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            latest_state_by_reviewer[reviewer_lower] = (
                review.author_login,
                upper_state,
                review.commit_id,
            )
        else:
            pass

    approvers: list[str] = []
    change_requesters: list[str] = []
    stale_approvers: list[str] = []
    for (
        original_login,
        final_state,
        review_commit_id,
    ) in latest_state_by_reviewer.values():
        if final_state == "DISMISSED":
            continue
        else:
            permission = permission_lookup(original_login)
        if permission not in APPROVER_REPO_PERMISSIONS:
            continue
        elif final_state == "APPROVED":
            # note (0xtoward): protect-main does not dismiss stale reviews on push,
            # so only approvals matching the current head SHA unlock auto-merge.
            if head_sha and review_commit_id == head_sha:
                approvers.append(original_login)
            else:
                stale_approvers.append(original_login)
        elif final_state == "CHANGES_REQUESTED":
            change_requesters.append(original_login)
        else:
            pass
    return (
        tuple(sorted(approvers)),
        tuple(sorted(change_requesters)),
        tuple(sorted(stale_approvers)),
    )


def is_voxt_or_mlx_path(path: str) -> bool:
    """Return whether one path falls under Voxt or sglang_omni_mlx."""
    return path.startswith("Voxt/") or path.startswith("sglang_omni_mlx/")


def is_voxt_go_trigger_path(path: str) -> bool:
    """Return whether one path matches voxtnew-ci.yaml pull request path filters."""
    return (
        path.startswith("Voxt/")
        or path == "docs/get_started/voxt.md"
        or path.startswith("docs/get_started/voxt-tutorials/")
    )


def required_check_names_for_pull(
    changed_files: Sequence[ChangedFile],
    labels: frozenset[str],
) -> tuple[str, ...]:
    """Compute required check-run names from the changed paths and CI labels."""
    all_paths: list[str] = []
    for changed_file in changed_files:
        all_paths.append(changed_file.filename)
        if changed_file.previous_filename is not None:
            all_paths.append(changed_file.previous_filename)
        else:
            pass

    required: list[str] = ["lint", PR_DESCRIPTION_CHECK]
    touches_non_mac_tree = any(not is_voxt_or_mlx_path(path) for path in all_paths)
    touches_playground = touches_non_mac_tree or any(
        path in PLAYGROUND_TRIGGER_EXACT_PATHS
        or any(path.startswith(prefix) for prefix in PLAYGROUND_TRIGGER_PREFIXES)
        for path in all_paths
    )
    if touches_playground:
        required.append("playback-test")
    else:
        pass
    if any(path.startswith("examples/sglive/") for path in all_paths):
        required.append(SGLIVE_BROWSER_GUARDS_CHECK)
    else:
        pass

    if touches_non_mac_tree:
        required.extend(DOCS_CHECK_NAMES)
    else:
        pass

    touches_voxt_any = any(path.startswith("Voxt/") for path in all_paths)
    touches_mlx_any = any(path.startswith("sglang_omni_mlx/") for path in all_paths)
    if touches_voxt_any or touches_mlx_any:
        required.append("mac-ci-gate")
    else:
        pass

    touches_voxt_code = any(
        path.startswith("Voxt/") and not path.endswith(".md") for path in all_paths
    )
    touches_voxt_go_trigger = any(is_voxt_go_trigger_path(path) for path in all_paths)
    # note (0xtoward): require Voxt Go shards and helper tests directly from changed
    # code paths so run-lint-only or run-mac-metal-ci alone cannot bypass them.
    if touches_voxt_code or (touches_voxt_go_trigger and RUN_MAC_CI_LABEL in labels):
        required.extend(VOXT_GO_SHARD_CHECKS)
    else:
        pass
    if touches_voxt_code:
        required.append(MAC_VOXT_HELPER_CHECK)
    else:
        pass

    touches_mlx_code = any(
        path.startswith("sglang_omni_mlx/") and not path.endswith(".md")
        for path in all_paths
    )
    if touches_mlx_code:
        required.append(MAC_NATIVE_RUNTIME_CHECK)
    else:
        pass
    if touches_mlx_code and RUN_MAC_METAL_CI_LABEL in labels:
        required.extend((MAC_METAL_GATE_CHECK, MAC_METAL_SUITE_CHECK))
    else:
        pass
    return tuple(required)


def is_skipped_check_run(check_run: CheckRunSummary) -> bool:
    """Return whether a completed check run was skipped or neutral."""
    return (
        check_run.status == "completed"
        and check_run.conclusion in SKIPPED_CHECK_CONCLUSIONS
    )


def latest_check_runs_by_name(
    check_runs: Sequence[CheckRunSummary],
) -> dict[str, CheckRunSummary]:
    """Deduplicate check runs by name without letting skipped label runs hide real runs."""
    ordered_runs = sorted(check_runs, key=lambda run: run.check_run_id)
    latest: dict[str, CheckRunSummary] = {}
    for check_run in ordered_runs:
        if check_run.name in IGNORED_CHECK_NAMES:
            continue
        else:
            existing = latest.get(check_run.name)
        if existing is None:
            latest[check_run.name] = check_run
        elif (
            check_run.name in SKIPPABLE_LABEL_RETRIGGER_CHECKS
            and is_skipped_check_run(check_run)
            and not is_skipped_check_run(existing)
        ):
            # note (0xtoward): voxtnew-ci and mac workflows emit skipped runs on later
            # unrelated label events; keep the earlier non-skipped outcome only for them.
            continue
        else:
            latest[check_run.name] = check_run
    return latest


def evaluate_checks(
    changed_files: Sequence[ChangedFile],
    labels: frozenset[str],
    check_runs: Sequence[CheckRunSummary],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return (missing_checks, pending_checks, failed_checks) for a pull request."""
    latest = latest_check_runs_by_name(check_runs)
    required_names = required_check_names_for_pull(changed_files, labels)

    missing: list[str] = []
    pending: list[str] = []
    failed: list[str] = []
    for check_name in required_names:
        check_run = latest.get(check_name)
        if check_run is None:
            missing.append(check_name)
        elif check_run.status != "completed":
            pending.append(check_name)
        elif check_run.conclusion != "success":
            failed.append(f"{check_name}={check_run.conclusion}")
        else:
            pass
    return tuple(missing), tuple(pending), tuple(failed)


def evaluate_pull_request(
    pull_request: PullRequestSnapshot,
    changed_files: Sequence[ChangedFile],
    reviews: Sequence[PullRequestReview],
    check_runs: Sequence[CheckRunSummary],
    permission_lookup: PermissionLookup,
) -> AutoMergeDecision:
    """Evaluate all safety gates before permitting an automatic squash merge."""
    if pull_request.state != "open":
        return AutoMergeDecision(
            status="skipped",
            reason=f"PR #{pull_request.pull_number} is {pull_request.state}, not open.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    elif pull_request.is_draft:
        return AutoMergeDecision(
            status="skipped",
            reason=f"PR #{pull_request.pull_number} is a draft.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    elif pull_request.base_ref != TARGET_BASE_BRANCH:
        return AutoMergeDecision(
            status="blocked",
            reason=(
                f"PR #{pull_request.pull_number} targets {pull_request.base_ref!r}, "
                f"expected {TARGET_BASE_BRANCH!r}."
            ),
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    else:
        pass

    lower_labels = {label.lower() for label in pull_request.labels}
    blocking_present = sorted(lower_labels & BLOCKING_LABELS)
    if blocking_present:
        return AutoMergeDecision(
            status="blocked",
            reason=f"Blocking labels present: {', '.join(blocking_present)}.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    else:
        pass

    if not changed_files:
        return AutoMergeDecision(
            status="blocked",
            reason="PR changed file list is empty; failing closed.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    elif (
        pull_request.reported_changed_files > len(changed_files)
        or pull_request.reported_changed_files >= MAX_LISTABLE_PULL_FILES
    ):
        return AutoMergeDecision(
            status="blocked",
            reason=(
                f"PR file list may be truncated ({len(changed_files)} fetched vs "
                f"{pull_request.reported_changed_files} reported); failing closed."
            ),
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    else:
        pass

    out_of_scope = find_out_of_scope_paths(changed_files)
    if out_of_scope:
        sample = ", ".join(out_of_scope[:5])
        suffix = f" (+{len(out_of_scope) - 5} more)" if len(out_of_scope) > 5 else ""
        return AutoMergeDecision(
            status="blocked",
            reason=f"Out-of-scope paths require manual merge: {sample}{suffix}.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
            out_of_scope_paths=out_of_scope,
        )
    else:
        pass

    if pull_request.mergeable is False or pull_request.mergeable_state == "dirty":
        return AutoMergeDecision(
            status="blocked",
            reason=f"PR #{pull_request.pull_number} has merge conflicts ({pull_request.mergeable_state}).",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    else:
        pass

    approvers, change_requesters, stale_approvers = evaluate_reviews(
        reviews,
        pull_request.author_login,
        pull_request.head_sha,
        permission_lookup,
    )
    if change_requesters:
        return AutoMergeDecision(
            status="blocked",
            reason=f"Active changes requested by: {', '.join(change_requesters)}.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
            approvers=approvers,
        )
    elif not approvers:
        if stale_approvers:
            waiting_reason = (
                f"Approval from {', '.join(stale_approvers)} is for an older commit; "
                f"waiting for approval on current head {pull_request.head_sha[:8]}."
            )
        else:
            waiting_reason = (
                "No approving review from a non-author maintainer for current head yet."
            )
        return AutoMergeDecision(
            status="waiting",
            reason=waiting_reason,
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
        )
    else:
        pass

    missing_checks, pending_checks, failed_checks = evaluate_checks(
        changed_files, pull_request.labels, check_runs
    )
    if failed_checks:
        return AutoMergeDecision(
            status="blocked",
            reason=f"Required checks failed: {', '.join(failed_checks)}.",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
            approvers=approvers,
            failed_checks=failed_checks,
        )
    elif pending_checks or missing_checks:
        parts: list[str] = []
        if pending_checks:
            parts.append(f"pending={', '.join(pending_checks)}")
        else:
            pass
        if missing_checks:
            parts.append(f"missing={', '.join(missing_checks)}")
        else:
            pass
        return AutoMergeDecision(
            status="waiting",
            reason=f"Waiting for required checks ({'; '.join(parts)}).",
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
            approvers=approvers,
            missing_checks=missing_checks,
            pending_checks=pending_checks,
        )
    else:
        return AutoMergeDecision(
            status="ready",
            reason=(
                f"All SGLive/Voxt/MLX auto-merge gates passed "
                f"(approved by {', '.join(approvers)})."
            ),
            pull_number=pull_request.pull_number,
            head_sha=pull_request.head_sha,
            approvers=approvers,
        )


def parse_pull_number_from_run_title(display_title: object) -> int | None:
    """Extract a pull request number from '(PR #<n> @ <40-hex-sha>)' run titles."""
    if not isinstance(display_title, str):
        return None
    else:
        match = PULL_REQUEST_RUN_TITLE_PATTERN.search(display_title.strip())
    if match is None:
        return None
    else:
        return int(match.group("pull_number"))


def resolve_candidate_pull_numbers(
    event_name: str,
    event_payload: Mapping[str, object],
    client: GitHubApiClient,
    *,
    explicit_pull_number: int | None = None,
) -> list[int]:
    """Determine which open pull request numbers to evaluate for the current trigger."""
    if explicit_pull_number is not None:
        return [explicit_pull_number]
    elif event_name == "workflow_run":
        workflow_run = event_payload.get("workflow_run")
        if not isinstance(workflow_run, Mapping):
            return []
        else:
            conclusion = str(workflow_run.get("conclusion", "")).lower()
        if conclusion != "success":
            return []
        else:
            pass
        raw_pulls = workflow_run.get("pull_requests")
        pull_numbers: list[int] = []
        if isinstance(raw_pulls, list):
            for entry in raw_pulls:
                if isinstance(entry, Mapping) and isinstance(entry.get("number"), int):
                    pull_numbers.append(int(entry["number"]))
                else:
                    pass
        else:
            pass
        if pull_numbers:
            return sorted(set(pull_numbers))
        else:
            pass
        # note (0xtoward): pull_request_target workflows (Mac CI, Mac Metal CI) and
        # the review relay embed (PR #<n> @ <sha>) in display_title because
        # workflow_run.pull_requests is empty for forks and head_sha is main.
        titled_pull = parse_pull_number_from_run_title(
            workflow_run.get("display_title")
        )
        if titled_pull is not None:
            return [titled_pull]
        else:
            pass
        # note (0xtoward): GitHub leaves workflow_run.pull_requests empty for fork
        # pull_request runs, so fall back to exact head_sha matching on open main PRs.
        head_sha = workflow_run.get("head_sha")
        if isinstance(head_sha, str) and len(head_sha) == 40:
            return sorted(
                set(client.find_open_pulls_by_head_sha(head_sha, TARGET_BASE_BRANCH))
            )
        else:
            return []
    else:
        return []


def process_pull_request(
    pull_number: int,
    client: GitHubApiClient,
    *,
    dry_run: bool = False,
) -> AutoMergeDecision:
    """Fetch live pull request state, evaluate all gates, and squash-merge if ready."""
    pull_request = client.get_pull_request(pull_number)
    if pull_request.state != "open" or pull_request.is_draft:
        return evaluate_pull_request(
            pull_request,
            [],
            [],
            [],
            client.get_collaborator_permission,
        )
    else:
        changed_files = client.list_pull_files(pull_number)
        reviews = client.list_pull_reviews(pull_number)
        check_runs = client.list_check_runs(pull_request.head_sha)

    decision = evaluate_pull_request(
        pull_request,
        changed_files,
        reviews,
        check_runs,
        client.get_collaborator_permission,
    )
    if decision.status != "ready":
        return decision
    elif dry_run:
        return AutoMergeDecision(
            status="dry_run",
            reason=f"Dry-run passed; would squash-merge PR #{pull_number} at {pull_request.head_sha}.",
            pull_number=pull_number,
            head_sha=pull_request.head_sha,
            approvers=decision.approvers,
        )
    else:
        commit_title = f"{pull_request.title} (#{pull_number})"
        merged, message = client.squash_merge_pull_request(
            pull_number=pull_number,
            head_sha=pull_request.head_sha,
            commit_title=commit_title,
        )
        if merged:
            return AutoMergeDecision(
                status="merged",
                reason=f"Squash-merged PR #{pull_number} at {pull_request.head_sha}: {message}",
                pull_number=pull_number,
                head_sha=pull_request.head_sha,
                approvers=decision.approvers,
            )
        else:
            return AutoMergeDecision(
                status="blocked",
                reason=f"Merge API declined PR #{pull_number}: {message}",
                pull_number=pull_number,
                head_sha=pull_request.head_sha,
                approvers=decision.approvers,
            )


class HttpGitHubApiClient:
    """Stdlib urllib GitHub REST client for the auto-merge workflow."""

    def __init__(self, token: str, repository: str) -> None:
        self.token = token
        self.repository = repository
        self.permission_cache: dict[str, str] = {}

    def request_json(
        self,
        method: str,
        endpoint: str,
        body: Mapping[str, object] | None = None,
    ) -> tuple[int, object]:
        url = f"{GITHUB_API_URL}/repos/{self.repository}{endpoint}"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        encoded_body: bytes | None = None
        if body is not None:
            encoded_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        else:
            pass
        request = urllib.request.Request(
            url, data=encoded_body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(
                request, timeout=REQUEST_TIMEOUT_SECONDS
            ) as response:
                raw_payload = response.read().decode("utf-8")
                return response.status, json.loads(raw_payload) if raw_payload else {}
        except urllib.error.HTTPError as error:
            raw_error = error.read().decode("utf-8", errors="replace")
            try:
                parsed_error: object = json.loads(raw_error) if raw_error else {}
            except json.JSONDecodeError:
                parsed_error = {"message": raw_error}
            return error.code, parsed_error

    def request_paginated_list(self, endpoint: str) -> list[Mapping[str, object]]:
        items: list[Mapping[str, object]] = []
        separator = "&" if "?" in endpoint else "?"
        page = 1
        while page <= 30:
            status_code, payload = self.request_json(
                "GET", f"{endpoint}{separator}per_page=100&page={page}"
            )
            if status_code != 200 or not isinstance(payload, list):
                raise RuntimeError(
                    f"GitHub API {endpoint} page {page} returned status {status_code}: {payload}"
                )
            else:
                pass
            page_mappings = [entry for entry in payload if isinstance(entry, Mapping)]
            items.extend(page_mappings)
            if len(payload) < 100:
                break
            else:
                page += 1
        return items

    def get_pull_request(self, pull_number: int) -> PullRequestSnapshot:
        status_code, payload = self.request_json("GET", f"/pulls/{pull_number}")
        if status_code != 200 or not isinstance(payload, Mapping):
            raise RuntimeError(
                f"Failed to fetch PR #{pull_number} (status {status_code}): {payload}"
            )
        else:
            pass
        base = payload.get("base")
        head = payload.get("head")
        user = payload.get("user")
        raw_labels = payload.get("labels")
        labels: set[str] = set()
        if isinstance(raw_labels, list):
            for entry in raw_labels:
                if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
                    labels.add(str(entry["name"]))
                else:
                    pass
        else:
            pass
        mergeable_raw = payload.get("mergeable")
        mergeable_value = mergeable_raw if isinstance(mergeable_raw, bool) else None
        changed_files_raw = payload.get("changed_files")
        reported_changed_files = (
            changed_files_raw if isinstance(changed_files_raw, int) else 0
        )
        return PullRequestSnapshot(
            pull_number=pull_number,
            title=str(payload.get("title", "")),
            state=str(payload.get("state", "")),
            is_draft=bool(payload.get("draft", False)),
            base_ref=str(base.get("ref", "")) if isinstance(base, Mapping) else "",
            head_sha=str(head.get("sha", "")) if isinstance(head, Mapping) else "",
            author_login=(
                str(user.get("login", "")) if isinstance(user, Mapping) else ""
            ),
            labels=frozenset(labels),
            reported_changed_files=reported_changed_files,
            mergeable=mergeable_value,
            mergeable_state=str(payload.get("mergeable_state", "")),
        )

    def list_pull_files(self, pull_number: int) -> list[ChangedFile]:
        raw_files = self.request_paginated_list(f"/pulls/{pull_number}/files")
        files: list[ChangedFile] = []
        for entry in raw_files:
            filename = entry.get("filename")
            previous = entry.get("previous_filename")
            if isinstance(filename, str):
                files.append(
                    ChangedFile(
                        filename=filename,
                        previous_filename=(
                            previous if isinstance(previous, str) else None
                        ),
                    )
                )
            else:
                pass
        return files

    def list_pull_reviews(self, pull_number: int) -> list[PullRequestReview]:
        raw_reviews = self.request_paginated_list(f"/pulls/{pull_number}/reviews")
        reviews: list[PullRequestReview] = []
        for entry in raw_reviews:
            review_id = entry.get("id")
            user = entry.get("user")
            state = entry.get("state")
            submitted_at = entry.get("submitted_at")
            commit_id = entry.get("commit_id")
            if (
                isinstance(review_id, int)
                and isinstance(user, Mapping)
                and isinstance(user.get("login"), str)
                and isinstance(state, str)
            ):
                reviews.append(
                    PullRequestReview(
                        review_id=review_id,
                        author_login=str(user["login"]),
                        state=state,
                        submitted_at=str(submitted_at or ""),
                        commit_id=str(commit_id) if isinstance(commit_id, str) else "",
                    )
                )
            else:
                pass
        return reviews

    def list_check_runs(self, head_sha: str) -> list[CheckRunSummary]:
        check_runs: list[CheckRunSummary] = []
        page = 1
        while page <= 10:
            status_code, payload = self.request_json(
                "GET", f"/commits/{head_sha}/check-runs?per_page=100&page={page}"
            )
            if status_code != 200 or not isinstance(payload, Mapping):
                raise RuntimeError(
                    f"Failed to fetch check runs for {head_sha} (status {status_code}): {payload}"
                )
            else:
                raw_runs = payload.get("check_runs")
            if not isinstance(raw_runs, list):
                break
            else:
                pass
            for entry in raw_runs:
                if (
                    isinstance(entry, Mapping)
                    and isinstance(entry.get("id"), int)
                    and isinstance(entry.get("name"), str)
                    and isinstance(entry.get("status"), str)
                ):
                    raw_conclusion = entry.get("conclusion")
                    check_runs.append(
                        CheckRunSummary(
                            check_run_id=int(entry["id"]),
                            name=str(entry["name"]),
                            status=str(entry["status"]),
                            conclusion=(
                                str(raw_conclusion)
                                if isinstance(raw_conclusion, str)
                                else None
                            ),
                        )
                    )
                else:
                    pass
            if len(raw_runs) < 100:
                break
            else:
                page += 1
        return check_runs

    def get_collaborator_permission(self, username: str) -> str:
        cache_key = username.lower()
        cached = self.permission_cache.get(cache_key)
        if cached is not None:
            return cached
        else:
            quoted_user = urllib.parse.quote(username, safe="")
            status_code, payload = self.request_json(
                "GET", f"/collaborators/{quoted_user}/permission"
            )
        if status_code == 200 and isinstance(payload, Mapping):
            permission = str(payload.get("permission", "none")).lower()
        else:
            permission = "none"
        self.permission_cache[cache_key] = permission
        return permission

    def find_open_pulls_by_head_sha(self, head_sha: str, base_branch: str) -> list[int]:
        quoted_base = urllib.parse.quote(base_branch, safe="")
        raw_pulls = self.request_paginated_list(f"/pulls?state=open&base={quoted_base}")
        matched: list[int] = []
        for entry in raw_pulls:
            head = entry.get("head")
            number = entry.get("number")
            if (
                isinstance(head, Mapping)
                and head.get("sha") == head_sha
                and isinstance(number, int)
            ):
                matched.append(number)
            else:
                pass
        return matched

    def squash_merge_pull_request(
        self,
        pull_number: int,
        head_sha: str,
        commit_title: str,
    ) -> tuple[bool, str]:
        status_code, payload = self.request_json(
            "PUT",
            f"/pulls/{pull_number}/merge",
            body={
                "sha": head_sha,
                "merge_method": "squash",
                "commit_title": commit_title,
            },
        )
        if (
            status_code == 200
            and isinstance(payload, Mapping)
            and payload.get("merged")
        ):
            return True, str(payload.get("message", "Pull Request successfully merged"))
        elif isinstance(payload, Mapping):
            return False, f"HTTP {status_code}: {payload.get('message', payload)}"
        else:
            return False, f"HTTP {status_code}: {payload}"


def write_step_summary(decisions: Sequence[AutoMergeDecision]) -> None:
    """Append human-readable gate decisions to GITHUB_STEP_SUMMARY when available."""
    summary_path_raw = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path_raw or not decisions:
        return
    else:
        lines = ["### SGLive & Voxt Auto-Merge Gate", ""]
    for decision in decisions:
        lines.append(
            f"- PR #{decision.pull_number} (`{decision.head_sha[:8]}`): "
            f"**{decision.status}** — {decision.reason}"
        )
    lines.append("")
    with Path(summary_path_raw).open("a", encoding="utf-8") as summary_file:
        summary_file.write("\n".join(lines))


def load_event_payload(event_path_raw: str) -> Mapping[str, object]:
    """Read the GitHub Actions event JSON payload."""
    if not event_path_raw:
        return {}
    else:
        raw_text = Path(event_path_raw).read_text(encoding="utf-8")
        parsed: object = json.loads(raw_text)
    if isinstance(parsed, Mapping):
        return parsed
    else:
        raise RuntimeError(f"Expected JSON object in {event_path_raw}.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-merge approved PRs scoped strictly to SGLive, Voxt, and MLX."
    )
    parser.add_argument(
        "--pull-number",
        type=int,
        default=None,
        help="Explicit PR number to evaluate (used for workflow_dispatch or local dry-runs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate all gates without calling the GitHub merge API.",
    )
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repository = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not token or not repository:
        print(
            "GITHUB_TOKEN and GITHUB_REPOSITORY must be set.",
            file=sys.stderr,
        )
        return 1
    else:
        pass

    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    event_payload = load_event_payload(os.environ.get("GITHUB_EVENT_PATH", "").strip())
    client = HttpGitHubApiClient(token=token, repository=repository)
    pull_numbers = resolve_candidate_pull_numbers(
        event_name,
        event_payload,
        client,
        explicit_pull_number=arguments.pull_number,
    )
    if not pull_numbers:
        print(f"No eligible pull requests to evaluate for event {event_name!r}.")
        return 0
    else:
        pass

    decisions: list[AutoMergeDecision] = []
    for pull_number in pull_numbers:
        decision = process_pull_request(
            pull_number,
            client,
            dry_run=arguments.dry_run,
        )
        decisions.append(decision)
        print(
            f"PR #{decision.pull_number} ({decision.head_sha[:8]}): "
            f"[{decision.status}] {decision.reason}"
        )
    write_step_summary(decisions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
