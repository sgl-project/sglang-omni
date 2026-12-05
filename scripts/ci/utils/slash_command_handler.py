# SPDX-License-Identifier: Apache-2.0
"""Handle PR slash commands for CI labels, commit approval, and workflow reruns."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import github
from github import Auth, Github
from pr_ci_approval import (
    APPROVAL_CONTEXT,
    APPROVAL_CREATOR,
    APPROVAL_LABEL,
    PULL_REQUEST_EVENTS,
    SECBOT_CONTEXT,
    SKIP_UNAPPROVED_STEP_NAME,
    TERMINAL_SECBOT_FAILURE_STATES,
    evaluate_approval,
    has_valid_approval_status,
    latest_secbot_status_state,
    parse_allowed_logins,
    parse_approval_mode,
    user_can_approve,
)
from resolve_ci_labels import (
    GATED_WORKFLOWS,
    build_labels_by_target,
    labels_after_tagging,
    resolve_ci_plan,
    select_workflows,
)

PERMISSIONS_FILE_PATH = ".github/CI_PERMISSIONS.json"
MIN_SHA_PREFIX_LENGTH = 7
SHA_PREFIX_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
MANAGED_WORKFLOW_NAMES_BY_PATH = {
    ".github/workflows/omni-ci.yaml": "Omni CI",
    ".github/workflows/omni-cpu-ci.yaml": "CPU CI",
    ".github/workflows/omni-xpu-ci.yaml": "XPU CI",
    ".github/workflows/mac-metal-ci.yaml": "Mac Metal CI",
}
APPROVAL_GATED_WORKFLOWS = frozenset(MANAGED_WORKFLOW_NAMES_BY_PATH.values())
MANAGED_RUN_TITLE_PATTERN = re.compile(
    r"\(PR #(?P<pull_number>\d+) @ (?P<head_sha>[0-9a-f]{40})\)$", re.IGNORECASE
)


def normalize_workflow_path(raw_path: object) -> str | None:
    # note (0xtoward): GitHub may suffix workflow_run.path with @<ref>.
    if isinstance(raw_path, str):
        return raw_path.split("@", 1)[0]
    else:
        return None


def canonical_workflow_name(workflow_run: github.WorkflowRun.WorkflowRun) -> str:
    # note (0xtoward): GitHub populates workflow_run.name with evaluated run-name when run-name is set, so resolve managed workflows from workflow_run.path first.
    workflow_path = normalize_workflow_path(getattr(workflow_run, "path", None))
    if workflow_path is not None and workflow_path in MANAGED_WORKFLOW_NAMES_BY_PATH:
        return MANAGED_WORKFLOW_NAMES_BY_PATH[workflow_path]
    else:
        return workflow_run.name


@dataclass(frozen=True, kw_only=True)
class RerunOutcome:
    rerun_count: int
    active_workflows: tuple[str, ...]
    rejected_workflows: tuple[str, ...]


def get_env_var(name: str) -> str:
    value = os.getenv(name)
    if not value:
        print(f"Error: Environment variable {name} not set.")
        sys.exit(1)
    else:
        return value


def load_permissions(user_login: str) -> dict[str, bool | str] | None:
    """Read the permissions JSON from the local workspace and return one user's entry."""
    try:
        print(f"Loading permissions from {PERMISSIONS_FILE_PATH}...")
        if not os.path.exists(PERMISSIONS_FILE_PATH):
            print(f"Error: Permissions file not found at {PERMISSIONS_FILE_PATH}")
            return None
        else:
            pass

        with open(PERMISSIONS_FILE_PATH, encoding="utf-8") as permissions_file:
            permissions_by_user = json.load(permissions_file)

        user_permissions = permissions_by_user.get(user_login)
        if not user_permissions:
            print(f"User '{user_login}' not found in permissions file.")
            return None
        else:
            return user_permissions
    except Exception as error:
        print(f"Failed to load or parse permissions file: {error}")
        sys.exit(1)


def get_collaborator_permission(
    repository: github.Repository.Repository, user_login: str
) -> str | None:
    try:
        return repository.get_collaborator_permission(user_login)
    except github.GithubException as error:
        if error.status in (403, 404):
            return None
        else:
            raise


def can_user_approve_commit(
    repository: github.Repository.Repository,
    user_login: str,
    user_permissions: Mapping[str, object] | None,
) -> bool:
    collaborator_permission = get_collaborator_permission(repository, user_login)
    return user_can_approve(collaborator_permission, user_permissions)


def run_matches_pull_request(
    workflow_run: github.WorkflowRun.WorkflowRun,
    pull_request: github.PullRequest.PullRequest,
    head_sha: str,
) -> bool:
    if workflow_run.event not in PULL_REQUEST_EVENTS:
        return False
    else:
        pass

    referenced_pulls = getattr(workflow_run, "pull_requests", None) or []
    if referenced_pulls:
        return any(
            getattr(referenced_pull, "number", None) == pull_request.number
            for referenced_pull in referenced_pulls
        )
    else:
        pass

    workflow_path = normalize_workflow_path(getattr(workflow_run, "path", None))
    if (
        workflow_run.event == "pull_request_target"
        and workflow_path in MANAGED_WORKFLOW_NAMES_BY_PATH
    ):
        display_title = getattr(workflow_run, "display_title", "") or ""
        title_match = MANAGED_RUN_TITLE_PATTERN.search(display_title)
        if title_match is not None:
            return (
                int(title_match.group("pull_number")) == pull_request.number
                and title_match.group("head_sha").lower() == head_sha.lower()
            )
        else:
            pass
    else:
        pass

    head_repository = workflow_run.head_repository
    pull_head_repository = pull_request.head.repo
    return (
        workflow_run.head_branch == pull_request.head.ref
        and head_repository is not None
        and pull_head_repository is not None
        and head_repository.id == pull_head_repository.id
    )


def list_pull_request_runs(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    head_sha: str,
) -> list[github.WorkflowRun.WorkflowRun]:
    return [
        workflow_run
        for workflow_run in repository.get_workflow_runs(head_sha=head_sha)
        if run_matches_pull_request(workflow_run, pull_request, head_sha)
    ]


def is_run_skipped_for_approval(
    workflow_run: github.WorkflowRun.WorkflowRun,
) -> bool:
    for job in workflow_run.jobs():
        for step in job.steps:
            if step.name == SKIP_UNAPPROVED_STEP_NAME and step.conclusion in {
                "success",
                "failure",
            }:
                return True
            else:
                pass
    return False


def latest_force_push_time(
    pull_request: github.PullRequest.PullRequest,
) -> datetime | None:
    force_push_times = [
        issue_event.created_at
        for issue_event in pull_request.get_issue_events()
        if getattr(issue_event, "event", None) == "head_ref_force_pushed"
        and getattr(issue_event, "created_at", None) is not None
    ]
    if force_push_times:
        return max(force_push_times)
    else:
        return None


def is_head_seen_before_comment(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    head_sha: str,
    comment_created_at: datetime,
) -> bool:
    # note (0xtoward): GitHub timestamps have one-second resolution, so require strict inequalities against both force-push and comment times.
    last_force_push = latest_force_push_time(pull_request)
    if last_force_push is not None and last_force_push >= comment_created_at:
        return False
    else:
        pass

    run_timestamps = [
        workflow_run.created_at
        for workflow_run in list_pull_request_runs(repository, pull_request, head_sha)
    ]
    return any(
        timestamp < comment_created_at
        and (last_force_push is None or timestamp > last_force_push)
        for timestamp in run_timestamps
    )


def latest_issue_event_label_actor(
    pull_request: github.PullRequest.PullRequest,
    label_name: str,
) -> str | None:
    events = list(pull_request.get_issue_events())
    for issue_event in reversed(events):
        event_type = getattr(issue_event, "event", None)
        if event_type not in {"labeled", "unlabeled"}:
            continue
        else:
            pass
        event_label = getattr(issue_event, "label", None)
        if getattr(event_label, "name", None) != label_name:
            continue
        else:
            pass
        if event_type == "unlabeled":
            return None
        else:
            actor = getattr(issue_event, "actor", None)
            actor_login = getattr(actor, "login", None)
            if isinstance(actor_login, str) and actor_login:
                return actor_login
            else:
                return None
    return None


def has_authorized_approval_label_on_pr(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    expected_head_sha: str,
) -> bool:
    if getattr(pull_request, "state", None) != "open":
        return False
    else:
        pass
    live_head_sha = getattr(getattr(pull_request, "head", None), "sha", None)
    if (
        not isinstance(live_head_sha, str)
        or live_head_sha.lower() != expected_head_sha.lower()
    ):
        return False
    else:
        pass
    current_labels: set[str] = set()
    for label in getattr(pull_request, "labels", None) or []:
        label_name = getattr(label, "name", None)
        if isinstance(label_name, str):
            current_labels.add(label_name)
        else:
            pass
    if APPROVAL_LABEL not in current_labels:
        return False
    else:
        pass
    latest_actor = latest_issue_event_label_actor(pull_request, APPROVAL_LABEL)
    return latest_actor is not None and (
        latest_actor.lower() == APPROVAL_CREATOR.lower()
        or can_user_approve_commit(
            repository, latest_actor, load_permissions(latest_actor)
        )
    )


def is_same_repo_authorized_pull_request(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
) -> bool:
    pull_head_repository = pull_request.head.repo
    repository_full_name = getattr(repository, "full_name", None)
    head_repo_full_name = (
        getattr(pull_head_repository, "full_name", None)
        if pull_head_repository is not None
        else None
    )
    author_login = pull_request.user.login
    return (
        repository_full_name is not None
        and head_repo_full_name == repository_full_name
        and can_user_approve_commit(
            repository, author_login, load_permissions(author_login)
        )
    )


def parse_approve_ci_arguments(arguments: list[str]) -> tuple[str | None, bool]:
    expected_sha: str | None = None
    force = False
    for argument in arguments:
        if argument == "--force":
            if force:
                raise ValueError(
                    "Usage: /approve-ci [sha] [--force] (duplicate --force flag)."
                )
            else:
                force = True
        elif argument.startswith("-"):
            raise ValueError(
                f"Usage: /approve-ci [sha] [--force] (unknown option {argument!r})."
            )
        elif expected_sha is not None:
            raise ValueError(
                "Usage: /approve-ci [sha] [--force] (pass at most one commit SHA prefix)."
            )
        else:
            expected_sha = argument
    if force and expected_sha is None:
        raise ValueError(
            "Usage: /approve-ci <sha> --force (--force requires an explicit commit SHA prefix)."
        )
    else:
        return expected_sha, force


def fetch_commit_statuses_for_sha(
    repository: github.Repository.Repository,
    head_sha: str,
) -> list[dict[str, object]]:
    commit = repository.get_commit(head_sha)
    statuses: list[dict[str, object]] = []
    for status in commit.get_statuses():
        creator = getattr(status, "creator", None)
        creator_login = getattr(creator, "login", None) if creator is not None else None
        statuses.append(
            {
                "context": getattr(status, "context", None),
                "state": getattr(status, "state", None),
                "creator": (
                    {"login": creator_login} if isinstance(creator_login, str) else None
                ),
            }
        )
    return statuses


def approve_pull_request_head(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
    user_permissions: Mapping[str, object] | None,
    expected_sha: str | None = None,
    force: bool = False,
    secbot_logins: frozenset[str] | None = None,
) -> tuple[bool, bool]:
    """Verify comment provenance and permissions, then post ci/run-ci-approved on the PR head."""
    if comment_action != "created":
        print("Refusing commit approval on an edited comment.")
        pull_request.create_issue_comment(
            "Commit approval requires a new comment, not an edited comment."
        )
        comment.create_reaction("confused")
        return False, False
    elif actor_login != user_login:
        print(
            f"Refusing commit approval: actor '{actor_login}' does not match "
            f"comment author '{user_login}'."
        )
        comment.create_reaction("confused")
        return False, False
    elif not can_user_approve_commit(repository, user_login, user_permissions):
        print(f"Permission denied: {user_login} cannot approve CI commits.")
        pull_request.create_issue_comment(
            f"No commit was approved for CI: {user_login} lacks write access "
            f"and can_tag_run_ci_label in {PERMISSIONS_FILE_PATH}."
        )
        comment.create_reaction("confused")
        return False, False
    else:
        pass

    head_sha = pull_request.head.sha
    if expected_sha is not None:
        normalized_expected_sha = expected_sha.lower()
        if SHA_PREFIX_PATTERN.fullmatch(normalized_expected_sha) is None:
            pull_request.create_issue_comment(
                f"No commit was approved for CI: expected a hex SHA prefix of at least "
                f"{MIN_SHA_PREFIX_LENGTH} characters, got {expected_sha!r}."
            )
            comment.create_reaction("confused")
            return False, False
        elif not head_sha.lower().startswith(normalized_expected_sha):
            pull_request.create_issue_comment(
                f"No commit was approved for CI: PR head is {head_sha[:12]}, which does "
                f"not match requested {expected_sha}. Review the current head and retry."
            )
            comment.create_reaction("confused")
            return False, False
        else:
            pass
    else:
        pass

    pull_head_repository = pull_request.head.repo
    repository_full_name = getattr(repository, "full_name", None)
    head_repo_full_name = (
        getattr(pull_head_repository, "full_name", None)
        if pull_head_repository is not None
        else None
    )
    author_login = pull_request.user.login
    author_permissions = load_permissions(author_login)
    if (
        repository_full_name is not None
        and head_repo_full_name == repository_full_name
        and can_user_approve_commit(repository, author_login, author_permissions)
    ):
        print(
            f"Same-repo PR by {author_login} already has approval permissions; "
            "no commit status needed."
        )
        return True, False
    else:
        pass

    if expected_sha is None and not is_head_seen_before_comment(
        repository, pull_request, head_sha, comment.created_at
    ):
        print(
            f"Not approving {head_sha}: commit was pushed at or after the comment "
            "or after a newer force-push, or has no PR workflow run yet."
        )
        pull_request.create_issue_comment(
            f"No commit was approved for CI: {head_sha[:8]} was pushed at or after "
            "this comment or has no CI run yet. Review the current head and "
            "post the command again (or pass the SHA explicitly: /approve-ci <sha>)."
        )
        comment.create_reaction("confused")
        return False, False
    else:
        pass

    resolved_secbot_logins = (
        parse_allowed_logins(os.getenv("SECBOT_AGENT_LOGINS"))
        if secbot_logins is None
        else secbot_logins
    )
    if resolved_secbot_logins:
        statuses = fetch_commit_statuses_for_sha(repository, head_sha)
        secbot_state = latest_secbot_status_state(statuses, resolved_secbot_logins)
        if (
            secbot_state in TERMINAL_SECBOT_FAILURE_STATES
            and not has_valid_approval_status(statuses)
            and not (force and expected_sha is not None)
        ):
            pull_request.create_issue_comment(
                f"No commit was approved for CI: {SECBOT_CONTEXT} reported "
                f"{secbot_state} on {head_sha[:12]}. Review the security finding and "
                f"comment '/approve-ci {head_sha[:12]} --force' to override."
            )
            comment.create_reaction("confused")
            return False, False
        else:
            pass
    else:
        pass

    description = (
        f"CI approved by {user_login} (override)"[:140]
        if force
        else f"CI approved by {user_login}"[:140]
    )
    repository.get_commit(head_sha).create_status(
        state="success",
        context=APPROVAL_CONTEXT,
        description=description,
    )
    print(f"Recorded {APPROVAL_CONTEXT} on {head_sha} by {user_login}.")
    return True, True


def plan_requested_labels(
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_permissions: dict[str, bool | str],
    requested_targets: frozenset[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]] | None:
    """Validate permissions and target labels before mutating PR state."""
    if not user_permissions.get("can_tag_run_ci_label", False):
        print("Permission denied: can_tag_run_ci_label is false.")
        comment.create_reaction("confused")
        return None
    elif not requested_targets:
        pull_request.create_issue_comment(
            "Specify CI targets, for example /tag-and-rerun-ci tts asr."
        )
        comment.create_reaction("confused")
        return None
    else:
        pass

    labels_by_target = build_labels_by_target()
    unknown_targets = requested_targets - labels_by_target.keys()
    if unknown_targets:
        pull_request.create_issue_comment(
            f"Unknown CI targets: {', '.join(sorted(unknown_targets))}."
        )
        comment.create_reaction("confused")
        return None
    else:
        pass
    requested_labels = frozenset(
        label for target in requested_targets for label in labels_by_target[target]
    )
    current_labels = frozenset(label.name for label in pull_request.get_labels())
    final_labels = labels_after_tagging(current_labels, requested_labels)
    try:
        resolve_ci_plan(final_labels, seed=str(pull_request.number))
    except ValueError as error:
        pull_request.create_issue_comment(str(error))
        comment.create_reaction("confused")
        return None
    return current_labels, requested_labels, final_labels


def apply_requested_labels(
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    current_labels: frozenset[str],
    requested_labels: frozenset[str],
    final_labels: frozenset[str],
    react_on_success: bool = True,
) -> None:
    for label in sorted(current_labels - final_labels):
        pull_request.remove_from_labels(label)
    pull_request.add_to_labels(*sorted(requested_labels))

    if react_on_success:
        comment.create_reaction("+1")
    else:
        pass


def handle_tag_run_ci(
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_permissions: dict[str, bool | str],
    requested_targets: frozenset[str],
    react_on_success: bool = True,
) -> bool:
    """Apply CI stage and model labels."""
    planned = plan_requested_labels(
        pull_request, comment, user_permissions, requested_targets
    )
    if planned is None:
        return False
    else:
        current_labels, requested_labels, final_labels = planned
        apply_requested_labels(
            pull_request,
            comment,
            current_labels,
            requested_labels,
            final_labels,
            react_on_success=react_on_success,
        )
        return True


def run_selection_priority(
    workflow_run: github.WorkflowRun.WorkflowRun,
) -> tuple[int, int, datetime, int]:
    # note (0xtoward): prefer pull_request_target over legacy pull_request on the same SHA so /tag-and-rerun-ci never reruns both into the same concurrency group, and prefer surviving runs over same-second cancelled runs.
    if workflow_run.event == "pull_request_target":
        event_rank = 1
    else:
        event_rank = 0
    if workflow_run.status != "completed":
        tier = 2
    elif workflow_run.conclusion != "cancelled":
        tier = 1
    else:
        tier = 0
    return (event_rank, tier, workflow_run.created_at, workflow_run.id)


def rerun_matching_workflows(
    gh_repo: github.Repository.Repository,
    pr: github.PullRequest.PullRequest,
    full_rerun_workflows: frozenset[str] | None = None,
    only_approval_skipped: bool = False,
    approval_mode: str | None = None,
    secbot_logins: frozenset[str] | None = None,
) -> RerunOutcome:
    head_sha = pr.head.sha
    resolved_approval_mode = parse_approval_mode(
        approval_mode if approval_mode is not None else os.getenv("CI_APPROVAL_MODE")
    )
    resolved_secbot_logins = (
        parse_allowed_logins(os.getenv("SECBOT_AGENT_LOGINS"))
        if secbot_logins is None
        else secbot_logins
    )
    print(f"Checking workflows for commit: {head_sha}")

    runs = list_pull_request_runs(gh_repo, pr, head_sha)
    latest_runs: dict[int, github.WorkflowRun.WorkflowRun] = {}
    for run in sorted(runs, key=run_selection_priority, reverse=True):
        latest_runs.setdefault(run.workflow_id, run)

    rerun_count = 0
    active_workflows: list[str] = []
    rejected_workflows: list[str] = []
    for run in latest_runs.values():
        workflow_name = canonical_workflow_name(run)
        if (
            full_rerun_workflows is not None
            and workflow_name not in full_rerun_workflows
        ):
            continue
        else:
            pass
        if run.status != "completed":
            print(
                f"Skipping latest workflow because it is still {run.status}: "
                f"{workflow_name} (ID: {run.id})"
            )
            active_workflows.append(workflow_name)
            continue
        elif run.conclusion == "action_required":
            print(f"GitHub workflow approval is required: {run.html_url}")
            continue
        elif only_approval_skipped and not is_run_skipped_for_approval(run):
            print(
                f"Skipping latest workflow because it was not waiting for approval: "
                f"{workflow_name} (ID: {run.id})"
            )
            continue
        elif (
            full_rerun_workflows is None
            and not only_approval_skipped
            and run.conclusion not in ("failure", "skipped")
        ):
            print(
                f"Skipping latest workflow with conclusion {run.conclusion}: "
                f"{workflow_name} (ID: {run.id})"
            )
            continue
        else:
            pass

        print(f"Processing {run.conclusion} workflow: {workflow_name} (ID: {run.id})")
        try:
            force_full_rerun = (
                full_rerun_workflows is not None
                or only_approval_skipped
                or run.conclusion == "skipped"
            )
            if (
                not force_full_rerun
                and workflow_name in APPROVAL_GATED_WORKFLOWS
                and not is_same_repo_authorized_pull_request(gh_repo, pr)
            ):
                live_pr = gh_repo.get_pull(pr.number)
                if getattr(live_pr, "state", None) != "open":
                    print(
                        f"Skipping {workflow_name} (ID: {run.id}) because PR #{pr.number} is not open."
                    )
                    continue
                else:
                    pass
                live_head_sha = getattr(getattr(live_pr, "head", None), "sha", None)
                if (
                    not isinstance(live_head_sha, str)
                    or live_head_sha.lower() != head_sha.lower()
                ):
                    print(
                        f"Skipping {workflow_name} (ID: {run.id}) because PR head moved from "
                        f"{head_sha[:12]} to {str(live_head_sha)[:12]}."
                    )
                    continue
                else:
                    pass
                statuses = fetch_commit_statuses_for_sha(gh_repo, head_sha)
                human_commit_approved = has_valid_approval_status(statuses)
                secbot_state = (
                    latest_secbot_status_state(statuses, resolved_secbot_logins)
                    if resolved_approval_mode == "commit"
                    else None
                )
                if not human_commit_approved and (
                    resolved_approval_mode == "pr" or bool(resolved_secbot_logins)
                ):
                    human_pr_approved = has_authorized_approval_label_on_pr(
                        gh_repo, live_pr, head_sha
                    )
                else:
                    human_pr_approved = False
                is_approved, _ = evaluate_approval(
                    approval_mode=resolved_approval_mode,
                    human_pr_approved=human_pr_approved,
                    human_commit_approved=human_commit_approved,
                    bot_commit_approved=(secbot_state == "success"),
                    bot_status_state=secbot_state,
                )
                if not is_approved:
                    force_full_rerun = True
                else:
                    pass
            else:
                pass
            if force_full_rerun:
                print("  Full rerun")
                rerun_started = run.rerun()
            else:
                print("  rerun_failed_jobs")
                rerun_started = run.rerun_failed_jobs()
            if rerun_started:
                rerun_count += 1
            else:
                print(f"GitHub did not accept the rerun of workflow {run.id}.")
                rejected_workflows.append(workflow_name)
        except github.GithubException as error:
            print(f"Failed to rerun workflow {run.id}: {error}")
            rejected_workflows.append(workflow_name)

    return RerunOutcome(
        rerun_count=rerun_count,
        active_workflows=tuple(sorted(set(active_workflows))),
        rejected_workflows=tuple(sorted(set(rejected_workflows))),
    )


def handle_rerun_failed_ci(
    gh_repo: github.Repository.Repository,
    pr: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_perms: dict[str, bool | str],
    react_on_success: bool = True,
    full_rerun_workflows: frozenset[str] | None = None,
    only_approval_skipped: bool = False,
) -> bool:
    """Retry failed jobs, or fully rerun selected completed PR workflows."""
    if not user_perms.get("can_rerun_failed_ci", False):
        print("Permission denied: can_rerun_failed_ci is false.")
        return False
    else:
        pass

    print("Permission granted. Triggering CI workflow reruns.")
    outcome = rerun_matching_workflows(
        gh_repo,
        pr,
        full_rerun_workflows=full_rerun_workflows,
        only_approval_skipped=only_approval_skipped,
    )
    if outcome.rerun_count > 0:
        print(f"Triggered rerun for {outcome.rerun_count} workflows.")
        if react_on_success:
            comment.create_reaction("+1")
        else:
            pass
    else:
        print("No eligible completed workflows were rerun.")
    return outcome.rerun_count > 0


def handle_approve_ci(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
    user_permissions: dict[str, bool | str] | None,
    expected_sha: str | None = None,
    force: bool = False,
) -> bool:
    """Approve the PR head commit and rerun gated workflows waiting on approval."""
    ok, _ = approve_pull_request_head(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login=user_login,
        actor_login=actor_login,
        comment_action=comment_action,
        user_permissions=user_permissions,
        expected_sha=expected_sha,
        force=force,
    )
    if not ok:
        return False
    else:
        pass

    labels = frozenset(label.name for label in pull_request.get_labels())
    workflows_to_rerun = select_workflows(labels) or GATED_WORKFLOWS
    outcome = rerun_matching_workflows(
        repository,
        pull_request,
        full_rerun_workflows=workflows_to_rerun,
        only_approval_skipped=True,
    )
    if outcome.active_workflows or outcome.rejected_workflows:
        details: list[str] = []
        if outcome.active_workflows:
            details.append(f"still running: {', '.join(outcome.active_workflows)}")
        else:
            pass
        if outcome.rejected_workflows:
            details.append(
                f"rerun not accepted: {', '.join(outcome.rejected_workflows)}"
            )
        else:
            pass
        pull_request.create_issue_comment(
            f"Recorded {APPROVAL_CONTEXT} for {pull_request.head.sha[:8]}, "
            f"but could not rerun all workflows ({'; '.join(details)}). "
            "Comment /approve-ci again once active runs finish if tests were skipped."
        )
        comment.create_reaction("confused")
    else:
        comment.create_reaction("+1")
    return True


def main() -> None:
    token = get_env_var("GITHUB_TOKEN")
    repo_name = get_env_var("REPO_FULL_NAME")
    pr_number = int(get_env_var("PR_NUMBER"))
    comment_id = int(get_env_var("COMMENT_ID"))
    comment_body = get_env_var("COMMENT_BODY").strip()
    user_login = get_env_var("USER_LOGIN")
    actor_login = os.getenv("ACTOR_LOGIN") or user_login
    comment_action = os.getenv("COMMENT_ACTION") or "created"

    user_perms = load_permissions(user_login)

    auth = Auth.Token(token)
    github_client = Github(auth=auth)

    repo = github_client.get_repo(repo_name)
    pr = repo.get_pull(pr_number)
    comment = repo.get_issue(pr_number).get_comment(comment_id)

    command, *label_arguments = comment_body.split("\n")[0].split()

    if command == "/approve-ci":
        try:
            expected_sha, force = parse_approve_ci_arguments(label_arguments)
        except ValueError as error:
            pr.create_issue_comment(str(error))
            comment.create_reaction("confused")
            return
        handle_approve_ci(
            repository=repo,
            pull_request=pr,
            comment=comment,
            user_login=user_login,
            actor_login=actor_login,
            comment_action=comment_action,
            user_permissions=user_perms,
            expected_sha=expected_sha,
            force=force,
        )
        return
    else:
        pass

    # PR authors can always rerun failed CI on their own PRs, even if they are
    # not listed in CI_PERMISSIONS.json.
    if pr.user.login == user_login:
        if user_perms is None:
            print(
                f"User {user_login} is the PR author (not in CI_PERMISSIONS.json). "
                "Granting CI rerun permissions."
            )
            user_perms = {}
        else:
            print(
                f"User {user_login} is the PR author and has existing CI permissions."
            )
        user_perms["can_rerun_failed_ci"] = True
    else:
        pass

    if not user_perms:
        print(f"User {user_login} does not have any configured permissions. Exiting.")
        return
    else:
        pass

    if command == "/tag-run-ci-label":
        handle_tag_run_ci(
            pr,
            comment,
            user_perms,
            frozenset(label_arguments),
        )

    elif command == "/rerun-failed-ci":
        handle_rerun_failed_ci(repo, pr, comment, user_perms)

    elif command == "/tag-and-rerun-ci":
        if not user_perms.get("can_rerun_failed_ci", False):
            print("Permission denied: can_rerun_failed_ci is false.")
            comment.create_reaction("confused")
            return
        else:
            pass
        planned = plan_requested_labels(
            pr,
            comment,
            user_perms,
            frozenset(label_arguments),
        )
        if planned is None:
            return
        else:
            pass
        approval_ok, _ = approve_pull_request_head(
            repository=repo,
            pull_request=pr,
            comment=comment,
            user_login=user_login,
            actor_login=actor_login,
            comment_action=comment_action,
            user_permissions=user_perms,
        )
        if not approval_ok:
            return
        else:
            pass
        current_labels, requested_labels, final_labels = planned
        apply_requested_labels(
            pr,
            comment,
            current_labels,
            requested_labels,
            final_labels,
            react_on_success=False,
        )
        time.sleep(5)
        pr.update()
        labels = frozenset(label.name for label in pr.get_labels())
        workflows_to_rerun = select_workflows(labels)
        if not workflows_to_rerun:
            comment.create_reaction("+1")
            return
        else:
            pass
        rerun = handle_rerun_failed_ci(
            repo,
            pr,
            comment,
            user_perms,
            react_on_success=False,
            full_rerun_workflows=workflows_to_rerun,
        )
        if rerun:
            comment.create_reaction("+1")
        else:
            comment.create_reaction("confused")
            pr.create_issue_comment(
                "Labels updated, but no workflow rerun was accepted. "
                "Active workflows are left running; retry after they finish. "
                "If GitHub requires workflow approval, approve it first. "
                "If no PR run exists for this commit, push a commit to create one."
            )

    else:
        print(f"Unknown or ignored command: {command}")


if __name__ == "__main__":
    main()
