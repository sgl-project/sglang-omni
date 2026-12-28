# SPDX-License-Identifier: Apache-2.0
"""Handle PR slash commands for CI labels, PR approval, and workflow reruns."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime

import github
from github import Auth, Github
from pr_ci_approval import (
    APPROVAL_CONTEXT,
    APPROVAL_LABEL,
    ENFORCE_CI_SECURITY_STEP_NAME,
    PULL_REQUEST_EVENTS,
    SKIP_UNAPPROVED_STEP_NAME,
    STRICT_APPROVAL_MODE,
    build_force_override_context,
    check_login_can_approve,
    fetch_commit_statuses,
    has_authorized_approval_label,
    has_force_override,
    is_full_commit_sha,
    parse_approval_mode,
)
from resolve_ci_labels import (
    GATED_WORKFLOWS,
    OMNI_CI_WORKFLOW,
    RUN_LINT_ONLY_LABEL,
    build_labels_by_target,
    is_lint_only_selection,
    labels_after_tagging,
    resolve_ci_plan,
    select_workflows,
)

PERMISSIONS_FILE_PATH = ".github/CI_PERMISSIONS.json"
MIN_SHA_PREFIX_LENGTH = 7
SHA_PREFIX_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")
MAC_CI_WORKFLOW_PATH = ".github/workflows/mac-ci.yaml"
VOXT_NIGHTLY_WORKFLOW_PATH = ".github/workflows/voxt-nightly.yaml"
MANAGED_WORKFLOW_NAMES_BY_PATH = {
    ".github/workflows/omni-ci.yaml": "Omni CI",
    ".github/workflows/omni-cpu-ci.yaml": "CPU CI",
    ".github/workflows/omni-xpu-ci.yaml": "XPU CI",
    ".github/workflows/omni-npu-ci.yaml": "NPU CI",
    MAC_CI_WORKFLOW_PATH: "Mac CI",
    ".github/workflows/mac-metal-ci.yaml": "Mac Metal CI",
}
MANAGED_RUN_TITLE_PATTERN = re.compile(
    r"\(PR #(?P<pull_number>\d+) @ (?P<head_sha>[0-9a-f]{40})\)$", re.IGNORECASE
)
DOCS_CHECK_WORKFLOW_FILE = "docs-check.yaml"
DOCS_PREVIEW_WORKFLOW_FILE = "docs-preview.yaml"
DOCS_HTML_ARTIFACT_NAME = "docs-html"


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
    rejection_reasons: tuple[str, ...] = ()


def legacy_rerun_rejection_reason(
    workflow_path: str | None, event_name: str | None
) -> str | None:
    if (
        workflow_path == VOXT_NIGHTLY_WORKFLOW_PATH
        and event_name in PULL_REQUEST_EVENTS
    ):
        return (
            "Voxt Nightly: legacy pull_request runs cannot be rerun after the Mac CI "
            "migration; trigger a new Mac CI pull_request_target run instead"
        )
    elif workflow_path == MAC_CI_WORKFLOW_PATH and event_name != "pull_request_target":
        return (
            "Mac CI: no eligible pull_request_target run exists for this head "
            "(legacy pull_request runs cannot be rerun); push a commit or reopen the "
            "PR to create one"
        )
    else:
        return None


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
            if step.name in {
                SKIP_UNAPPROVED_STEP_NAME,
                ENFORCE_CI_SECURITY_STEP_NAME,
            } and step.conclusion in {
                "success",
                "failure",
            }:
                return True
            else:
                pass
    return False


def parse_approve_ci_arguments(arguments: list[str]) -> tuple[str | None, bool]:
    """Parse optional commit SHA prefix and --force flag for /approve-ci."""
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
            raise ValueError("Usage: /approve-ci [sha] [--force] (unknown option).")
        elif expected_sha is not None:
            raise ValueError(
                "Usage: /approve-ci [sha] [--force] (pass at most one commit SHA prefix)."
            )
        else:
            expected_sha = argument
    if force and expected_sha is None:
        raise ValueError(
            "Usage: /approve-ci <full-40-char-sha> --force (--force requires the full 40-character commit SHA)."
        )
    elif force and not is_full_commit_sha(expected_sha or ""):
        raise ValueError(
            "Usage: /approve-ci <full-40-char-sha> --force (--force requires the full 40-character commit SHA)."
        )
    else:
        return expected_sha, force


def load_comment_body() -> str:
    """Read comment text from COMMENT_BODY or GITHUB_EVENT_PATH without logging untrusted input."""
    env_body = os.getenv("COMMENT_BODY")
    if env_body:
        return env_body.strip()
    else:
        event_path = os.getenv("GITHUB_EVENT_PATH", "").strip()
        if event_path and os.path.exists(event_path):
            with open(event_path, encoding="utf-8") as event_file:
                payload = json.load(event_file)
            body = str((payload.get("comment") or {}).get("body") or "").strip()
            if body:
                return body
            else:
                pass
        else:
            pass
    print(
        "Error: Environment variable COMMENT_BODY not set and event payload missing comment body."
    )
    sys.exit(1)


def write_step_output(key: str, value: str) -> None:
    output_path = os.getenv("GITHUB_OUTPUT", "").strip()
    if output_path:
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write(f"{key}={value}\n")
    else:
        pass


def validate_command_comment(
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
) -> bool:
    """Verify a CI command is a new comment from its author."""
    if comment_action != "created":
        print("Refusing command on an edited comment.")
        pull_request.create_issue_comment(
            "CI commands require a new comment, not an edited comment."
        )
        comment.create_reaction("confused")
        return False
    elif actor_login != user_login:
        print(
            f"Refusing command: actor '{actor_login}' does not match "
            f"comment author '{user_login}'."
        )
        comment.create_reaction("confused")
        return False
    else:
        return True


def validate_approval_comment(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
) -> bool:
    """Verify an approval command came from an authorized approver on a new comment."""
    if not validate_command_comment(
        pull_request,
        comment,
        user_login,
        actor_login,
        comment_action,
    ):
        return False
    else:
        pass
    token = get_env_var("GITHUB_TOKEN")
    if not check_login_can_approve(token, repository.full_name, user_login):
        print(f"Permission denied: {user_login} cannot approve CI.")
        pull_request.create_issue_comment(
            f"PR was not approved for CI: {user_login} lacks write access "
            f"and can_approve_ci in {PERMISSIONS_FILE_PATH}."
        )
        comment.create_reaction("confused")
        return False
    else:
        return True


def approve_pull_request_ci(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
    expected_sha: str | None = None,
    force: bool = False,
) -> bool:
    """Verify the approving comment, then authorize this PR and its future commits."""
    token = get_env_var("GITHUB_TOKEN")
    if not validate_approval_comment(
        repository,
        pull_request,
        comment,
        user_login,
        actor_login,
        comment_action,
    ):
        return False
    else:
        pass

    head_sha = pull_request.head.sha
    if expected_sha is not None:
        normalized_expected_sha = expected_sha.lower()
        if force and not is_full_commit_sha(normalized_expected_sha):
            pull_request.create_issue_comment(
                "PR was not force-approved for CI: --force requires the full 40-character commit SHA."
            )
            comment.create_reaction("confused")
            return False
        elif SHA_PREFIX_PATTERN.fullmatch(normalized_expected_sha) is None:
            pull_request.create_issue_comment(
                f"PR was not approved for CI: expected a hex SHA prefix of at least "
                f"{MIN_SHA_PREFIX_LENGTH} characters, got {expected_sha!r}."
            )
            comment.create_reaction("confused")
            return False
        elif not head_sha.lower().startswith(normalized_expected_sha):
            pull_request.create_issue_comment(
                f"PR was not approved for CI: PR head is {head_sha[:12]}, which does "
                f"not match requested {expected_sha}. Review the current head and retry."
            )
            comment.create_reaction("confused")
            return False
        else:
            pass
    else:
        pass

    pull_head_repository = pull_request.head.repo
    repository_full_name = repository.full_name
    head_repo_full_name = (
        pull_head_repository.full_name if pull_head_repository is not None else None
    )
    author_login = pull_request.user.login
    is_same_repo_authorized = (
        head_repo_full_name == repository_full_name
        and check_login_can_approve(token, repository.full_name, author_login)
    )
    if is_same_repo_authorized and not force:
        print(
            f"Same-repo PR by {author_login} already has approval permissions; "
            "no approval label needed."
        )
        return True
    else:
        pass

    base_sha = getattr(getattr(pull_request, "base", None), "sha", "") or ""
    if force and not is_full_commit_sha(base_sha):
        pull_request.create_issue_comment(
            "PR was not force-approved for CI: missing valid PR base SHA to bind the override."
        )
        comment.create_reaction("confused")
        return False
    else:
        pass

    label_added = False
    if not is_same_repo_authorized:
        if APPROVAL_LABEL in {label.name for label in pull_request.get_labels()}:
            if not has_authorized_approval_label(
                token, repository.full_name, pull_request.number, head_sha
            ):
                # note (fengxiaohu): replacing an unauthorized label records the trusted command actor.
                pull_request.remove_from_labels(APPROVAL_LABEL)
            else:
                pass
        else:
            pass
        if APPROVAL_LABEL not in {label.name for label in pull_request.get_labels()}:
            try:
                repository.get_label(APPROVAL_LABEL)
            except github.GithubException as error:
                if error.status != 404:
                    raise
                else:
                    try:
                        repository.create_label(
                            name=APPROVAL_LABEL,
                            color="0e8a16",
                            description="Maintainer CI approval for this PR and future commits",
                        )
                    except github.GithubException as create_error:
                        if create_error.status != 422:
                            raise
                        else:
                            # note (fengxiaohu): another approval command may have created the label.
                            repository.get_label(APPROVAL_LABEL)
            pull_request.add_to_labels(APPROVAL_LABEL)
            label_added = True
        else:
            pass
    else:
        pass

    # note (0xtoward): only explicit /approve-ci <full-sha> --force posts a 4-tuple-bound override status, and comment-id tagging prevents re-running an old comment workflow from issuing a second override after a base change.
    if force:
        statuses = fetch_commit_statuses(token, repository.full_name, head_sha)
        target_context = build_force_override_context(pull_request.number, base_sha)
        comment_id = getattr(comment, "id", None)
        comment_marker = f"[c:{comment_id}]" if comment_id is not None else ""
        pr_context_prefix = f"{APPROVAL_CONTEXT}/pr-{pull_request.number}/"
        if comment_marker:
            reused_on_other_base = any(
                str(item.get("context") or "").startswith(pr_context_prefix)
                and str(item.get("context") or "") != target_context
                and comment_marker in str(item.get("description") or "")
                for item in statuses
            )
            if reused_on_other_base:
                print(
                    f"Refusing to reuse force-override comment {comment_id} across a changed PR base."
                )
                comment.create_reaction("confused")
                return False
            else:
                pass
        else:
            pass
        already_overridden = has_force_override(
            token,
            repository.full_name,
            pull_request.number,
            base_sha,
            head_sha,
            statuses=statuses,
        )
        if not already_overridden:
            suffix = f" {comment_marker}" if comment_marker else ""
            description = f"CI force-approved by {user_login}{suffix}"[:140]
            repository.get_commit(head_sha).create_status(
                state="success",
                context=target_context,
                description=description,
            )
        else:
            pass
    else:
        pass

    if label_added:
        print(
            f"Approved PR #{pull_request.number} and future commits for CI by {user_login}."
        )
    else:
        pass
    return True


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


def has_secbot_gate_job(workflow_run: github.WorkflowRun.WorkflowRun) -> bool:
    return any(
        (getattr(job, "name", "") or "").startswith("secbot-gate")
        for job in workflow_run.jobs()
    )


def rerun_matching_workflows(
    gh_repo: github.Repository.Repository,
    pr: github.PullRequest.PullRequest,
    full_rerun_workflows: frozenset[str] | None = None,
    only_approval_skipped: bool = False,
    allow_lint_only_omni_rerun: bool = False,
) -> RerunOutcome:
    head_sha = pr.head.sha
    live_pull_request = gh_repo.get_pull(pr.number)
    if live_pull_request.head.sha != head_sha:
        print(f"PR #{pr.number} head changed; refusing to rerun stale workflows.")
        return RerunOutcome(rerun_count=0, active_workflows=(), rejected_workflows=())
    else:
        pass
    print(f"Checking workflows for commit: {head_sha}")
    runs = list_pull_request_runs(gh_repo, pr, head_sha)
    requires_approval = any(
        normalize_workflow_path(run.path) in MANAGED_WORKFLOW_NAMES_BY_PATH
        for run in runs
    )
    if allow_lint_only_omni_rerun:
        live_labels = frozenset(label.name for label in live_pull_request.get_labels())
        is_lint_only_omni_rerun = is_lint_only_selection(live_labels)
    else:
        is_lint_only_omni_rerun = False
    head_repository = live_pull_request.head.repo
    same_repo_approved = (
        head_repository is not None
        and head_repository.full_name == gh_repo.full_name
        and check_login_can_approve(
            get_env_var("GITHUB_TOKEN"), gh_repo.full_name, live_pull_request.user.login
        )
    )
    token = get_env_var("GITHUB_TOKEN")
    if not requires_approval or same_repo_approved:
        pr_approved = True
    else:
        # note (0xtoward): managed reruns always execute a full workflow rerun, so synchronous secbot-gate still gates self-hosted jobs on commit mode.
        pr_approved = has_authorized_approval_label(
            token, gh_repo.full_name, pr.number, head_sha
        )
    latest_runs: dict[int, github.WorkflowRun.WorkflowRun] = {}
    for run in sorted(runs, key=run_selection_priority, reverse=True):
        latest_runs.setdefault(run.workflow_id, run)

    rerun_count = 0
    active_workflows: list[str] = []
    rejected_workflows: list[str] = []
    rejection_reasons: list[str] = []
    for run in latest_runs.values():
        workflow_path = normalize_workflow_path(getattr(run, "path", None))
        workflow_name = canonical_workflow_name(run)
        workflow_requires_approval = workflow_path in MANAGED_WORKFLOW_NAMES_BY_PATH
        lint_only_omni_rerun = (
            is_lint_only_omni_rerun
            and workflow_requires_approval
            and workflow_name == OMNI_CI_WORKFLOW
        )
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
        elif (
            only_approval_skipped
            and run.conclusion != "cancelled"
            and not is_run_skipped_for_approval(run)
        ):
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

        legacy_reason = legacy_rerun_rejection_reason(workflow_path, run.event)
        if legacy_reason is not None:
            print(f"Refusing legacy rerun for PR #{pr.number}: {legacy_reason}")
            rejected_workflows.append(workflow_name)
            rejection_reasons.append(legacy_reason)
            continue
        else:
            pass

        if workflow_requires_approval and not pr_approved and not lint_only_omni_rerun:
            print(
                f"PR #{pr.number} lacks authorized {APPROVAL_LABEL}; refusing CI rerun."
            )
            rejected_workflows.append(workflow_name)
            continue
        elif (
            workflow_requires_approval
            and not same_repo_approved
            and parse_approval_mode(os.environ.get("CI_APPROVAL_MODE"))
            == STRICT_APPROVAL_MODE
            and not has_secbot_gate_job(run)
        ):
            pre_gate_reason = (
                f"{workflow_name}: workflow run predates secbot-gate; "
                "push a new commit or re-apply label to trigger a gated run"
            )
            print(f"Refusing pre-gate rerun for PR #{pr.number}: {pre_gate_reason}")
            rejected_workflows.append(workflow_name)
            rejection_reasons.append(pre_gate_reason)
            continue
        else:
            pass

        print(f"Processing {run.conclusion} workflow: {workflow_name} (ID: {run.id})")
        try:
            if (
                workflow_requires_approval
                or full_rerun_workflows is not None
                or only_approval_skipped
                or run.conclusion == "skipped"
            ):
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
        rejection_reasons=tuple(dict.fromkeys(rejection_reasons)),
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
            if outcome.rejection_reasons:
                comment.create_reaction("confused")
                pr.create_issue_comment(
                    "Triggered rerun for eligible workflows, but could not rerun others: "
                    + "; ".join(outcome.rejection_reasons)
                    + "."
                )
            else:
                comment.create_reaction("+1")
        else:
            pass
    else:
        if outcome.rejection_reasons:
            for reason in outcome.rejection_reasons:
                print(f"Refused workflow rerun: {reason}")
            if react_on_success:
                comment.create_reaction("confused")
                pr.create_issue_comment(
                    "Could not rerun eligible workflows: "
                    + "; ".join(outcome.rejection_reasons)
                    + "."
                )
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
    expected_sha: str | None = None,
    force: bool = False,
) -> bool:
    """Approve this PR and future commits, then rerun workflows waiting on approval."""
    ok = approve_pull_request_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login=user_login,
        actor_login=actor_login,
        comment_action=comment_action,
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
        if outcome.rejection_reasons:
            explained = {
                reason.split(":", 1)[0] for reason in outcome.rejection_reasons
            }
            unexplained = [
                name
                for name in outcome.rejected_workflows
                if not any(
                    name == prefix or name.startswith(f"{prefix} ")
                    for prefix in explained
                )
            ]
            if unexplained:
                details.append(f"rerun not accepted: {', '.join(unexplained)}")
            else:
                pass
            details.extend(outcome.rejection_reasons)
        elif outcome.rejected_workflows:
            details.append(
                f"rerun not accepted: {', '.join(outcome.rejected_workflows)}"
            )
        else:
            pass
        pull_request.create_issue_comment(
            f"Approved PR #{pull_request.number} and future commits for CI, "
            f"but could not rerun all workflows ({'; '.join(details)}). "
            "PR approval is recorded; use /rerun-failed-ci once active runs finish if tests were skipped."
        )
        comment.create_reaction("confused")
    else:
        comment.create_reaction("+1")
    return True


def find_docs_build_run(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
) -> github.WorkflowRun.WorkflowRun | None:
    """Return the newest successful Docs Check run of the PR head that uploaded a preview build."""
    workflow = repository.get_workflow(DOCS_CHECK_WORKFLOW_FILE)
    for run in workflow.get_runs(
        head_sha=pull_request.head.sha, event="pull_request", status="success"
    ):
        # Docs Check uploads docs-html only when the pull request changes docs/.
        if any(
            artifact.name == DOCS_HTML_ARTIFACT_NAME and not artifact.expired
            for artifact in run.get_artifacts()
        ):
            return run
        else:
            pass
    return None


def handle_preview_docs(
    repository: github.Repository.Repository,
    pull_request: github.PullRequest.PullRequest,
    comment: github.IssueComment.IssueComment,
    user_login: str,
    actor_login: str,
    comment_action: str,
) -> bool:
    """Deploy the Docs Preview of this PR's current head after checking the commenter's permission."""
    token = get_env_var("GITHUB_TOKEN")
    if comment_action != "created":
        print("Refusing /preview-docs on an edited comment.")
        pull_request.create_issue_comment(
            "/preview-docs requires a new comment, not an edited comment."
        )
        comment.create_reaction("confused")
        return False
    elif actor_login != user_login:
        print(
            f"Refusing /preview-docs: actor '{actor_login}' does not match "
            f"comment author '{user_login}'."
        )
        comment.create_reaction("confused")
        return False
    elif not check_login_can_approve(token, repository.full_name, user_login):
        print(f"Permission denied: {user_login} cannot deploy a docs preview.")
        pull_request.create_issue_comment(
            f"Docs preview was not deployed: {user_login} lacks write access "
            f"and can_approve_ci in {PERMISSIONS_FILE_PATH}."
        )
        comment.create_reaction("confused")
        return False
    elif pull_request.state != "open":
        pull_request.create_issue_comment(
            "Docs preview was not deployed: the pull request is not open."
        )
        comment.create_reaction("confused")
        return False
    else:
        pass

    head_sha = pull_request.head.sha
    run = find_docs_build_run(repository, pull_request)
    if run is None:
        pull_request.create_issue_comment(
            f"Docs preview was not deployed: no successful Docs Check build with a "
            f"documentation change exists for the current head {head_sha[:12]}. "
            "Approve the fork workflow run if GitHub asks for it, wait for Docs Check "
            "to finish, and run /preview-docs again. A pull request that leaves "
            "docs/ unchanged has no preview."
        )
        comment.create_reaction("confused")
        return False
    else:
        pass

    dispatched = repository.get_workflow(DOCS_PREVIEW_WORKFLOW_FILE).create_dispatch(
        repository.default_branch, {"pr_number": str(pull_request.number)}
    )
    if not dispatched:
        print(
            f"GitHub did not accept the Docs Preview dispatch for #{pull_request.number}."
        )
        pull_request.create_issue_comment(
            "Docs preview was not deployed: GitHub did not accept the workflow dispatch."
        )
        comment.create_reaction("confused")
        return False
    else:
        print(
            f"Dispatched Docs Preview for PR #{pull_request.number} at {head_sha[:12]} "
            f"(Docs Check run {run.id}) by {user_login}."
        )
        comment.create_reaction("+1")
        return True


def main() -> None:
    token = get_env_var("GITHUB_TOKEN")
    repo_name = get_env_var("REPO_FULL_NAME")
    pr_number = int(get_env_var("PR_NUMBER"))
    comment_id = int(get_env_var("COMMENT_ID"))
    comment_body = load_comment_body()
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

    if command == "/preview-docs":
        handle_preview_docs(
            repository=repo,
            pull_request=pr,
            comment=comment,
            user_login=user_login,
            actor_login=actor_login,
            comment_action=comment_action,
        )
        return
    else:
        pass

    if command == "/approve-ci":
        if comment_action != "created":
            print("Refusing PR approval on an edited comment.")
            comment.create_reaction("confused")
            return
        elif actor_login != user_login or not check_login_can_approve(
            token, repo.full_name, user_login
        ):
            print(f"Permission denied: {user_login} cannot approve CI.")
            comment.create_reaction("confused")
            return
        else:
            pass
        try:
            expected_sha, force = parse_approve_ci_arguments(label_arguments)
        except ValueError as error:
            pr.create_issue_comment(str(error))
            comment.create_reaction("confused")
            return
        approved_ok = handle_approve_ci(
            repository=repo,
            pull_request=pr,
            comment=comment,
            user_login=user_login,
            actor_login=actor_login,
            comment_action=comment_action,
            expected_sha=expected_sha,
            force=force,
        )
        if approved_ok:
            write_step_output("refresh_suggestion", "true")
        else:
            pass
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
        if handle_tag_run_ci(
            pr,
            comment,
            user_perms,
            frozenset(label_arguments),
        ):
            write_step_output("refresh_suggestion", "true")
        else:
            pass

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
        current_labels, requested_labels, final_labels = planned
        is_lint_only_request = requested_labels == frozenset({RUN_LINT_ONLY_LABEL})
        if is_lint_only_request:
            if not validate_command_comment(
                pr,
                comment,
                user_login,
                actor_login,
                comment_action,
            ):
                return
            else:
                pass
        else:
            approval_ok = approve_pull_request_ci(
                repository=repo,
                pull_request=pr,
                comment=comment,
                user_login=user_login,
                actor_login=actor_login,
                comment_action=comment_action,
            )
            if not approval_ok:
                return
            else:
                pass
        apply_requested_labels(
            pr,
            comment,
            current_labels,
            requested_labels,
            final_labels,
            react_on_success=False,
        )
        write_step_output("refresh_suggestion", "true")
        time.sleep(5)
        pr.update()
        labels = frozenset(label.name for label in pr.get_labels())
        if is_lint_only_request:
            if is_lint_only_selection(labels):
                workflows_to_rerun = frozenset({OMNI_CI_WORKFLOW})
            else:
                comment.create_reaction("+1")
                pr.create_issue_comment(
                    "Applied lint-only selection. Existing hardware targets are not authorized or rerun by a lint-only request; use /approve-ci or /tag-and-rerun-ci with a hardware target to run them."
                )
                return
        else:
            workflows_to_rerun = select_workflows(labels)
        if not workflows_to_rerun:
            comment.create_reaction("+1")
            return
        else:
            pass
        outcome = rerun_matching_workflows(
            repo,
            pr,
            full_rerun_workflows=workflows_to_rerun,
            allow_lint_only_omni_rerun=is_lint_only_request,
        )
        if outcome.rerun_count > 0:
            if outcome.rejection_reasons:
                comment.create_reaction("confused")
                pr.create_issue_comment(
                    "Labels updated and eligible workflows rerun, but other workflows could not be rerun: "
                    + "; ".join(outcome.rejection_reasons)
                    + "."
                )
            else:
                comment.create_reaction("+1")
        elif outcome.rejection_reasons:
            comment.create_reaction("confused")
            pr.create_issue_comment(
                "Labels updated, but no workflow rerun was accepted ("
                + "; ".join(outcome.rejection_reasons)
                + ")."
            )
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
