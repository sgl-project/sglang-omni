# SPDX-License-Identifier: Apache-2.0
"""Keep one pull request comment with the CI targets and approval needed to test it."""

from __future__ import annotations

import json
import os
import subprocess

from pr_ci_approval import (
    APPROVAL_LABEL,
    can_auto_approve_source,
    check_login_can_approve,
    has_authorized_approval_label,
)
from resolve_ci_labels import (
    MODEL_DIRECTORY_ROOT,
    RUN_LINT_ONLY_LABEL,
    StageSuggestion,
    resolve_ci_plan,
    select_workflows,
    suggest_shared_code_targets,
    suggest_stage_targets,
)

COMMENT_MARKER = "<!-- ci-stage-suggestion -->"
DOCS_PREVIEW_MARKER = "<!-- docs-preview -->"
DOCS_PATH_PREFIX = "docs/"
APPROVAL_GATED_WORKFLOWS = frozenset(
    {"Omni CI", "CPU CI", "XPU CI", "Mac CI", "Mac Metal CI"}
)
MLX_PATH_PREFIX = "sglang_omni_mlx/"
VOXT_PATH_PREFIX = "Voxt/"
MAC_CI_WORKFLOW_PATH = ".github/workflows/mac-ci.yaml"
MAC_METAL_CI_WORKFLOW_PATH = ".github/workflows/mac-metal-ci.yaml"
VOXT_WORKFLOW_PREFIX = ".github/workflows/voxt"


def call_github(arguments: list[str]) -> str:
    return subprocess.run(
        ["gh", "api", *arguments], check=True, capture_output=True, text=True
    ).stdout


def is_mlx_only_path(path: str) -> bool:
    return (
        path.startswith(MLX_PATH_PREFIX)
        or path.startswith(VOXT_PATH_PREFIX)
        or path == MAC_CI_WORKFLOW_PATH
        or (path.startswith(VOXT_WORKFLOW_PREFIX) and path.endswith(".yaml"))
    )


def build_comment_body(
    suggestions: list[StageSuggestion],
    shared_code_targets: list[str],
    needs_ci_approval: bool = False,
    has_selected_approval_workflow: bool = False,
    has_unauthorized_approval_label: bool = False,
    missing_target_command: str | None = None,
    has_ci_approval: bool = False,
    label_conflict_error: str | None = None,
    docs_preview_hint: bool = False,
) -> str:
    lines = [COMMENT_MARKER]
    command_suggestions = [
        suggestion for suggestion in suggestions if suggestion.is_in_command
    ]
    if command_suggestions:
        command_targets = dict.fromkeys(
            target
            for suggestion in command_suggestions
            for target in suggestion.targets
        )
        lines += [
            "This pull request changes model code. A maintainer can test it on GPU with:",
            "",
            f"`/tag-and-rerun-ci {' '.join(command_targets)}`",
            "",
            *(
                f"- `{' '.join(suggestion.targets)}` tests `{MODEL_DIRECTORY_ROOT}{suggestion.model_directory}/`"
                for suggestion in command_suggestions
            ),
            "",
        ]
    else:
        pass
    lines += [
        f"Note: a stage runs only one model per run, and this pull request changes several models of one stage: {', '.join(f'`{model_directory}`' for model_directory in suggestion.stage_model_directories)}. `/tag-and-rerun-ci {' '.join(suggestion.targets)}` runs that stage on `{suggestion.model_directory}`."
        for suggestion in suggestions
        if not suggestion.is_in_command
    ]
    if shared_code_targets:
        quoted_targets = [f"`{target}`" for target in shared_code_targets]
        lines.append(
            f"This pull request changes code that every model shares. A maintainer can test it on GPU with `/tag-and-rerun-ci` followed by {', '.join(quoted_targets[:-1])} or {quoted_targets[-1]}, whichever it can affect. Each runs that stage on one of its models."
        )
    else:
        pass
    if needs_ci_approval:
        if len(lines) > 1 and lines[-1] != "":
            lines.append("")
        else:
            pass
        if len(lines) > 1:
            if has_selected_approval_workflow:
                lines.append(
                    f"This pull request also needs `{APPROVAL_LABEL}`. A maintainer can run `/approve-ci` for the currently selected CI labels, or use `/tag-and-rerun-ci` above to select another stage and approve it together."
                )
            else:
                lines.append(
                    f"This pull request also needs `{APPROVAL_LABEL}`; `/tag-and-rerun-ci` adds it automatically, or a maintainer can run `/approve-ci` after adding labels manually."
                )
        elif has_unauthorized_approval_label:
            lines.append(
                f"Self-hosted CI targets are selected, but the current `{APPROVAL_LABEL}` label is not from an authorized approver. A maintainer can run `/approve-ci` to authorize this pull request and its future commits."
            )
        else:
            lines.append(
                f"Self-hosted CI targets are selected, but this pull request still needs `{APPROVAL_LABEL}`. A maintainer can run `/approve-ci` once to authorize this pull request and its future commits."
            )
    else:
        pass
    if missing_target_command is not None:
        if len(lines) > 1 and lines[-1] != "":
            lines.append("")
        else:
            pass
        if has_ci_approval:
            lines.append(
                f"CI approval is in place, but no CI target label is selected yet. A maintainer can run `{missing_target_command}`, or add `{RUN_LINT_ONLY_LABEL}` manually if no self-hosted test is needed."
            )
        else:
            lines.append(
                f"No CI target label is selected yet. A maintainer can run `{missing_target_command}`, or add `{RUN_LINT_ONLY_LABEL}` manually if no self-hosted test is needed."
            )
    else:
        pass
    if label_conflict_error is not None:
        if len(lines) > 1 and lines[-1] != "":
            lines.append("")
        else:
            pass
        lines.append(f"CI labels conflict: {label_conflict_error}")
    else:
        pass
    if len(lines) == 1:
        lines.append(
            "All set. The code this pull request changes needs no further CI targets."
        )
    else:
        pass
    if docs_preview_hint:
        lines += [
            "",
            "This pull request changes `docs/` and has no rendered preview yet. A maintainer can run `/preview-docs` to deploy the pages with a side-by-side diff of each changed page.",
        ]
    else:
        pass
    return "\n".join(lines).rstrip()


def update_stage_suggestion(repository: str, pull_request_number: int) -> None:
    """Create the comment when there is something to run or approve, and rewrite it only when its text changes."""
    pull_request = json.loads(
        call_github([f"repos/{repository}/pulls/{pull_request_number}"])
    )
    if pull_request["draft"] or pull_request.get("state") != "open":
        return
    else:
        pass
    changed_paths = call_github(
        [
            "--paginate",
            f"repos/{repository}/pulls/{pull_request_number}/files",
            "--jq",
            ".[] | .filename, (.previous_filename // empty)",
        ]
    ).splitlines()
    comments = [
        json.loads(line)
        for line in call_github(
            [
                "--paginate",
                f"repos/{repository}/issues/{pull_request_number}/comments",
                "--jq",
                ".[] | {id, body, user_type: .user.type} | @json",
            ]
        ).splitlines()
    ]
    labels = frozenset(label["name"] for label in pull_request["labels"])
    head = pull_request.get("head")
    head_sha = (
        head.get("sha")
        if isinstance(head, dict) and isinstance(head.get("sha"), str)
        else ""
    )
    head_repository = head.get("repo") if isinstance(head, dict) else None
    head_repository_full_name = (
        head_repository.get("full_name")
        if isinstance(head_repository, dict)
        and isinstance(head_repository.get("full_name"), str)
        else None
    )
    user = pull_request.get("user")
    author_login = (
        user.get("login")
        if isinstance(user, dict) and isinstance(user.get("login"), str)
        else ""
    )
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if head_repository_full_name == repository and author_login:
        author_can_approve = check_login_can_approve(token, repository, author_login)
    else:
        author_can_approve = False
    if can_auto_approve_source(
        repository=repository,
        head_repo_full_name=head_repository_full_name,
        author_can_approve=author_can_approve,
    ):
        is_ci_approved = True
    elif APPROVAL_LABEL in labels and head_sha:
        is_ci_approved = has_authorized_approval_label(
            token, repository, pull_request_number, head_sha
        )
    else:
        is_ci_approved = False

    suggestions = suggest_stage_targets(changed_paths, labels)
    shared_code_targets = (
        [] if suggestions else suggest_shared_code_targets(changed_paths, labels)
    )
    has_target_suggestion = bool(suggestions or shared_code_targets)
    runs_omni_ci = any(not is_mlx_only_path(path) for path in changed_paths)
    runs_mac_ci_jobs = any(
        path == MAC_CI_WORKFLOW_PATH
        or (
            (path.startswith(MLX_PATH_PREFIX) or path.startswith(VOXT_PATH_PREFIX))
            and not path.endswith(".md")
        )
        for path in changed_paths
    )
    needs_mac_ci_label = any(
        is_mlx_only_path(path)
        and not (path.startswith(VOXT_PATH_PREFIX) and path.endswith(".md"))
        for path in changed_paths
    )
    touches_mac_metal_paths = any(
        (path.startswith(MLX_PATH_PREFIX) and not path.endswith(".md"))
        or path == MAC_METAL_CI_WORKFLOW_PATH
        for path in changed_paths
    )
    selected_workflows = select_workflows(labels)
    active_approval_workflows: set[str] = set()
    for workflow_name in selected_workflows & APPROVAL_GATED_WORKFLOWS:
        if workflow_name in {"Omni CI", "CPU CI", "XPU CI"} and not runs_omni_ci:
            continue
        elif workflow_name == "Mac CI" and not runs_mac_ci_jobs:
            continue
        elif workflow_name == "Mac Metal CI" and not touches_mac_metal_paths:
            continue
        else:
            active_approval_workflows.add(workflow_name)

    has_selected_approval_workflow = bool(active_approval_workflows)
    needs_ci_approval = not is_ci_approved and (
        has_selected_approval_workflow or has_target_suggestion
    )
    has_unauthorized_approval_label = needs_ci_approval and APPROVAL_LABEL in labels
    requires_label_gate = runs_omni_ci or needs_mac_ci_label
    has_any_ci_label = bool(selected_workflows) or RUN_LINT_ONLY_LABEL in labels
    # note (0xtoward): a person can paste the marker, so only a comment the bot wrote is ever rewritten.
    own_comments = [
        comment
        for comment in comments
        if comment["user_type"] == "Bot" and COMMENT_MARKER in comment["body"]
    ]
    label_conflict_error: str | None = None
    if requires_label_gate and has_any_ci_label:
        try:
            resolve_ci_plan(labels, seed=str(pull_request_number))
        except ValueError as error:
            label_conflict_error = str(error)
    else:
        pass
    if (
        requires_label_gate
        and not has_any_ci_label
        and not has_target_suggestion
        and (is_ci_approved or bool(own_comments))
    ):
        missing_target_command: str | None = (
            "/tag-and-rerun-ci mac"
            if needs_mac_ci_label and not runs_omni_ci
            else "/tag-and-rerun-ci unit-test"
        )
    else:
        missing_target_command = None

    body = build_comment_body(
        suggestions,
        shared_code_targets,
        needs_ci_approval=needs_ci_approval,
        has_selected_approval_workflow=has_selected_approval_workflow,
        has_unauthorized_approval_label=has_unauthorized_approval_label,
        missing_target_command=missing_target_command,
        has_ci_approval=is_ci_approved,
        label_conflict_error=label_conflict_error,
        # The hint rides on a comment that exists for another reason; it never
        # creates one, and it disappears once the Docs Preview bot has commented.
        docs_preview_hint=any(
            path.startswith(DOCS_PATH_PREFIX) for path in changed_paths
        )
        and not any(
            comment["user_type"] == "Bot" and DOCS_PREVIEW_MARKER in comment["body"]
            for comment in comments
        ),
    )
    has_actionable_notice = (
        has_target_suggestion
        or needs_ci_approval
        or label_conflict_error is not None
        or (missing_target_command is not None and is_ci_approved)
    )
    if own_comments and own_comments[0]["body"] != body:
        call_github(
            [
                "--method",
                "PATCH",
                f"repos/{repository}/issues/comments/{own_comments[0]['id']}",
                "-f",
                f"body={body}",
            ]
        )
    elif not own_comments and has_actionable_notice:
        call_github(
            [
                "--method",
                "POST",
                f"repos/{repository}/issues/{pull_request_number}/comments",
                "-f",
                f"body={body}",
            ]
        )
    else:
        pass


if __name__ == "__main__":
    update_stage_suggestion(
        os.environ["GITHUB_REPOSITORY"], int(os.environ["PR_NUMBER"])
    )
