# SPDX-License-Identifier: Apache-2.0
"""Keep one pull request comment with the CI targets and approval needed to test it."""

from __future__ import annotations

import json
import os
import subprocess

from pr_ci_approval import (
    APPROVAL_CREATOR,
    APPROVAL_LABEL,
    can_auto_approve_source,
    check_login_can_approve,
    has_authorized_approval_label,
)
from resolve_ci_labels import (
    MODEL_DIRECTORY_ROOT,
    RUN_LINT_ONLY_LABEL,
    build_labels_by_target,
    labels_after_tagging,
    resolve_ci_plan,
    select_stage_names,
    select_workflows,
    should_run_pr_test,
    suggest_shared_code_targets,
    suggest_stage_targets,
)

COMMENT_MARKER = "<!-- ci-stage-suggestion -->"
COMMENT_HEADER = f"{COMMENT_MARKER}\n### CI label recommendations"
MLX_PATH_PREFIX = "sglang_omni_mlx/"
VOXT_PATH_PREFIX = "Voxt/"
MAC_CI_WORKFLOW_PATH = ".github/workflows/mac-ci.yaml"
MAC_METAL_CI_WORKFLOW_PATH = ".github/workflows/mac-metal-ci.yaml"
VOXT_WORKFLOW_PREFIX = ".github/workflows/voxt"
INTEL_PLATFORMS = ("cpu", "xpu")
INTEL_PLATFORM_PATHS = {
    f"sglang_omni/platforms/{platform}.py" for platform in INTEL_PLATFORMS
}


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


def format_labels(labels: frozenset[str]) -> str:
    return ", ".join(f"`{label}`" for label in sorted(labels))


def recommend_labels(
    changed_paths: list[str],
    labels: frozenset[str],
    mac_targets: list[str],
    needs_target: bool,
) -> list[str]:
    """Describe manual choices using the same model selection rules as the CI handler."""
    labels_by_target = build_labels_by_target()
    recommendations: list[str] = []
    suggested_labels: set[str] = set()
    suggestions = suggest_stage_targets(changed_paths, labels)
    for suggestion in suggestions:
        requested = frozenset().union(
            *(labels_by_target[target] for target in suggestion.targets)
        )
        replaced = labels - labels_after_tagging(labels, requested)
        suggested_labels.update(requested)
        choice = format_labels(requested - labels)
        if replaced:
            choice = f"Replace {format_labels(replaced)} with {choice}"
        else:
            pass
        if not suggestion.is_in_command:
            choice = f"Separate run (one model per stage) — {choice}"
        else:
            pass
        recommendations.append(
            f"- {choice} — covers `{MODEL_DIRECTORY_ROOT}{suggestion.model_directory}/`."
        )
    shared_paths = [path for path in changed_paths if path not in INTEL_PLATFORM_PATHS]
    shared_targets = (
        [] if suggestions else suggest_shared_code_targets(shared_paths, labels)
    )
    if shared_targets:
        for target in shared_targets:
            suggested_labels.update(labels_by_target[target])
        choices = " or ".join(
            format_labels(labels_by_target[target]) for target in shared_targets
        )
        recommendations.append(
            f"- Shared runtime — choose the affected stage: {choices}."
        )
    else:
        pass

    for target in mac_targets:
        if target == "mac":
            reason = "MLX runtime or Voxt checks"
        elif "mac" in mac_targets:
            reason = "optional real-model tests on the self-hosted Apple GPU"
        else:
            reason = "Mac Metal workflow tests on the self-hosted Apple GPU"
        recommendations.append(
            f"- {format_labels(labels_by_target[target])} — {reason}."
        )

    for platform in INTEL_PLATFORMS:
        target = f"intel-{platform}"
        if labels_by_target[target] & labels:
            continue
        else:
            pass
        if any(
            path.startswith((f"tests/unit_test/{platform}/", f"scripts/{platform}/"))
            or path
            in {
                f"sglang_omni/platforms/{platform}.py",
                f"pyproject_{platform}.toml",
                f"docker/{platform}.Dockerfile",
                f".github/workflows/omni-{platform}-ci.yaml",
            }
            for path in changed_paths
        ):
            suggested_labels.update(labels_by_target[target])
            recommendations.append(
                f"- {format_labels(labels_by_target[target])} — Intel {platform.upper()} code or tests."
            )
        else:
            pass
    if should_run_pr_test(select_stage_names(frozenset(suggested_labels))):
        recommendations.extend(
            ["", "Model and Intel CI labels also select PR Test on H100."]
        )
    elif not recommendations and needs_target:
        recommendations.append(
            f"- {format_labels(labels_by_target['unit-test'])} — baseline unit tests, including H100. No dedicated model target matched. Check whether manual model validation is needed."
        )
    else:
        pass
    return recommendations


def build_comment_body(
    changed_paths: list[str],
    labels: frozenset[str],
    pull_request_number: int,
    is_ci_approved: bool,
) -> str | None:
    """Return the outstanding choices for a maintainer, or None when none remain."""
    if not changed_paths:
        return None
    else:
        selected_workflows = select_workflows(labels)
    has_any_ci_label = bool(selected_workflows) or RUN_LINT_ONLY_LABEL in labels
    if has_any_ci_label:
        try:
            resolve_ci_plan(labels, seed=str(pull_request_number))
        except ValueError as error:
            return f"{COMMENT_HEADER}\n\nCI labels conflict: {error}"
    else:
        pass

    runs_omni_ci = any(not is_mlx_only_path(path) for path in changed_paths)
    changes_mlx = any(
        path.startswith(MLX_PATH_PREFIX) and not path.endswith(".md")
        for path in changed_paths
    )
    changes_voxt = any(
        path.startswith(VOXT_PATH_PREFIX) and not path.endswith(".md")
        for path in changed_paths
    )
    runs_mac_ci_jobs = (
        changes_mlx or changes_voxt or MAC_CI_WORKFLOW_PATH in changed_paths
    )
    voxt_docs_only = all(
        path.startswith(VOXT_PATH_PREFIX) and path.endswith(".md")
        for path in changed_paths
    )
    touches_mac_metal_paths = changes_mlx or MAC_METAL_CI_WORKFLOW_PATH in changed_paths
    mac_selected = runs_mac_ci_jobs and "Mac CI" in selected_workflows
    metal_selected = touches_mac_metal_paths and "Mac Metal CI" in selected_workflows
    has_selected_approval_workflow = (
        (
            runs_omni_ci
            and not selected_workflows.isdisjoint({"Omni CI", "CPU CI", "XPU CI"})
        )
        or mac_selected
        or metal_selected
    )
    mac_targets: list[str] = []
    if (
        runs_mac_ci_jobs
        and not mac_selected
        and (
            not metal_selected or changes_voxt or MAC_CI_WORKFLOW_PATH in changed_paths
        )
    ):
        mac_targets.append("mac")
    else:
        pass
    if (
        touches_mac_metal_paths
        and not metal_selected
        and (not mac_selected or MAC_METAL_CI_WORKFLOW_PATH in changed_paths)
    ):
        mac_targets.append("mac-metal")
    else:
        pass
    needs_target = not voxt_docs_only and not has_any_ci_label
    docs_only = all(
        path.startswith("docs/") or path in {"README.md", "CONTRIBUTING.md"}
        for path in changed_paths
    )
    lint_only = docs_only or (not runs_omni_ci and not runs_mac_ci_jobs)
    if lint_only and needs_target:
        reason = "Documentation only" if docs_only else "No Mac job matches these files"
        recommendations = [
            f"- `{RUN_LINT_ONLY_LABEL}` — {reason}. No hardware tests or CI approval needed."
        ]
    else:
        recommendations = recommend_labels(
            changed_paths,
            labels,
            mac_targets,
            needs_target,
        )
    if not recommendations and (is_ci_approved or not has_selected_approval_workflow):
        return None
    else:
        lines = [COMMENT_HEADER]
    if recommendations:
        lines.extend(
            [
                "",
                "Maintainers can select the suggested labels in the PR sidebar. No labels were applied by this comment.",
                "",
            ]
        )
        lines.extend(recommendations)
    else:
        pass
    if has_selected_approval_workflow and not is_ci_approved:
        if APPROVAL_LABEL in labels:
            lines.extend(
                [
                    "",
                    f"The current `{APPROVAL_LABEL}` label is not from an authorized approver.",
                ]
            )
        else:
            pass
        lines.extend(
            [
                "",
                f"**Approval pending.** After reviewing the PR, a maintainer can use `/approve-ci` for the currently selected CI labels. This grants `{APPROVAL_LABEL}` for this PR and future commits.",
            ]
        )
    elif recommendations and not lint_only:
        if is_ci_approved:
            lines.extend(["", "CI approval is in place. Adding a target may start CI."])
        else:
            lines.extend(
                [
                    "",
                    f"Hardware tests require separate maintainer approval (`{APPROVAL_LABEL}`).",
                ]
            )
    else:
        pass
    return "\n".join(lines)


def update_stage_suggestion(repository: str, pull_request_number: int) -> None:
    """Create the comment when there is something to run or approve, and rewrite it only when its text changes."""
    pull_request = json.loads(
        call_github([f"repos/{repository}/pulls/{pull_request_number}"])
    )
    if pull_request["draft"] or pull_request.get("state") != "open":
        return
    else:
        pass
    changed_files = call_github(
        [
            "--paginate",
            f"repos/{repository}/pulls/{pull_request_number}/files",
            "--jq",
            ".[] | [.filename, (.previous_filename // empty)] | @json",
        ]
    ).splitlines()
    changed_paths = [path for entry in changed_files for path in json.loads(entry)]
    comments = [
        json.loads(line)
        for line in call_github(
            [
                "--paginate",
                f"repos/{repository}/issues/{pull_request_number}/comments",
                "--jq",
                ".[] | {id, body, login: .user.login} | @json",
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

    if len(changed_files) != pull_request["changed_files"]:
        body = f"{COMMENT_HEADER}\n\nThe changed file list is incomplete. Review the diff manually before selecting CI labels."
    else:
        body = build_comment_body(
            changed_paths, labels, pull_request_number, is_ci_approved
        )

    own_comments = [
        comment
        for comment in comments
        if comment["login"] == APPROVAL_CREATOR
        and comment["body"].startswith(COMMENT_MARKER)
    ]
    if body is None and not own_comments:
        return
    elif body is None:
        body = f"{COMMENT_HEADER}\n\nAll set. No additional CI labels suggested."
    else:
        pass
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
    elif not own_comments:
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
