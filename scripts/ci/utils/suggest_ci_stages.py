# SPDX-License-Identifier: Apache-2.0
"""Keep one pull request comment with the CI targets and approval needed to test it."""

from __future__ import annotations

import json
import os
import re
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
    OMNI_CI_WORKFLOW,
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
from sglive_voxt_auto_merge import BLOCKING_LABELS as AUTO_MERGE_BLOCKING_LABELS
from sglive_voxt_auto_merge import TARGET_BASE_BRANCH as AUTO_MERGE_TARGET_BASE_BRANCH
from sglive_voxt_auto_merge import (
    is_allowed_scope_path as is_sglive_voxt_auto_merge_path,
)

COMMENT_MARKER = "<!-- ci-stage-suggestion -->"
COMMENT_HEADER = f"{COMMENT_MARKER}\n### CI label recommendations"
DOCS_PREVIEW_MARKER = "<!-- docs-preview -->"
DOCS_PATH_PREFIX = "docs/"
DOCS_CHECK_PATHS = {
    "scripts/check_doc_style.py",
    ".github/scripts/docs_diff.py",
    "tests/unit_test/scripts/test_docs_diff.py",
}
DOC_STYLE_TEST_PATTERN = re.compile(
    r"tests/unit_test/scripts/test_check_doc_style[^/]*\.py"
)
WORKFLOWS_PATH_PREFIX = ".github/workflows/"
WORKFLOWS_POLICY_HINT = (
    "This pull request modifies `.github/workflows/`. If it adds a new workflow "
    "file or trigger event (`pull_request`, `pull_request_target`, `workflow_run`, "
    "`merge_group`), confirm it is allowlisted in repository Actions Policies before "
    "merging. Note that `pull_request_target` workflows execute the default branch copy "
    "during pull request runs."
)
SGLIVE_VOXT_AUTO_MERGE_HINT = (
    "This pull request touches only SGLive / Voxt / MLX paths and will auto-merge "
    "once approved and required checks pass (add the `do-not-merge` or `hold` label to opt out)."
)
MLX_PATH_PREFIX = "sglang_omni_mlx/"
VOXT_PATH_PREFIX = "Voxt/"
MAC_CI_WORKFLOW_PATH = ".github/workflows/mac-ci.yaml"
MAC_METAL_CI_WORKFLOW_PATH = ".github/workflows/mac-metal-ci.yaml"
VOXT_WORKFLOW_PREFIX = ".github/workflows/voxt"
VOXT_GO_WORKFLOW_PATH = ".github/workflows/voxtnew-ci.yaml"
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


def is_documentation_path(path: str) -> bool:
    return path.startswith(DOCS_PATH_PREFIX) or path in {"README.md", "CONTRIBUTING.md"}


def format_labels(labels: frozenset[str]) -> str:
    return ", ".join(f"`{label}`" for label in sorted(labels))


def recommend_labels(
    changed_paths: list[str],
    labels: frozenset[str],
    mac_targets: list[str],
    needs_omni_baseline: bool,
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
            or (
                platform == "xpu"
                and path.startswith("tests/unit_test/")
                and path.endswith("_xpu.py")
            )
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
    elif needs_omni_baseline:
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

    omni_paths = [path for path in changed_paths if not is_mlx_only_path(path)]
    docs_check_only = all(
        is_documentation_path(path)
        or path in DOCS_CHECK_PATHS
        or DOC_STYLE_TEST_PATTERN.fullmatch(path)
        for path in changed_paths
    )
    has_omni_code = not docs_check_only and any(
        path != MAC_METAL_CI_WORKFLOW_PATH and not is_documentation_path(path)
        for path in omni_paths
    )
    needs_omni_baseline = (
        has_omni_code
        and RUN_LINT_ONLY_LABEL not in labels
        and OMNI_CI_WORKFLOW not in selected_workflows
    )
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
    changes_voxt_workflow = VOXT_GO_WORKFLOW_PATH in changed_paths
    voxt_docs_only = all(
        path.startswith(VOXT_PATH_PREFIX) and path.endswith(".md")
        for path in changed_paths
    )
    touches_mac_metal_paths = changes_mlx or MAC_METAL_CI_WORKFLOW_PATH in changed_paths
    mac_selected = runs_mac_ci_jobs and "Mac CI" in selected_workflows
    metal_selected = touches_mac_metal_paths and "Mac Metal CI" in selected_workflows
    has_selected_approval_workflow = (
        (
            bool(omni_paths)
            and not selected_workflows.isdisjoint(
                {OMNI_CI_WORKFLOW, "CPU CI", "XPU CI", "NPU CI"}
            )
        )
        or mac_selected
        or metal_selected
    )
    mac_targets: list[str] = []
    if (
        runs_mac_ci_jobs
        and not mac_selected
        and (
            not metal_selected
            or changes_voxt
            or changes_voxt_workflow
            or MAC_CI_WORKFLOW_PATH in changed_paths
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
    lint_only = not (
        has_omni_code
        or runs_mac_ci_jobs
        or touches_mac_metal_paths
        or changes_voxt_workflow
    )
    if lint_only and not voxt_docs_only and not has_any_ci_label:
        docs_only = all(is_documentation_path(path) for path in changed_paths)
        if docs_only:
            reason = "Documentation only"
        elif docs_check_only:
            reason = "Docs Check covers the documentation tools and their tests"
        else:
            reason = "No Mac job matches these files"
        recommendations = [
            f"- `{RUN_LINT_ONLY_LABEL}` — {reason}. No hardware tests or hardware approval needed."
        ]
    else:
        recommendations = recommend_labels(
            changed_paths,
            labels,
            mac_targets,
            needs_omni_baseline,
        )
    has_hardware_recommendations = bool(recommendations) and not lint_only
    if (
        changes_voxt_workflow
        and not runs_mac_ci_jobs
        and "Mac CI" not in selected_workflows
    ):
        mac_label = format_labels(build_labels_by_target()["mac"])
        recommendations.append(
            f"- {mac_label} — Voxt Go tests on GitHub-hosted Ubuntu."
        )
    else:
        pass
    invalid_approval = APPROVAL_LABEL in labels and not is_ci_approved
    if (
        not recommendations
        and not invalid_approval
        and (is_ci_approved or not has_selected_approval_workflow)
    ):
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
    if invalid_approval:
        lines.extend(
            [
                "",
                f"The current `{APPROVAL_LABEL}` label is not from an authorized approver.",
            ]
        )
    else:
        pass
    if has_selected_approval_workflow and not is_ci_approved:
        lines.extend(
            [
                "",
                f"**Approval pending.** After reviewing the PR, a maintainer can use `/approve-ci` for the currently selected CI labels, or `/tag-and-rerun-ci <targets>` to select targets and grant `{APPROVAL_LABEL}` for this PR and future commits.",
            ]
        )
    elif has_hardware_recommendations:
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
    base = pull_request.get("base")
    base_ref = (
        base.get("ref")
        if isinstance(base, dict) and isinstance(base.get("ref"), str)
        else ""
    )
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
    changes_workflows = any(
        path.startswith(WORKFLOWS_PATH_PREFIX) for path in changed_paths
    )
    eligible_for_auto_merge = (
        base_ref == AUTO_MERGE_TARGET_BASE_BRANCH
        and len(changed_files) == pull_request["changed_files"]
        and bool(changed_paths)
        and all(is_sglive_voxt_auto_merge_path(path) for path in changed_paths)
        and not ({label.lower() for label in labels} & AUTO_MERGE_BLOCKING_LABELS)
    )
    if (
        body is None
        and not own_comments
        and not changes_workflows
        and not eligible_for_auto_merge
    ):
        return
    elif body is None:
        body = f"{COMMENT_HEADER}\n\nAll set. No additional CI labels suggested."
    else:
        pass
    if changes_workflows:
        body += f"\n\n{WORKFLOWS_POLICY_HINT}"
    else:
        pass
    if eligible_for_auto_merge:
        body += f"\n\n{SGLIVE_VOXT_AUTO_MERGE_HINT}"
    else:
        pass
    if any(path.startswith(DOCS_PATH_PREFIX) for path in changed_paths) and not any(
        comment["login"] == APPROVAL_CREATOR
        and comment["body"].startswith(DOCS_PREVIEW_MARKER)
        for comment in comments
    ):
        body += "\n\nThis pull request changes `docs/` and has no rendered preview yet. A maintainer can run `/preview-docs` to deploy the pages with a side-by-side diff of each changed page."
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
