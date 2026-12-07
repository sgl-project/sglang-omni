# SPDX-License-Identifier: Apache-2.0
"""Keep one pull request comment with the CI targets and approval needed to test it."""

from __future__ import annotations

import json
import os
import subprocess

from pr_ci_approval import APPROVAL_LABEL
from resolve_ci_labels import (
    MODEL_DIRECTORY_ROOT,
    RUN_LINT_ONLY_LABEL,
    StageSuggestion,
    select_workflows,
    suggest_shared_code_targets,
    suggest_stage_targets,
)

COMMENT_MARKER = "<!-- ci-stage-suggestion -->"


def call_github(arguments: list[str]) -> str:
    return subprocess.run(
        ["gh", "api", *arguments], check=True, capture_output=True, text=True
    ).stdout


def pull_request_needs_ci_approval(
    repository: str,
    head_repository_full_name: str | None,
    labels: frozenset[str],
    has_target_suggestion: bool,
) -> bool:
    """Whether a fork pull request lacks ci-approved for selected or suggested self-hosted CI."""
    is_same_repository = (
        head_repository_full_name is not None
        and head_repository_full_name.lower() == repository.lower()
    )
    if is_same_repository or APPROVAL_LABEL in labels:
        return False
    else:
        return bool(select_workflows(labels)) or has_target_suggestion


def pull_request_needs_ci_target_label(
    labels: frozenset[str],
    has_target_suggestion: bool,
) -> bool:
    """Whether ci-approved is already set while no CI selection label or target suggestion exists."""
    return (
        APPROVAL_LABEL in labels
        and not select_workflows(labels)
        and RUN_LINT_ONLY_LABEL not in labels
        and not has_target_suggestion
    )


def build_comment_body(
    suggestions: list[StageSuggestion],
    shared_code_targets: list[str],
    needs_ci_approval: bool = False,
    needs_ci_target_label: bool = False,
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
        if len(lines) > 1:
            lines.append(
                f"This fork pull request also needs `{APPROVAL_LABEL}`; `/tag-and-rerun-ci` adds it automatically, or a maintainer can run `/approve-ci` after adding labels manually."
            )
        else:
            lines.append(
                f"Self-hosted CI targets are selected, but this fork pull request still needs `{APPROVAL_LABEL}`. A maintainer can run `/approve-ci` once to authorize this pull request and its future commits."
            )
    else:
        pass
    if needs_ci_target_label:
        lines.append(
            f"This pull request has `{APPROVAL_LABEL}`, but no CI target label is selected yet. A maintainer can run `/tag-and-rerun-ci unit-test`, or `/tag-and-rerun-ci lint` if no self-hosted test is needed."
        )
    else:
        pass
    if len(lines) == 1:
        lines.append(
            "All set. The code this pull request changes needs no further CI targets."
        )
    else:
        pass
    return "\n".join(lines).rstrip()


def update_stage_suggestion(repository: str, pull_request_number: int) -> None:
    """Create the comment when there is something to run or approve, and rewrite it only when its text changes."""
    pull_request = json.loads(
        call_github([f"repos/{repository}/pulls/{pull_request_number}"])
    )
    if pull_request["draft"]:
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
    head_repository = head.get("repo") if isinstance(head, dict) else None
    head_repository_full_name = (
        head_repository.get("full_name")
        if isinstance(head_repository, dict)
        and isinstance(head_repository.get("full_name"), str)
        else None
    )
    suggestions = suggest_stage_targets(changed_paths, labels)
    shared_code_targets = (
        [] if suggestions else suggest_shared_code_targets(changed_paths, labels)
    )
    has_target_suggestion = bool(suggestions or shared_code_targets)
    needs_ci_approval = pull_request_needs_ci_approval(
        repository=repository,
        head_repository_full_name=head_repository_full_name,
        labels=labels,
        has_target_suggestion=has_target_suggestion,
    )
    needs_ci_target_label = pull_request_needs_ci_target_label(
        labels=labels,
        has_target_suggestion=has_target_suggestion,
    )
    body = build_comment_body(
        suggestions,
        shared_code_targets,
        needs_ci_approval=needs_ci_approval,
        needs_ci_target_label=needs_ci_target_label,
    )
    # note (0xtoward): a person can paste the marker, so only a comment the bot wrote is ever rewritten.
    own_comments = [
        comment
        for comment in comments
        if comment["user_type"] == "Bot" and COMMENT_MARKER in comment["body"]
    ]
    has_actionable_notice = (
        has_target_suggestion or needs_ci_approval or needs_ci_target_label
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
