# SPDX-License-Identifier: Apache-2.0
"""Read the pull request's changes from git. This never runs scripts from the pull request."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from scripts.docs_review.developer_reference import (
    DEVELOPER_REFERENCE_SECTIONS_PREFIX,
    MARKDOWN_SUFFIXES,
    build_developer_reference_changes,
)
from scripts.docs_review.models import (
    CheckRecord,
    DeveloperReferenceChanges,
    ReviewChanges,
    ReviewRequest,
)

DOCUMENTATION_SUFFIXES = {".md", ".rst", ".mdx"}
GIT_COMMAND_PREFIX = ["git", "-c", "core.hooksPath=/dev/null"]
GIT_TIMEOUT_SECONDS = 60
NO_DOCUMENTATION_ANCHOR = ("scope.txt", "No documentation files in scope.")


def collect_changes(request: ReviewRequest) -> ReviewChanges:
    repository = request.repository.resolve()
    merge_base = require_git(
        repository, ["merge-base", request.base_commit_sha, request.head_commit_sha]
    ).strip()
    changed_paths = [
        line.split("\t")[-1]
        for line in require_git(
            repository, ["diff", "--name-status", merge_base, request.head_commit_sha]
        ).splitlines()
        if line and not line.startswith("D")
    ]
    reviewed_paths = [path for path in changed_paths if is_documentation(path)]
    if reviewed_paths:
        added_lines = [
            line[1:]
            for line in require_git(
                repository,
                [
                    "diff",
                    "-U0",
                    merge_base,
                    request.head_commit_sha,
                    "--",
                    *reviewed_paths,
                ],
            ).splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
    else:
        added_lines = []
    anchor_file_path, anchor_quote = NO_DOCUMENTATION_ANCHOR
    for file_path in reviewed_paths:
        first_lines = (
            git_show(repository, request.head_commit_sha, file_path) or ""
        ).splitlines()
        if first_lines:
            anchor_file_path, anchor_quote = file_path, first_lines[0]
            break
        else:
            pass
    developer_reference = collect_developer_reference_changes(
        repository, merge_base, request.head_commit_sha
    )
    return ReviewChanges(
        repository_identity=repository_identity(repository),
        base_commit_sha=request.base_commit_sha,
        head_commit_sha=request.head_commit_sha,
        merge_base_commit_sha=merge_base,
        reviewed_paths=reviewed_paths,
        added_documentation_text="\n".join(added_lines),
        anchor_file_path=anchor_file_path,
        anchor_quote=anchor_quote,
        developer_reference=developer_reference,
    )


def collect_developer_reference_changes(
    repository: Path, merge_base: str, head_commit_sha: str
) -> DeveloperReferenceChanges:
    def read_file(commit_sha: str, file_path: str) -> str | None:
        return git_show(repository, commit_sha, file_path)

    def list_section_files(commit_sha: str) -> list[str]:
        directory = DEVELOPER_REFERENCE_SECTIONS_PREFIX.rstrip("/")
        completed = run_git(
            repository, ["ls-tree", "--name-only", f"{commit_sha}:{directory}"]
        )
        if completed.returncode != 0:
            return []
        else:
            return sorted(
                f"{DEVELOPER_REFERENCE_SECTIONS_PREFIX}{name}"
                for name in completed.stdout.splitlines()
                if name and Path(name).suffix in MARKDOWN_SUFFIXES
            )

    diff_output = require_git(
        repository,
        [
            "diff",
            "--name-status",
            merge_base,
            head_commit_sha,
            "--",
            "docs/developer_reference",
        ],
    )
    changed_entries: list[tuple[str, str, str]] = []
    for line in diff_output.splitlines():
        if not line:
            continue
        else:
            pass
        fields = line.split("\t")
        status = fields[0]
        if status.startswith(("R", "C")) and len(fields) >= 3:
            changed_entries.append((status, fields[1], fields[2]))
        elif len(fields) >= 2:
            changed_entries.append((status, fields[1], fields[1]))
        else:
            pass
    return build_developer_reference_changes(
        base_commit_sha=merge_base,
        head_commit_sha=head_commit_sha,
        read_file=read_file,
        list_section_files=list_section_files,
        changed_dev_ref_entries=changed_entries,
    )


def review_input_sha256(
    changes: ReviewChanges,
    request: ReviewRequest,
    review_input: str,
    prompt_version: str,
    policy_version: str,
    *,
    legacy_model_settings: bool = False,
) -> str:
    """Hash every input that can change the report; the reviewed commit pins file contents."""
    # note (estellaliu233): the request timeout does not change the review, so it does not invalidate cached reports.
    model_configuration = (
        request.model_settings.model_dump(exclude={"request_timeout_seconds"})
        if request.model_settings is not None
        else None
    )
    # Historical model settings predate the tool result budget.
    if legacy_model_settings and model_configuration is not None:
        model_configuration.pop("max_tool_result_bytes", None)
    parts = [
        changes.repository_identity,
        changes.base_commit_sha,
        changes.head_commit_sha,
        changes.merge_base_commit_sha,
        policy_version,
        prompt_version,
        json.dumps(model_configuration, sort_keys=True),
        review_input,
        request.pull_request_text,
        checks_canonical(request.checks),
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def repository_identity(repository: Path) -> str:
    completed = run_git(repository, ["remote", "get-url", "origin"])
    if completed.returncode == 0:
        origin = completed.stdout.strip()
    else:
        origin = ""
    return f"{repository.resolve().as_posix()}\n{origin}"


def is_documentation(file_path: str) -> bool:
    return (
        file_path.startswith("docs/")
        and Path(file_path).suffix in DOCUMENTATION_SUFFIXES
    )


def checks_canonical(checks: list[CheckRecord]) -> str:
    rows = [
        json.dumps(check.model_dump(mode="json"), sort_keys=True)
        for check in sorted(checks, key=lambda check: check.name)
    ]
    return "\n".join(rows)


def git_show(repository: Path, commit_sha: str, file_path: str) -> str | None:
    completed = run_git(repository, ["show", f"{commit_sha}:{file_path}"])
    if completed.returncode != 0:
        return None
    else:
        return completed.stdout


def require_git(repository: Path, arguments: list[str]) -> str:
    completed = run_git(repository, arguments)
    if completed.returncode != 0:
        message = completed.stderr.strip() or "git command failed"
        raise RuntimeError(message)
    else:
        return completed.stdout


def run_git(repository: Path, arguments: list[str]) -> subprocess.CompletedProcess[str]:
    if arguments and arguments[0] == "diff":
        git_arguments = ["diff", "--no-ext-diff", "--no-textconv", *arguments[1:]]
    else:
        git_arguments = arguments
    try:
        return subprocess.run(
            [*GIT_COMMAND_PREFIX, "-C", str(repository), *git_arguments],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"git {git_arguments[0]} timed out after {GIT_TIMEOUT_SECONDS} seconds"
        ) from error
