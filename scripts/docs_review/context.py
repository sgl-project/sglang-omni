# SPDX-License-Identifier: Apache-2.0
"""Read pinned Git objects and prepare excerpts for reviews without tools."""

from __future__ import annotations

import posixpath
import re
import subprocess
from dataclasses import replace
from pathlib import Path, PurePosixPath

from scripts.docs_review.models import CollectedFile, FileChange, FileExcerpt
from scripts.docs_review.reporting import render_collected_file

DOCUMENTATION_SUFFIXES = {".md", ".rst", ".mdx"}
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json"}
GIT_COMMAND_PREFIX = [
    "git",
    "--literal-pathspecs",
    "--no-replace-objects",
    "--no-lazy-fetch",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.quotePath=true",
]

GIT_TOOL_TIMEOUT_SECONDS = 15
MAX_FULL_CODE_FILE_BYTES = 16_000
MAX_AUTO_CONTEXT_FILES = 8
MAX_REFERENCE_CANDIDATES = 64
MAX_AUTO_CONTEXT_FILE_BYTES = 12_000

PATH_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_/@:-])(?:\.\.?/)*[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|ya?ml|toml|json)(?=[#:\s`'\"(),;]|$)"
)


def is_documentation(file_path: str) -> bool:
    return (
        file_path.startswith("docs/")
        and Path(file_path).suffix in DOCUMENTATION_SUFFIXES
    )


def is_code_or_config(file_path: str) -> bool:
    return Path(file_path).suffix in CODE_SUFFIXES and not is_documentation(file_path)


def change_from_status(status: str) -> FileChange:
    kind = status[:1]
    if kind in ("A", "R", "C"):
        return "added"
    elif kind == "D":
        return "deleted"
    else:
        return "modified"


def git_show(repository: Path, commit_sha: str, file_path: str) -> str | None:
    completed = run_git(repository, ["cat-file", "blob", f"{commit_sha}:{file_path}"])
    if completed.returncode != 0:
        return None
    else:
        return completed.stdout


def resolve_commit(repository: Path, revision: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    else:
        completed = run_git(
            repository,
            ["rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
            timeout_seconds=GIT_TOOL_TIMEOUT_SECONDS,
        )
        commit_sha = completed.stdout.strip()
        if completed.returncode or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
            raise ValueError("Invalid commit.")
        else:
            return commit_sha


def require_git(repository: Path, arguments: list[str]) -> str:
    completed = run_git(repository, arguments)
    if completed.returncode != 0:
        message = completed.stderr.strip() or "git command failed"
        raise RuntimeError(message)
    else:
        return completed.stdout


def run_git(
    repository: Path, arguments: list[str], *, timeout_seconds: int | None = None
) -> subprocess.CompletedProcess[str]:
    if arguments and arguments[0] == "diff":
        git_arguments = ["diff", "--no-ext-diff", "--no-textconv", *arguments[1:]]
    else:
        git_arguments = arguments
    return subprocess.run(
        [*GIT_COMMAND_PREFIX, "-C", str(repository), *git_arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )


def referenced_paths(
    documents: list[CollectedFile], diffs: dict[str, str]
) -> list[str]:
    cookbook_configs: list[str] = []
    paths: list[str] = []
    for document in documents:
        path = PurePosixPath(document.file_path)
        if path.parts[:2] == ("docs", "cookbook"):
            model_name = path.stem if len(path.parts) == 3 else path.parts[2]
            cookbook_configs.append(f"sglang_omni/models/{model_name}/config.py")
        else:
            pass
        text = document.content + "\n" + diffs.get(document.file_path, "")
        for match in PATH_TOKEN_PATTERN.finditer(text):
            token = match.group()
            paths.extend(
                (
                    posixpath.normpath(str(path.parent / token)),
                    posixpath.normpath(token),
                )
            )
    return list(dict.fromkeys(paths + cookbook_configs))


def bounded_file(
    file: CollectedFile,
    budget: int,
    ranges: list[tuple[int, int]],
    *,
    mark_truncated: bool = False,
) -> CollectedFile | None:
    if len(render_collected_file(file).encode()) + 1 <= budget:
        return file
    else:
        pass
    lines = file.content.splitlines()
    candidate = replace(file, content="", truncated=mark_truncated)
    if len(render_collected_file(candidate).encode()) + 1 > budget:
        return None
    else:
        pass
    for start, end in ranges or [(1, len(lines))]:
        low, high = start - 1, min(len(lines), end)
        best = candidate
        while low < high:
            middle = (low + high + 1) // 2
            excerpt = FileExcerpt(
                line_start=start,
                line_end=middle,
                content="\n".join(lines[start - 1 : middle]),
            )
            trial = replace(candidate, excerpts=(*candidate.excerpts, excerpt))
            if len(render_collected_file(trial).encode()) + 1 <= budget:
                best = trial
                low = middle
            else:
                high = middle - 1
        candidate = best
        if low < end:
            break
        else:
            pass
    return replace(
        candidate, content="\n".join(part.content for part in candidate.excerpts)
    )


def collect_code_context(
    repository: Path,
    base: str,
    head: str,
    changed: list[tuple[str, str]],
    documents: list[CollectedFile],
    diffs: dict[str, str],
    files: list[CollectedFile],
    remaining: int | None,
) -> None:
    seen = {file.file_path for file in files}
    changed_entries = [(path, change_from_status(status)) for status, path in changed]
    seen.update(path for path, change in changed_entries)
    references = [
        path
        for path in referenced_paths(documents, diffs)
        if path not in seen and not path.startswith(("../", "/")) and len(path) <= 1024
    ][:MAX_REFERENCE_CANDIDATES]
    included_entries: list[tuple[str, FileChange]] = []
    if references:
        tracked = set(
            require_git(
                repository, ["ls-tree", "-z", "--name-only", head, "--", *references]
            ).split("\0")
        )
        included_entries = [
            (path, "included") for path in references if path in tracked
        ][:MAX_AUTO_CONTEXT_FILES]
    else:
        pass
    for group in (changed_entries, included_entries):
        for index, (path, change) in enumerate(group):
            budget = (
                MAX_AUTO_CONTEXT_FILE_BYTES
                if change == "included"
                else MAX_FULL_CODE_FILE_BYTES
            )
            if remaining is not None:
                budget = min(budget, remaining // (len(group) - index))
            else:
                pass
            if budget <= 0:
                continue
            else:
                pass
            content = "" if change == "deleted" else git_show(repository, head, path)
            file = CollectedFile(
                file_path=path,
                change=change,
                content=content or "",
                missing=content is None,
                truncated=False,
            )
            windows: list[tuple[int, int]] = []
            if (
                change == "modified"
                and len(render_collected_file(file).encode()) + 1 > budget
            ):
                diff = require_git(repository, ["diff", "-U16", base, head, "--", path])
                for start, count in re.findall(
                    r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.M
                ):
                    first = max(1, int(start))
                    windows.append((first, first + int(count or 1) - 1))
            else:
                pass
            file = bounded_file(file, budget, windows)
            if file is not None:
                files.append(file)
                if remaining is not None:
                    remaining -= len(render_collected_file(file).encode()) + 1
                else:
                    pass
            else:
                pass
