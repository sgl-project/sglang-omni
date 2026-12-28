# SPDX-License-Identifier: Apache-2.0
"""Verify Docs Publish retries gh-pages push races while preserving PR previews."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
PUBLISH_SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "publish_docs.sh"
PUBLISH_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "publish-docs.yaml"
HEAD_COMMIT_SHA = "a" * 40
PREVIEW_COMMIT_MESSAGE = "Deploy docs preview for PR #5462"


def find_bash_executable() -> str | None:
    if os.name == "nt":
        git_executable = shutil.which("git")
        if git_executable is not None:
            git_bash = Path(git_executable).resolve().parents[1] / "bin" / "bash.exe"
            if git_bash.is_file():
                return str(git_bash)
            else:
                pass
        else:
            pass
    else:
        pass
    return shutil.which("bash")


BASH_EXECUTABLE = find_bash_executable()


def run_git(repository_path: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=repository_path,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def write_file(file_path: Path, content: str) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")


def create_gh_pages_fixture(workspace: Path) -> tuple[Path, Path]:
    bare_origin = workspace / "origin.git"
    bare_origin.mkdir()
    run_git(bare_origin, "init", "--bare")

    seed_clone = workspace / "seed"
    seed_clone.mkdir()
    run_git(seed_clone, "init", "-b", "gh-pages")
    run_git(seed_clone, "config", "user.name", "Test Bot")
    run_git(seed_clone, "config", "user.email", "test@example.com")
    write_file(seed_clone / "index.html", "old index\n")
    write_file(seed_clone / "stale.html", "stale page\n")
    write_file(seed_clone / ".nojekyll", "")
    write_file(seed_clone / "pr-preview" / "pr-100" / "index.html", "preview 100\n")
    run_git(seed_clone, "add", "-A")
    run_git(seed_clone, "commit", "-m", "initial gh-pages")
    run_git(seed_clone, "remote", "add", "origin", str(bare_origin))
    run_git(seed_clone, "push", "-q", "origin", "gh-pages")

    pages_checkout = workspace / "gh-pages"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--branch",
            "gh-pages",
            str(bare_origin),
            str(pages_checkout),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return bare_origin, pages_checkout


def install_pre_receive_hook(bare_origin: Path, script_body: str) -> None:
    hook_path = bare_origin / "hooks" / "pre-receive"
    hook_path.write_text(script_body, encoding="utf-8", newline="\n")
    current_mode = hook_path.stat().st_mode
    hook_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def run_publish_script(
    site_directory: Path,
    pages_checkout: Path,
    head_commit_sha: str,
    *,
    max_attempts: int | None = None,
) -> subprocess.CompletedProcess[str]:
    assert BASH_EXECUTABLE is not None
    environment = dict(os.environ)
    if max_attempts is not None:
        environment["MAX_ATTEMPTS"] = str(max_attempts)
    else:
        pass
    return subprocess.run(
        [
            BASH_EXECUTABLE,
            PUBLISH_SCRIPT_PATH.as_posix(),
            site_directory.as_posix(),
            pages_checkout.as_posix(),
            head_commit_sha,
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


@pytest.mark.skipif(BASH_EXECUTABLE is None, reason="bash is not installed")
def test_publish_docs_retries_after_concurrent_preview_push_and_preserves_previews(
    tmp_path: Path,
) -> None:
    """Retry a rejected push and keep PR previews added mid-race."""
    bare_origin, pages_checkout = create_gh_pages_fixture(tmp_path)

    preview_checkout = tmp_path / "preview-competitor"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--branch",
            "gh-pages",
            str(bare_origin),
            str(preview_checkout),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    run_git(preview_checkout, "config", "user.name", "github-actions[bot]")
    run_git(
        preview_checkout,
        "config",
        "user.email",
        "41898282+github-actions[bot]@users.noreply.github.com",
    )
    write_file(
        preview_checkout / "pr-preview" / "pr-5462" / "index.html",
        "preview 5462\n",
    )
    run_git(preview_checkout, "add", "-A", "pr-preview")
    run_git(preview_checkout, "commit", "-m", PREVIEW_COMMIT_MESSAGE)

    race_marker = tmp_path / "race-fired"
    quarantine_vars = (
        "GIT_DIR GIT_WORK_TREE GIT_OBJECT_DIRECTORY "
        "GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_QUARANTINE_PATH"
    )
    preview_push = (
        f'  git -C "{preview_checkout.as_posix()}" push -q origin HEAD:gh-pages'
    )
    install_pre_receive_hook(
        bare_origin,
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f'marker="{race_marker.as_posix()}"',
                'if [ ! -f "$marker" ]; then',
                '  touch "$marker"',
                f"  unset {quarantine_vars}",
                preview_push,
                "  exit 1",
                "fi",
                "",
            ]
        ),
    )

    site_directory = tmp_path / "site"
    write_file(site_directory / "index.html", "new index\n")
    write_file(site_directory / "guide" / "page.html", "new guide\n")
    write_file(site_directory / ".nojekyll", "")
    write_file(site_directory / ".buildinfo", "buildinfo\n")

    process_result = run_publish_script(site_directory, pages_checkout, HEAD_COMMIT_SHA)

    assert process_result.returncode == 0, process_result.stderr
    assert "push rejected, retrying (1/5)" in process_result.stdout
    assert "pushed on attempt 2" in process_result.stdout

    tree_entries = set(
        run_git(bare_origin, "ls-tree", "-r", "--name-only", "gh-pages").splitlines()
    )
    assert tree_entries == {
        ".buildinfo",
        ".nojekyll",
        "guide/page.html",
        "index.html",
        "pr-preview/pr-100/index.html",
        "pr-preview/pr-5462/index.html",
    }
    assert run_git(bare_origin, "show", "gh-pages:index.html") == "new index"
    assert (
        run_git(bare_origin, "show", "gh-pages:pr-preview/pr-100/index.html")
        == "preview 100"
    )
    assert (
        run_git(bare_origin, "show", "gh-pages:pr-preview/pr-5462/index.html")
        == "preview 5462"
    )
    assert (
        run_git(bare_origin, "log", "-1", "--format=%s", "gh-pages")
        == f"deploy: {HEAD_COMMIT_SHA}"
    )
    assert (
        run_git(bare_origin, "log", "-1", "--format=%s", "gh-pages^")
        == PREVIEW_COMMIT_MESSAGE
    )


@pytest.mark.skipif(BASH_EXECUTABLE is None, reason="bash is not installed")
def test_publish_docs_skips_commit_when_site_is_unchanged(tmp_path: Path) -> None:
    """Exit cleanly without creating an empty commit when site content is unchanged."""
    bare_origin, pages_checkout = create_gh_pages_fixture(tmp_path)
    site_directory = tmp_path / "site"
    write_file(site_directory / "index.html", "same index\n")
    write_file(site_directory / ".nojekyll", "")

    first_result = run_publish_script(site_directory, pages_checkout, HEAD_COMMIT_SHA)
    assert first_result.returncode == 0, first_result.stderr
    commit_after_first = run_git(bare_origin, "rev-parse", "gh-pages")

    second_result = run_publish_script(site_directory, pages_checkout, HEAD_COMMIT_SHA)
    assert second_result.returncode == 0, second_result.stderr
    assert "gh-pages already up to date" in second_result.stdout
    assert run_git(bare_origin, "rev-parse", "gh-pages") == commit_after_first


@pytest.mark.skipif(BASH_EXECUTABLE is None, reason="bash is not installed")
def test_publish_docs_fails_when_retries_are_exhausted(tmp_path: Path) -> None:
    """Exit non-zero when every push attempt is rejected."""
    bare_origin, pages_checkout = create_gh_pages_fixture(tmp_path)
    install_pre_receive_hook(
        bare_origin,
        "#!/usr/bin/env bash\nexit 1\n",
    )
    site_directory = tmp_path / "site"
    write_file(site_directory / "index.html", "updated index\n")

    process_result = run_publish_script(
        site_directory,
        pages_checkout,
        HEAD_COMMIT_SHA,
        max_attempts=2,
    )

    assert process_result.returncode != 0
    assert "could not push to gh-pages after 2 attempts" in process_result.stderr


def test_publish_docs_workflow_uses_retrying_publish_script() -> None:
    """Verify publish-docs.yaml checks out gh-pages and calls publish_docs.sh."""
    workflow = yaml.safe_load(PUBLISH_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["deploy-github-pages"]["steps"]

    assert not any(
        str(step.get("uses", "")).startswith("peaceiris/actions-gh-pages")
        for step in steps
    )
    assert any(
        str(step.get("uses", "")).startswith("actions/checkout@")
        and isinstance(step.get("with"), dict)
        and step["with"].get("ref") == "gh-pages"
        for step in steps
    )
    assert any(
        ".github/scripts/publish_docs.sh" in str(step.get("run", "")) for step in steps
    )
