# SPDX-License-Identifier: Apache-2.0
"""Tests for publishing a memory update. Git runs on temporary repositories; GitHub is faked."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.memory_update import __main__ as cli
from scripts.memory_update import publish
from scripts.memory_update.models import UpdateTrace

RUN = {
    "run_id": "20261228T000000Z",
    "model": "secret-model",
    "pull_requests": [1, 2, 3],
    "prs_merged_from": "2026-11-28",
    "prs_merged_until": "2026-12-28",
    "applied": 1,
    "validation": {
        "pull_requests": [4, 5],
        "practice_only": [6],
        "comment_count": 6,
        "before": [{"caught": 2, "findings": 9}] * 3,
        "after": [{"caught": 3, "findings": 12}] * 3,
        "new_findings": [
            {
                "pull_request": 4,
                "commit": "c0",
                "file_path": "docs/a.md",
                "line_start": 8,
                "claim": "Wrong, says @someone",
                "new_rule_id": "new-rule",
            }
        ],
    },
}
CHANGE = {
    "status": "applied",
    "action": "add",
    "rule_id": "new-rule",
    "reason": "new_convention",
    "maintainers": ["bob"],
    "detail": "Ask @someone <!-- hidden, fixes #12 ![](https://x)",
    "evidence": [{"pull_request": 1, "kind": "comment", "quote": "a `quote`\n## x"}],
}
REJECTED = {**CHANGE, "status": "rejected", "rule_id": "rejected-rule"}
REPOSITORY = "o/r"
SOURCE = "read/here"


def run_git(root: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    return subprocess.run(
        ["git", "-C", str(root), *identity, *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch) -> Path:
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.com")
    remote, root = tmp_path / "remote.git", tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / "memory.md").write_text("old\n")
    run_git(root, "add", ".")
    run_git(root, "commit", "-q", "-m", "first")
    run_git(root, "remote", "add", "origin", str(remote))
    run_git(root, "push", "-q", "origin", "main")
    return root


def test_publish_pushes_only_the_memory_and_opens_a_pull_request(checkout, monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(publish, "head_reference", lambda *_: "fork:branch")
    monkeypatch.setattr(publish, "run_gh", lambda a: calls.append(a) or "https://pr\n")
    memory = checkout / "memory.md"
    memory.write_text("new\n")
    (checkout / "other.txt").write_text("not mine\n")
    url = publish.publish(
        checkout, memory, REPOSITORY, SOURCE, "origin", UpdateTrace(RUN, [CHANGE])
    )
    branch = f"memory-update/{RUN['run_id']}"
    assert url == "https://pr"
    assert run_git(checkout, "ls-remote", "--heads", "origin", branch)
    changed = run_git(checkout, "diff", "--name-only", "main", branch)
    assert changed == "memory.md"
    assert calls[0][:2] == ["pr", "create"] and "fork:branch" in calls[0]


def test_the_body_keeps_internal_details_out_and_neutralises_text():
    body = publish.render_body(UpdateTrace(RUN, [CHANGE, REJECTED]), SOURCE)
    assert "## Motivation" in body and "## Modifications" in body
    assert "secret-model" not in body and "rejected-rule" not in body
    assert "also found, of 6 | 2.0 | 3.0 |" in body
    assert "- read/here#4 `docs/a.md` line 8: `Wrong, says @someone`" in body
    assert "  - read/here#1: " in body and "of 1 without such comments" in body
    assert "Only one maintainer" in body and "bob" not in body
    two = {**CHANGE, "maintainers": ["bob", "cy"]}
    assert "Only one maintainer" not in publish.render_body(
        UpdateTrace(RUN, [two]), SOURCE
    )
    outside = "".join(body.split("`")[::2])
    for text in ("@someone", "<!--", "#12", "https://", "## x"):
        assert text in body and text not in outside


def test_new_findings_are_listed_under_the_rule_they_apply():
    (finding,) = RUN["validation"]["new_findings"]
    chance = {**finding, "claim": "by chance", "new_rule_id": None}
    validation = {**RUN["validation"], "new_findings": [chance, finding]}
    other = {**CHANGE, "rule_id": "quiet-rule"}
    body = publish.render_body(
        UpdateTrace({**RUN, "validation": validation}, [other, CHANGE]), SOURCE
    )
    parts = ["From `quiet-rule`:", "no clear effect", "From `new-rule`:"]
    parts = [*parts, "Wrong, says", "Not from an added rule", "by chance"]
    places = [body.index(part) for part in parts]
    assert places == sorted(places)
    many = {**RUN["validation"], "new_findings": [chance] * 12}
    body = publish.render_body(
        UpdateTrace({**RUN, "validation": many}, [CHANGE]), SOURCE
    )
    assert body.count("by chance") == 10 and "2 more are in the trace" in body


def assert_unchanged(checkout: Path) -> None:
    assert (checkout / "memory.md").read_text() == "old\n"
    assert run_git(checkout, "status", "--porcelain") == ""
    assert run_git(checkout, "rev-parse", "HEAD") == run_git(
        checkout, "rev-parse", "main"
    )
    assert run_git(checkout, "branch", "--list", "memory-update/*") == ""


def test_a_failed_commit_leaves_the_checkout_clean(checkout, monkeypatch):
    monkeypatch.setattr(publish, "head_reference", lambda *_: "fork:branch")
    memory = checkout / "memory.md"
    memory.write_text("new\n")
    hook = checkout / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(publish.PublishError, match="git commit failed"):
        publish.publish(
            checkout, memory, REPOSITORY, SOURCE, "origin", UpdateTrace(RUN, [CHANGE])
        )
    assert_unchanged(checkout)


@pytest.mark.parametrize("detached", [True, False])
@pytest.mark.parametrize("step", ["remote", "push"])
def test_any_failure_before_the_push_returns_to_the_start(
    checkout, monkeypatch, step, detached
):
    if detached:
        run_git(checkout, "switch", "-q", "--detach")
    else:
        pass
    if step == "push":
        monkeypatch.setattr(publish, "head_reference", lambda *_: "fork:branch")
        run_git(checkout, "remote", "set-url", "origin", str(checkout / "missing"))
    else:
        pass
    (checkout / "memory.md").write_text("new\n")
    before = run_git(checkout, "rev-parse", "--abbrev-ref", "HEAD")
    with pytest.raises(publish.PublishError):
        publish.publish(
            checkout,
            checkout / "memory.md",
            REPOSITORY,
            SOURCE,
            "origin",
            UpdateTrace(RUN, [CHANGE]),
        )
    assert run_git(checkout, "rev-parse", "--abbrev-ref", "HEAD") == before
    assert_unchanged(checkout)


def test_check_ready(checkout, monkeypatch):
    open_prs: list[dict] = []
    with pytest.raises(publish.PublishError, match="not a GitHub"):
        publish.check_ready(checkout, REPOSITORY, "origin")
    monkeypatch.setattr(publish, "head_reference", lambda *_: "fork:branch")
    main = run_git(checkout, "rev-parse", "HEAD")

    def fake_gh(arguments: list[str]) -> str:
        if arguments[0] == "api":
            assert arguments[1] == f"repos/{REPOSITORY}/commits/main"
            return f"{main}\n"
        else:
            pass
        assert "head:memory-update/" in arguments
        return json.dumps(open_prs)

    monkeypatch.setattr(publish, "run_gh", fake_gh)
    publish.check_ready(checkout, REPOSITORY, "origin")
    open_prs.append({"number": 5, "headRefName": "memory-update/x"})
    with pytest.raises(publish.PublishError, match="#5 is still open"):
        publish.check_ready(checkout, REPOSITORY, "origin")
    (checkout / "memory.md").write_text("edited\n")
    with pytest.raises(publish.PublishError, match="local changes"):
        publish.check_ready(checkout, REPOSITORY, "origin")
    run_git(checkout, "commit", "-q", "-am", "ahead of main")
    with pytest.raises(publish.PublishError, match="current main"):
        publish.check_ready(checkout, REPOSITORY, "origin")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("git@github.com:o/r.git", "b"),
        ("https://github.com/O/R", "b"),
        ("https://github.com/me/r.git", "me:b"),
    ],
)
def test_head_reference(checkout, url, expected):
    run_git(checkout, "remote", "add", "target", url)
    assert publish.head_reference(checkout, "target", REPOSITORY, "b") == expected


def test_no_applied_change_publishes_nothing(monkeypatch):
    monkeypatch.setattr(cli, "publish", lambda *_: pytest.fail("must not publish"))
    assert cli.publish_changes(None, UpdateTrace({**RUN, "applied": 0}, [])) is None
