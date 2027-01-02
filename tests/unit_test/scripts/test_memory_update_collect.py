# SPDX-License-Identifier: Apache-2.0
"""Tests for choosing pull requests and comments. GitHub is faked."""

from __future__ import annotations

import subprocess
from datetime import date

import pytest

from scripts.memory_update import collect

DAY = date(2026, 12, 1)


def said(login: str, body: str = "text", **changes) -> dict:
    values = {
        "author": {"login": login, "__typename": "User"},
        "authorAssociation": "MEMBER",
        "body": body,
    }
    return {**values, **changes}


def listed(*items: dict, total: int | None = None) -> dict:
    count = len(items) if total is None else total
    return {"totalCount": count, "nodes": list(items)}


def node(number: int = 1, **changes) -> dict:
    values = {
        "number": number,
        "title": "t",
        "mergedAt": "2026-12-01T00:00:00Z",
        "author": {"login": "ann"},
        "files": {"totalCount": 2, "nodes": [{"path": "docs/a.md"}, {"path": "a.py"}]},
        "comments": listed(said("bob", "general")),
        "reviews": listed(said("bob", "", state="APPROVED")),
        "reviewThreads": listed(
            {"path": "docs/a.md", "comments": listed(said("bob", "on docs"))},
            {"path": "a.py", "comments": listed(said("bob", "on code"))},
        ),
    }
    return {**values, **changes}


def review(login: str, **changes) -> dict:
    return {"reviews": listed(said(login, "", **{"state": "APPROVED", **changes}))}


@pytest.fixture
def github(monkeypatch):
    def use(*nodes: dict, files: tuple[str, ...] = ("docs/a.md", "a.py")):
        found = [{"filename": name, "patch": f"+{name}"} for name in files]
        monkeypatch.setattr(collect, "merged_on", lambda *_: list(nodes))
        monkeypatch.setattr(collect, "read_files", lambda *_: found)
        by_number = {n["number"]: n for n in nodes}
        monkeypatch.setattr(
            collect,
            "query",
            lambda _, **v: {"repository": {"pullRequest": by_number[v["number"]]}},
        )

    return use


def run(included=(), excluded=()) -> collect.Collected:
    return collect.collect("o/r", DAY, DAY, list(included), set(excluded))


@pytest.mark.parametrize(
    ("comment", "kept"),
    [
        (said("bob"), True),
        (said("ann"), False),
        (said("bob", authorAssociation="CONTRIBUTOR"), False),
        (said("github-actions"), False),
        (said("gemini-code-assist"), False),
        (said("bob", "[review-bot][P1] text"), False),
        (said("bob", "I agree with [review-bot]"), True),
        (said("x", author={"login": "x", "__typename": "Bot"}), False),
        (said("x", author=None), False),
        (said("bob", " "), False),
    ],
)
def test_only_comments_by_another_maintainer_count(github, comment, kept):
    thread = {"path": "docs/a.md", "comments": listed(comment)}
    github(node(reviewThreads=listed(thread)))
    assert len(run().pull_requests) == int(kept)


@pytest.mark.parametrize(
    ("reviews", "approved"),
    [
        (review("bob"), True),
        (review("ann"), False),
        (review("bob", state="COMMENTED"), False),
        (review("bob", state="DISMISSED"), False),
        (review("bob", authorAssociation="CONTRIBUTOR"), False),
        (review("github-actions"), False),
    ],
)
def test_only_an_approval_by_another_maintainer_counts(github, reviews, approved):
    github(node(**reviews))
    found = run()
    assert [pr.number for pr in found.pull_requests] == ([1] if approved else [])
    assert found.not_approved == (() if approved else (1,))


def test_a_mixed_pull_request_keeps_comments_on_documentation_lines_only(github):
    github(node())
    (pr,) = run().pull_requests
    assert [(c.author, c.path, c.body) for c in pr.comments] == [
        ("bob", "docs/a.md", "on docs")
    ]
    assert "+docs/a.md" in pr.diff and "+a.py" not in pr.diff


def test_a_documentation_only_pull_request_keeps_general_comments(github):
    github(node(), files=("docs/a.md",))
    (pr,) = run().pull_requests
    assert "general" in [c.body for c in pr.comments]


def test_excluded_and_unrelated_pull_requests_are_left_out(github):
    code = {"totalCount": 1, "nodes": [{"path": "README.md"}]}
    github(node(1), node(2), node(3, files=code))
    found = run(excluded=[2])
    assert [pr.number for pr in found.pull_requests] == [1]
    assert (found.merged_count, found.documentation_count) == (3, 2)
    assert found.excluded_count == 1


def test_an_included_pull_request_adds_the_code_diff_but_not_code_comments(github):
    github(node(1))
    (pr,) = run(included=[1]).pull_requests
    assert "+a.py" in pr.diff and [c.body for c in pr.comments] == ["on docs"]
    with pytest.raises(collect.CollectError, match="also excluded"):
        run(included=[1], excluded=[1])
    assert [pr.number for pr in run(included=[1, 1]).pull_requests] == [1]
    github(node(1, mergedAt=None))
    with pytest.raises(collect.CollectError, match="not merged"):
        run(included=[1])
    github(node(1, **review("ann")))
    with pytest.raises(collect.CollectError, match="approved"):
        run(included=[1])


def test_every_result_page_is_read(monkeypatch):
    def page(number: int, following: bool) -> dict:
        info = {"hasNextPage": following, "endCursor": "next"}
        return {"search": {"issueCount": 2, "pageInfo": info, "nodes": [node(number)]}}

    pages = {None: page(1, True), "next": page(2, False)}
    monkeypatch.setattr(collect, "query", lambda _, **v: pages[v.get("after")])
    assert [n["number"] for n in collect.merged_on("o/r", DAY)] == [1, 2]


def test_gh_is_retried_and_its_failure_reported(monkeypatch):
    replies = [(1, "", "busy"), (0, "ok", "")]

    def fake(command, **_):
        code, out, error = replies.pop(0)
        return subprocess.CompletedProcess(command, code, out, error)

    monkeypatch.setattr(collect.subprocess, "run", fake)
    assert collect.run_gh(["api"], attempts=2) == "ok"
    replies.append((1, "", "down"))
    with pytest.raises(collect.CollectError, match="down"):
        collect.run_gh(["api"])


def test_a_pull_request_with_many_reviews_is_read_again(github, monkeypatch):
    remark = said("bob", "", state="COMMENTED")
    first = node(1, reviews=listed(remark, total=67))
    github(first)
    full = node(1, **review("bob"))
    monkeypatch.setattr(collect, "fetch_node", lambda *_: full)
    found = run()
    assert [pr.number for pr in found.pull_requests] == [1] and found.cut == ()
    monkeypatch.setattr(collect, "fetch_node", lambda *_: first)
    assert run().cut == (1,)


def test_approved_pull_requests_without_usable_comments_are_kept_apart(github):
    silent = {"comments": listed(), "reviewThreads": listed()}
    on_code = listed({"path": "a.py", "comments": listed(said("bob", "on code"))})
    github(
        node(1),
        node(2, **silent),
        node(3, **{**silent, "reviewThreads": on_code}),
        node(4, **{**silent, **review("ann")}),
    )
    found = run()
    assert [pr.number for pr in found.pull_requests] == [1]
    assert [pr.number for pr in found.without_comments] == [2, 3]


def test_checks_come_first_in_the_diff_of_an_included_pull_request(github):
    github(node(1), files=("docs/a.md", "scripts/check.py"))
    (pr,) = run(included=[1]).pull_requests
    assert pr.diff.index("=== scripts/check.py") < pr.diff.index("=== docs/a.md")
