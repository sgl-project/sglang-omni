# SPDX-License-Identifier: Apache-2.0
"""Tests for dropping rules that merged pull requests do not follow. The model is faked."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.docs_review.mine import PullRequestRecord, TextHistory
from scripts.docs_review.transport import (
    ReviewerError,
    ToolCall,
    ToolCallFunction,
    ToolChatTurn,
)
from scripts.memory_update import practice
from scripts.memory_update.memory_file import make_rule
from scripts.memory_update.models import Comment, PullRequest
from scripts.memory_update.validate import Validation, ValidationFailed

RULE = make_rule("Link the runs", "Flag it.", [1])
OTHER = make_rule("Other rule", "Flag it.", [2])
REQUEST = "please link the run behind these numbers"


class FakeSender:
    def __init__(self, judgements: list[dict]) -> None:
        self.judgements = judgements

    def send(self, messages, tools, name):
        self.text = messages[1].content
        arguments = json.dumps({"judgements": self.judgements})
        call = ToolCall(
            id="1", function=ToolCallFunction(name=name, arguments=arguments)
        )
        return ToolChatTurn(content="", tool_calls=[call])


def judgement(finding: int, **changes) -> dict:
    values = {"finding": finding, "rule_id": RULE.rule_id, "still_broken": True}
    return {**values, "maintainer_quote": "", **changes}


def pull_request(number: int, body: str | None = None) -> PullRequest:
    said = () if body is None else (Comment(author="bob", path=None, body=body),)
    return PullRequest(
        number=number,
        title="t",
        author="ann",
        merged_at="2026-12-20T00:00:00Z",
        changed_paths=(),
        diff="",
        comments=said,
    )


def judge(
    monkeypatch, judgements: list[dict], numbers=(1, 2, 3), body: str = REQUEST
) -> tuple[list[dict], list[dict]]:
    monkeypatch.setattr(practice, "merged_heads", lambda _, n: dict.fromkeys(n, "c0"))
    monkeypatch.setattr(practice, "merged_page", lambda *_: "page")
    findings = [
        {"pull_request": n, "file_path": "docs/a.md", "claim": "c"} for n in numbers
    ]
    pull_requests = tuple(pull_request(n, body) for n in sorted(set(numbers)))
    setup = Validation(Path("clone"), "origin", Path("o"), Path("m"), Path("b"))
    return practice.judge_practice(
        FakeSender(judgements), setup, (RULE, OTHER), findings, pull_requests
    )


@pytest.mark.parametrize(
    ("third", "dropped"),
    [
        ({}, True),
        ({"still_broken": False}, False),
        ({"rule_id": "none"}, False),
        ({"maintainer_quote": REQUEST}, False),
        ({"maintainer_quote": "nobody wrote this sentence here"}, True),
    ],
)
def test_a_rule_is_dropped_only_when_three_merges_break_it_unnoticed(
    monkeypatch, third, dropped
):
    judged = [judgement(1), judgement(2), judgement(3, **third)]
    (first, other), linked = judge(monkeypatch, judged)
    assert first["dropped"] is dropped and other["dropped"] is False
    expected = None if third.get("rule_id") == "none" else RULE.rule_id
    assert linked[2]["new_rule_id"] == expected


def test_several_findings_in_one_pull_request_count_once(monkeypatch):
    judged = [judgement(n) for n in (1, 2, 3)]
    (first, _), _ = judge(monkeypatch, judged, numbers=(1, 1, 2))
    assert first["not_followed"] == [1, 2] and first["dropped"] is False


def test_every_finding_must_be_judged(monkeypatch):
    with pytest.raises(ReviewerError, match="every finding"):
        judge(monkeypatch, [judgement(1), judgement(1), judgement(2)])


def test_the_merged_version_is_read_even_when_lines_moved(tmp_path):
    remote, clone = tmp_path / "remote", tmp_path / "clone"

    def run(root: Path, *arguments: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", "-C", str(root), *identity, *arguments], check=True)

    for root in (remote, clone):
        root.mkdir()
        run(root, "init", "-q")
    added = [f"line {n}" for n in range(200)]
    (remote / "a.md").write_text("\n".join([*added, "| numbers | 5 |", "Runs: link"]))
    run(remote, "add", ".")
    run(remote, "commit", "-q", "-m", "x")
    run(remote, "update-ref", "refs/pull/7/head", "HEAD")
    setup = Validation(clone, str(remote), tmp_path, tmp_path, tmp_path)
    heads = practice.merged_heads(setup, {7})
    finding = {"file_path": "a.md", "line_start": 3, "quote": "| numbers | 5 |"}
    page = practice.merged_page(clone, heads[7], finding)
    assert "Runs: link" in page and "line 3\n" not in page
    gone = practice.merged_page(clone, heads[7], {**finding, "file_path": "b.md"})
    assert "not in the merged version" in gone
    shorter = {**finding, "line_start": 9000, "quote": "gone"}
    assert "Runs: link" in practice.merged_page(clone, heads[7], shorter)


@pytest.mark.parametrize(
    ("body", "quote", "asked"),
    [
        (f"{'x' * 700} {REQUEST}", REQUEST, True),
        (f"> {REQUEST}\n\nI disagree with this.", REQUEST, False),
        ("ok", "bob: [on removed lines] ok", False),
    ],
)
def test_only_the_whole_own_words_of_a_maintainer_ask_for_a_rule(
    monkeypatch, body, quote, asked
):
    judged = [judgement(n, maintainer_quote=quote) for n in (1, 2, 3)]
    (first, _), _ = judge(monkeypatch, judged, body=body)
    assert (first["asked_for"] == [1, 2, 3]) is asked
    assert first["dropped"] is not asked


def test_many_findings_are_judged_in_several_questions(monkeypatch):
    questions: list[int] = []

    def answer(sender, text: str, count: int) -> tuple[practice.Judgement, ...]:
        questions.append(count)
        return tuple(
            practice.Judgement(
                **judgement(n, rule_id=RULE.rule_id if n == 1 else "none")
            )
            for n in range(1, count + 1)
        )

    monkeypatch.setattr(practice, "ask", answer)
    (first, _), linked = judge(monkeypatch, [], numbers=tuple(range(1, 26)))
    assert questions == [10, 10, 5]
    assert first["not_followed"] == [1, 11, 21] and first["dropped"]
    found = [f["pull_request"] for f in linked if f["new_rule_id"]]
    assert found == [1, 11, 21]


def test_the_sample_is_stable_and_bounded():
    pull_requests = tuple(pull_request(n) for n in range(50))
    chosen = practice.sample(pull_requests, 20)
    assert len({found.number for found in chosen}) == 20
    assert practice.sample(pull_requests[::-1], 20) == chosen
    assert len(practice.sample(pull_requests[:3], 20)) == 3
    assert practice.sample(pull_requests, 0) == ()
    assert len(practice.sample(pull_requests, None)) == 50


def test_a_pull_request_without_comments_is_reviewed_as_merged(monkeypatch):
    when = datetime(2026, 12, 20, tzinfo=UTC)
    base, head = "a" * 40, "b" * 40

    def record(_, repository: str, number: int) -> PullRequestRecord:
        assert repository == "o/r"
        return PullRequestRecord(
            repo=repository,
            number=number,
            title=TextHistory(current="t"),
            author="ann",
            created_at=when,
            merged_at=when,
            base_ref="other" if number == 9 else "main",
            body=TextHistory(current="the description"),
        )

    changed = {7: ["docs/a.md"], 8: []}
    heads = {7: head, 8: "c" * 40, 9: head}
    monkeypatch.setattr(practice, "fetch_record", record)
    monkeypatch.setattr(practice, "merged_heads", lambda *_: heads)
    monkeypatch.setattr(practice, "merge_base", lambda *_: base)
    monkeypatch.setattr(
        practice,
        "changed_documentation",
        lambda _, __, commit: changed[7 if commit == head else 8],
    )
    setup = Validation(Path("clone"), "origin", Path("o"), Path("m"), Path("b"))
    found = (pull_request(7), pull_request(8), pull_request(9))
    (case,) = practice.merged_cases(setup, "o/r", found)
    assert (case["sample_id"], case["pull_request_number"]) == ("pr7-merged", 7)
    assert (case["base_commit_sha"], case["head_commit_sha"]) == (base, head)
    assert case["labeled_defects"] == []

    def unreadable(*_):
        raise RuntimeError("no such commit")

    monkeypatch.setattr(practice, "merge_base", unreadable)
    with pytest.raises(ValidationFailed, match="#7 could not be read"):
        practice.merged_cases(setup, "o/r", found)
