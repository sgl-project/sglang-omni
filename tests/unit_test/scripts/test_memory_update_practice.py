# SPDX-License-Identifier: Apache-2.0
"""Tests for dropping rules that merged pull requests do not follow. The model is faked."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.docs_review.transport import (
    ReviewerError,
    ToolCall,
    ToolCallFunction,
    ToolChatTurn,
)
from scripts.memory_update import practice
from scripts.memory_update.memory_file import make_rule
from scripts.memory_update.validate import Validation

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


def judge(
    monkeypatch, judgements: list[dict], numbers=(1, 2, 3)
) -> tuple[list[dict], list[dict]]:
    monkeypatch.setattr(practice, "merged_heads", lambda _, n: dict.fromkeys(n, "c0"))
    monkeypatch.setattr(practice, "merged_page", lambda *_: "page")
    findings = [
        {"pull_request": n, "file_path": "docs/a.md", "claim": "c"} for n in numbers
    ]
    cases = [
        {"pull_request_number": n, "labeled_defects": [{"note": f"bob: {REQUEST}"}]}
        for n in numbers
    ]
    setup = Validation(Path("clone"), "origin", Path("o"), Path("m"), Path("b"))
    return practice.judge_practice(
        FakeSender(judgements), setup, (RULE, OTHER), findings, cases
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
