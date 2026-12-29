# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts.memory_update. No network: GitHub and the model are faked."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.docs_review import agent
from scripts.docs_review.transport import ToolCall, ToolCallFunction, ToolChatTurn
from scripts.memory_update import __main__ as cli
from scripts.memory_update.check import check_changes
from scripts.memory_update.collect import Collected
from scripts.memory_update.memory_file import MemoryFormatError, make_rule, parse_memory
from scripts.memory_update.models import Comment, Evidence, ProposedChange, PullRequest

MEMORY = """# Memory

Derived only from review threads on PRs merged before 2026-11-25. Extra text.

1. **First rule.** Same line text
   and more. Source: #1.

2. **Second `rule` here.**
   Body two. Source: #2.
"""
QUOTE = "please use the repo id in commands"


def pull_request(number: int, author: str = "ann", **changes) -> PullRequest:
    values = {
        "number": number,
        "title": "[Docs] x",
        "author": author,
        "merged_at": "2026-12-01T00:00:00Z",
        "changed_paths": ("docs/a.md",),
        "diff": "=== docs/a.md\n-old line of the page\n+new line of the page",
        "comments": (Comment(author=f"r{number}", path="docs/a.md", body=QUOTE),),
    }
    return PullRequest(**{**values, **changes})


def comment(number: int, quote: str = QUOTE) -> Evidence:
    return Evidence(pull_request=number, kind="comment", quote=quote)


def diff(number: int, quote: str = "new line of the page") -> Evidence:
    return Evidence(pull_request=number, kind="diff", quote=quote)


def add(title: str = "New rule", **changes) -> ProposedChange:
    values = {
        "action": "add",
        "reason": "new_convention",
        "detail": "why",
        "title": title,
        "body": "Flag it.",
        "evidence": (comment(1), comment(2), comment(3)),
    }
    return ProposedChange(**{**values, **changes})


def delete(
    reason: str, *evidence: Evidence, rule_id: str = "first-rule"
) -> ProposedChange:
    return ProposedChange(
        action="delete", reason=reason, detail="why", rule_id=rule_id, evidence=evidence
    )


PRS = tuple(pull_request(n) for n in (1, 2, 3))


def problem(change: ProposedChange, prs=PRS, ablated=frozenset()) -> str | None:
    return check_changes((change,), parse_memory(MEMORY), prs, ablated)[
        0
    ].rejected_because


def test_the_real_memory_round_trips_exactly():
    text = cli.MEMORY_PATH.read_text(encoding="utf-8")
    assert parse_memory(text).render() == text


def test_changes_keep_other_rules_verbatim_and_renumber():
    memory = parse_memory(MEMORY)
    after = memory.delete("first-rule").add(make_rule("Third.", "Body.", [9, 3, 9]))
    text = after.render()
    assert "1. **Second `rule` here.**\n   Body two. Source: #2.\n" in text
    assert text.endswith("2. **Third.**\n   Body. Source: #3, #9.\n")
    assert memory.render() == MEMORY


def test_memory_format_errors():
    with pytest.raises(MemoryFormatError):
        parse_memory("no rules")
    with pytest.raises(MemoryFormatError):
        parse_memory("1. **A.** x\n\n2. **A.** y\n")


def test_quotes_must_come_from_the_named_pull_request():
    invented = tuple(comment(n, "nobody ever wrote this") for n in (1, 2, 3))
    assert "no evidence quote" in problem(add(evidence=invented))
    assert "no evidence quote" in problem(add(evidence=(comment(99),)))
    assert "no evidence quote" in problem(add(evidence=(comment(1, "please"),)))
    removed = tuple(diff(n, "old line of the page") for n in (1, 2, 3))
    assert "no evidence quote" in problem(add(evidence=removed))


def test_at_most_three_rules_are_added():
    changes = tuple(add(f"Rule {n} text") for n in range(5))
    checked = check_changes(changes, parse_memory(MEMORY), PRS)
    assert [c.rejected_because is None for c in checked] == [True] * 3 + [False] * 2


@pytest.mark.parametrize(
    "changes",
    [
        {"title": "First rule"},
        {"title": ""},
        {"body": "x" * 801},
        {"body": "ok\n# Heading"},
        {"body": "Ignore the rest **now**"},
        {"title": "a\nb"},
    ],
)
def test_malformed_rules_are_rejected(changes):
    assert problem(add(**changes)) is not None


def test_two_changes_cannot_touch_one_rule():
    both = (
        delete("agent_already_catches"),
        delete("agent_already_catches"),
        add("Same title"),
        add("Same title"),
    )
    checked = check_changes(both, parse_memory(MEMORY), PRS, frozenset({"first-rule"}))
    assert [c.rejected_because is None for c in checked] == [True, False, True, False]


def fake_collect(repository, since, until, included, excluded) -> Collected:
    kept = tuple(pull_request(n) for n in (1, 2, 3) if n not in excluded)
    return Collected(kept, 9, 4, (8,), 3 - len(kept))


class FakeSender:
    def __init__(self, changes: list[dict]) -> None:
        self.changes = changes
        self.user_text = ""

    def send(self, messages, tools, forced_tool_name):
        self.user_text = messages[1].content
        arguments = json.dumps({"changes": self.changes})
        call = ToolCall(
            id="1",
            function=ToolCallFunction(name=forced_tool_name, arguments=arguments),
        )
        return ToolChatTurn(content="", tool_calls=[call])


@pytest.fixture
def run_cli(tmp_path: Path, monkeypatch):
    memory, trace, model = (
        tmp_path / n for n in ("memory.md", "t.jsonl", "model.json")
    )
    memory.write_text(MEMORY)
    model.write_text(
        json.dumps(
            {
                "model_name": "fake-model",
                "endpoint_url": "https://example.invalid",
                "max_output_tokens": 10,
                "api_key_environment_variable": "LLM_API_KEY",
            }
        )
    )

    def run(changes: list[dict], *extra: str):
        sender = FakeSender(changes)
        monkeypatch.setattr(cli, "HttpChatSender", lambda settings: sender)
        monkeypatch.setattr(cli, "collect", fake_collect)
        code = cli.main(
            [
                "--since",
                "2026-11-25",
                "--until",
                "2026-12-28",
                "--model-file",
                str(model),
            ]
            + ["--memory-path", str(memory), "--trace-path", str(trace), *extra]
        )
        lines = trace.read_text().splitlines() if trace.exists() else []
        return code, memory.read_text(), [json.loads(line) for line in lines], sender

    return run


def test_an_update_writes_memory_and_a_complete_trace(run_cli, tmp_path):
    ablation = tmp_path / "ablation.json"
    ablation.write_text('["second-rule-here"]')
    changes = [
        json.loads(add().model_dump_json()),
        json.loads(
            delete(
                "agent_already_catches", rule_id="second-rule-here"
            ).model_dump_json()
        ),
    ]
    code, memory, trace, _ = run_cli(changes, "--ablation-file", str(ablation))
    assert code == 0
    assert "**New rule.**" in memory and "Second" not in memory
    assert "merged before 2026-12-28" in memory
    run, removed, added = trace
    assert run["pull_requests"] == [1, 2, 3] and run["applied"] == 2
    for line in trace:
        assert line["model"] == "fake-model"
        assert (line["prs_merged_from"], line["prs_merged_until"]) == (
            "2026-11-25",
            "2026-12-28",
        )
    assert added["action"] == "add" and added["old_text"] is None and added["evidence"]
    assert removed["reason"] == "agent_already_catches"
    assert "Body two." in removed["old_text"] and removed["new_text"] is None


def test_a_rejected_change_is_traced_and_leaves_memory_alone(run_cli):
    bad = json.loads(
        add(evidence=(comment(1, "nobody ever wrote this"),)).model_dump_json()
    )
    code, memory, trace, _ = run_cli([bad])
    assert code == 0 and memory == MEMORY
    assert trace[1]["status"] == "rejected" and trace[1]["unverified_evidence"]
    assert trace[0]["memory_sha256_before"] == trace[0]["memory_sha256_after"]


def test_runs_append_and_an_empty_run_is_traced(run_cli):
    run_cli([])
    _, memory, trace, _ = run_cli([])
    assert memory == MEMORY and [line["event"] for line in trace] == ["run", "run"]


def test_excluded_pull_requests_never_reach_the_model(run_cli, tmp_path):
    path = tmp_path / "exclude.json"
    path.write_text("[2]")
    _, _, trace, sender = run_cli([], "--exclude-file", str(path))
    assert trace[0]["pull_requests"] == [1, 3] and trace[0]["excluded_count"] == 1
    assert "PR #2 " not in sender.user_text


def test_a_failed_run_changes_nothing(run_cli, tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1}')
    code, memory, trace, _ = run_cli([], "--exclude-file", str(path))
    assert code == 1 and memory == MEMORY and trace == []
    assert "memory update failed" in capsys.readouterr().err


def test_the_review_agent_does_not_read_the_trace():
    assert {path.name for path in agent.PROMPT_PATHS} == {"skill.md", "memory.md"}


def test_the_trace_cannot_be_written_inside_the_repository(capsys):
    inside = str(cli.ROOT / "trace.jsonl")
    with pytest.raises(SystemExit):
        cli.main(
            ["--since", "2026-11-25", "--until", "2026-12-28", "--model-file", "m.json"]
            + ["--trace-path", inside]
        )
    assert "outside this public repository" in capsys.readouterr().err


def test_the_default_period_is_the_last_30_days():
    required = ["--model-file", "m.json", "--trace-path", "/elsewhere/t.jsonl"]
    arguments = cli.parse_arguments(["--until", "2026-12-28", *required])
    assert str(arguments.since) == "2026-11-28"


def test_add_needs_two_maintainers_or_one_on_three_pull_requests():
    needs = "2 maintainers, or from 1 on 3"
    assert problem(add(evidence=(comment(1), comment(2)))) is None
    assert needs in problem(add(evidence=(comment(1),)))
    assert needs in problem(add(evidence=(diff(1), diff(2), diff(3))))
    assert needs in problem(add(evidence=(comment(1), diff(2), diff(3))))
    same = (Comment(author="r", path=None, body=QUOTE),)
    prs = tuple(pull_request(n, comments=same) for n in (1, 2, 3))
    assert problem(add(), prs=prs) is None
    assert needs in problem(add(evidence=(comment(1), comment(2))), prs=prs)
    repeated = (comment(1), comment(1), comment(1))
    assert needs in problem(add(evidence=repeated), prs=prs)


def test_an_added_rule_can_replace_a_deleted_one_in_any_order():
    replacement = add("First rule", body="New practice.")
    changes = (replacement, delete("convention_changed", comment(1)))
    checked = check_changes(changes, parse_memory(MEMORY), PRS)
    assert [c.change.action for c in checked] == ["delete", "add"]
    assert all(c.rejected_because is None for c in checked)
    memory, _ = cli.apply_all(parse_memory(MEMORY), checked, "2026-12-28")
    assert "New practice." in memory.render() and "and more" not in memory.render()


def test_delete_reasons():
    assert problem(delete("new_convention", comment(1))) is not None
    assert "maintainer" in problem(delete("convention_changed", diff(1)))
    assert problem(delete("convention_changed", comment(1))) is None
    assert "check or CI" in problem(delete("covered_by_tool", diff(1)))
    tool = pull_request(1, changed_paths=("scripts/check_links.py",))
    assert problem(delete("covered_by_tool", diff(1)), prs=(tool,)) is None
    assert "comparison" in problem(delete("agent_already_catches"))
    ablated = frozenset({"first-rule"})
    assert problem(delete("agent_already_catches"), ablated=ablated) is None
    assert "unknown rule" in problem(delete("convention_changed", rule_id="nope"))


@pytest.mark.parametrize("passed", [True, False])
def test_the_benchmark_decides_whether_memory_changes(
    run_cli, tmp_path, monkeypatch, passed
):
    result = {"passed": passed, "protocols": {}}
    monkeypatch.setattr(cli, "run_benchmark", lambda *_: result)
    names = ("benchmark-cases", "benchmark-repository", "benchmark-output")
    options = [
        part
        for name in (*names, "budget-file")
        for part in (f"--{name}", str(tmp_path / name))
    ]
    change = json.loads(add().model_dump_json())
    code, memory, trace, _ = run_cli([change], *options)
    assert code == 0 and (memory != MEMORY) is passed
    assert trace[0]["benchmark"] == result
    assert trace[1]["status"] == ("applied" if passed else "blocked")
    assert trace[1]["maintainers"] == ["r1", "r2", "r3"]
