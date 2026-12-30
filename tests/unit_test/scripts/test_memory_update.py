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
from scripts.memory_update.propose import CHANGE_SCHEMA
from scripts.memory_update.validate import ValidationFailed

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


def comment(number: int, quote: str = QUOTE, author: str | None = None) -> Evidence:
    author = author or f"r{number}"
    return Evidence(pull_request=number, kind="comment", quote=quote, author=author)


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
        {"title": "---"},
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
    assert "merged before 2026-12-18" in memory
    run, removed, added = trace
    assert run["pull_requests"] == [1, 2, 3] and run["applied"] == 2
    for line in trace:
        assert line["model"] == "fake-model"
        assert (line["prs_merged_from"], line["prs_merged_until"]) == (
            "2026-11-25",
            "2026-12-18",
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


def test_the_latest_10_days_are_kept_for_the_validation():
    required = ["--model-file", "m.json", "--trace-path", "/elsewhere/t.jsonl"]
    arguments = cli.parse_arguments(["--until", "2026-12-28", *required])
    period = (str(arguments.since), str(arguments.learn_until))
    assert period == ("2026-11-18", "2026-12-18")


def test_add_needs_two_maintainers_or_one_on_three_pull_requests():
    needs = "2 maintainers, or from 1 on 3"
    assert problem(add(evidence=(comment(1), comment(2)))) is None
    assert needs in problem(add(evidence=(comment(1),)))
    assert needs in problem(add(evidence=(diff(1), diff(2), diff(3))))
    assert needs in problem(add(evidence=(comment(1), diff(2), diff(3))))
    same = (Comment(author="r", path=None, body=QUOTE),)
    prs = tuple(pull_request(n, comments=same) for n in (1, 2, 3))
    by_one = tuple(comment(n, author="r") for n in (1, 2, 3))
    assert problem(add(evidence=by_one), prs=prs) is None
    assert needs in problem(add(evidence=by_one[:2]), prs=prs)
    repeated = (by_one[0], by_one[0], by_one[0])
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
    both = "=== docs/a.md\n+new line of the page\n=== scripts/x.py\n+def check_every_link():"
    tool = pull_request(1, diff=both)
    assert "check or CI" in problem(delete("covered_by_tool", diff(1)), prs=(tool,))
    quoted = diff(1, "def check_every_link():")
    assert problem(delete("covered_by_tool", quoted), prs=(tool,)) is None
    assert "comparison" in problem(delete("agent_already_catches"))
    ablated = frozenset({"first-rule"})
    assert problem(delete("agent_already_catches"), ablated=ablated) is None
    assert "unknown rule" in problem(delete("convention_changed", rule_id="nope"))


@pytest.mark.parametrize("passed", [True, False])
def test_the_validation_uses_later_pull_requests_and_decides(
    run_cli, tmp_path, monkeypatch, passed
):
    result = {"passed": passed, "new_findings": []}
    periods: list[tuple] = []
    monkeypatch.setattr(cli, "make_cases", lambda *_: [])
    monkeypatch.setattr(cli, "validate", lambda *_: result)
    path = tmp_path / "exclude.json"
    path.write_text("[9]")
    options = ["--exclude-file", str(path), "--include-pr", "2"]
    for name in cli.VALIDATION_ARGUMENTS:
        options = [*options, f"--{name}", str(tmp_path / name)]
    real = fake_collect

    def record(repository, since, until, included, excluded):
        periods.append((str(since), str(until), included, excluded))
        return real(repository, since, until, included, excluded)

    monkeypatch.setitem(globals(), "fake_collect", record)
    change = json.loads(add().model_dump_json())
    code, memory, trace, _ = run_cli([change], *options)
    assert code == 0 and (memory != MEMORY) is passed
    assert periods == [
        ("2026-11-25", "2026-12-18", [2], {9}),
        ("2026-12-19", "2026-12-28", [], {9, 2}),
    ]
    assert trace[0]["validation"]["passed"] is passed
    assert trace[1]["status"] == ("applied" if passed else "blocked")
    assert trace[1]["maintainers"] == ["r1", "r2", "r3"]


def test_agreement_needs_each_maintainers_own_words():
    reply = Comment(author="cy", path=None, body=f"> {QUOTE}\n\nI disagree with this.")
    asked = Comment(author="bob", path=None, body=QUOTE)
    prs = (pull_request(1, comments=(asked, reply)),)
    both = (comment(1, author="bob"), comment(1, author="cy"))
    (checked,) = check_changes((add(evidence=both),), parse_memory(MEMORY), prs)
    assert checked.maintainers == ("bob",) and "2 maintainers" in (
        checked.rejected_because or ""
    )
    praise = tuple(
        Comment(author=n, path=None, body="Looks good to me") for n in ("bob", "cy")
    )
    stock = tuple(comment(1, "Looks good to me", n) for n in ("bob", "cy"))
    prs = (pull_request(1, comments=praise),)
    assert "no evidence quote" in problem(add(evidence=stock), prs=prs)


def test_one_run_cannot_empty_the_memory():
    text = "# M\n\n" + "\n\n".join(f"{n}. **Rule {n}.** x" for n in range(1, 7))
    memory = parse_memory(text)
    ids = [rule.rule_id for rule in memory.rules]
    same = tuple(delete("convention_changed", comment(1), rule_id=i) for i in ids)
    checked = check_changes(same, memory, PRS)
    assert [c.rejected_because is None for c in checked] == [True] + [False] * 5
    ablated = tuple(delete("agent_already_catches", rule_id=i) for i in ids)
    checked = check_changes(ablated, memory, PRS, frozenset(ids))
    assert sum(c.rejected_because is None for c in checked) == 3
    last = parse_memory("1. **Only.** x\n")
    (kept,) = check_changes(
        (delete("convention_changed", comment(1), rule_id="only"),), last, PRS
    )
    assert "last rule" in (kept.rejected_because or "")


def test_the_model_can_see_and_submit_an_ablated_rule(run_cli, tmp_path):
    reasons = CHANGE_SCHEMA["properties"]["reason"]["enum"]
    assert "agent_already_catches" in reasons
    path = tmp_path / "ablation.json"
    path.write_text('["first-rule"]')
    *_, sender = run_cli([], "--ablation-file", str(path))
    assert "# Rules not needed\n\nfirst-rule\n" in sender.user_text


def test_a_dropped_rule_is_traced_and_the_rest_is_validated_again(
    run_cli, tmp_path, monkeypatch
):
    validated: list[str] = []
    result = {"passed": True, "new_findings": [{}]}

    def fake_validate(validation, root, before, after, model, cases):
        validated.append(after)
        return result

    def judge(sender, validation, rules, findings, pull_requests):
        found = [rule.rule_id for rule in rules]
        judged = [
            {"rule_id": i, "not_followed": [7, 8, 9], "dropped": i == "bad-rule"}
            for i in found
        ]
        return judged, findings

    monkeypatch.setattr(cli, "make_cases", lambda *_: [])
    monkeypatch.setattr(cli, "validate", fake_validate)
    monkeypatch.setattr(cli, "judge_practice", judge)
    options: list[str] = []
    for name in cli.VALIDATION_ARGUMENTS:
        options = [*options, f"--{name}", str(tmp_path / name)]
    # An addition with a rule_id must still be judged, and dropped, under its own title.
    changes = [
        json.loads(add(title, rule_id="first-rule").model_dump_json())
        for title in ("Bad rule", "Good rule")
    ]
    code, memory, trace, _ = run_cli(changes, *options)
    assert code == 0 and "Good rule" in memory and "Bad rule" not in memory
    assert len(validated) == 2 and validated[-1] == memory
    assert [line["status"] for line in trace[1:]] == ["rejected", "applied"]
    assert "#7, #8, #9" in trace[1]["rejected_because"]
    assert [line["rule_id"] for line in trace[1:]] == ["bad-rule", "good-rule"]
    assert [line["old_text"] for line in trace[1:]] == [None, None]
    assert len(trace[0]["validation"]["earlier_rounds"]) == 1
    validated.clear()
    _, unchanged, trace, _ = run_cli(changes[:1], *options)
    assert unchanged == memory and trace[-2]["applied"] == 0 and len(validated) == 1


def test_the_reasons_are_traced_even_when_the_validation_breaks(
    run_cli, tmp_path, monkeypatch
):
    def broken(*_):
        raise ValidationFailed("a review failed")

    monkeypatch.setattr(cli, "make_cases", lambda *_: [])
    monkeypatch.setattr(cli, "validate", broken)
    options: list[str] = []
    for name in cli.VALIDATION_ARGUMENTS:
        options = [*options, f"--{name}", str(tmp_path / name)]
    deletion = delete("convention_changed", comment(1))
    changes = [json.loads(c.model_dump_json()) for c in (add(), deletion)]
    code, memory, trace, _ = run_cli(changes, *options)
    assert code == 1 and memory == MEMORY
    assert trace[0]["validation"]["error"] == "a review failed"
    found = [(c["action"], c["status"], c["reason"], c["detail"]) for c in trace[1:]]
    assert found == [
        ("delete", "blocked", "convention_changed", "why"),
        ("add", "blocked", "new_convention", "why"),
    ]


def test_a_drop_that_changes_nothing_stops_the_update(run_cli, tmp_path, monkeypatch):
    dropped = [{"rule_id": "unknown", "not_followed": [7], "dropped": True}]
    result = {"passed": True, "new_findings": [{}]}
    monkeypatch.setattr(cli, "make_cases", lambda *_: [])
    monkeypatch.setattr(cli, "validate", lambda *_: result)
    monkeypatch.setattr(cli, "judge_practice", lambda *_: (dropped, []))
    options: list[str] = []
    for name in cli.VALIDATION_ARGUMENTS:
        options = [*options, f"--{name}", str(tmp_path / name)]
    code, memory, trace, _ = run_cli([json.loads(add().model_dump_json())], *options)
    assert code == 1 and memory == MEMORY
    assert "not among the proposals" in trace[0]["validation"]["error"]


def test_parts_of_one_comment_delete_one_rule():
    said = (Comment(author="bob", path=None, body=f"{QUOTE}, and drop the second one"),)
    first = comment(1, author="bob")
    second = comment(1, "and drop the second one", "bob")
    changes = (
        delete("convention_changed", first),
        delete("convention_changed", second, rule_id="second-rule-here"),
        add(evidence=(second, comment(2))),
    )
    prs = (pull_request(1, comments=said), pull_request(2))
    checked = check_changes(changes, parse_memory(MEMORY), prs)
    assert [c.rejected_because is None for c in checked] == [True, False, True]


@pytest.mark.parametrize("commented", [True, False])
def test_pull_requests_without_a_case_are_sampled_for_the_practice_check(
    monkeypatch, commented
):
    labeled = [{"pull_request_number": 1}] if commented else []
    asked: list[tuple] = []

    def merged(validation, repository, pull_requests):
        numbers = sorted(found.number for found in pull_requests)
        asked.append((repository, numbers))
        return [{"pull_request_number": number} for number in numbers]

    monkeypatch.setattr(cli, "make_cases", lambda *_: labeled)
    monkeypatch.setattr(cli, "merged_cases", merged)
    required = ["--model-file", "m.json", "--trace-path", "/elsewhere/t.jsonl"]
    arguments = cli.parse_arguments([*required, "--practice-pull-requests", "9"])
    silent = (pull_request(4, comments=()), pull_request(5, comments=()))
    recent = Collected(PRS, 9, 5, (), 0, without_comments=silent)
    cases = cli.recent_cases(arguments, None, recent)
    if commented:
        assert asked == [("sgl-project/sglang-omni", [2, 3, 4, 5])]
        assert [case["pull_request_number"] for case in cases] == [1, 2, 3, 4, 5]
    else:
        assert cases == [] and asked == []


def test_the_update_can_be_opened_in_another_repository():
    required = ["--model-file", "m.json", "--trace-path", "/elsewhere/t.jsonl"]
    same = cli.parse_arguments(required)
    assert same.publish_repository == same.repository
    other = cli.parse_arguments([*required, "--publish-repository", "o/private"])
    assert other.publish_repository == "o/private"
    assert other.repository == same.repository
