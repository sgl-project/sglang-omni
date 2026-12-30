# SPDX-License-Identifier: Apache-2.0
"""Tests for the validation of a memory update. The reviewer is faked."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.docs_review.agent import agent_fingerprint, read_tool_prompt
from scripts.docs_review.models import ModelSettings
from scripts.memory_update import __main__ as cli
from scripts.memory_update import validate as module
from scripts.memory_update.models import Comment, PullRequest
from scripts.memory_update.validate import Validation, ValidationFailed

MODEL = ModelSettings(
    model_name="fake",
    endpoint_url="https://example.invalid",
    max_output_tokens=10,
    api_key_environment_variable="LLM_API_KEY",
)


def place(line: int, path: str = "docs/a.md", **changes) -> dict:
    values = {"file_path": path, "line_start": line, "line_end": line + 2}
    return {**values, "rule_id": "R", "quote": "q", "claim": f"claim {line}", **changes}


def case(name: str = "a", **changes) -> dict:
    values = {
        "sample_id": name,
        "pull_request_number": 7,
        "head_commit_sha": "c0",
        "title": "t",
        "labeled_defects": [{**place(10), "note": "bob: secret comment"}],
        "ignored_rule_ids": ["IGNORED"],
    }
    return {**values, **changes}


CASES = [case("a"), case("b", pull_request_number=8)]


@pytest.fixture
def reviewer(tmp_path: Path, monkeypatch):
    """Records each replay and writes the files a run leaves. findings maps memory to findings."""
    calls: list[str] = []
    settings = {"complete": 2, "model": MODEL, "code": "v1"}
    findings = {"old": [place(10)], "new": [place(10)]}

    def fake(framework: Path, arguments: list[str]) -> str:
        memory = (framework / module.MEMORY_FILE).read_text().strip()
        if arguments[0] == "-c":
            return f"prompt-of-{memory}"
        value = {k: v for k, v in zip(arguments, arguments[1:]) if k.startswith("--")}
        output = Path(value["--output-directory"])
        assert not output.exists(), "a failed run must not be continued"
        assert value["--remote"] == "upstream"
        text = Path(value["--cases"]).read_text()
        assert "secret comment" not in text
        calls.append(memory)
        for entry in json.loads(text):
            folder = output / entry["sample_id"]
            folder.mkdir(parents=True)
            report = {"findings": findings[memory]}
            (folder / "report.json").write_text(json.dumps(report))
        record = {
            "prompt_versions": [f"prompt-of-{memory}"],
            "model_settings": settings["model"].model_dump(
                exclude={"api_key_environment_variable"}
            ),
            "complete_case_count": settings["complete"],
        }
        (output / "baseline.json").write_text(json.dumps(record))
        (output / "cases.json").write_text(text)
        return ""

    def export(root: Path, memory_text: str, target: Path) -> None:
        path = target / module.MEMORY_FILE
        path.parent.mkdir(parents=True)
        path.write_text(memory_text)

    monkeypatch.setattr(module, "run_python", fake)
    monkeypatch.setattr(module, "export_reviewer", export)
    monkeypatch.setattr(module, "reviewer_files", lambda _: settings["code"])
    files = (tmp_path / "model.json", tmp_path / "budget.json")
    setup = Validation(tmp_path / "clone", "upstream", tmp_path / "runs", *files)
    return setup, calls, settings, findings


def run(setup: Validation, cases=CASES, model: ModelSettings = MODEL) -> dict:
    return module.validate(setup, Path("root"), "old", "new", model, cases)


def test_comments_stay_away_from_the_reviewer_and_finished_runs_are_reused(reviewer):
    setup, calls, _, _ = reviewer
    result = run(setup)
    assert result["passed"] and result["comment_count"] == 2
    assert result["pull_requests"] == [7, 8]
    assert [r["caught"] for r in result["after"]] == [2, 2, 2]
    assert sorted(calls) == ["new"] * 3 + ["old"] * 3
    run(setup)
    assert len(calls) == 6


def test_missing_more_maintainer_comments_fails_but_extra_findings_do_not(reviewer):
    setup, _, _, findings = reviewer
    findings["new"] = [place(10), place(100), place(200)]
    assert run(setup)["passed"]
    setup = Validation(**{**vars(setup), "output": setup.output / "x"})
    findings["new"] = [place(100)]
    result = run(setup)
    assert result["passed"] is False
    assert [r["caught"] for r in result["after"]] == [0, 0, 0]


def test_without_a_recent_comment_the_update_does_not_pass(reviewer):
    setup, calls, _, _ = reviewer
    assert run(setup, cases=[])["passed"] is False and calls == []


def write_run(folder: Path, *findings: dict) -> Path:
    (folder / "a").mkdir(parents=True)
    (folder / "a" / "report.json").write_text(json.dumps({"findings": findings}))
    return folder


def test_only_repeated_findings_of_the_proposed_memory_are_shown(tmp_path):
    ignored = place(400, rule_id="IGNORED")
    before = [write_run(tmp_path / "b1", place(10)), write_run(tmp_path / "b2")]
    after = [
        write_run(tmp_path / "a1", place(11), place(100), place(200), ignored),
        write_run(tmp_path / "a2", place(101), place(10, "docs/b.md"), ignored),
        write_run(tmp_path / "a3", place(12, "docs/b.md"), ignored),
    ]
    shown = module.new_findings(before, after, [case()])
    assert [(f["file_path"], f["line_start"]) for f in shown] == [
        ("docs/a.md", 100),
        ("docs/b.md", 10),
    ]


def test_an_incomplete_run_stops_the_update_and_is_repeated(reviewer):
    setup, _, settings, _ = reviewer
    settings["complete"] = 1
    with pytest.raises(ValidationFailed, match="incomplete"):
        run(setup)
    settings["complete"] = 2
    assert run(setup)["passed"], "the next update repeats the failed runs"
    settings["model"] = MODEL.model_copy(update={"model_name": "other"})
    with pytest.raises(ValidationFailed, match="another model"):
        run(Validation(**{**vars(setup), "output": setup.output / "x"}))


def test_runs_are_repeated_when_anything_they_depend_on_changes(reviewer):
    setup, calls, settings, _ = reviewer

    def replays(cases=CASES, model: ModelSettings = MODEL) -> int:
        calls.clear()
        run(setup, cases, model)
        return len(calls)

    assert (replays(), replays()) == (6, 0)
    assert replays([case("a", title="edited"), CASES[1]]) == 6
    settings["code"] = "v2"
    assert replays() == 6
    settings["model"] = MODEL.model_copy(update={"model_name": "other"})
    assert replays(model=settings["model"]) == 6


def test_only_comments_by_maintainers_are_targets(tmp_path, monkeypatch):
    def comment(name: str, text: str = "text") -> dict:
        return {**place(1), "note": f"{name}: {text}"}

    mined = [
        case("pr7-r1", labeled_defects=[comment("bob"), comment("stranger")]),
        case("pr7-r2", labeled_defects=[comment("stranger")]),
        case("pr7-r3", labeled_defects=[comment("bob", "[on removed lines] text")]),
        case("pr7-r4", labeled_defects=[comment("bob", "[review-bot][P1] text")]),
    ]

    def mine(_, arguments: list[str]) -> str:
        assert arguments[arguments.index("--pull-request") + 1] == "7"
        Path(arguments[arguments.index("--output") + 1]).write_text(json.dumps(mined))
        return ""

    monkeypatch.setattr(module, "run_python", mine)
    monkeypatch.setattr(
        module.subprocess, "run", lambda c, **_: subprocess.CompletedProcess(c, 0)
    )
    setup = Validation(tmp_path, "origin", tmp_path, tmp_path, tmp_path)
    said = (Comment(author="bob", path="docs/a.md", body="text"),)
    pr = PullRequest(
        number=7,
        title="t",
        author="ann",
        merged_at="2026-12-20T00:00:00Z",
        changed_paths=("docs/a.md",),
        diff="",
        comments=said,
    )
    (kept,) = module.make_cases(setup, tmp_path, "o/r", (pr,))
    assert [d["note"] for d in kept["labeled_defects"]] == ["bob: text"]
    assert module.make_cases(setup, tmp_path, "o/r", ()) == []


def test_the_reviewer_files_leave_out_the_memory():
    listed = module.reviewer_files(cli.ROOT)
    assert "agent.py" in listed and "memory.md" not in listed


def test_the_exported_reviewer_uses_the_given_memory(tmp_path):
    module.export_reviewer(cli.ROOT, "text\n", tmp_path)
    assert (tmp_path / module.MEMORY_FILE).read_text() == "text\n"
    command = "from scripts.docs_review.agent import read_tool_prompt as p"
    shown = module.run_python(tmp_path, ["-c", f"{command}; print(p())"])
    assert shown.endswith("text")
    with pytest.raises(ValidationFailed, match="failed"):
        module.run_python(tmp_path, ["-c", "raise SystemExit('no')"])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--publish"], "needs the validation"),
        (["--budget-file", "/x/b"], "give all of"),
        (
            ["--validation-output", str(cli.ROOT / "runs"), "--budget-file", "/x/b"]
            + ["--validation-repository", "/x/r"],
            "outside this public repository",
        ),
        (["--until", "2026-12-28", "--since", "2026-12-20"], "more than 10 days"),
    ],
)
def test_validation_arguments(extra, message, capsys):
    required = ["--model-file", "/x/m.json", "--trace-path", "/x/t.jsonl"]
    with pytest.raises(SystemExit):
        cli.parse_arguments([*required, *extra])
    assert message in capsys.readouterr().err


def test_the_prompt_version_is_the_one_reviews_record(tmp_path):
    memory = cli.MEMORY_PATH.read_text(encoding="utf-8")
    module.export_reviewer(cli.ROOT, memory, tmp_path)
    version = module.run_python(tmp_path, ["-c", module.PROMPT_VERSION_CODE])
    expected = hashlib.sha256((read_tool_prompt() + agent_fingerprint()).encode())
    assert version == expected.hexdigest()


def test_a_case_without_comments_only_adds_findings_to_judge(reviewer):
    setup, _, _, findings = reviewer
    findings["new"] = [place(10), place(100)]
    silent = case("b", pull_request_number=8, labeled_defects=[])
    result = run(setup, cases=[CASES[0], silent])
    assert (result["pull_requests"], result["practice_only"]) == ([7], [8])
    assert (result["case_count"], result["comment_count"]) == (1, 1)
    assert [r["findings"] for r in result["after"]] == [2, 2, 2]
    assert {f["pull_request"] for f in result["new_findings"]} == {7, 8}


def test_only_cases_without_comments_cannot_pass(reviewer):
    setup, calls, _, _ = reviewer
    assert run(setup, cases=[case("a", labeled_defects=[])])["passed"] is False
    assert calls == []


def test_a_git_timeout_is_a_failed_validation(tmp_path, monkeypatch):
    def slow(command, **_):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(module.subprocess, "run", slow)
    with pytest.raises(ValidationFailed, match="git fetch could not run"):
        module.git(tmp_path, "fetch")
