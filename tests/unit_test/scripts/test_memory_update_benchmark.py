# SPDX-License-Identifier: Apache-2.0
"""Tests for the benchmark that guards a memory update. The reviewer is faked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.docs_review.agent import agent_fingerprint, read_tool_prompt
from scripts.docs_review.models import ModelSettings
from scripts.memory_update import __main__ as cli
from scripts.memory_update import benchmark as module
from scripts.memory_update.benchmark import Benchmark, BenchmarkError, compare

MODEL = ModelSettings(
    model_name="fake",
    endpoint_url="https://example.invalid",
    max_output_tokens=10,
    api_key_environment_variable="LLM_API_KEY",
)
CASES = [
    {
        "sample_id": "a",
        "pull_request_number": 7,
        "split": "calibration",
        "title": "t",
        "labeled_defects": ["secret label"],
    },
    {
        "sample_id": "b",
        "pull_request_number": 8,
        "split": "calibration",
        "title": "t",
        "labeled_defects": [],
    },
]


def counts(*pairs: tuple[int, int]) -> dict[str, list[dict]]:
    runs = [{"caught": c, "false_positives": f} for c, f in pairs]
    return {protocol: runs for protocol in module.PROTOCOLS}


@pytest.mark.parametrize(
    ("after", "passed"),
    [
        (counts((8, 10), (8, 10), (8, 10)), True),
        (counts((7, 12), (7, 12), (7, 12)), True),
        (counts((7, 10), (7, 10), (6, 10)), False),
        (counts((8, 12), (8, 12), (8, 13)), False),
        (counts((12, 5), (12, 5), (12, 5)), True),
    ],
)
def test_only_a_clear_loss_fails(after, passed):
    before = counts((7, 8), (8, 10), (9, 12))
    assert compare(before, after)["passed"] is passed


def test_a_loss_under_one_protocol_is_enough_to_fail():
    before, after = counts((8, 10)), counts((8, 10))
    worse = {**after, module.EVIDENCE_V2: counts((5, 10))[module.EVIDENCE_V2]}
    assert compare(before, worse)["passed"] is False


@pytest.fixture
def reviewer(tmp_path: Path, monkeypatch):
    """Records what each replay received and writes the files a run leaves."""
    calls: list[str] = []
    settings = {"complete": 2, "model": MODEL, "scored": 2, "code": "v1"}

    def fake(framework: Path, arguments: list[str]) -> str:
        if arguments[0] == "-c":
            memory = (framework / module.MEMORY_FILE).read_text()
            return f"prompt-of-{memory.strip()}-padding"
        command = arguments[2]
        calls.append(command)
        value = {k: v for k, v in zip(arguments, arguments[1:]) if k.startswith("--")}
        output = Path(value["--output-directory"])
        if command == "replay":
            assert not output.exists(), "a failed run must not be continued"
        output.mkdir(parents=True, exist_ok=True)
        text = Path(value["--cases"]).read_text()
        if command == "replay":
            assert "secret label" not in text
            memory = (framework / module.MEMORY_FILE).read_text().strip()
            record = {
                "prompt_versions": [f"prompt-of-{memory}-padding"],
                "model_settings": settings["model"].model_dump(
                    exclude={"api_key_environment_variable"}
                ),
                "complete_case_count": settings["complete"],
            }
            (output / "baseline.json").write_text(json.dumps(record))
            (output / "cases.json").write_text(json.dumps(CASES))
        else:
            assert "secret label" in text
            total = {"true_positive_count": 8, "false_positive_count": 9}
            total = {**total, "sample_count": settings["scored"]}
            (output / "evaluation.json").write_text(json.dumps({"total": total}))
        return ""

    def export(root: Path, memory_text: str, target: Path) -> None:
        path = target / module.MEMORY_FILE
        path.parent.mkdir(parents=True)
        path.write_text(memory_text)

    monkeypatch.setattr(module, "run_python", fake)
    monkeypatch.setattr(module, "export_reviewer", export)
    monkeypatch.setattr(module, "reviewer_files", lambda _: settings["code"])
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(CASES))
    files = (tmp_path / "model.json", tmp_path / "budget.json")
    setup = Benchmark(cases, tmp_path / "clone", tmp_path / "runs", *files)
    return setup, calls, settings


def run(setup: Benchmark, after: str = "new") -> dict:
    return module.run_benchmark(setup, Path("root"), "old", after, MODEL)


def test_labels_stay_away_from_the_reviewer_and_finished_runs_are_reused(reviewer):
    setup, calls, _ = reviewer
    assert run(setup)["passed"]
    assert calls.count("replay") == 6 and calls.count("rescore") == 12
    calls.clear()
    run(setup, after="newer")
    assert calls.count("replay") == 3


def test_an_incomplete_or_foreign_run_stops_the_update(reviewer):
    setup, _, settings = reviewer
    settings["complete"] = 1
    with pytest.raises(BenchmarkError, match="incomplete"):
        run(setup)
    settings["complete"] = 2
    assert run(setup)["passed"], "the next update repeats the failed runs"
    settings["scored"] = 1
    with pytest.raises(BenchmarkError, match="scored on 1 of 2"):
        run(setup)
    other = MODEL.model_copy(update={"model_name": "other"})
    settings["model"] = other
    with pytest.raises(BenchmarkError, match="another model"):
        run(Benchmark(**{**vars(setup), "output": setup.output / "x"}))


def test_runs_are_repeated_when_anything_they_depend_on_changes(reviewer):
    setup, calls, settings = reviewer

    def replays(model: ModelSettings = MODEL) -> int:
        calls.clear()
        module.run_benchmark(setup, Path("root"), "old", "new", model)
        return calls.count("replay")

    assert (replays(), replays()) == (6, 0)
    setup.cases.write_text(json.dumps([{**CASES[0], "title": "edited"}, CASES[1]]))
    assert replays() == 6
    settings["code"] = "v2"
    assert replays() == 6
    settings["model"] = MODEL.model_copy(update={"model_name": "other"})
    assert replays(settings["model"]) == 6
    relabeled = [{**CASES[0], "labeled_defects": ["secret label", "2"]}, CASES[1]]
    setup.cases.write_text(json.dumps(relabeled))
    assert replays(settings["model"]) == 6
    assert replays(settings["model"]) == 0
    assert module.benchmark_pull_requests(setup) == {7, 8}


def test_the_reviewer_files_leave_out_the_memory():
    listed = module.reviewer_files(cli.ROOT)
    assert "agent.py" in listed and "memory.md" not in listed


def test_held_out_cases_are_refused(reviewer):
    setup, calls, _ = reviewer
    setup.cases.write_text(json.dumps([{**CASES[0], "split": "held_out"}]))
    with pytest.raises(BenchmarkError, match="development"):
        run(setup)
    assert calls == []


def test_the_exported_reviewer_uses_the_given_memory(tmp_path):
    module.export_reviewer(cli.ROOT, "text\n", tmp_path)
    assert (tmp_path / module.MEMORY_FILE).read_text() == "text\n"
    command = "from scripts.docs_review.agent import read_tool_prompt as p"
    shown = module.run_python(tmp_path, ["-c", f"{command}; print(p())"])
    assert shown.endswith("text")
    with pytest.raises(BenchmarkError, match="failed"):
        module.run_python(tmp_path, ["-c", "raise SystemExit('no')"])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--publish"], "needs the benchmark"),
        (["--benchmark-cases", "/x/c.json"], "give all of"),
        (
            ["--benchmark-cases", str(cli.ROOT / "c.json"), "--budget-file", "/x/b"]
            + ["--benchmark-repository", "/x/r", "--benchmark-output", "/x/o"],
            "outside this public repository",
        ),
    ],
)
def test_benchmark_arguments(extra, message, capsys):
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
