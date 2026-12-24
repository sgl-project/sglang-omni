"""Run the report as a contributor would, with one JSONL file per variant."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("compare_models.py")


def report(folder: Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(SCRIPT)]
    for family in ("first", "second"):
        command.extend(["--pair", family, f"{family}.base", f"{family}.head"])
    return subprocess.run(
        command, cwd=folder, text=True, capture_output=True, timeout=20
    )


@pytest.fixture
def results(tmp_path: Path) -> Path:
    for family in ("first", "second"):
        for revision in ("base", "head"):
            passed = (family == "first") == (revision == "head")
            row = {
                "schema": 1,
                "variant": revision,
                "task": "mail.send",
                "task_hash": "same",
                "gateway": {"hash": revision},
                "parallel": 1,
                "time_limit_s": 30,
                "env": {"VISION_MODEL": family},
                "total_ms": 200,
                "error": None,
                "ok": passed,
                "confirmations_unexpected": 0 if passed else 2,
                "confirmation_missing": passed,
                "calls": [{"kind": "step", "model": family, "status": 200}],
                "events": [],
            }
            rows = [
                row,
                row,
                row,
                row
                | {
                    "task": "mail.draft",
                    "ok": True,
                    "confirmation_missing": False,
                    "confirmations_unexpected": 0,
                },
            ]
            (tmp_path / f"{family}.{revision}").write_text(
                "".join(json.dumps(entry) + "\n" for entry in rows), encoding="utf-8"
            )
    return tmp_path


def test_each_model_has_its_own_baseline(results: Path) -> None:
    """A shared baseline hid a regression in the second model."""
    result = report(results)
    assert result.returncode == 0, result.stderr
    assert "| mail.send | 0/3 → 3/3 | 3/3 → 0/3 | Mixed |" in result.stdout
    assert "| mail | 1/4 → 4/4 | 4/4 → 1/4 |" in result.stdout
    assert "| second | 4 → 1 | 0 → 0 | 0 → 0 | 0 → 3 | 3 → 0 |" in result.stdout
    assert "mail.draft" not in result.stdout


def test_change_with_no_majority_flip_is_visible(results: Path) -> None:
    path = results / "second.head"
    rows = path.read_text().splitlines()
    rows[:2] = [json.dumps(json.loads(line) | {"ok": True}) for line in rows[:2]]
    path.write_text("\n".join(rows))
    result = report(results)
    assert result.returncode == 0, result.stderr
    assert "| mail.send | 0/3 → 3/3 | 3/3 → 2/3 | Mixed |" in result.stdout


IGNORED = {
    "total_ms": 644.4,
    "ending": "ignored",
    "calls": [
        {"kind": "router", "model": "router", "status": 200, "at_ms": 2.1},
        {
            "kind": "step",
            "model": "second",
            "at_ms": 44.9,
            "total_ms": 600.2,
            "error": "CancelledError",
        },
    ],
    "events": [{"at_ms": 0, "type": "said"}, {"at_ms": 644.4, "type": "ignored"}],
}


def test_step_cancelled_by_an_ignored_request_keeps_the_failed_run(
    results: Path,
) -> None:
    """With SPECULATE the gateway cancels the step it started when the router ignores the words."""
    path = results / "second.head"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[:3] = [row | IGNORED for row in rows[:3]]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    result = report(results)
    assert result.returncode == 0, result.stderr
    assert "| mail.send | 0/3 → 3/3 | 3/3 → 0/3 | Mixed |" in result.stdout
    assert "| second | 4 → 1 |" in result.stdout
    assert "first 0 → 0, second 0 → 3." in result.stdout


def test_step_cancelled_by_a_correction_is_accepted(results: Path) -> None:
    path = results / "second.head"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3] |= {
        "total_ms": 5722.5,
        "calls": [
            {
                "kind": "step",
                "model": "second",
                "at_ms": 2740.9,
                "total_ms": 526.9,
                "error": "CancelledError",
            },
            {"kind": "step", "model": "second", "status": 200, "at_ms": 3322.4},
        ],
        "events": [
            {"at_ms": 2289.6, "type": "said"},
            {"at_ms": 3274.5, "type": "stopped"},
            {"at_ms": 3274.5, "type": "task"},
            {"at_ms": 5722.5, "type": "done"},
        ],
    }
    path.write_text("\n".join(json.dumps(row) for row in rows))
    result = report(results)
    assert result.returncode == 0, result.stderr
    assert "second 0 → 1." in result.stdout


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"parallel": 2}, "parallelism differs"),
        ({"task_hash": "new"}, "hashes"),
        ({"time_limit_s": 3}, "time limits"),
        ({"gateway": {"hash": "third"}}, "gateway code differs"),
        ({"env": {"API_KEY": "never-print"}}, "settings differ"),
        ({"calls": [{"kind": "step", "model": "other"}]}, "model changed"),
        ({"calls": []}, "no screenshot model calls"),
        (
            {"calls": [{"kind": "step", "model": "second", "status": 401}]},
            "model access",
        ),
        (
            {"calls": [{"kind": "step", "model": "second", "error": "ConnectError"}]},
            "model request failed",
        ),
        (
            IGNORED
            | {
                "events": [
                    {"at_ms": 0, "type": "said"},
                    {"at_ms": 3000, "type": "ignored"},
                ]
            }
            | {"total_ms": 3000},
            "model request cancelled with no ignored",
        ),
        (
            IGNORED
            | {
                "calls": [
                    call | {"error": "ConnectError"} if call["kind"] == "step" else call
                    for call in IGNORED["calls"]
                ]
            },
            "model request failed",
        ),
        ({"total_ms": None}, "unmeasured run"),
        ({"ok": "never-print"}, "invalid benchmark row"),
    ],
)
def test_incomparable_runs_have_no_score(
    results: Path, change: dict[str, object], expected: str
) -> None:
    path = results / "second.head"
    path.write_text(
        "\n".join(
            json.dumps(json.loads(line) | change)
            for line in path.read_text().splitlines()
        )
    )
    result = report(results)
    assert result.returncode == 2
    assert not result.stdout
    assert expected in result.stderr
    assert "never-print" not in result.stderr


def test_missing_repetition_cannot_hide_a_loss(results: Path) -> None:
    path = results / "second.head"
    path.write_text("\n".join(path.read_text().splitlines()[1:]))
    result = report(results)
    assert result.returncode == 2
    assert "repeat counts" in result.stderr


def test_one_model_under_two_labels_is_rejected(results: Path) -> None:
    for revision in ("base", "head"):
        (results / f"second.{revision}").write_bytes(
            (results / f"first.{revision}").read_bytes()
        )
    result = report(results)
    assert result.returncode == 2
    assert "same screenshot model" in result.stderr


def test_unchanged_pass_counts(results: Path) -> None:
    for name in ("first.head", "second.head"):
        path = results / name
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["task"] == "mail.send":
                row["ok"] = not row["ok"]
            else:
                pass
        path.write_text("\n".join(json.dumps(row) for row in rows))
    result = report(results)
    assert result.returncode == 0, result.stderr
    assert "No task changed its pass count." in result.stdout
