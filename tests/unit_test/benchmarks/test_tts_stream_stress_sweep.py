# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the TTS stream stress QPM sweep: pass rule, stop rule, and reports."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.tts_serving.stream_stress.sweep import (
    PassRule,
    StepMetrics,
    StepResult,
    evaluate,
    main,
    max_sustainable_qpm,
    metrics_from_summary,
    parse_qpm_steps,
)

DEFAULT_RULE = PassRule(
    max_broken_rate=0.0,
    min_success_rate=1.0,
    max_ttfa_p95_s=0.35,
    max_underrun_s=0.0,
    min_delivered_ratio=0.9,
    allow_lagged=False,
)
# run_stress counts a stream as broken only past its 200 ms underrun line.
BROKEN_UNDERRUN_S = 0.2
HEALTHY = StepMetrics(
    dispatched=100,
    succeeded=100,
    success_rate=1.0,
    broken_streams=0,
    broken_rate=0.0,
    achieved_qpm=60.0,
    planned_qpm=60.0,
    ttfa_p50_s=0.1,
    ttfa_p95_s=0.2,
    max_underrun_s=0.0,
    rtf_p50=0.4,
    broken_reasons={},
    load_generator_lagged=False,
    peak_inflight=4,
)


def summary_payload(
    *,
    max_underrun_s: float = 0.0,
    achieved_qpm: float = 60.0,
    planned_wall_clock_s: float = 99.0,
    total_requests: int = 100,
) -> dict[str, object]:
    """A summary.json in the shape run_stress --summary-json writes."""
    broken_rate = 0.05 if max_underrun_s > BROKEN_UNDERRUN_S else 0.0
    return {
        "config": {
            "load": {
                "total_requests": total_requests,
                "planned_wall_clock_s": planned_wall_clock_s,
            }
        },
        "summary": {
            "requests": {
                "dispatched": total_requests,
                "succeeded": total_requests,
                "success_rate": 1.0,
                "broken_streams": round(broken_rate * total_requests),
                "broken_rate": broken_rate,
                "achieved_qpm": achieved_qpm,
            },
            "metrics": {
                "ttfa_s": {"p50": 0.1, "p95": 0.2},
                "max_playback_underrun_s": {"max": max_underrun_s},
                "rtf": {"p50": 0.4},
            },
            "health": {"broken_reasons": {"underrun": 1} if broken_rate else {}},
            "load": {"load_generator_lagged": False, "peak_inflight": 4},
        },
    }


class FakeStress:
    """Stands in for run_stress.main: writes the step's summary.json and records its argv."""

    def __init__(self, max_underrun_s_by_qpm: dict[float, float]) -> None:
        self.max_underrun_s_by_qpm = max_underrun_s_by_qpm
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str] | None = None) -> int:
        assert argv is not None
        arguments = list(argv)
        self.calls.append(arguments)
        qpm = float(arguments[arguments.index("--qpm") + 1])
        summary_path = Path(arguments[arguments.index("--summary-json") + 1])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                summary_payload(
                    max_underrun_s=self.max_underrun_s_by_qpm[qpm],
                    achieved_qpm=qpm,
                    planned_wall_clock_s=99 / qpm * 60,
                )
            ),
            encoding="utf-8",
        )
        return 0


def write_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"id": "s0", "text": "hello"}) + "\n")
    return corpus


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, []),
        ({"broken_rate": 0.005}, ["broken_rate"]),
        ({"success_rate": 0.995}, ["success_rate"]),
        ({"ttfa_p95_s": 0.36}, ["ttfa_p95"]),
        ({"ttfa_p95_s": None}, ["ttfa_p95"]),
        ({"max_underrun_s": 0.005}, ["underrun"]),
        ({"max_underrun_s": None}, ["underrun"]),
        ({"load_generator_lagged": True}, ["load_generator_lagged"]),
        ({"achieved_qpm": 50.0}, ["load_not_delivered"]),
        ({"dispatched": 0, "broken_rate": 1.0}, ["no_requests"]),
        (
            {"broken_rate": 0.5, "success_rate": 0.5},
            ["broken_rate", "success_rate"],
        ),
    ],
)
def test_evaluate_names_every_failed_threshold(
    change: dict[str, object], expected: list[str]
) -> None:
    assert evaluate(replace(HEALTHY, **change), DEFAULT_RULE) == expected


def test_delivered_load_is_judged_against_the_planned_rate_not_the_target() -> None:
    """A Poisson plan whose span came out long asks for fewer than the target QPM; meeting that plan passes."""
    metrics = metrics_from_summary(
        summary_payload(achieved_qpm=50.0, planned_wall_clock_s=118.8)
    )
    assert metrics.planned_qpm == pytest.approx(50.0)
    assert evaluate(metrics, DEFAULT_RULE) == []


def test_max_sustainable_qpm_ignores_a_pass_above_the_first_failure() -> None:
    """A noisy pass at 240 after a failure at 120 must not be reported as the limit."""
    steps = [
        StepResult(
            qpm=qpm,
            text_offset=0,
            exit_code=0,
            passed=passed,
            reasons=[],
            output_dir="",
            elapsed_s=0.0,
            metrics=None,
        )
        for qpm, passed in [(240.0, True), (30.0, True), (120.0, False), (60.0, True)]
    ]
    assert max_sustainable_qpm(steps) == 60.0
    assert max_sustainable_qpm(steps[2:3]) is None


def test_parse_qpm_steps_sorts_dedupes_and_rejects_bad_values() -> None:
    assert parse_qpm_steps("120, 30,60,30,") == [30.0, 60.0, 120.0]
    for raw_steps in ("", "30,abc", "30,0"):
        with pytest.raises(ValueError):
            parse_qpm_steps(raw_steps)


def test_sweep_stops_at_first_failure_and_writes_reports(tmp_path: Path) -> None:
    corpus = write_corpus(tmp_path)
    sweep_dir = tmp_path / "sweep"
    fake = FakeStress({30.0: 0.0, 60.0: 0.0, 120.0: 0.3, 240.0: 0.0})

    exit_code = main(
        [
            "--qpm-steps",
            "240,30,60,120",
            "--sweep-dir",
            str(sweep_dir),
            "--cooldown-s",
            "0",
            "--min-sustainable-qpm",
            "100",
            "--save-audio",
            "--text-jsonl",
            str(corpus),
            "--max-concurrency",
            "8",
            "--tag",
            "model=tiny",
        ],
        runner=fake,
    )

    assert exit_code == 1
    assert [call[call.index("--qpm") + 1] for call in fake.calls] == [
        "30",
        "60",
        "120",
    ]
    first_call = fake.calls[0]
    assert first_call[first_call.index("--max-concurrency") + 1] == "8"
    assert Path(first_call[first_call.index("--save-audio-dir") + 1]) == (
        sweep_dir / "qpm_30" / "audio"
    )
    report = json.loads((sweep_dir / "sweep.json").read_text(encoding="utf-8"))
    assert report["max_sustainable_qpm"] == 60.0
    assert report["skipped_qpm"] == [240.0]
    assert [step["passed"] for step in report["steps"]] == [True, True, False]
    assert report["steps"][2]["reasons"] == ["broken_rate", "underrun"]
    assert report["labels"] == {"model": "tiny"}
    assert [call[call.index("--text-offset") + 1] for call in fake.calls] == [
        "0",
        "100",
        "200",
    ]
    assert report["corpus_reused_from_qpm"] == 30.0
    summary_markdown = (sweep_dir / "summary.md").read_text()
    assert "Max sustainable QPM: 60" in summary_markdown
    assert "- labels: model=tiny" in summary_markdown
    assert "| 120 | 120.0 | 120.0 | 100 / 100 | 5 / 100 |" in summary_markdown


def test_default_rule_fails_a_step_with_one_short_stall(tmp_path: Path) -> None:
    """With no rule flags, one 5 ms stall fails a step, though run_stress does not count it as a broken stream."""
    sweep_dir = tmp_path / "sweep"
    exit_code = main(
        [
            "--qpm-steps",
            "30,60",
            "--sweep-dir",
            str(sweep_dir),
            "--cooldown-s",
            "0",
            "--text-jsonl",
            str(write_corpus(tmp_path)),
        ],
        runner=FakeStress({30.0: 0.0, 60.0: 0.005}),
    )
    assert exit_code == 0
    report = json.loads((sweep_dir / "sweep.json").read_text(encoding="utf-8"))
    assert report["max_sustainable_qpm"] == 30.0
    assert report["steps"][1]["reasons"] == ["underrun"]
    assert report["steps"][1]["metrics"]["broken_rate"] == 0.0


@pytest.mark.parametrize(
    "owned_flag", ["--qpm", "--output", "--summary-json=x.json", "--text-offset"]
)
def test_flags_the_sweep_sets_cannot_be_passed_through(
    tmp_path: Path, owned_flag: str
) -> None:
    """--qpm must not be read as an abbreviation of --qpm-steps or reach run_stress twice."""
    fake = FakeStress({30.0: 0.0})
    exit_code = main(
        [
            "--qpm-steps",
            "30",
            "--sweep-dir",
            str(tmp_path / "sweep"),
            "--text-jsonl",
            str(write_corpus(tmp_path)),
            owned_flag,
            "60",
        ],
        runner=fake,
    )
    assert exit_code == 2
    assert fake.calls == []
