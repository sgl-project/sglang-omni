# SPDX-License-Identifier: Apache-2.0
"""Step run_stress through rising QPM levels and report the highest level that holds.

Run as python -m benchmarks.tts_serving.stream_stress.sweep from the repository root. Flags the sweep does not know go to every run_stress step.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from benchmarks.tts_serving.stream_stress import run_stress
from benchmarks.tts_serving.stream_stress.config_parser import parse_config

# The sweep sets these on every step, so they may not be passed through.
SWEEP_OWNED_FLAGS: tuple[str, ...] = (
    "--qpm",
    "--output",
    "--summary-json",
    "--save-audio-dir",
    "--text-offset",
    "--run-id",
    "--dry-run",
    "--strict",
)
SIGINT_EXIT_CODE = 130
SWEEP_SCHEMA_VERSION = 1


class StepRunner(Protocol):
    def __call__(self, argv: Sequence[str] | None = None) -> int: ...


@dataclass(frozen=True, kw_only=True)
class PassRule:
    """Thresholds a step must meet to count as sustained."""

    max_broken_rate: float
    min_success_rate: float
    max_ttfa_p95_s: float | None
    max_underrun_p99_s: float | None
    min_delivered_ratio: float
    allow_lagged: bool


@dataclass(frozen=True, kw_only=True)
class StepMetrics:
    """The numbers of one step's summary.json that the pass rule and the table read."""

    dispatched: int
    succeeded: int
    success_rate: float
    broken_streams: int
    broken_rate: float
    achieved_qpm: float | None
    planned_qpm: float | None
    ttfa_p50_s: float | None
    ttfa_p95_s: float | None
    underrun_p99_s: float | None
    rtf_p50: float | None
    broken_reasons: dict[str, int]
    load_generator_lagged: bool
    peak_inflight: int | None


@dataclass(frozen=True, kw_only=True)
class StepResult:
    qpm: float
    text_offset: int
    exit_code: int
    passed: bool
    reasons: list[str]
    output_dir: str
    elapsed_s: float
    metrics: StepMetrics | None


@dataclass(frozen=True, kw_only=True)
class SweepReport:
    schema_version: int
    sweep_id: str
    created_at: str
    qpm_steps: list[float]
    skipped_qpm: list[float]
    interrupted: bool
    stop_after_failures: int
    pass_rule: PassRule
    passthrough: list[str]
    labels: dict[str, str]
    corpus_size: int
    corpus_reused_from_qpm: float | None
    environment: dict[str, str | None]
    max_sustainable_qpm: float | None
    steps: list[StepResult] = field(default_factory=list)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.tts_serving.stream_stress.sweep",
        allow_abbrev=False,
        description=(
            "Run the TTS stream stress test at rising QPM levels and report the "
            "highest level that passes. Unknown flags go to every run_stress step."
        ),
    )
    sweep = parser.add_argument_group("sweep")
    sweep.add_argument(
        "--qpm-steps",
        required=True,
        help="comma-separated QPM levels, for example 30,60,120,240,480",
    )
    sweep.add_argument(
        "--sweep-dir",
        default=None,
        help="output root, defaults to sweep_results/<sweep id>",
    )
    sweep.add_argument(
        "--stop-after-failures",
        type=int,
        default=1,
        help="stop after this many failing steps, 0 runs every step",
    )
    sweep.add_argument(
        "--cooldown-s",
        type=float,
        default=10.0,
        help="idle seconds between steps so the server drains",
    )
    sweep.add_argument(
        "--min-sustainable-qpm",
        type=float,
        default=None,
        help="exit 1 when the max sustainable QPM is below this value",
    )
    sweep.add_argument(
        "--save-audio",
        action="store_true",
        help="keep each step's audio in <step dir>/audio for score_wer",
    )
    sweep.add_argument(
        "--dry-run",
        action="store_true",
        help="validate every step and print each plan without sending requests",
    )

    rule = parser.add_argument_group("pass rule")
    rule.add_argument(
        "--max-broken-rate",
        type=float,
        default=0.01,
        help="highest share of broken streams a passing step may have",
    )
    rule.add_argument(
        "--min-success-rate",
        type=float,
        default=0.99,
        help="lowest share of successful requests a passing step may have",
    )
    rule.add_argument(
        "--max-ttfa-p95-s",
        type=float,
        default=None,
        help="fail a step whose p95 time to first audio exceeds this",
    )
    rule.add_argument(
        "--max-underrun-p99-s",
        type=float,
        default=None,
        help="fail a step whose p99 max playback underrun exceeds this",
    )
    rule.add_argument(
        "--min-delivered-ratio",
        type=float,
        default=0.9,
        help="fail a step whose achieved QPM is below this share of its planned QPM",
    )
    rule.add_argument(
        "--allow-lagged",
        action="store_true",
        help="do not fail a step when the load generator fell behind its schedule",
    )
    return parser


def parse_qpm_steps(raw_steps: str) -> list[float]:
    """Parse, dedupe and sort the step list; reject empty or non-positive values."""
    qpm_values: set[float] = set()
    for text in (part.strip() for part in raw_steps.split(",")):
        if not text:
            continue
        else:
            pass
        try:
            qpm = float(text)
        except ValueError:
            raise ValueError(f"--qpm-steps: {text!r} is not a number") from None
        if qpm <= 0:
            raise ValueError(f"--qpm-steps: {text!r} must be positive")
        else:
            qpm_values.add(qpm)
    if not qpm_values:
        raise ValueError("--qpm-steps needs at least one value")
    else:
        return sorted(qpm_values)


def format_qpm(qpm: float) -> str:
    return f"{qpm:g}"


def step_argv(
    passthrough: Sequence[str],
    qpm: float,
    step_dir: Path,
    run_id: str,
    save_audio: bool,
    text_offset: int,
) -> list[str]:
    audio_flags = ["--save-audio-dir", str(step_dir / "audio")] if save_audio else []
    return [
        *passthrough,
        *audio_flags,
        "--text-offset",
        str(text_offset),
        "--qpm",
        format_qpm(qpm),
        "--output",
        str(step_dir / "records.jsonl"),
        "--summary-json",
        str(step_dir / "summary.json"),
        "--run-id",
        run_id,
        "--tag",
        f"sweep_qpm={format_qpm(qpm)}",
    ]


def json_section(parent: dict[str, object], name: str) -> dict[str, object]:
    section = parent.get(name)
    if isinstance(section, dict):
        return section
    else:
        return {}


def json_number(parent: dict[str, object], name: str) -> float | None:
    value = parent.get(name)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    else:
        return None


def metrics_from_summary(payload: dict[str, object]) -> StepMetrics:
    """Read the step's summary.json written by run_stress --summary-json."""
    load_config = json_section(json_section(payload, "config"), "load")
    summary = json_section(payload, "summary")
    requests = json_section(summary, "requests")
    metrics = json_section(summary, "metrics")
    load_stats = json_section(summary, "load")
    broken_reasons = json_section(json_section(summary, "health"), "broken_reasons")

    # Compare with the step's own arrival plan, not the target QPM: Poisson gaps and ramp-up both move the planned rate.
    planned_span_s = json_number(load_config, "planned_wall_clock_s") or 0.0
    planned_requests = json_number(load_config, "total_requests") or 0.0
    if planned_span_s > 0 and planned_requests >= 2:
        planned_qpm = (planned_requests - 1) / planned_span_s * 60.0
    else:
        planned_qpm = None
    peak_inflight = json_number(load_stats, "peak_inflight")
    return StepMetrics(
        dispatched=int(json_number(requests, "dispatched") or 0),
        succeeded=int(json_number(requests, "succeeded") or 0),
        success_rate=json_number(requests, "success_rate") or 0.0,
        broken_streams=int(json_number(requests, "broken_streams") or 0),
        broken_rate=json_number(requests, "broken_rate") or 0.0,
        achieved_qpm=json_number(requests, "achieved_qpm"),
        planned_qpm=planned_qpm,
        ttfa_p50_s=json_number(json_section(metrics, "ttfa_s"), "p50"),
        ttfa_p95_s=json_number(json_section(metrics, "ttfa_s"), "p95"),
        underrun_p99_s=json_number(
            json_section(metrics, "max_playback_underrun_s"), "p99"
        ),
        rtf_p50=json_number(json_section(metrics, "rtf"), "p50"),
        broken_reasons={
            reason: int(json_number(broken_reasons, reason) or 0)
            for reason in broken_reasons
        },
        load_generator_lagged=load_stats.get("load_generator_lagged") is True,
        peak_inflight=None if peak_inflight is None else int(peak_inflight),
    )


def evaluate(metrics: StepMetrics, rule: PassRule) -> list[str]:
    """Return the reasons a step failed; an empty list means it passed."""
    if metrics.dispatched == 0:
        return ["no_requests"]
    else:
        pass
    reasons: list[str] = []
    if metrics.broken_rate > rule.max_broken_rate:
        reasons.append("broken_rate")
    else:
        pass
    if metrics.success_rate < rule.min_success_rate:
        reasons.append("success_rate")
    else:
        pass
    if rule.max_ttfa_p95_s is not None and (
        metrics.ttfa_p95_s is None or metrics.ttfa_p95_s > rule.max_ttfa_p95_s
    ):
        reasons.append("ttfa_p95")
    else:
        pass
    if rule.max_underrun_p99_s is not None and (
        metrics.underrun_p99_s is None
        or metrics.underrun_p99_s > rule.max_underrun_p99_s
    ):
        reasons.append("underrun_p99")
    else:
        pass
    if metrics.load_generator_lagged and not rule.allow_lagged:
        reasons.append("load_generator_lagged")
    else:
        pass
    if (
        metrics.achieved_qpm is not None
        and metrics.planned_qpm is not None
        and metrics.achieved_qpm < rule.min_delivered_ratio * metrics.planned_qpm
    ):
        reasons.append("load_not_delivered")
    else:
        pass
    return reasons


def max_sustainable_qpm(steps: Sequence[StepResult]) -> float | None:
    """The highest step in the unbroken run of passing steps from the lowest QPM."""
    best_qpm: float | None = None
    for step in sorted(steps, key=lambda result: result.qpm):
        if not step.passed:
            break
        else:
            best_qpm = step.qpm
    return best_qpm


def command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return ", ".join(lines) if lines else None


def run_step(
    qpm: float,
    passthrough: Sequence[str],
    sweep_dir: Path,
    sweep_id: str,
    rule: PassRule,
    save_audio: bool,
    text_offset: int,
    runner: StepRunner,
) -> StepResult:
    step_dir = sweep_dir / f"qpm_{format_qpm(qpm)}"
    started_at = time.perf_counter()
    exit_code = runner(
        step_argv(
            passthrough,
            qpm,
            step_dir,
            f"{sweep_id}-qpm{format_qpm(qpm)}",
            save_audio,
            text_offset,
        )
    )
    elapsed_s = time.perf_counter() - started_at
    summary_path = step_dir / "summary.json"
    if summary_path.exists():
        metrics = metrics_from_summary(
            json.loads(summary_path.read_text(encoding="utf-8"))
        )
        reasons = evaluate(metrics, rule)
    else:
        metrics = None
        reasons = [f"no_summary_exit_{exit_code}"]
    return StepResult(
        qpm=qpm,
        text_offset=text_offset,
        exit_code=exit_code,
        passed=not reasons,
        reasons=reasons,
        output_dir=str(step_dir),
        elapsed_s=round(elapsed_s, 3),
        metrics=metrics,
    )


def render_markdown(report: SweepReport) -> str:
    def cell(value: float | None, digits: int = 3) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    best_qpm = report.max_sustainable_qpm
    rule = report.pass_rule
    labels = ", ".join(f"{name}={value}" for name, value in report.labels.items())
    lines = [
        "# TTS stream stress sweep",
        "",
        f"**Max sustainable QPM: {'none' if best_qpm is None else format_qpm(best_qpm)}**",
        "",
        f"- sweep id: {report.sweep_id}",
        f"- git commit: {report.environment['git_commit']}",
        f"- GPU: {report.environment['gpu']}",
        f"- pass rule: broken rate <= {rule.max_broken_rate}, success rate >= "
        f"{rule.min_success_rate}, TTFA p95 <= {cell(rule.max_ttfa_p95_s)} s, "
        f"underrun p99 <= {cell(rule.max_underrun_p99_s)} s, achieved >= "
        f"{rule.min_delivered_ratio} x planned QPM",
        f"- labels: {labels or '(none)'}",
        f"- run_stress flags: {' '.join(report.passthrough) or '(none)'}",
        "",
        "| QPM | planned QPM | achieved QPM | ok / sent | broken / sent "
        "| TTFA p50 (s) | TTFA p95 (s) | underrun p99 (s) | RTF p50 | result |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for step in report.steps:
        verdict = "pass" if step.passed else "fail: " + ", ".join(step.reasons)
        metrics = step.metrics
        if metrics is None:
            lines.append(
                f"| {format_qpm(step.qpm)} | n/a | n/a | n/a | n/a | n/a | n/a "
                f"| n/a | n/a | {verdict} |"
            )
        else:
            lines.append(
                f"| {format_qpm(step.qpm)} | {cell(metrics.planned_qpm, 1)} "
                f"| {cell(metrics.achieved_qpm, 1)} "
                f"| {metrics.succeeded} / {metrics.dispatched} "
                f"| {metrics.broken_streams} / {metrics.dispatched} "
                f"| {cell(metrics.ttfa_p50_s)} "
                f"| {cell(metrics.ttfa_p95_s)} | {cell(metrics.underrun_p99_s)} "
                f"| {cell(metrics.rtf_p50)} | {verdict} |"
            )
    lines += [
        "",
        "Planned QPM is the rate of the step's own arrival schedule. Every step reuses one arrival seed, so Poisson arrivals put it above or below the target by the same factor at every step.",
    ]
    if report.corpus_reused_from_qpm is not None:
        lines += [
            "",
            f"From QPM {format_qpm(report.corpus_reused_from_qpm)} on, steps reuse prompts of the {report.corpus_size}-line corpus that earlier steps sent, so the server's prefix cache may flatter them; confirm the maximum on a fresh server.",
        ]
    else:
        pass
    if report.skipped_qpm:
        skipped = ", ".join(format_qpm(qpm) for qpm in report.skipped_qpm)
        lines += ["", f"Not run: QPM {skipped}."]
    else:
        pass
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None, runner: StepRunner = run_stress.main
) -> int:
    options, passthrough = build_arg_parser().parse_known_args(argv)
    owned = [
        token for token in passthrough if token.split("=", 1)[0] in SWEEP_OWNED_FLAGS
    ]
    try:
        qpm_steps = parse_qpm_steps(options.qpm_steps)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if owned:
        print(f"the sweep sets {', '.join(owned)} on each step", file=sys.stderr)
        return 2
    else:
        pass

    sweep_id = time.strftime("sweep-%Y%m%d-%H%M%S")
    sweep_dir = Path(options.sweep_dir or Path("sweep_results") / sweep_id)
    rule = PassRule(
        max_broken_rate=options.max_broken_rate,
        min_success_rate=options.min_success_rate,
        max_ttfa_p95_s=options.max_ttfa_p95_s,
        max_underrun_p99_s=options.max_underrun_p99_s,
        min_delivered_ratio=options.min_delivered_ratio,
        allow_lagged=options.allow_lagged,
    )

    # Validate every step first so a bad flag fails before any load is sent.
    # Each step starts where the previous step's measured requests ended, so no step replays prompts the server has already cached.
    labels: dict[str, str] = {}
    text_offsets: dict[float, int] = {}
    next_text_offset = 0
    corpus_size = 0
    corpus_reused_from_qpm: float | None = None
    for qpm in qpm_steps:
        try:
            step_config = parse_config(
                step_argv(
                    passthrough, qpm, sweep_dir, sweep_id, False, next_text_offset
                )
            )
        except ValueError as exc:
            print(f"QPM {format_qpm(qpm)}: {exc}", file=sys.stderr)
            return 2
        labels = {
            name: value
            for name, value in step_config.labels.items()
            if name != "sweep_qpm"
        }
        corpus_size = len(step_config.corpus)
        text_offsets[qpm] = next_text_offset
        next_text_offset += step_config.total_requests
        if corpus_reused_from_qpm is None and next_text_offset > corpus_size:
            corpus_reused_from_qpm = qpm
        else:
            pass
    if options.dry_run:
        print(f"sweep dir : {sweep_dir}\npass rule : {asdict(rule)}")
        for qpm in qpm_steps:
            print(f"\n--- QPM {format_qpm(qpm)} ---")
            runner(
                [
                    *step_argv(
                        passthrough,
                        qpm,
                        sweep_dir / f"qpm_{format_qpm(qpm)}",
                        f"{sweep_id}-qpm{format_qpm(qpm)}",
                        options.save_audio,
                        text_offsets[qpm],
                    ),
                    "--dry-run",
                ]
            )
        return 0
    else:
        pass

    steps: list[StepResult] = []
    for index, qpm in enumerate(qpm_steps):
        if index > 0 and options.cooldown_s > 0:
            time.sleep(options.cooldown_s)
        else:
            pass
        print(
            f"sweep: QPM {format_qpm(qpm)} ({index + 1}/{len(qpm_steps)})", flush=True
        )
        step = run_step(
            qpm,
            passthrough,
            sweep_dir,
            sweep_id,
            rule,
            options.save_audio,
            text_offsets[qpm],
            runner,
        )
        steps.append(step)
        failures = sum(not result.passed for result in steps)
        if step.exit_code == SIGINT_EXIT_CODE:
            break
        elif 0 < options.stop_after_failures <= failures:
            break
        else:
            pass

    report = SweepReport(
        schema_version=SWEEP_SCHEMA_VERSION,
        sweep_id=sweep_id,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        qpm_steps=qpm_steps,
        skipped_qpm=qpm_steps[len(steps) :],
        interrupted=bool(steps) and steps[-1].exit_code == SIGINT_EXIT_CODE,
        stop_after_failures=options.stop_after_failures,
        pass_rule=rule,
        passthrough=list(passthrough),
        labels=labels,
        corpus_size=corpus_size,
        corpus_reused_from_qpm=corpus_reused_from_qpm,
        environment={
            "git_commit": command_output(["git", "rev-parse", "HEAD"]),
            "gpu": command_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
            ),
            "python": platform.python_version(),
        },
        max_sustainable_qpm=max_sustainable_qpm(steps),
        steps=steps,
    )
    markdown = render_markdown(report)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / "sweep.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (sweep_dir / "summary.md").write_text(markdown, encoding="utf-8")
    print(f"\n{markdown}\nsweep json : {sweep_dir / 'sweep.json'}")
    print(f"summary md : {sweep_dir / 'summary.md'}")

    if report.interrupted:
        return SIGINT_EXIT_CODE
    elif options.min_sustainable_qpm is not None and (
        report.max_sustainable_qpm is None
        or report.max_sustainable_qpm < options.min_sustainable_qpm
    ):
        return 1
    else:
        return 0


if __name__ == "__main__":
    sys.exit(main())
