# SPDX-License-Identifier: Apache-2.0
"""Compare two server configs from the legs of an interleaved A/B sweep.

Each leg is one fresh server. A leg's value for a metric is the mean over its
repeats; a side's value is the mean over its legs, and its spread is the gap
between its legs relative to that mean, so drift between legs stays visible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from benchmarks.metrics.speculative import (
    change_percent,
    gap_percent,
    mean_or_none,
    number,
)

Side = Literal["A", "B"]
SIDES: tuple[Side, ...] = ("A", "B")

# (label, unit, speed_results.json summary key, digits)
SPEED_METRICS: tuple[tuple[str, str, str, int], ...] = (
    ("p50 latency", "s", "latency_median_s", 3),
    ("p95 latency", "s", "latency_p95_s", 3),
    ("RTF mean", "x", "rtf_mean", 4),
    ("audio throughput", "audio s/s", "audio_throughput_s_per_s", 2),
    ("device GPU memory peak", "MiB", "gpu_memory_peak_mib", 0),
)


class TtsLatencySummary(BaseModel):
    """The speed_results.json summary fields the A/B reads; a point whose requests all failed has no timings."""

    total_requests: int = Field(ge=0)
    completed_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    latency_median_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_p95_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    rtf_mean: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    audio_throughput_s_per_s: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    gpu_memory_peak_mib: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class TtsLatencyFile(BaseModel):
    summary: TtsLatencySummary


@dataclass(frozen=True, kw_only=True)
class LegRun:
    """One fresh server, in run order."""

    name: str
    side: Side
    port: int
    startup_s: float


@dataclass(frozen=True, kw_only=True)
class SideStats:
    mean: float | None
    values: list[float | None]
    spread_percent: float | None


@dataclass(frozen=True, kw_only=True)
class MetricRow:
    metric: str
    unit: str
    digits: int
    a: SideStats
    b: SideStats
    b_over_a: float | None
    spread_exceeds_difference: bool


@dataclass(frozen=True, kw_only=True)
class ConcurrencyBlock:
    concurrency: int
    rows: list[MetricRow]
    failed: dict[str, int]
    total: dict[str, int]


@dataclass(kw_only=True)
class SweepSummary:
    labels: dict[str, str]
    order: str
    model_path: str
    settings: Mapping[str, object]
    config_difference: dict[str, tuple[object, object]]
    legs: list[LegRun]
    startup: MetricRow
    wer: MetricRow | None
    blocks: list[ConcurrencyBlock]
    incomplete: list[str] = field(default_factory=list)


def point_directory(leg_dir: Path, concurrency: int, repeat: int, repeats: int) -> Path:
    """The client writes c{n} for a single repeat and c{n}_r{k} otherwise."""
    return leg_dir / (
        f"c{concurrency}" if repeats == 1 else f"c{concurrency}_r{repeat}"
    )


def read_point(
    path: Path, label: str, incomplete: list[str]
) -> TtsLatencySummary | None:
    """A missing or malformed file is reported as incomplete instead of ending the comparison."""
    speed_file = path / "speed_results.json"
    if not speed_file.is_file():
        incomplete.append(f"{label}: no speed_results.json")
        return None
    else:
        pass
    try:
        summary = TtsLatencyFile.model_validate_json(speed_file.read_text()).summary
    except ValidationError as error:
        incomplete.append(f"{label}: unreadable summary ({error.error_count()} errors)")
        return None
    if summary.completed_requests == 0:
        incomplete.append(f"{label}: no request completed")
    elif summary.failed_requests:
        incomplete.append(
            f"{label}: {summary.failed_requests} of {summary.total_requests} requests failed"
        )
    else:
        pass
    if summary.completed_requests and summary.gpu_memory_peak_mib is None:
        # note (Zhendong Li): the client writes null when NVML is unavailable and only warns in its log.
        incomplete.append(f"{label}: no GPU memory peak")
    else:
        pass
    return summary


def side_stats(values: Sequence[float | None]) -> SideStats:
    """A side with a missing leg value has no mean, so a lost leg cannot pass as a full side."""
    present = [value for value in values if value is not None]
    complete = len(present) == len(values)
    return SideStats(
        mean=mean_or_none(present) if complete else None,
        values=list(values),
        spread_percent=gap_percent(present) if complete else None,
    )


def metric_row(
    metric: str, unit: str, digits: int, values: Mapping[str, Sequence[float | None]]
) -> MetricRow:
    a = side_stats(values["A"])
    b = side_stats(values["B"])
    b_over_a = b.mean / a.mean if a.mean and b.mean is not None else None
    largest_spread = max(
        (
            spread
            for spread in (a.spread_percent, b.spread_percent)
            if spread is not None
        ),
        default=None,
    )
    return MetricRow(
        metric=metric,
        unit=unit,
        digits=digits,
        a=a,
        b=b,
        b_over_a=b_over_a,
        spread_exceeds_difference=(
            b_over_a is not None
            and largest_spread is not None
            and largest_spread > abs(b_over_a - 1) * 100
        ),
    )


def summarize(
    *,
    legs: list[LegRun],
    output_dir: Path,
    concurrencies: list[int],
    repeats: int,
    wer_by_leg: dict[str, float | None] | None,
    quality_incomplete: list[str],
    labels: dict[str, str],
    order: str,
    model_path: str,
    settings: Mapping[str, object],
    config_difference: dict[str, tuple[object, object]],
) -> SweepSummary:
    incomplete = list(quality_incomplete)
    startup = metric_row(
        "startup",
        "s",
        1,
        {side: [leg.startup_s for leg in legs if leg.side == side] for side in SIDES},
    )
    blocks: list[ConcurrencyBlock] = []
    for concurrency in concurrencies:
        per_leg: dict[str, list[TtsLatencySummary | None]] = {
            leg.name: [
                read_point(
                    point_directory(
                        output_dir / leg.name, concurrency, repeat, repeats
                    ),
                    f"{leg.name}/{point_directory(Path(), concurrency, repeat, repeats).name}",
                    incomplete,
                )
                for repeat in range(1, repeats + 1)
            ]
            for leg in legs
        }
        rows: list[MetricRow] = []
        for metric, unit, key, digits in SPEED_METRICS:
            values: dict[str, list[float | None]] = {side: [] for side in SIDES}
            for leg in legs:
                points = [
                    getattr(point, key) if point else None
                    for point in per_leg[leg.name]
                ]
                present = [value for value in points if value is not None]
                values[leg.side].append(
                    mean_or_none(present) if len(present) == len(points) else None
                )
            rows.append(metric_row(metric, unit, digits, values))
        blocks.append(
            ConcurrencyBlock(
                concurrency=concurrency,
                rows=rows,
                failed={
                    side: sum(
                        point.failed_requests
                        for leg in legs
                        if leg.side == side
                        for point in per_leg[leg.name]
                        if point
                    )
                    for side in SIDES
                },
                total={
                    side: sum(
                        point.total_requests
                        for leg in legs
                        if leg.side == side
                        for point in per_leg[leg.name]
                        if point
                    )
                    for side in SIDES
                },
            )
        )
    wer = (
        None
        if wer_by_leg is None
        else metric_row(
            "WER",
            "%",
            3,
            {
                side: [
                    None if rate is None else rate * 100
                    for leg in legs
                    if leg.side == side
                    for rate in (wer_by_leg[leg.name],)
                ]
                for side in SIDES
            },
        )
    )
    return SweepSummary(
        labels=labels,
        order=order,
        model_path=model_path,
        settings=settings,
        config_difference=config_difference,
        legs=legs,
        startup=startup,
        wer=wer,
        blocks=blocks,
        incomplete=incomplete,
    )


def leg_values(stats: SideStats, digits: int) -> str:
    return ", ".join(number(value, digits) for value in stats.values)


def render_row(row: MetricRow) -> str:
    return (
        f"| {row.metric} ({row.unit}) | {number(row.a.mean, row.digits)} | "
        f"{number(row.b.mean, row.digits)} | {change_percent(row.b_over_a)} | "
        f"{number(row.a.spread_percent, 1, '%')} | {number(row.b.spread_percent, 1, '%')} | "
        f"{leg_values(row.a, row.digits)} | {leg_values(row.b, row.digits)} |"
    )


def render(summary: SweepSummary) -> str:
    a_label, b_label = summary.labels["A"], summary.labels["B"]
    header = (
        f"| Metric | {a_label} | {b_label} | B vs A | {a_label} spread | "
        f"{b_label} spread | {a_label} legs | {b_label} legs |\n"
        "|---|---:|---:|---:|---:|---:|---|---|"
    )
    lines = [
        f"# {a_label} (A) against {b_label} (B) on {summary.model_path}",
        "",
        f"Order {summary.order}, one fresh server per leg. "
        + ", ".join(f"{name} {value}" for name, value in summary.settings.items())
        + ".",
        "",
        "Spread is the gap between one side's legs relative to their mean. Leg values are listed in run order.",
        "",
        "## Config difference",
        "",
        f"| Key | {a_label} | {b_label} |",
        "|---|---|---|",
        *(
            f"| {key} | {a_value} | {b_value} |"
            for key, (a_value, b_value) in summary.config_difference.items()
        ),
        "",
        "## Startup and quality",
        "",
        header,
        render_row(summary.startup),
    ]
    if summary.wer is None:
        lines += [
            "",
            "Quality was not checked, so this run is not evidence for a speed claim.",
        ]
    else:
        lines.append(render_row(summary.wer))
    for block in summary.blocks:
        lines += [
            "",
            f"## Concurrency {block.concurrency}",
            "",
            header,
            *(render_row(row) for row in block.rows),
            "",
            f"Failed requests: {a_label} {block.failed['A']} of {block.total['A']}, "
            f"{b_label} {block.failed['B']} of {block.total['B']}.",
        ]
    noisy = [
        f"c{block.concurrency} {row.metric}"
        for block in summary.blocks
        for row in block.rows
        if row.spread_exceeds_difference
    ] + [
        row.metric
        for row in (summary.startup, summary.wer)
        if row is not None and row.spread_exceeds_difference
    ]
    if noisy:
        lines += [
            "",
            "## Spread exceeds the difference",
            "",
            "The legs of one side differ by more than the two sides do for: "
            + ", ".join(noisy)
            + ". Do not read these as a difference.",
        ]
    else:
        pass
    if summary.incomplete:
        lines += [
            "",
            "## Incomplete",
            "",
            *(f"- {reason}" for reason in summary.incomplete),
        ]
    else:
        pass
    return "\n".join(lines) + "\n"
