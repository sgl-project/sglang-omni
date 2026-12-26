# SPDX-License-Identifier: Apache-2.0
"""The results every benchmark writes: results.json (schema 3) and requests.jsonl."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Annotated, Literal, TextIO

from pydantic import BaseModel, Field, JsonValue

SCHEMA_VERSION = 3
RESULTS_FILE = "results.json"
REQUESTS_FILE = "requests.jsonl"
# note (wilsonzheng0327): every reply as received, written before scoring.
RAW_OUTPUTS_FILE = "raw_outputs.jsonl"


class Stat(BaseModel):
    """One metric over a load's repeats; n counts the repeats that have it."""

    mean: float | None
    min: float | None
    max: float | None
    n: int


class Distribution(BaseModel):
    mean: float | None = None
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None


class Speed(BaseModel):
    throughput_rps: float
    latency_s: Distribution | None = None
    first_output_s: Distribution | None = None
    inter_chunk_s: Distribution | None = None
    rtf: Distribution | None = None
    rtfx: float | None = None


def distribution(
    block: dict[str, JsonValue], prefix: str, *, has_values: bool = True
) -> Distribution | None:
    """Read mean/median/p95/p99 keys named <prefix>_<statistic>[_s]; None when the block has none."""
    suffix = "_s" if f"{prefix}_mean_s" in block or f"{prefix}_p95_s" in block else ""
    names = {
        "mean": f"{prefix}_mean{suffix}",
        "p50": f"{prefix}_median{suffix}",
        "p95": f"{prefix}_p95{suffix}",
        "p99": f"{prefix}_p99{suffix}",
    }
    if not has_values or not any(name in block for name in names.values()):
        return None
    else:
        return Distribution(**{field: block.get(name) for field, name in names.items()})


class CacheLocation(BaseModel, frozen=True):
    stage: str
    rank: int | None
    role: str | None


class CacheKey(CacheLocation):
    scope: Literal["stage_caches", "process_caches"]
    cache_id: str


MeasuredCount = Annotated[int, Field(strict=True, ge=0)]


class CacheDelta(CacheKey):
    hits: MeasuredCount | None
    misses: MeasuredCount | None
    merged: MeasuredCount | None = None
    evictions: MeasuredCount | None


class PrefixCacheDelta(CacheLocation):
    new_tokens: MeasuredCount | None
    cached_tokens: MeasuredCount | None
    cached_share: float | None = Field(ge=0, le=1)


class RepeatResult(BaseModel):
    repeat: int
    cache_stats: list[CacheDelta] | None = None
    prefix_cache_stats: list[PrefixCacheDelta] | None = None
    wall_s: float
    requests: int
    failed: int
    # note (wilsonzheng0327): turned away at capacity (a worker's queue-full 503 or the router's 429), counted apart from failed.
    rejected: int
    scored: int
    skipped: int
    # note (wilsonzheng0327): generations that ended at their token cap, out of the finish_reason_observed that reported a reason.
    # finish_reason_observed is None where the server reports only the cap and a normal stop looks like no report, as transcription does.
    max_token_hits: int
    finish_reason_observed: int | None
    speed: Speed
    accuracy: dict[str, float | None]
    workers: dict[str, JsonValue] = Field(default_factory=dict)
    resources: dict[str, JsonValue] = Field(default_factory=dict)
    utilization: dict[str, JsonValue] | None = None
    # note (wilsonzheng0327): the family's own metric blocks, unchanged, for CI artifacts and calibration that read their keys.
    details: dict[str, JsonValue] = Field(default_factory=dict)


class LoadResult(BaseModel):
    concurrency: int
    requests: int
    failed: int
    rejected: int
    scored: int
    skipped: int
    max_token_hits: int
    finish_reason_observed: int | None
    repeats: list[RepeatResult]
    aggregate: dict[str, Stat]
    profile: JsonValue = None
    # note (wilsonzheng0327): a mixture or a soak names its load, since concurrency counts its clients and two mixtures can share that count; a concurrency load has no name.
    name: str | None = None
    # note (wilsonzheng0327): a soak offers more than the server admits, so its rejections are the measurement and do not fail it.
    rejections_expected: bool = False


class InputCounts(BaseModel):
    """Requests per pass, and how many distinct inputs they carry."""

    sent: int
    unique: int


class Results(BaseModel):
    schema_version: int = SCHEMA_VERSION
    benchmark: str
    provenance: dict[str, JsonValue]
    options: dict[str, JsonValue]
    inputs: InputCounts
    # note (wilsonzheng0327): true when the run stopped before every planned load and repeat finished; options holds what was planned.
    partial: bool = False
    loads: list[LoadResult]
    # note (wilsonzheng0327): one record per request, written to requests.jsonl and kept here for callers of run().
    requests: list[dict[str, JsonValue]] = Field(default_factory=list, exclude=True)

    @property
    def is_complete(self) -> bool:
        # note (wilsonzheng0327): a skipped request was answered and has a reference that cannot be scored (it normalizes to nothing), which no server can change, so it does not fail the run.
        return not self.partial and all(
            load.failed == 0 and (load.rejections_expected or load.rejected == 0)
            for load in self.loads
        )


AGGREGATED_BLOCKS = ("speed", "accuracy", "resources")


def numeric_leaves(prefix: str, value: JsonValue) -> dict[str, float]:
    """Flatten nested mappings to dotted names, keeping numbers only."""
    if isinstance(value, bool) or value is None:
        return {}
    elif isinstance(value, (int, float)):
        return {prefix: float(value)}
    elif isinstance(value, dict):
        leaves: dict[str, float] = {}
        for name, child in value.items():
            leaves.update(numeric_leaves(f"{prefix}.{name}", child))
        return leaves
    else:
        return {}


def aggregate_repeats(
    concurrency: int,
    repeats: list[RepeatResult],
    *,
    name: str | None = None,
    rejections_expected: bool = False,
) -> LoadResult:
    """Combine a load's repeats without hiding failed or partial work."""
    if not repeats:
        raise ValueError("At least one repeat is required")
    else:
        pass
    per_repeat: list[dict[str, float]] = []
    for repeat in repeats:
        dumped = repeat.model_dump(mode="json")
        leaves = {"wall_s": repeat.wall_s}
        for block in AGGREGATED_BLOCKS:
            leaves.update(numeric_leaves(block, dumped[block]))
        per_repeat.append(leaves)
    metrics = sorted({metric for leaves in per_repeat for metric in leaves})
    aggregate: dict[str, Stat] = {}
    for metric in metrics:
        values = [leaves[metric] for leaves in per_repeat if metric in leaves]
        aggregate[metric] = Stat(
            mean=statistics.mean(values),
            min=min(values),
            max=max(values),
            n=len(values),
        )
    observed = [repeat.finish_reason_observed for repeat in repeats]
    return LoadResult(
        concurrency=concurrency,
        requests=sum(repeat.requests for repeat in repeats),
        failed=sum(repeat.failed for repeat in repeats),
        rejected=sum(repeat.rejected for repeat in repeats),
        scored=sum(repeat.scored for repeat in repeats),
        skipped=sum(repeat.skipped for repeat in repeats),
        max_token_hits=sum(repeat.max_token_hits for repeat in repeats),
        finish_reason_observed=None if None in observed else sum(observed),
        repeats=repeats,
        aggregate=aggregate,
        name=name,
        rejections_expected=rejections_expected,
    )


def write_results(results: Results, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RESULTS_FILE).write_text(results.model_dump_json(indent=2))


def append_request_records(handle: TextIO, records: list[dict[str, JsonValue]]) -> None:
    """Write one line per request and flush, so the records outlive a run that stops early."""
    for record in records:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def read_results(output_dir: Path) -> Results:
    return Results.model_validate_json((output_dir / RESULTS_FILE).read_text())
