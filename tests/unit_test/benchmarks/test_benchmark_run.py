# SPDX-License-Identifier: Apache-2.0
"""The run engine: cache states, the extra profiled pass and aggregation over repeats."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path

import pytest

from benchmarks.benchmarker import run as benchmark_run
from benchmarks.benchmarker.data import RequestResult, is_capacity_rejection
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import BENCHMARKS, LoadedSamples
from benchmarks.benchmarker.results import (
    REQUESTS_FILE,
    Distribution,
    LoadResult,
    RepeatResult,
    Speed,
    aggregate_repeats,
    read_results,
)
from benchmarks.dataset.seedtts import SampleInput


def make_repeat_result(repeat: int, median: float | None) -> RepeatResult:
    return RepeatResult(
        repeat=repeat,
        wall_s=2.0,
        requests=10,
        failed=0,
        rejected=0,
        scored=10,
        skipped=0,
        max_token_hits=0,
        finish_reason_observed=0,
        speed=Speed(
            throughput_rps=5.0,
            latency_s=(
                None
                if median is None
                else Distribution(mean=0.5, p50=median, p95=0.9, p99=1.1)
            ),
            rtf=Distribution(mean=0.1, p95=0.2),
            rtfx=20.0,
        ),
        accuracy={"wer": 0.01, "per_sample_max": 0.05},
    )


def test_aggregate_counts_only_the_repeats_that_have_a_metric() -> None:
    """A repeat whose requests all failed has no latency, and must not drag the mean to zero."""
    load = aggregate_repeats(
        8,
        [
            make_repeat_result(1, 0.4),
            make_repeat_result(2, 0.6),
            make_repeat_result(3, None),
        ],
    )

    assert load.aggregate["speed.latency_s.p50"].mean == pytest.approx(0.5)
    assert load.aggregate["speed.latency_s.p50"].n == 2
    assert load.aggregate["speed.throughput_rps"].n == 3
    assert load.requests == 30
    # note (luojiaxuan): the markdown table must render the p50 column without raising.
    benchmark_run.print_table([load])


def test_profiled_pass_is_an_extra_repeat_outside_the_aggregate(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    lifecycle: dict[str, object] = {}
    measured_repeats: list[int] = []

    async def fake_measure_asr_repeat(
        loaded, options, *, model, concurrency, warmup, repeat, session=None
    ):
        measured_repeats.append(repeat)
        return make_repeat_result(repeat, 0.4), []

    async def fake_run_profiled_pass(**settings):
        lifecycle.update(settings)
        return {"pass_metrics": await settings["run_pass"]()}

    monkeypatch.setattr(benchmark_run.time, "time", lambda: 123)
    monkeypatch.setattr(benchmark_run, "measure_asr_repeat", fake_measure_asr_repeat)
    monkeypatch.setattr(benchmark_run, "run_profiled_pass", fake_run_profiled_pass)
    options = RunOptions(
        concurrency=[4],
        repeats=2,
        profile_events=True,
        profile_dir="/tmp/asr-profile",
        profile_urls=["http://worker-0:8000", "http://worker-1:8000"],
        profile_event_buffer_capacity=32768,
    )
    loaded = LoadedSamples(
        samples=[],
        unique_count=0,
        dataset_id="example",
        revision=None,
        language="en",
        extra_sample=None,
    )

    loads: list[LoadResult] = []
    asyncio.run(
        benchmark_run.measure_loads(
            BENCHMARKS["asr/seedtts-en"],
            loaded,
            options,
            model="model",
            output_dir=tmp_path,
            loads=loads,
            keep_records=lambda records: None,
        )
    )

    assert lifecycle["run_id"] == "asrbench-c4-123"
    assert lifecycle["event_dir"] == "/tmp/asr-profile/asrbench-c4-123"
    assert lifecycle["profile_urls"] == ["http://worker-0:8000", "http://worker-1:8000"]
    assert lifecycle["log_prefix"] == "[conc=4]"
    assert lifecycle["event_buffer_capacity"] == 32768
    assert measured_repeats == [1, 2, 0]
    assert len(loads[0].repeats) == 2
    assert loads[0].profile["pass_metrics"]["repeat"] == 0


@pytest.mark.parametrize(
    ("cache", "expected"),
    [
        pytest.param(
            "shared",
            [
                "c1 timed warmup=3",
                "c1 timed warmup=3",
                "c4 timed warmup=3",
                "c4 timed warmup=3",
            ],
            id="shared",
        ),
        pytest.param(
            "warm",
            [
                "c1 pass measured",
                "c1 timed warmup=3",
                "c1 timed warmup=3",
                "c4 pass measured",
                "c4 timed warmup=3",
                "c4 timed warmup=3",
            ],
            id="warm-passes-once-per-load",
        ),
        pytest.param(
            "cold",
            ["start", "c1 pass extra,extra,extra", "c1 timed warmup=0", "stop"] * 2
            + ["start", "c4 pass extra,extra,extra", "c4 timed warmup=0", "stop"] * 2,
            id="cold-restarts-and-warms-up-outside-the-measured-set",
        ),
    ],
)
def test_cache_state_decides_what_the_server_sees_before_a_timed_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache: str, expected: list[str]
) -> None:
    """A warm run sends every measured input before timing; a cold run must never send one, even as warmup."""
    events: list[str] = []
    sessions: dict[int, set[object]] = {}
    measured = [SampleInput("measured", "text", "measured.wav", "text")]
    extra = SampleInput("extra", "text", "extra.wav", "text")

    async def fake_transcribe(
        samples, options, *, model, language, concurrency, warmup, session=None
    ):
        names = ",".join(sample.sample_id for sample in samples)
        sessions.setdefault(concurrency, set()).add(session)
        events.append(f"c{concurrency} pass {names}")
        return [], 1.0

    async def fake_measure_asr_repeat(
        loaded, options, *, model, concurrency, warmup, repeat, session=None
    ):
        sessions.setdefault(concurrency, set()).add(session)
        events.append(f"c{concurrency} timed warmup={warmup}")
        return make_repeat_result(repeat, 0.4), []

    @contextmanager
    def fake_managed_server(options, model, output_dir, *, is_active):
        if is_active:
            events.append("start")
            yield
            events.append("stop")
        else:
            yield

    monkeypatch.setattr(benchmark_run, "transcribe", fake_transcribe)
    monkeypatch.setattr(benchmark_run, "measure_asr_repeat", fake_measure_asr_repeat)
    monkeypatch.setattr(benchmark_run, "managed_server", fake_managed_server)
    loaded = LoadedSamples(
        samples=measured,
        unique_count=1,
        dataset_id="example",
        revision=None,
        language="en",
        extra_sample=extra,
    )

    asyncio.run(
        benchmark_run.measure_loads(
            BENCHMARKS["asr/seedtts-en"],
            loaded,
            RunOptions(
                cache=cache,
                concurrency=[1, 4],
                repeats=2,
                warmup=3,
                serve_config="server.yaml",
            ),
            model="model",
            output_dir=tmp_path,
            loads=[],
            keep_records=lambda records: None,
        )
    )

    assert events == expected
    # One HTTP session serves every pass of a load, except under cold, where each pass meets a restarted server.
    if cache == "cold":
        assert sessions == {1: {None}, 4: {None}}
    else:
        assert all(len(seen) == 1 and None not in seen for seen in sessions.values())
        assert sessions[1] != sessions[4]


def test_a_run_that_stops_early_keeps_its_finished_repeats_marked_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three of four planned repeats finish before the failure; all three must be on disk and the run must not read as complete."""
    sample = SampleInput("clip", "text", "clip.wav", "text")

    async def fake_measure_asr_repeat(
        loaded, options, *, model, concurrency, warmup, repeat, session=None
    ):
        if (concurrency, repeat) == (4, 2):
            raise RuntimeError("server went away")
        else:
            return make_repeat_result(repeat, 0.4), [
                {"concurrency": concurrency, "repeat": repeat, "sample_id": "clip"}
            ]

    monkeypatch.setattr(benchmark_run, "measure_asr_repeat", fake_measure_asr_repeat)
    monkeypatch.setattr(
        benchmark_run,
        "load_samples",
        lambda benchmark, options: LoadedSamples(
            samples=[sample],
            unique_count=1,
            dataset_id="example",
            revision=None,
            language="en",
            extra_sample=None,
        ),
    )
    monkeypatch.setattr(
        benchmark_run, "evaluation_input_sha256", lambda samples, namespace: "0" * 64
    )
    options = RunOptions(
        model="model", concurrency=[1, 4], repeats=2, output_dir=tmp_path
    )

    with pytest.raises(RuntimeError, match="server went away"):
        benchmark_run.run("asr/seedtts-en", options)

    results = read_results(tmp_path)
    assert results.partial
    assert not results.is_complete
    assert [len(load.repeats) for load in results.loads] == [2, 1]
    assert results.options["concurrency"] == [1, 4]
    assert results.options["repeats"] == 2
    assert len((tmp_path / REQUESTS_FILE).read_text().splitlines()) == 3


@pytest.mark.parametrize(
    ("options", "listed", "expected"),
    [
        pytest.param(RunOptions(model="named"), ["served"], "named", id="option"),
        pytest.param(RunOptions(), ["served", "other"], "served", id="server"),
    ],
)
def test_served_model_prefers_the_option_then_asks_the_server(
    monkeypatch: pytest.MonkeyPatch,
    options: RunOptions,
    listed: list[str],
    expected: str,
) -> None:
    monkeypatch.setattr(
        benchmark_run,
        "collect_server_identity",
        lambda base_url: {"url": base_url, "models": listed},
    )

    assert benchmark_run.served_model(options) == expected


def test_served_model_fails_when_the_server_lists_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        benchmark_run,
        "collect_server_identity",
        lambda base_url: {"url": base_url, "models": None},
    )

    with pytest.raises(RuntimeError, match="lists no model"):
        benchmark_run.served_model(RunOptions())


@pytest.mark.parametrize(
    ("http_status", "body", "expected"),
    [
        pytest.param(
            503,
            '{"error": {"message": "The request queue is full."}}',
            True,
            id="queue-full",
        ),
        pytest.param(429, "router overloaded", True, id="router-overloaded"),
        pytest.param(503, "no worker is ready", False, id="unavailable"),
        pytest.param(500, "The request queue is full.", False, id="server-error"),
    ],
)
def test_only_a_structured_capacity_reply_is_a_rejection(
    http_status: int, body: str, expected: bool
) -> None:
    """A 503 that is not the queue-full reply means the server is down, which is a failure."""
    assert is_capacity_rejection(http_status, body) is expected


@pytest.mark.parametrize(
    ("is_transcribed", "is_success", "result", "expected"),
    [
        pytest.param(True, True, RequestResult(is_success=True), "ok", id="ok"),
        pytest.param(
            True, False, RequestResult(is_success=True), "skipped", id="skipped"
        ),
        pytest.param(
            False, False, RequestResult(error="timeout"), "failed", id="failed"
        ),
        pytest.param(
            False, False, RequestResult(is_rejected=True), "rejected", id="rejected"
        ),
        pytest.param(False, False, None, "failed", id="no-result"),
    ],
)
def test_every_request_has_exactly_one_status(
    is_transcribed: bool,
    is_success: bool,
    result: RequestResult | None,
    expected: str,
) -> None:
    record = {"is_transcribed": is_transcribed, "is_success": is_success}
    assert benchmark_run.request_status(record, result) == expected


def test_a_load_sums_its_counts_over_repeats() -> None:
    """Counts are totals; a mean would turn one failure in three repeats into 0.33."""
    repeats = [
        make_repeat_result(repeat, 0.4).model_copy(
            update={
                "failed": 1,
                "rejected": 2,
                "max_token_hits": 3,
                "finish_reason_observed": 8,
            }
        )
        for repeat in (1, 2, 3)
    ]

    load = aggregate_repeats(1, repeats)

    assert (load.requests, load.failed, load.rejected) == (30, 3, 6)
    assert (load.max_token_hits, load.finish_reason_observed) == (9, 24)
    unreported = repeats[0].model_copy(update={"finish_reason_observed": None})
    assert aggregate_repeats(1, [unreported, repeats[1]]).finish_reason_observed is None
    assert not any(name.startswith(("failed", "rejected")) for name in load.aggregate)
