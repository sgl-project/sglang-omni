# SPDX-License-Identifier: Apache-2.0
"""The run engine: cache states, the extra profiled pass and aggregation over repeats."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from benchmarks.benchmarker import run as benchmark_run
from benchmarks.benchmarker.data import RequestResult, is_capacity_rejection
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import (
    RAW_OUTPUTS_FILE,
    REQUESTS_FILE,
    Distribution,
    InputCounts,
    LoadResult,
    RepeatResult,
    Results,
    Speed,
    aggregate_repeats,
    read_results,
)
from benchmarks.benchmarker.task import (
    Benchmark,
    LoadedSamples,
    refuse_unaccepted_options,
)
from benchmarks.dataset.mmsu import MmsuSample
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.tasks import (
    omni_benchmark,
    omni_understanding,
    transcribe_diarize_benchmark,
)
from benchmarks.tasks.asr_benchmark import AsrTask, request_status
from benchmarks.tasks.omni_benchmark import OmniUnderstandingTask
from benchmarks.tasks.omni_understanding import (
    OmniOptions,
    check_omni_options,
    parse_subset,
)
from benchmarks.tasks.transcribe_diarize import Movies800Sample
from benchmarks.tasks.transcribe_diarize_benchmark import (
    TRANSCRIBE_DIARIZE_TASK,
    TranscribeDiarizeTask,
)
from benchmarks.tasks.tts_seedtts import TtsOptions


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

    async def fake_measure_repeat(
        benchmark,
        loaded,
        options,
        *,
        model,
        concurrency,
        warmup,
        repeat,
        session=None,
        output_dir=None,
    ):
        measured_repeats.append(repeat)
        return make_repeat_result(repeat, 0.4), []

    async def fake_run_profiled_pass(**settings):
        lifecycle.update(settings)
        return {"pass_metrics": await settings["run_pass"]()}

    monkeypatch.setattr(benchmark_run.time, "time", lambda: 123)
    monkeypatch.setattr(benchmark_run, "measure_repeat", fake_measure_repeat)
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
            server_identity={},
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


def test_a_cold_profiled_pass_has_a_server_to_switch_profiling_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Profiling starts over HTTP, so under cold the server must be up before the lifecycle and through the pass."""
    events: list[str] = []

    async def fake_measure_repeat(
        benchmark,
        loaded,
        options,
        *,
        model,
        concurrency,
        warmup,
        repeat,
        session=None,
        output_dir=None,
    ):
        events.append(f"repeat {repeat}")
        return make_repeat_result(repeat, 0.4), []

    async def fake_run_profiled_pass(**settings):
        events.append("profile on")
        await settings["run_pass"]()
        events.append("profile off")
        return {}

    @contextmanager
    def fake_managed_server(options, model, output_dir, *, slots=None):
        events.append("start")
        yield
        events.append("stop")

    monkeypatch.setattr(benchmark_run, "measure_repeat", fake_measure_repeat)
    monkeypatch.setattr(benchmark_run, "run_profiled_pass", fake_run_profiled_pass)
    monkeypatch.setattr(benchmark_run, "managed_server", fake_managed_server)

    asyncio.run(
        benchmark_run.measure_loads(
            BENCHMARKS["asr/seedtts-en"],
            LoadedSamples(
                samples=[],
                unique_count=0,
                dataset_id="example",
                revision=None,
                language="en",
                extra_sample=None,
            ),
            RunOptions(
                cache="cold",
                concurrency=[2],
                repeats=1,
                warmup=0,
                profile_events=True,
                serve_config="server.yaml",
            ),
            model="model",
            output_dir=tmp_path,
            loads=[],
            keep_records=lambda records: None,
            server_identity={},
        )
    )

    assert events == [
        "start",
        "repeat 1",
        "stop",
        "start",
        "profile on",
        "repeat 0",
        "profile off",
        "stop",
    ]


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

    async def fake_send(
        task,
        samples,
        loaded,
        options,
        *,
        benchmark,
        model,
        concurrency,
        warmup,
        session,
    ):
        names = ",".join(sample.sample_id for sample in samples)
        sessions.setdefault(concurrency, set()).add(session)
        events.append(f"c{concurrency} pass {names}")
        return [], 1.0

    async def fake_measure_repeat(
        benchmark,
        loaded,
        options,
        *,
        model,
        concurrency,
        warmup,
        repeat,
        session=None,
        output_dir=None,
    ):
        sessions.setdefault(concurrency, set()).add(session)
        events.append(f"c{concurrency} timed warmup={warmup}")
        return make_repeat_result(repeat, 0.4), []

    @contextmanager
    def fake_managed_server(options, model, output_dir, *, slots=None):
        events.append("start")
        yield
        events.append("stop")

    monkeypatch.setattr(AsrTask, "send", fake_send)
    monkeypatch.setattr(benchmark_run, "measure_repeat", fake_measure_repeat)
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
            server_identity={},
        )
    )

    assert events == expected
    # One HTTP session serves every pass of a load, except under cold, where each pass meets a restarted server.
    if cache == "cold":
        assert sessions == {1: {None}, 4: {None}}
    else:
        assert all(len(seen) == 1 and None not in seen for seen in sessions.values())
        assert sessions[1] != sessions[4]


def test_a_cold_run_warms_up_by_default_and_fingerprints_the_server_while_it_is_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without --warmup a cold server still gets one untimed request per concurrent slot, and a managed server is read before it stops."""
    events: list[str] = []
    extra = SampleInput("extra", "text", "extra.wav", "text")

    async def fake_send(task, samples, loaded, options, **settings):
        events.append(f"c{settings['concurrency']} warmup x{len(samples)}")
        return [], 1.0

    async def fake_measure_repeat(
        benchmark,
        loaded,
        options,
        *,
        model,
        concurrency,
        warmup,
        repeat,
        session=None,
        output_dir=None,
    ):
        events.append(f"c{concurrency} timed")
        return make_repeat_result(repeat, 0.4), []

    @contextmanager
    def fake_managed_server(options, model, output_dir, *, slots=None):
        events.append("start")
        yield
        events.append("stop")

    def fake_identity(base_url):
        events.append("identity")
        return {"models": ["model"]}

    monkeypatch.setattr(AsrTask, "send", fake_send)
    monkeypatch.setattr(benchmark_run, "measure_repeat", fake_measure_repeat)
    monkeypatch.setattr(benchmark_run, "managed_server", fake_managed_server)
    monkeypatch.setattr(benchmark_run, "collect_server_identity", fake_identity)
    server_identity: dict[str, object] = {}

    asyncio.run(
        benchmark_run.measure_loads(
            BENCHMARKS["asr/seedtts-en"],
            LoadedSamples(
                samples=[SampleInput("measured", "text", "measured.wav", "text")],
                unique_count=1,
                dataset_id="example",
                revision=None,
                language="en",
                extra_sample=extra,
            ),
            RunOptions(
                cache="cold",
                concurrency=[2, 4],
                repeats=1,
                serve_config="server.yaml",
                fingerprint=True,
            ),
            model="model",
            output_dir=tmp_path,
            loads=[],
            keep_records=lambda records: None,
            server_identity=server_identity,
        )
    )

    assert events == [
        "start",
        "c2 warmup x2",
        "c2 timed",
        "identity",
        "stop",
        "start",
        "c4 warmup x4",
        "c4 timed",
        "stop",
    ]
    assert server_identity == {"models": ["model"]}


def test_a_run_that_stops_early_keeps_its_finished_repeats_marked_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three of four planned repeats finish before the failure; all three must be on disk and the run must not read as complete."""
    sample = SampleInput("clip", "text", "clip.wav", "text")

    async def fake_measure_repeat(
        benchmark,
        loaded,
        options,
        *,
        model,
        concurrency,
        warmup,
        repeat,
        session=None,
        output_dir=None,
    ):
        if (concurrency, repeat) == (4, 2):
            raise RuntimeError("server went away")
        else:
            return make_repeat_result(repeat, 0.4), [
                {"concurrency": concurrency, "repeat": repeat, "sample_id": "clip"}
            ]

    monkeypatch.setattr(benchmark_run, "measure_repeat", fake_measure_repeat)
    monkeypatch.setattr(
        AsrTask,
        "load",
        lambda task, benchmark, options: LoadedSamples(
            samples=[sample],
            unique_count=1,
            dataset_id="example",
            revision=None,
            language="en",
            extra_sample=None,
        ),
    )
    monkeypatch.setattr(
        AsrTask, "input_sha256", lambda task, benchmark, loaded: "0" * 64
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
    assert request_status(record, result) == expected


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        pytest.param({"scored": 9, "skipped": 1}, True, id="unscorable-reference"),
        pytest.param({"scored": 9, "failed": 1}, False, id="failed"),
        pytest.param({"scored": 9, "rejected": 1}, False, id="rejected"),
    ],
)
def test_a_reference_that_cannot_be_scored_does_not_fail_the_run(
    counts: dict[str, int], expected: bool
) -> None:
    """A dataset with one such row (asr/pipecat-stt has one) could otherwise never exit 0."""
    repeat = make_repeat_result(1, 0.4).model_copy(
        update={"requests": 10, "failed": 0, "rejected": 0, "skipped": 0, **counts}
    )
    results = Results(
        benchmark="asr/pipecat-stt",
        provenance={},
        options={},
        inputs=InputCounts(sent=10, unique=10),
        loads=[aggregate_repeats(1, [repeat])],
    )
    assert results.is_complete is expected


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


def test_run_hands_every_family_step_to_the_benchmarks_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run() owns the ladder and the results; what is refused, loaded, sent and scored is the task's, in that order, so a new family adds a task and not a branch."""
    calls: list[str] = []
    sample = SampleInput("clip", "text", "clip.wav", "text")

    class RecordingTask:
        accepts: frozenset[str] = frozenset()

        def check(self, benchmark, options) -> None:
            calls.append("check")

        def load(self, benchmark, options) -> LoadedSamples:
            calls.append("load")
            return LoadedSamples(
                samples=[sample],
                unique_count=1,
                dataset_id="example",
                revision=None,
                language="en",
                extra_sample=None,
            )

        def input_sha256(self, benchmark, loaded) -> str:
            calls.append("input_sha256")
            return "0" * 64

        async def send(self, samples, loaded, options, **settings):
            calls.append(f"send c{settings['concurrency']}")
            return [RequestResult(request_id="clip", is_success=True)], 2.0

        def score(self, loaded, outputs, wall_clock_s, **settings):
            calls.append(f"score rep{settings['repeat']}")
            return make_repeat_result(settings["repeat"], 0.4), [{"id": "clip"}]

    benchmark = dataclasses.replace(BENCHMARKS["asr/seedtts-en"], task=RecordingTask())
    monkeypatch.setitem(BENCHMARKS, "asr/seedtts-en", benchmark)
    monkeypatch.setattr(benchmark_run, "fetch_worker_snapshot", lambda base_url: None)
    results = benchmark_run.run(
        "asr/seedtts-en",
        RunOptions(
            model="model",
            concurrency=[2],
            repeats=2,
            monitor=False,
            output_dir=tmp_path,
        ),
    )
    assert calls == [
        "check",
        "load",
        "input_sha256",
        "send c2",
        "score rep1",
        "send c2",
        "score rep2",
    ]
    assert results.loads[0].requests == 20
    assert results.provenance["artifacts"]["evaluation_input_sha256"] == "0" * 64


def test_run_leaves_the_loads_to_a_task_that_plans_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A speech load can be a mixture or a soak and every pass saves audio, so such a task names and measures its loads itself; run() still refuses, loads, fingerprints and writes the results."""
    calls: list[str] = []

    class RecordingLadderTask:
        accepts: frozenset[str] = frozenset()

        def check(self, benchmark, options) -> None:
            calls.append("check")

        def load(self, benchmark, options) -> LoadedSamples:
            calls.append("load")
            return LoadedSamples(
                samples=[SampleInput("clip", "text", "clip.wav", "text")],
                unique_count=1,
                dataset_id="example",
                revision=None,
                language="en",
            )

        def input_sha256(self, benchmark, loaded) -> str:
            return "0" * 64

        def concurrencies(self, benchmark, options, *, model) -> list[int]:
            return [0]

        def planned(self, benchmark, options, *, model, concurrencies):
            return {"seed": 7}

        async def measure_loads(
            self,
            benchmark,
            loaded,
            options,
            *,
            model,
            output_dir,
            loads,
            keep_records,
            server_identity,
        ) -> None:
            calls.append("measure_loads")
            loads.append(aggregate_repeats(0, [make_repeat_result(1, 0.4)]))
            keep_records([{"id": "clip"}])

    benchmark = dataclasses.replace(
        BENCHMARKS["asr/seedtts-en"], task=RecordingLadderTask()
    )
    monkeypatch.setitem(BENCHMARKS, "asr/seedtts-en", benchmark)
    results = benchmark_run.run(
        "asr/seedtts-en",
        RunOptions(model="model", concurrency=[0], output_dir=tmp_path),
    )
    assert calls == ["check", "load", "measure_loads"]
    assert (results.options["concurrency"], results.options["seed"]) == ([0], 7)
    assert [load.concurrency for load in results.loads] == [0]
    assert (tmp_path / "requests.jsonl").read_text().count("clip") == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (RunOptions(concurrency=[0]), "needs a --concurrency above 0"),
        (RunOptions(duration_s=5.0), "takes no --duration"),
        (RunOptions(sample_offset=4, top_p=0.9), "takes no --sample-offset, --top-p"),
        (RunOptions(tts=TtsOptions(voice="alloy")), "takes no tts options"),
    ],
)
def test_speech_only_options_are_refused_on_other_benchmarks(
    options: RunOptions, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        benchmark_run.run("asr/seedtts-en", options)


@pytest.mark.parametrize(
    ("benchmark_id", "max_tokens", "expected_sample_count"),
    [
        ("asr/movies800times", None, 800),
        ("asr/aishell4-long", 65536, 20),
        ("asr/googletime", 65536, 25),
    ],
)
def test_transcribe_diarize_presets(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_id: str,
    max_tokens: int | None,
    expected_sample_count: int,
) -> None:
    """A 65536-token budget on movies800times let short clips loop for over a minute, so only the long-meeting sets send one; a full load checks its row count and a subset does not."""
    benchmark = BENCHMARKS[benchmark_id]
    assert benchmark.max_tokens == max_tokens
    assert benchmark.timeout_s == 1800
    assert (benchmark.concurrency, benchmark.repeats, benchmark.warmup) == ((16,), 1, 0)
    loads: list[dict[str, object]] = []

    def fake_load_movies800_samples(**settings: object) -> list[object]:
        loads.append(settings)
        return []

    monkeypatch.setattr(
        transcribe_diarize_benchmark,
        "load_movies800_samples",
        fake_load_movies800_samples,
    )
    benchmark.task.load(benchmark, RunOptions())
    benchmark.task.load(benchmark, RunOptions(max_samples=4))
    assert [load["expected_sample_count"] for load in loads] == [
        expected_sample_count,
        None,
    ]
    assert loads[0]["repo_id"] == benchmark.dataset.source


def test_transcribe_diarize_score_counts_add_up_and_keeps_unrounded_throughput() -> (
    None
):
    """Every request lands under exactly one count, and throughput is completed over wall clock, not the 3-decimal rate of the speed block."""
    samples = [
        Movies800Sample(f"clip-{index}", f"clip-{index}.wav", "[0.00][S01]hello[1.00]")
        for index in range(3)
    ]
    outputs = [
        RequestResult(
            request_id="clip-0",
            text="[0.00][S01]hello[1.00]",
            is_success=True,
            latency_s=40.0,
            audio_duration_s=60.0,
            rtf=40.0 / 60.0,
            http_status=200,
        ),
        RequestResult(request_id="clip-1", error="HTTP 500: boom", http_status=500),
        RequestResult(
            request_id="clip-2",
            error="HTTP 429: busy",
            http_status=429,
            is_rejected=True,
        ),
    ]
    result, records = TRANSCRIBE_DIARIZE_TASK.score(
        LoadedSamples(
            samples=samples,
            unique_count=3,
            dataset_id="zhaochenyang20/AISHELL4",
            revision=None,
            language=None,
            extra_sample=None,
        ),
        outputs,
        716.0,
        benchmark=BENCHMARKS["asr/aishell4-long"],
        model="model",
        concurrency=1,
        repeat=1,
    )
    assert (result.requests, result.scored, result.failed, result.rejected) == (
        3,
        1,
        1,
        1,
    )
    assert result.skipped == 0
    assert result.speed.throughput_rps == pytest.approx(1 / 716.0)
    assert result.details["speed"]["throughput_qps"] == 0.001
    assert result.accuracy["cer"] == 0.0
    assert set(result.accuracy) == {"cer", "cp_cer", "cer_no_spk", "delta_cer", "der"}
    assert [record["status"] for record in records] == ["ok", "failed", "rejected"]


def test_replies_are_saved_before_they_are_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A scoring failure after a long pass must not lose the replies."""

    async def fake_send(task, samples, loaded, options, **settings):
        return [RequestResult(request_id="clip-0", text="hello", is_success=True)], 1.0

    def failing_score(task, *arguments, **settings):
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(TranscribeDiarizeTask, "send", fake_send)
    monkeypatch.setattr(TranscribeDiarizeTask, "score", failing_score)
    monkeypatch.setattr(benchmark_run, "fetch_worker_snapshot", lambda base_url: None)
    with pytest.raises(RuntimeError, match="scoring failed"):
        asyncio.run(
            benchmark_run.measure_repeat(
                BENCHMARKS["asr/movies800times"],
                LoadedSamples(
                    samples=[Movies800Sample("clip-0", "clip-0.wav", "hello")],
                    unique_count=1,
                    dataset_id="example",
                    revision=None,
                    language=None,
                    extra_sample=None,
                ),
                RunOptions(monitor=False),
                model="model",
                concurrency=2,
                warmup=0,
                repeat=1,
                output_dir=tmp_path,
            )
        )
    [saved] = [
        json.loads(line)
        for line in (tmp_path / RAW_OUTPUTS_FILE).read_text().splitlines()
    ]
    assert (
        saved["request_id"],
        saved["text"],
        saved["concurrency"],
        saved["repeat"],
    ) == (
        "clip-0",
        "hello",
        2,
        1,
    )


def test_a_pass_with_no_success_is_still_reported() -> None:
    """A dead server fails every request; the run must reach its results file instead of crashing on a missing speed figure."""
    result, records = TRANSCRIBE_DIARIZE_TASK.score(
        LoadedSamples(
            samples=[Movies800Sample("clip-0", "clip-0.wav", "[0.00][S01]hi[1.00]")],
            unique_count=1,
            dataset_id="example",
            revision=None,
            language=None,
            extra_sample=None,
        ),
        [RequestResult(request_id="clip-0", error="refused")],
        1.0,
        benchmark=BENCHMARKS["asr/movies800times"],
        model="model",
        concurrency=1,
        repeat=1,
    )
    assert (result.failed, result.scored, result.speed.rtfx) == (1, 0, None)
    assert "rtfx=n/a" in benchmark_run.repeat_line(1, result)
    assert [record["status"] for record in records] == ["failed"]


@pytest.mark.parametrize(
    ("benchmark_id", "options", "max_new_tokens", "request_rate"),
    [
        ("asr/movies800times", RunOptions(), None, float("inf")),
        ("asr/googletime", RunOptions(), 65536, float("inf")),
        ("asr/googletime", RunOptions(max_tokens=100, request_rate=2.0), 100, 2.0),
    ],
)
def test_transcribe_diarize_request_carries_the_benchmark_defaults(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_id: str,
    options: RunOptions,
    max_new_tokens: int | None,
    request_rate: float,
) -> None:
    """The token budget, timeout and arrival rate that reach the client: the benchmark's own unless the run names one."""
    sent: dict[str, object] = {}

    async def fake_run_eval(samples, **settings):
        sent.update(settings)
        return [], 0.0

    monkeypatch.setattr(transcribe_diarize_benchmark, "run_eval", fake_run_eval)
    asyncio.run(
        TRANSCRIBE_DIARIZE_TASK.send(
            [],
            LoadedSamples(
                samples=[],
                unique_count=0,
                dataset_id="example",
                revision=None,
                language=None,
                extra_sample=None,
            ),
            options,
            benchmark=BENCHMARKS[benchmark_id],
            model="model",
            concurrency=4,
            warmup=0,
            session=None,
        )
    )
    assert (
        sent["max_new_tokens"],
        sent["request_timeout_s"],
        sent["request_rate"],
    ) == (max_new_tokens, 1800, request_rate)


@pytest.mark.parametrize(
    ("benchmark_id", "options"),
    [
        ("asr/seedtts-en", RunOptions(max_tokens=64)),
        ("asr/seedtts-en", RunOptions(request_rate=2.0)),
        ("asr/movies800times", RunOptions(inputs="unique")),
    ],
)
def test_an_option_the_benchmark_cannot_honor_is_refused_before_loading(
    monkeypatch: pytest.MonkeyPatch, benchmark_id: str, options: RunOptions
) -> None:
    def must_not_load(task, benchmark, options):
        raise AssertionError("loaded samples before refusing the option")

    monkeypatch.setattr(AsrTask, "load", must_not_load)
    monkeypatch.setattr(TranscribeDiarizeTask, "load", must_not_load)
    with pytest.raises(ValueError, match="takes no"):
        benchmark_run.run(benchmark_id, options)


def test_a_limit_the_serve_config_sets_wins_over_the_load_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sizing the server to the load must not shrink a max_running_requests the config chose."""
    serve_config = tmp_path / "server.yaml"
    serve_config.write_text(
        "stages:\n  asr:\n    engine:\n      max_running_requests: 64\n"
    )
    launched: dict[str, object] = {}

    @contextmanager
    def fake_managed_omni_server(**settings):
        launched.update(settings)
        yield

    monkeypatch.setattr(benchmark_run, "managed_omni_server", fake_managed_omni_server)
    options = RunOptions(base_url="http://127.0.0.1:0", serve_config=str(serve_config))

    with benchmark_run.managed_server(options, "model", tmp_path, slots=16):
        pass

    assert launched["max_running_requests"] is None
    assert launched["cuda_graph_max_bs"] == 16


def load_checked(benchmark: Benchmark, options: RunOptions) -> LoadedSamples:
    """What run() does before it sends: refuse what the benchmark cannot honor, then load."""
    refuse_unaccepted_options(benchmark, options)
    benchmark.task.check(benchmark, options)
    return benchmark.task.load(benchmark, options)


@pytest.mark.parametrize(
    ("benchmark_id", "options", "expected"),
    [
        ("omni/mmsu", RunOptions(), (32, 0.0, 300, None, "Reply with only A, B, C")),
        ("omni/mmar", RunOptions(), (32, 0.0, 300, None, "only the option letter")),
        ("omni/mmmu", RunOptions(), (2048, 0.0, 300, None, None)),
        (
            "omni/videomme",
            RunOptions(max_tokens=64, temperature=0.7, timeout_s=500, warmup=2),
            (64, 0.7, 500, 2, None),
        ),
    ],
)
def test_omni_request_carries_the_benchmark_defaults(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_id: str,
    options: RunOptions,
    expected: tuple[int, float, int, int | None, str | None],
) -> None:
    """Each omni set keeps the token budget, temperature, timeout, warmup and instruction its script sent, unless the run names another."""
    sent: dict[str, object] = {}

    class FakeRunner:
        wall_clock_s = 1.0

        def __init__(self, config) -> None:
            sent.update(timeout_s=config.timeout_s, warmup=config.warmup)

        async def run(self, samples, send_fn):
            return []

    def fake_make_omni_send_fn(loader, model, api_url, **settings):
        sent.update(settings, api_url=api_url)
        return None

    monkeypatch.setattr(omni_benchmark, "BenchmarkRunner", FakeRunner)
    monkeypatch.setattr(omni_benchmark, "make_omni_send_fn", fake_make_omni_send_fn)
    benchmark = BENCHMARKS[benchmark_id]
    asyncio.run(
        benchmark.task.send(
            [],
            LoadedSamples(
                samples=[],
                unique_count=0,
                dataset_id="example",
                revision=None,
                language=None,
            ),
            options,
            benchmark=benchmark,
            model="model",
            concurrency=4,
            warmup=benchmark.warmup if options.warmup is None else options.warmup,
            session=None,
        )
    )
    max_tokens, temperature, timeout_s, warmup, prompt = expected
    assert (
        sent["max_tokens"],
        sent["temperature"],
        sent["timeout_s"],
        sent["warmup"],
    ) == (max_tokens, temperature, timeout_s, warmup)
    assert sent["api_url"] == "http://127.0.0.1:8000/v1/chat/completions"
    if prompt is None:
        assert sent["prompt"] is None
    else:
        assert prompt in sent["prompt"]


def test_omni_accuracy_is_over_every_request_sent() -> None:
    """A failed, rejected or unparseable answer counts as wrong, and each request lands under exactly one status."""
    samples = [
        MmsuSample(
            f"q{index}", "clip.wav", "?", ["a", "b", "c", "d"], "a", 0, *[""] * 5
        )
        for index in range(4)
    ]
    outputs = [
        RequestResult(request_id="q0", text="A", is_success=True, latency_s=1.0),
        RequestResult(request_id="q1", text="no idea", is_success=True, latency_s=3.0),
        RequestResult(request_id="q2", error="500", http_status=500),
        RequestResult(request_id="q3", error="429", http_status=429, is_rejected=True),
    ]
    result, records = BENCHMARKS["omni/mmsu"].task.score(
        LoadedSamples(
            samples=samples,
            unique_count=4,
            dataset_id="example",
            revision=None,
            language=None,
        ),
        outputs,
        4.0,
        benchmark=BENCHMARKS["omni/mmsu"],
        model="model",
        concurrency=2,
        repeat=1,
    )
    assert (result.requests, result.scored, result.failed, result.rejected) == (
        4,
        2,
        1,
        1,
    )
    assert result.accuracy == {"accuracy": 0.25, "unparseable": 3}
    assert result.speed.throughput_rps == pytest.approx(0.5)
    assert result.details["summary"]["correct"] == 1
    assert [record["status"] for record in records] == [
        "ok",
        "ok",
        "failed",
        "rejected",
    ]
    assert "corpus_accuracy=0.2500" in benchmark_run.repeat_line(2, result)


def test_subset_filters_are_named_fields_of_the_dataset() -> None:
    assert parse_subset("category=a,category=b,task=c", "mmsu") == {
        "category": ["a", "b"],
        "task": ["c"],
    }
    assert parse_subset(None, "mmmu") == {}
    for subset, loader in (
        ("modality=x", "mmsu"),
        ("reasoning", "mmar"),
        ("category=a", "mmmu"),
    ):
        with pytest.raises(ValueError, match="--subset"):
            parse_subset(subset, loader)


@pytest.mark.parametrize(
    ("benchmark_id", "options"),
    [
        ("asr/seedtts-en", RunOptions(temperature=0.5)),
        ("asr/seedtts-en", RunOptions(omni=OmniOptions(prompt="x"))),
        ("omni/mmsu", RunOptions(profile_events=True)),
    ],
)
def test_an_option_of_another_family_is_refused_before_loading(
    monkeypatch: pytest.MonkeyPatch, benchmark_id: str, options: RunOptions
) -> None:
    def must_not_load(task, benchmark, options):
        raise AssertionError("loaded samples before refusing the option")

    monkeypatch.setattr(AsrTask, "load", must_not_load)
    monkeypatch.setattr(OmniUnderstandingTask, "load", must_not_load)
    with pytest.raises(ValueError, match="takes no"):
        benchmark_run.run(benchmark_id, options)


def test_an_option_the_omni_request_cannot_carry_is_refused() -> None:
    with pytest.raises(ValueError, match="video benchmarks take no"):
        check_omni_options("videomme", OmniOptions(), stream=True)
    with pytest.raises(ValueError, match="only the video benchmarks"):
        check_omni_options("mmsu", OmniOptions(video_fps=2.0), stream=False)
    check_omni_options("videoamme", OmniOptions(video_fps=2.0), stream=False)


def test_omni_loader_gets_the_source_split_and_filters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory is MMAR audio beside the registered questions, the full MMMU set is its loader's default, and MMAU is the split that has answers."""
    calls: dict[str, dict[str, object]] = {}

    def record(name: str):
        def load(*arguments: object, **settings: object) -> list[object]:
            calls[name] = settings
            return []

        return load

    for name in ("mmar", "mmmu", "mmau"):
        monkeypatch.setattr(omni_understanding, f"load_{name}_samples", record(name))
    load_checked(
        BENCHMARKS["omni/mmar"],
        RunOptions(dataset_source=str(tmp_path), subset="modality=speech", seed=3),
    )
    assert calls["mmar"]["audio_root"] == str(tmp_path)
    assert "repo_id" not in calls["mmar"]
    assert (calls["mmar"]["modalities"], calls["mmar"]["seed"]) == (["speech"], 3)
    load_checked(BENCHMARKS["omni/mmmu"], RunOptions())
    assert calls["mmmu"]["repo_id"] is None
    load_checked(BENCHMARKS["omni/mmmu-ci-50"], RunOptions())
    assert calls["mmmu"]["repo_id"] == "zhaochenyang20/mmmu-ci-50"
    loaded = load_checked(BENCHMARKS["omni/mmau"], RunOptions())
    assert calls["mmau"]["split"] == "test_mini"
    assert loaded.dataset_id == "lmms-lab/mmau"


@pytest.mark.parametrize(
    "options",
    [
        RunOptions(revision="abc"),
        RunOptions(language="en"),
        RunOptions(inputs="unique"),
        RunOptions(cache="cold"),
        RunOptions(split="test"),
        RunOptions(subset="category=x"),
    ],
)
def test_omni_refuses_a_selection_it_cannot_apply(options: RunOptions) -> None:
    with pytest.raises(ValueError):
        load_checked(BENCHMARKS["omni/mmmu"], options)
