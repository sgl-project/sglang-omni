# SPDX-License-Identifier: Apache-2.0
"""SeedTTS speech benchmark: model profiles, WER filter, run options, per-point output directories, soak and mixture loads, and scoring of saved audio."""

import argparse
import asyncio
import base64
import io
import json
import os
import re
import socket
import sys
import threading
import wave
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from aiohttp import web
from pydantic import JsonValue

from benchmarks.benchmarker import runner as runner_module
from benchmarks.benchmarker import speech
from benchmarks.benchmarker.data import FinishReason
from benchmarks.benchmarker.options import (
    RunOptions,
    add_run_arguments,
    run_options_from_arguments,
)
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import (
    Distribution,
    InputCounts,
    LoadResult,
    Results,
    Stat,
    aggregate_repeats,
    read_results,
    write_results,
)
from benchmarks.benchmarker.runner import BenchmarkRunner, RunConfig
from benchmarks.benchmarker.speech import score
from benchmarks.benchmarker.task import (
    Benchmark,
    LoadedSamples,
    refuse_unaccepted_options,
)
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.eval import benchmark_drama3_codec as codec_benchmark
from benchmarks.eval.benchmark_drama3_codec import frame_partitions, read_codes
from benchmarks.metrics.mixture import MixtureLoad
from benchmarks.metrics.wer import (
    SampleOutput,
    calculate_asr_speed_metrics,
    calculate_wer_metrics,
)
from benchmarks.tasks import asr
from benchmarks.tasks import tts as tts_tasks
from benchmarks.tasks import tts_benchmark
from benchmarks.tasks import tts_seedtts as tts
from benchmarks.tasks.audio_artifacts import TtsAudioArtifacts
from benchmarks.tasks.tts import (
    _build_tts_payload,
    make_tts_send_fn,
    stream_outcome_collector,
)
from benchmarks.tasks.tts_benchmark import (
    TTS_SEEDTTS_TASK,
    speech_points,
    speech_repeat,
    tts_config,
)
from benchmarks.tasks.tts_seedtts import (
    TtsSeedttsBenchmarkConfig,
    _build_results_config,
    parse_mixture_loads,
    plan_sustained_overshoot,
    run_tts_mixture_sweep,
    run_tts_sustained_overshoot,
)
from sglang_omni.admission import QueueFullError
from tests.utils import QWEN3_ASR_WER_CONCURRENCY, assert_wer_partitioned

SEEDTTS_SAMPLE = SampleInput(
    sample_id="sample-1",
    ref_text="reference",
    ref_audio="ref.wav",
    target_text="hello world",
)
SEEDTTS_EN = BENCHMARKS["tts/seedtts-en"]


def options_from_cli(*arguments: str) -> RunOptions:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    return run_options_from_arguments(parser.parse_args(list(arguments)))


def check_tts_options(benchmark: Benchmark, options: RunOptions) -> None:
    """What run() refuses before anything loads: the options the task does not accept, then the combinations its engine cannot run."""
    refuse_unaccepted_options(benchmark, options)
    benchmark.task.check(benchmark, options)


def config_from_cli(*arguments: str) -> TtsSeedttsBenchmarkConfig:
    """The engine config of a run's first load, built the way the run command builds it."""
    options = options_from_cli(*arguments)
    check_tts_options(SEEDTTS_EN, options)
    model = options.model or "tts"
    return tts_config(
        SEEDTTS_EN,
        options,
        model=model,
        concurrency=speech_points(SEEDTTS_EN, options, model=model)[0][0],
        output_dir=options.output_dir or Path("results"),
    )


@pytest.mark.parametrize(
    "model, is_auk",
    [
        ("tencent/AuK", True),
        ("tencent/AuK-Flash", True),
        ("tencent/AuK@revision", True),
        ("/ckpt/auk-flash", True),
        ("fishaudio/s2-pro", False),
    ],
)
def test_cli_defaults_follow_checkpoint_name(model: str, is_auk: bool) -> None:
    config = config_from_cli("--model", model)
    if is_auk:
        assert config.concurrency == config.warmup == 1
        assert config.seed == 1234
    else:
        assert config.concurrency == tts.DEFAULT_TTS_BENCHMARK_CONCURRENCY
        assert config.warmup is None
        assert config.seed is None


def test_filtered_wer_mean_keeps_exactly_50_percent_and_excludes_failures():
    metrics = calculate_wer_metrics(
        [
            SampleOutput(is_success=True, wer=0, hits=10),
            SampleOutput(is_success=True, wer=0.5, hits=1, deletions=1),
            SampleOutput(is_success=True, wer=0.75, hits=1, deletions=3),
            SampleOutput(is_success=False),
        ],
        "en",
    )
    assert metrics["wer_below_50_per_sample_mean"] == 0.25
    assert metrics["wer_below_50_corpus"] == pytest.approx(1 / 12)
    assert metrics["n_above_50_pct_wer"] == 1
    assert metrics["evaluated"] == 3
    assert metrics["skipped"] == 1


def test_explicit_cli_overrides_model_profile_defaults() -> None:
    config = config_from_cli(
        "--model",
        "tencent/AuK",
        "--concurrency",
        "3",
        "--warmup",
        "0",
        "--seed",
        "7",
        "--output-dir",
        "custom-results",
        "--serve-config",
        "custom.yaml",
        "--max-tokens",
        "512",
    )
    assert config.concurrency == 3
    assert config.warmup == 0
    assert config.seed == 7
    assert config.output_dir == "custom-results"
    assert config.server_config == "custom.yaml"
    assert tts.resolve_max_new_tokens(config) == 512


@pytest.mark.parametrize(
    "model, max_new_tokens",
    [
        ("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", None),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", None),
        ("tencent/AuK-Flash", None),
    ],
)
def test_max_new_tokens_default_applies_without_cli(model, max_new_tokens):
    # note (Yucheng Hu): TTS CI builds the config directly, so the per-model
    # default has to resolve at request-build time, not only in _parse_args.
    config = tts.TtsSeedttsBenchmarkConfig(model=model, meta="meta.lst")
    payload = _build_tts_payload(
        SEEDTTS_SAMPLE,
        model,
        **tts._build_generation_kwargs(
            config
        ),  # noqa: leading-underscore  # production name
    )
    assert payload.get("max_new_tokens") == max_new_tokens


def test_stream_send_fn_records_the_ids_the_outcome_collector_needs():
    async def iter_pcm_chunks() -> AsyncIterator[tuple[bytes, bool]]:
        yield bytes(8), True

    session = MagicMock()
    session.post.return_value.__aenter__.return_value = MagicMock(
        status=200,
        headers={
            "Content-Type": "audio/pcm",
            "X-Request-Id": "correlation-1",
            "X-SGLang-Omni-Speech-Id": "speech-1",
            "X-SGLang-Omni-Worker": "worker-b",
            "x-sample-rate": "4",
            "x-channels": "1",
            "x-bit-depth": "16",
        },
        content=MagicMock(iter_chunks=iter_pcm_chunks),
    )
    send_fn = make_tts_send_fn(
        "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        "http://host/v1/audio/speech",
        stream=True,
    )

    result = asyncio.run(send_fn(session, SEEDTTS_SAMPLE))

    assert result.is_success
    assert result.speech_outcome_id == "speech-1"
    assert result.server_worker_id == "worker-b"

    session.get.assert_not_called()


@pytest.mark.parametrize("save_audio_dir", ["out", None])
def test_removed_save_audio_dir_fails_before_post(
    tmp_path: Path, save_audio_dir: str | None
) -> None:
    session = MagicMock()
    removed_dir = str(tmp_path) if save_audio_dir is not None else None
    with pytest.raises(TypeError, match="audio_artifacts") as exc_info:
        make_tts_send_fn(
            "tts",
            "http://host/v1/audio/speech",
            save_audio_dir=removed_dir,
        )
    assert "await artifacts.flush()" in str(exc_info.value)
    session.post.assert_not_called()
    with pytest.raises(TypeError, match="audio_artifacts") as payload_exc_info:
        _build_tts_payload(
            SEEDTTS_SAMPLE,
            "tts",
            save_audio_dir=removed_dir,
        )
    assert "await artifacts.flush()" in str(payload_exc_info.value)


@pytest.mark.asyncio
async def test_slow_outcomes_do_not_occupy_generation_connections() -> None:
    lookup_started = asyncio.Event()
    generations_finished = asyncio.Event()
    release_lookups = asyncio.Event()
    completed = 0
    request_count = 120
    lookup_ids: list[str] = []

    async def speech(request: web.Request) -> web.Response:
        nonlocal completed
        if completed:
            await lookup_started.wait()
        else:
            pass
        completed += 1
        if completed == request_count:
            generations_finished.set()
        else:
            pass
        return web.Response(
            body=bytes(8),
            content_type="audio/pcm",
            headers={
                "X-SGLang-Omni-Speech-Id": f"speech#{completed}?%",
                "X-SGLang-Omni-Worker": "worker-b",
                "X-Sample-Rate": "4",
                "X-Channels": "1",
                "X-Bit-Depth": "16",
            },
        )

    async def outcome(request: web.Request) -> web.Response:
        lookup_ids.append(request.match_info["speech_id"])
        assert request.headers["x-sglang-omni-route-worker"] == "worker-b"
        lookup_started.set()
        await release_lookups.wait()
        return web.json_response(
            {
                "finish_reason": "length",
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 120,
                    "engine_time_s": 4.8,
                },
            }
        )

    application = web.Application()
    application.router.add_post("/v1/audio/speech", speech)
    application.router.add_get("/v1/audio/speech/{speech_id}", outcome)
    server = web.AppRunner(application)
    await server.setup()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.setblocking(False)
        api_url = f"http://127.0.0.1:{listener.getsockname()[1]}/v1/audio/speech"
        await web.SockSite(server, listener).start()
        try:
            runner = BenchmarkRunner(
                RunConfig(max_concurrency=1, warmup=0, disable_tqdm=True)
            )
            send = make_tts_send_fn(
                "tts", api_url, stream=True, no_ref_audio=True, no_ref_text=True
            )
            async with stream_outcome_collector(api_url) as collect:
                task = asyncio.create_task(
                    runner.run(
                        [SEEDTTS_SAMPLE] * request_count, send, after_send=collect
                    )
                )
                try:
                    await asyncio.wait_for(generations_finished.wait(), timeout=3)
                    assert not task.done()
                finally:
                    release_lookups.set()
                    results = await asyncio.wait_for(task, timeout=5)
            assert all(result.is_success for result in results)
            assert all(
                result.finish_reason is FinishReason.LENGTH for result in results
            )
            assert all(result.completion_tokens == 120 for result in results)
            assert all(result.tok_per_s == pytest.approx(25.0) for result in results)
            assert set(lookup_ids) == {
                f"speech#{index}?%" for index in range(1, request_count + 1)
            }
        finally:
            await server.cleanup()


def test_wer_fanout_preserves_all_twenty_samples_at_long_audio_admission_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # note (wenyao): routing can send every request to one four-slot worker.
    slots = threading.BoundedSemaphore(4)
    cohort = threading.Barrier(min(QWEN3_ASR_WER_CONCURRENCY, 20))
    uploaded: list[str] = []

    def post(
        url: str, *, files: dict[str, tuple[str, BinaryIO, str]], **kwargs: object
    ) -> requests.Response:
        admitted = slots.acquire(blocking=False)
        try:
            # note (wenyao): all requests attempt admission before slots reopen.
            cohort.wait(timeout=5)
            uploaded.append(files["file"][0])
            response = requests.Response()
            response.url = url
            response.status_code = 200 if admitted else 503
            response._content = json.dumps(  # noqa: leading-underscore  # upstream name
                {"text": "hello world"}
                if admitted
                else {
                    "detail": "Too many long-audio transcriptions in flight "
                    "(limit 4); retry later"
                }
            ).encode()
            return response
        finally:
            if admitted:
                slots.release()

    monkeypatch.setattr(asr.requests, "post", post)
    records: list[dict[str, str | bool | int]] = []
    for index in range(20):
        path = tmp_path / f"sample-{index}.wav"
        path.write_bytes(b"saved audio for mocked transcription service")
        records.append(
            {
                "sample_id": f"sample-{index}",
                "raw_response": "hello world",
                "is_success": True,
                "wav_path": str(path),
                "audio_duration_s": 31,
            }
        )
    result = asr.compute_text_audio_consistency_from_records(
        records,
        "en",
        "cuda:0",
        asr_router_port=12345,
        asr_concurrency=QWEN3_ASR_WER_CONCURRENCY,
    )

    assert len(uploaded) == len(set(uploaded)) == 20
    assert result["summary"]["evaluated"] == 20
    assert result["summary"]["skipped"] == 0
    assert_wer_partitioned(result, max_wer_below_50_corpus=0, max_n_above_50=0)
    assert asr.DEFAULT_ASR_TRANSCRIBE_CONCURRENCY == 32


def test_seedtts_benchmark_batch_args_default_to_64() -> None:
    config = config_from_cli()

    assert config.max_running_requests == 64
    assert config.max_queued_requests is None

    results_config = _build_results_config(
        config,
        base_url="http://localhost:8000",
    )
    assert results_config["max_running_requests"] == 64
    assert results_config["max_queued_requests"] is None


def test_seedtts_benchmark_batch_args_are_independent() -> None:
    config = config_from_cli(
        "--max-running-requests",
        "32",
        "--max-queued-requests",
        "16",
    )

    assert config.max_running_requests == 32
    assert config.max_queued_requests == 16

    results_config = _build_results_config(
        config,
        base_url="http://localhost:8000",
    )
    assert results_config["max_running_requests"] == 32
    assert results_config["max_queued_requests"] == 16


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ([], False),
        (["--stream"], True),
        (["--stream", "--no-collect-stream-outcomes"], False),
    ],
)
def test_outcome_collection_control_is_preserved_in_results(
    arguments: list[str],
    expected: bool,
) -> None:
    config = config_from_cli(*arguments)
    results_config = _build_results_config(config, base_url="http://localhost:8000")
    assert results_config["collect_stream_outcomes"] is expected


def test_results_config_records_sampling_and_omits_fingerprint() -> None:
    config = config_from_cli(
        "--temperature",
        "0.2",
        "--top-p",
        "0.9",
        "--top-k",
        "10",
        "--repetition-penalty",
        "1.1",
        "--seed",
        "3",
    )
    results_config = _build_results_config(config, base_url="http://localhost:8000")
    assert results_config["temperature"] == 0.2
    assert results_config["top_p"] == 0.9
    assert results_config["top_k"] == 10
    assert results_config["repetition_penalty"] == 1.1
    assert results_config["seed"] == 3
    assert "environment_fingerprint" not in results_config

    unset = _build_results_config(config_from_cli(), base_url="http://localhost:8000")
    assert unset["temperature"] is None
    assert unset["top_p"] is None
    assert unset["top_k"] is None
    assert unset["repetition_penalty"] is None
    assert unset["seed"] is None


@pytest.mark.parametrize(
    "model, max_new_tokens",
    [
        ("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", None),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", None),
    ],
)
def test_results_config_records_the_resolved_max_new_tokens(
    model: str, max_new_tokens: int | None
) -> None:
    results_config = _build_results_config(
        config_from_cli("--model", model), base_url="http://localhost:8000"
    )
    assert results_config["max_new_tokens"] == max_new_tokens


def test_plan_sustained_overshoot() -> None:
    plan = plan_sustained_overshoot(
        max_running_requests=32,
        max_queued_requests=16,
        duration_s=10,
    )
    assert plan.capacity == 48
    assert plan.concurrency == 0
    assert plan.request_rate == 96
    assert plan.request_count == 960
    assert plan.overshoot_ratio == 2.0
    with pytest.raises(ValueError, match="request_rate > admission capacity"):
        plan_sustained_overshoot(
            max_running_requests=32,
            max_queued_requests=16,
            duration_s=10,
            request_rate=48,
        )


def make_sample(sample_id: str) -> SampleInput:
    return SampleInput(
        sample_id=sample_id, ref_text="r", ref_audio="r.wav", target_text="t"
    )


def stub_seedtts_benchmark(monkeypatch, run_fn, *, samples=None) -> None:
    monkeypatch.setattr(
        "benchmarks.tasks.tts_seedtts.run_tts_seedtts_benchmark",
        run_fn,
    )
    monkeypatch.setattr(
        "benchmarks.tasks.tts_seedtts.print_speed_summary",
        lambda *args, **kwargs: None,
    )
    if samples is not None:
        monkeypatch.setattr(
            "benchmarks.tasks.tts_seedtts._load_benchmark_samples",
            lambda config: samples,
        )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--duration", "5"], "a soak, which needs --max-queued-requests"),
        (
            [
                "--duration",
                "5",
                "--max-queued-requests",
                "16",
                "--concurrency",
                "16,32",
            ],
            "a soak has no --concurrency or --repeats",
        ),
        (
            ["--duration", "5", "--max-queued-requests", "16", "--repeats", "3"],
            "a soak has no --concurrency or --repeats",
        ),
        (["--concurrency", "0"], "it needs --request-rate"),
        (
            ["--mixture", "48+16", "--concurrency", "8"],
            "--mixture sets its own clients",
        ),
        (["--mixture", "48+16", "--stream"], "--mixture sets its own clients"),
        (
            ["--mixture", "48+16", "--request-rate", "4"],
            "--mixture sets its own clients",
        ),
        (
            ["--mixture", "48+16", "--arrival-seed", "3"],
            "--mixture sets its own clients",
        ),
        (["--mixture", "48+16", "--warmup", "2"], "--mixture sets its own clients"),
        (["--inputs", "unique"], "takes no --inputs"),
        (["--fallback-percentage", "5"], "takes no asr options"),
        (["--cache", "warm"], "takes no --cache"),
        (["--language", "en"], "the language is the benchmark id"),
        (["--profile-events"], "takes no --profile-events"),
    ],
)
def test_cli_rejects_options_the_tts_engine_cannot_run(
    arguments: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        check_tts_options(SEEDTTS_EN, options_from_cli(*arguments))


@pytest.mark.parametrize(
    "arguments, model, expected",
    [
        ([], "tts", [(tts.DEFAULT_TTS_BENCHMARK_CONCURRENCY, None)]),
        (["--concurrency", "4,8"], "tts", [(4, None), (8, None)]),
        ([], "tencent/AuK-Flash", [(1, None)]),
        (["--concurrency", "3"], "tencent/AuK", [(3, None)]),
        (["--concurrency", "0", "--request-rate", "4"], "tts", [(0, None)]),
        (
            ["--mixture", "4+2,0+2", "--duration", "30"],
            "tts",
            [
                (6, MixtureLoad(non_streaming_clients=4, streaming_clients=2)),
                (2, MixtureLoad(non_streaming_clients=0, streaming_clients=2)),
            ],
        ),
    ],
)
def test_speech_points_list_each_concurrency_or_mixture_load(
    arguments: list[str], model: str, expected: list[tuple[int, MixtureLoad | None]]
) -> None:
    options = options_from_cli(*arguments)
    check_tts_options(SEEDTTS_EN, options)
    points = speech_points(SEEDTTS_EN, options, model=model)
    assert [(clients, mixture) for clients, name, mixture in points] == expected
    assert [name for clients, name, mixture in points] == [
        f"c{clients}" if mixture is None else mixture.name
        for clients, mixture in expected
    ]


def test_a_soak_is_one_point_with_no_client_cap() -> None:
    options = options_from_cli("--duration", "5", "--max-queued-requests", "16")
    check_tts_options(SEEDTTS_EN, options)
    assert speech_points(SEEDTTS_EN, options, model="tts") == [(0, "overshoot", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repeats, point_names",
    [(1, ["c16", "c32"]), (2, ["c16_r1", "c16_r2", "c32_r1", "c32_r2"])],
)
async def test_concurrency_loads_write_per_point_output_dirs_and_aggregate_repeats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repeats: int,
    point_names: list[str],
) -> None:
    seen_output_dirs: list[str] = []

    async def fake_run(
        config: TtsSeedttsBenchmarkConfig, *, samples: list[SampleInput]
    ) -> dict[str, JsonValue]:
        seen_output_dirs.append(config.output_dir)
        return {
            "summary": {
                "total_requests": 1,
                "completed_requests": 1,
                "failed_requests": 0,
                "wall_clock_s": 0.25,
                "latency_p95_s": 3.0 if config.output_dir.endswith("_r2") else 1.0,
            },
            "per_request": [{"id": samples[0].sample_id, "is_success": True}],
        }

    monkeypatch.setattr(tts_benchmark, "run_tts_seedtts_benchmark", fake_run)
    loads: list[LoadResult] = []
    records: list[dict[str, JsonValue]] = []
    await TTS_SEEDTTS_TASK.measure_loads(
        SEEDTTS_EN,
        LoadedSamples(
            samples=[make_sample("s0")],
            unique_count=1,
            dataset_id="seedtts",
            revision=None,
            language="en",
        ),
        options_from_cli("--concurrency", "16,32", "--repeats", str(repeats)),
        model="tts",
        output_dir=tmp_path,
        loads=loads,
        keep_records=records.extend,
        server_identity={},
    )

    expected_dirs = [str(tmp_path / name) for name in point_names]
    assert seen_output_dirs == expected_dirs
    assert [load.concurrency for load in loads] == [16, 32]
    assert [
        repeat.details["output_dir"] for load in loads for repeat in load.repeats
    ] == point_names
    assert loads[0].aggregate["speed.latency_s.p95"] == Stat(
        mean=float(repeats), min=1.0, max=float(2 * repeats - 1), n=repeats
    )
    assert loads[0].aggregate["speed.throughput_rps"].mean == 4.0
    assert "speed.latency_s.mean" not in loads[0].aggregate
    assert [(record["concurrency"], record["repeat"]) for record in records] == [
        (concurrency, repeat)
        for concurrency in (16, 32)
        for repeat in range(1, repeats + 1)
    ]


def test_speech_repeat_counts_queue_full_replies_as_rejected(tmp_path: Path) -> None:
    """A queue-full reply is the server holding its limit, so it is counted apart from a failed request."""
    result, records = speech_repeat(
        {
            "summary": {
                "total_requests": 3,
                "completed_requests": 1,
                "failed_requests": 2,
                "wall_clock_s": 2.0,
                "latency_mean_s": 0.4,
                "latency_p95_s": 0.5,
                "audio_ttfp_p95_s": 0.05,
                "rtf_mean": 0.2,
                "rtf_p95": 0.3,
                "audio_throughput_s_per_s": 6.0,
                "gpu_memory_peak_mib": 312,
            },
            "per_request": [
                {"id": "ok", "is_success": True, "error": None},
                {
                    "id": "full",
                    "is_success": False,
                    "error": f"HTTP 503: {QueueFullError.MESSAGE}",
                },
                {"id": "boom", "is_success": False, "error": "HTTP 500: boom"},
            ],
        },
        repeat=2,
        output_dir=tmp_path,
    )
    assert (result.requests, result.scored, result.failed, result.rejected) == (
        3,
        1,
        1,
        1,
    )
    assert result.speed.throughput_rps == 0.5
    assert result.speed.latency_s == Distribution(mean=0.4, p95=0.5)
    assert result.speed.first_output_s == Distribution(p95=0.05)
    assert result.speed.inter_chunk_s is None
    assert result.speed.rtf == Distribution(mean=0.2, p95=0.3)
    assert result.speed.rtfx == 6.0
    assert result.resources["gpu_memory_used_mib"] == {"max": 312}
    assert result.details["output_dir"] == tmp_path.name
    assert [(record["repeat"], record["status"]) for record in records] == [
        (2, "ok"),
        (2, "rejected"),
        (2, "failed"),
    ]


@pytest.mark.parametrize(
    "benchmark_id, error_rate, asr_base_url",
    [
        ("tts/seedtts-en", "wer", "http://127.0.0.1:9000"),
        ("tts/seedtts-zh", "cer", None),
    ],
)
def test_score_adds_the_error_rate_to_the_results_of_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_id: str,
    error_rate: str,
    asr_base_url: str | None,
) -> None:
    """A clip that generated but could not be transcribed is skipped, so the run no longer reads as fully scored."""
    point_dir = tmp_path / "c2"
    point_dir.mkdir()
    saved_pass: dict[str, JsonValue] = {
        "summary": {
            "total_requests": 2,
            "completed_requests": 2,
            "failed_requests": 0,
            "wall_clock_s": 1.0,
        },
        "per_request": [
            {"id": "first", "is_success": True},
            {"id": "second", "is_success": True},
        ],
        "config": {"model": "tts", "meta": "unused", "concurrency": 2},
    }
    (point_dir / "speed_results.json").write_text(json.dumps(saved_pass))
    (point_dir / "generated.json").write_text(
        json.dumps([{"sample_id": "sample-1", "wav_path": "sample-1.wav"}])
    )
    generated = speech_repeat(saved_pass, repeat=1, output_dir=point_dir)[0]
    write_results(
        Results(
            benchmark=benchmark_id,
            provenance={},
            options={},
            inputs=InputCounts(sent=2, unique=2),
            loads=[aggregate_repeats(2, [generated], name="16+16")],
        ),
        tmp_path,
    )
    assert read_results(tmp_path).is_complete
    server_ports: list[int] = []
    transcribed: list[tuple[str, str, str, int]] = []

    @contextmanager
    def server(*, model_path: str, port: int, **keywords: object) -> Iterator[None]:
        assert model_path == "test-asr"
        server_ports.append(port)
        yield

    def transcribe(
        config: TtsSeedttsBenchmarkConfig, *, asr_router_port: int
    ) -> dict[str, JsonValue]:
        transcribed.append(
            (config.output_dir, config.lang, config.asr_model_path, asr_router_port)
        )
        return {
            "wer_summary": {
                "wer_corpus": 0.25,
                "wer_per_sample_max": 0.5,
                "wer_below_50_corpus": 0.2,
                "n_above_50_pct_wer": 0,
                "evaluated": 1,
            }
        }

    monkeypatch.setattr(speech, "managed_omni_server", server)
    monkeypatch.setattr(tts_benchmark, "run_tts_seedtts_transcribe", transcribe)
    with pytest.raises(ValueError, match="--asr-base-url must be"):
        score(tmp_path, metrics=["wer"], asr_base_url="http://10.0.0.1:9000")

    scored = score(
        tmp_path, metrics=["wer"], asr_base_url=asr_base_url, asr_model="test-asr"
    )

    expected_port = 9000 if asr_base_url is not None else server_ports[0]
    assert server_ports == ([] if asr_base_url is not None else [expected_port])
    assert transcribed == [
        (str(point_dir), benchmark_id.rsplit("-", 1)[1], "test-asr", expected_port)
    ]
    assert scored[0].accuracy == {
        error_rate: 0.25,
        "per_sample_max": 0.5,
        "wer_below_50_corpus": 0.2,
        "n_above_50_pct_wer": 0,
    }
    rewritten = read_results(tmp_path)
    load = rewritten.loads[0]
    assert (load.scored, load.skipped, load.name) == (1, 1, "16+16")
    assert load.aggregate[f"accuracy.{error_rate}"].mean == 0.25
    assert load.repeats[0].accuracy == scored[0].accuracy
    assert load.repeats[0].details["wer_summary"]["evaluated"] == 1


@pytest.mark.asyncio
async def test_sustained_overshoot_uses_open_loop_and_unique_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[TtsSeedttsBenchmarkConfig] = []
    seen_samples: list[list[str]] = []

    async def fake_run(config: TtsSeedttsBenchmarkConfig, **kwargs) -> dict:
        seen.append(config)
        seen_samples.append([sample.sample_id for sample in kwargs["samples"]])
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        return {
            "summary": {
                "completed_requests": 1,
                "failed_requests": 1,
                "latency_p95_s": 0.4,
                "audio_ttfp_p95_s": 0.05,
            },
            "per_request": [
                {
                    "is_success": True,
                    "error": None,
                    "audio_ttfp_s": 0.05,
                    "latency_s": 0.4,
                },
                {
                    "is_success": False,
                    "error": f"HTTP 503: {QueueFullError.MESSAGE}",
                    "audio_ttfp_s": None,
                    "latency_s": 0.01,
                },
                {
                    "is_success": False,
                    "error": "HTTP 500: boom",
                    "audio_ttfp_s": None,
                    "latency_s": 1.0,
                },
            ],
            "config": {"concurrency": config.concurrency},
        }

    stub_seedtts_benchmark(monkeypatch, fake_run, samples=[make_sample("s0")])

    payload = await run_tts_sustained_overshoot(
        config_from_cli(
            "--output-dir",
            str(tmp_path),
            "--duration",
            "1",
            "--max-running-requests",
            "32",
            "--max-queued-requests",
            "16",
            "--request-rate",
            "64",
        )
    )

    assert seen[0].concurrency == 0
    assert seen[0].request_rate == 64
    assert seen[0].output_dir == str(tmp_path / "overshoot")
    assert payload["outcomes"] == {
        "total_requests": 3,
        "success": 1,
        "queue_full": 1,
        "other_failed": 1,
        "success_ttfa_p95_s": 0.05,
        "queue_full_latency_p95_s": 0.01,
    }
    assert len(set(seen_samples[0])) == 64
    assert (tmp_path / "overshoot" / "sustained_overshoot.json").is_file()


@pytest.mark.parametrize("frame_count", [1, 10, 63, 64, 65, 129, 500])
def test_codec_reproduction_covers_every_frame_once(frame_count: int) -> None:
    counts = frame_partitions(frame_count)
    assert sum(counts) == frame_count
    assert all(1 <= count <= 64 for count in counts)
    with pytest.raises(ValueError, match="at least one frame"):
        frame_partitions(0)


def test_codec_reproduction_retains_failed_manifest_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes = tmp_path / "codes.npy"
    np.save(codes, np.zeros((10, 3), dtype=np.int64))
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codec",
            "--codec-path",
            "checkpoint",
            "--codes",
            str(codes),
            "--output-dir",
            str(output),
        ],
    )
    monkeypatch.setattr(
        codec_benchmark.subprocess,
        "check_output",
        lambda command, **kwargs: "test-head\n" if kwargs.get("text") else b"",
    )

    def fail_decode(codec_path: str, device: str, code_tensor, directory: Path) -> None:
        raise RuntimeError("decode failed")

    monkeypatch.setattr(codec_benchmark, "run_comparison", fail_decode)
    with pytest.raises(RuntimeError, match="decode failed"):
        codec_benchmark.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["frames"] == 3
    assert manifest["error"] == "RuntimeError: decode failed"
    with pytest.raises(FileExistsError):
        codec_benchmark.main()
    assert json.loads((output / "manifest.json").read_text()) == manifest


def test_codec_reproduction_validates_integer_code_inputs(tmp_path: Path) -> None:
    path = tmp_path / "codes.npy"
    expected = np.arange(30, dtype=np.int64).reshape(10, 3)
    np.save(path, expected)
    assert np.array_equal(read_codes(path).numpy()[0], expected)
    for invalid in [expected.astype(np.float32), expected.reshape(-1), -expected]:
        np.save(path, invalid)
        with pytest.raises(ValueError):
            read_codes(path)


@pytest.mark.skipif(sys.platform != "darwin", reason="libproc is macOS only")
@pytest.mark.asyncio
async def test_native_server_run_inlines_references_and_samples_its_tree(
    tmp_path: Path,
) -> None:
    """A native server reads ref_audio only as a data URI, and its stage
    workers' memory must count toward the peak."""
    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"RIFF-reference")
    received: list[dict[str, object]] = []

    async def speech(request: web.Request) -> web.Response:
        received.append(await request.json())
        audio = io.BytesIO()
        with wave.open(audio, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(bytes(4800))
        return web.Response(body=audio.getvalue(), content_type="audio/wav")

    application = web.Application()
    application.router.add_post("/v1/audio/speech", speech)
    server = web.AppRunner(application)
    await server.setup()
    # A child of this process stands in for a server's stage worker.
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(30)"
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.setblocking(False)
        await web.SockSite(server, listener).start()
        try:
            config = config_from_cli(
                "--model",
                "tencent/AuK-Flash",
                "--base-url",
                f"http://127.0.0.1:{listener.getsockname()[1]}",
                "--inline-ref-audio",
                "--server-pid",
                str(os.getpid()),
                "--warmup",
                "0",
                "--output-dir",
                str(tmp_path / "results"),
            )
            await tts.run_tts_seedtts_benchmark(
                config,
                samples=[
                    SampleInput(
                        sample_id="sample-1",
                        ref_text="reference",
                        ref_audio=str(reference),
                        target_text="hello world",
                    )
                ],
            )
        finally:
            worker.kill()
            await worker.wait()
            await server.cleanup()
    assert received[0]["ref_audio"] == "data:audio/wav;base64," + base64.b64encode(
        b"RIFF-reference"
    ).decode("ascii")
    assert "max_new_tokens" not in received[0]
    memory = json.loads((tmp_path / "results" / "memory.json").read_text())
    sampled_processes = {
        process["process_id"]
        for sample in memory["samples"]
        for process in sample["processes"]
    }
    assert {os.getpid(), worker.pid} <= sampled_processes
    assert memory["peak_physical_footprint_bytes"] > 0


def test_asr_speed_counts_scored_and_unscorable_transcriptions() -> None:
    """Scored and unscorable transcriptions both contribute to speed, unlike request failures."""
    outputs = [
        SampleOutput(
            is_transcribed=True,
            is_success=True,
            asr_latency_s=0.25,
            audio_duration_s=1.0,
        ),
        SampleOutput(is_transcribed=True, asr_latency_s=0.75, audio_duration_s=3.0),
        SampleOutput(error="Transcription failed", asr_latency_s=9.0),
    ]
    speed = calculate_asr_speed_metrics(outputs, wall_time_s=2.0)
    wer = calculate_wer_metrics(outputs, "en")
    assert speed["evaluated"] == 2
    assert speed["failed_requests"] == 1
    assert speed["asr_throughput_samples_per_s"] == 1.0
    assert speed["asr_latency_mean_s"] == 0.5
    assert speed["asr_latency_p95_s"] == pytest.approx(0.725)
    assert speed["asr_audio_processed_s"] == 4.0
    assert speed["asr_rtf_mean"] == 0.25
    assert wer["evaluated"] == 1
    assert wer["skipped"] == 2


def test_parse_mixture_loads_keeps_the_given_order() -> None:
    assert parse_mixture_loads("48+16, 16+16,48+0,0+16") == [
        MixtureLoad(non_streaming_clients=48, streaming_clients=16),
        MixtureLoad(non_streaming_clients=16, streaming_clients=16),
        MixtureLoad(non_streaming_clients=48, streaming_clients=0),
        MixtureLoad(non_streaming_clients=0, streaming_clients=16),
    ]


@pytest.mark.parametrize(
    "value", ["48", "48+", "+16", "-1+2", "0+0", "a+b", "48+16,48+16", ""]
)
def test_parse_mixture_loads_rejects_malformed_loads(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_mixture_loads(value)


def test_cli_accepts_a_mixture_above_capacity_without_warmup() -> None:
    config = config_from_cli(
        "--mixture",
        "48+16",
        "--max-running-requests",
        "32",
        "--max-queued-requests",
        "16",
        "--warmup",
        "0",
    )
    assert (config.concurrency, config.warmup) == (64, 0)


def test_mixture_config_records_the_load_and_keeps_the_legacy_concurrency() -> None:
    legacy = config_from_cli()
    assert legacy.concurrency == tts.DEFAULT_TTS_BENCHMARK_CONCURRENCY
    assert _build_results_config(legacy, base_url="http://h")["mixture"] is None

    load = MixtureLoad(non_streaming_clients=48, streaming_clients=16)
    # note (wilsonzheng0327): the mixture sweep sets each point's load on the leg config the same way.
    single = replace(config_from_cli("--mixture", "48+16"), mixture=load)
    results_config = _build_results_config(single, base_url="http://h")
    assert (results_config["concurrency"], results_config["warmup"]) == (64, 64)
    assert results_config["stream"] is None
    assert results_config["collect_stream_outcomes"] is True
    assert results_config["mixture"] == {
        "non_streaming_clients": 48,
        "streaming_clients": 16,
        "settle_s": 10.0,
        "duration_s": 120.0,
    }

    for warmup, expected_warmup in ((None, 64), (0, 0)):
        direct = TtsSeedttsBenchmarkConfig(
            model="tts", meta="unused", mixture=load, warmup=warmup
        )
        recorded = _build_results_config(direct, base_url="http://h")
        assert (recorded["concurrency"], recorded["warmup"]) == (64, expected_warmup)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repeats, point_names, streaming_audio",
    [
        (1, ["ns48_s16", "ns48_s0"], {"mean": 50.0, "min": 50.0, "max": 50.0, "n": 1}),
        (
            2,
            ["ns48_s16_r1", "ns48_s16_r2", "ns48_s0_r1", "ns48_s0_r2"],
            {"mean": 75.0, "min": 50.0, "max": 100.0, "n": 2},
        ),
    ],
)
async def test_mixture_sweep_writes_per_load_output_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repeats: int,
    point_names: list[str],
    streaming_audio: dict[str, float | int],
) -> None:
    seen: list[TtsSeedttsBenchmarkConfig] = []

    async def fake_run(config: TtsSeedttsBenchmarkConfig, **_kwargs) -> dict:
        seen.append(config)
        audio_scale = 2.0 if config.output_dir.endswith("_r2") else 1.0
        classes = list(config.mixture.clients_by_class)
        return {
            "summary": {"completed_requests": 4, "failed_requests": 0},
            "summary_by_class": {
                request_class: {"audio_throughput_s_per_s": 50.0 * audio_scale}
                for request_class in classes
            },
            "mixture": {
                "outside_window_failed_requests": {
                    request_class: 1 for request_class in classes
                }
            },
        }

    stub_seedtts_benchmark(monkeypatch, fake_run)
    monkeypatch.setattr(tts, "print_mixture_summary", lambda *args, **kwargs: None)
    loads = parse_mixture_loads("48+16,48+0")
    config = config_from_cli(
        "--output-dir",
        str(tmp_path),
        "--mixture",
        "48+16,48+0",
        "--mixture-settle",
        "5",
        "--duration",
        "60",
    )

    with pytest.raises(RuntimeError) as error:
        await run_tts_mixture_sweep(config, loads, repeats=repeats)

    expected_dirs = [str(tmp_path / name) for name in point_names]
    for point_dir in expected_dirs:
        failed_requests = 2 if "ns48_s16" in point_dir else 1
        assert f"{point_dir} ({failed_requests} failed)" in str(error.value)
    assert [point.output_dir for point in seen] == expected_dirs
    assert [(point.mixture, point.concurrency) for point in seen] == [
        (load, load.total_clients) for load in loads for _ in range(repeats)
    ]
    written = json.loads((tmp_path / "mixture_sweep.json").read_text())
    assert written["loads"] == ["ns48_s16", "ns48_s0"]
    leg_config = written["config"]
    assert leg_config["mixture"] == {
        "loads": ["ns48_s16", "ns48_s0"],
        "settle_s": 5.0,
        "duration_s": 60.0,
    }
    assert {leg_config[name] for name in ("stream", "concurrency", "warmup")} == {None}
    assert leg_config["collect_stream_outcomes"] is True
    mixture_row, single_row = written["rows"]
    assert mixture_row["category"] == "mixture"
    assert single_row["category"] == "non_streaming"
    assert set(single_row["summary_by_class"]) == {"non_streaming"}
    assert (
        mixture_row["summary_by_class"]["streaming"]["audio_throughput_s_per_s"]
        == streaming_audio
    )
    assert mixture_row["failed_requests"] == 2 * repeats
    per_repeat_dirs = [item["output_dir"] for item in mixture_row["per_repeat"]]
    assert per_repeat_dirs == expected_dirs[:repeats]


@asynccontextmanager
async def fake_speech_server(
    stream_flags: list[bool], streaming_status: int
) -> AsyncIterator[str]:
    """Serve WAV to non streaming requests and PCM or the given error status to streams."""
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(bytes(1600))

    async def speech(request: web.Request) -> web.Response:
        payload = await request.json()
        stream_flags.append(bool(payload.get("stream")))
        await asyncio.sleep(0.01)
        if payload.get("stream") and streaming_status != 200:
            return web.Response(status=streaming_status, text="queue full")
        elif payload.get("stream"):
            return web.Response(
                body=bytes(1600),
                content_type="audio/pcm",
                headers={
                    "X-SGLang-Omni-Speech-Id": "speech-1",
                    "X-Sample-Rate": "8000",
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                },
            )
        else:
            return web.Response(body=wav_buffer.getvalue(), content_type="audio/wav")

    async def outcome(request: web.Request) -> web.Response:
        return web.Response(status=404)

    application = web.Application()
    application.router.add_post("/v1/audio/speech", speech)
    application.router.add_get("/v1/audio/speech/{speech_id}", outcome)
    server = web.AppRunner(application)
    await server.setup()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.setblocking(False)
        await web.SockSite(server, listener).start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            await server.cleanup()


@pytest.mark.asyncio
async def test_mixture_run_against_a_fake_server_tags_both_classes(
    tmp_path: Path,
) -> None:
    """Each class reaches the server in its own mode and every request is saved."""
    stream_flags: list[bool] = []
    async with fake_speech_server(stream_flags, streaming_status=200) as base_url:
        config = TtsSeedttsBenchmarkConfig(
            model="tts",
            meta="unused",
            base_url=base_url,
            output_dir=str(tmp_path),
            concurrency=3,
            mixture=MixtureLoad(non_streaming_clients=2, streaming_clients=1),
            mixture_duration_s=0.2,
            mixture_settle_s=0.05,
        )
        results = await tts.run_tts_seedtts_benchmark(
            config, samples=[make_sample(f"s{index}") for index in range(4)]
        )

    per_request = results["per_request"]
    assert set(results["summary_by_class"]) == {"non_streaming", "streaming"}
    assert {entry["request_class"] for entry in per_request} == {
        "non_streaming",
        "streaming",
    }
    for entry in per_request:
        is_stream = entry["request_class"] == "streaming"
        assert entry["id"].split("#")[1][0] == ("s" if is_stream else "n")
        assert (entry["audio_ttfp_s"] is not None) is is_stream
    assert set(stream_flags) == {True, False}
    generated = json.loads((tmp_path / "generated.json").read_text())
    assert {entry["sample_id"] for entry in generated} == {
        entry["id"] for entry in per_request
    }
    saved = json.loads((tmp_path / "speed_results.json").read_text())
    assert saved["mixture"]["load"] == "ns2_s1"
    assert saved["config"]["mixture"]["streaming_clients"] == 1


@pytest.mark.asyncio
async def test_a_mixture_whose_streams_are_rejected_fails_after_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streams rejected with 503 read like starved streams, and the run used to exit 0."""
    monkeypatch.setattr(
        tts,
        "_load_benchmark_samples",
        lambda config: [make_sample(f"s{index}") for index in range(4)],
    )
    stream_flags: list[bool] = []
    async with fake_speech_server(stream_flags, streaming_status=503) as base_url:
        config = TtsSeedttsBenchmarkConfig(
            model="tts",
            meta="unused",
            base_url=base_url,
            output_dir=str(tmp_path),
            concurrency=3,
            warmup=0,
            mixture_duration_s=0.2,
            mixture_settle_s=0.05,
        )
        with pytest.raises(
            tts.MixtureFailedError, match=re.escape(f"{tmp_path / 'ns2_s1'} (1 failed)")
        ):
            await tts.run_tts_mixture_sweep(
                config,
                [MixtureLoad(non_streaming_clients=2, streaming_clients=1)],
                repeats=1,
            )

    assert stream_flags.count(True) == 1
    saved = json.loads((tmp_path / "ns2_s1" / "speed_results.json").read_text())
    assert [
        entry["error"]
        for entry in saved["per_request"]
        if entry["request_class"] == "streaming"
    ] == ["HTTP 503: queue full"]


@pytest.mark.asyncio
async def test_mixture_config_rejects_settings_the_runner_ignores() -> None:
    """A config built without the CLI used to run a mixture load with these dropped."""
    config = TtsSeedttsBenchmarkConfig(
        model="tts",
        meta="unused",
        mixture=MixtureLoad(non_streaming_clients=2, streaming_clients=1),
        warmup=5,
        stream=True,
        request_rate=4.0,
        arrival_seed=3,
        subtalker_dosample_ratio=0.5,
        inline_ref_audio=True,
        server_process_id=123,
    )
    with pytest.raises(ValueError) as error:
        await tts.run_tts_seedtts_benchmark(config)
    for name in (
        "warmup other than 0",
        "stream",
        "request_rate",
        "arrival_seed",
        "subtalker_dosample_ratio",
        "inline_ref_audio",
        "server_process_id",
    ):
        assert name in str(error.value)


@pytest.mark.parametrize(
    "saved_config, expected_mode, expected_concurrency",
    [
        (
            {
                "stream": None,
                "collect_stream_outcomes": True,
                "concurrency": 6,
                "mixture": {
                    "non_streaming_clients": 4,
                    "streaming_clients": 2,
                    "settle_s": 10.0,
                    "duration_s": 120.0,
                },
            },
            "mixture",
            6,
        ),
        ({"stream": False}, "non-streaming", tts.DEFAULT_TTS_BENCHMARK_CONCURRENCY),
    ],
)
def test_a_later_transcribe_keeps_the_generation_mode_of_the_saved_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved_config: dict,
    expected_mode: str,
    expected_concurrency: int,
) -> None:
    """Scoring after a mixture run used to record non streaming at concurrency 16."""
    (tmp_path / "speed_results.json").write_text(
        json.dumps({"summary": {}, "config": saved_config}), encoding="utf-8"
    )
    calls: list[dict] = []
    monkeypatch.setattr(
        tts, "run_seedtts_transcribe", lambda config, **kwargs: calls.append(kwargs)
    )

    tts.run_tts_seedtts_transcribe(
        config_from_cli("--output-dir", str(tmp_path)),
        asr_router_port=8000,
    )

    assert calls[0]["generation_mode"] == expected_mode
    assert calls[0]["wer_config"]["concurrency"] == expected_concurrency
    assert calls[0]["wer_config"]["mixture"] == saved_config.get("mixture")


@pytest.mark.parametrize(
    ("sample_ids", "max_samples", "expected_ids"),
    [
        (("row0#n0", "row1#s0", "row0#n2"), None, ("row0#n0", "row1#s0", "row0#n2")),
        (
            ("row2#s0", "row0#n0", "row1#s1", "row0#n3"),
            2,
            ("row0#n0", "row1#s1", "row0#n3"),
        ),
    ],
)
def test_similarity_after_a_mixture_run_scores_each_repeat_against_its_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_ids: tuple[str, ...],
    max_samples: int | None,
    expected_ids: tuple[str, ...],
) -> None:
    """Similarity on a mixture output used to skip every suffixed id, and --max-samples kept the first completions instead of the selected rows."""
    reference_paths = {
        name: tmp_path / f"{name}.ref.wav" for name in ("row0", "row1", "row2")
    }
    for reference_path in reference_paths.values():
        reference_path.write_bytes(b"reference")
    generated = []
    for sample_id in sample_ids:
        wav_path = tmp_path / f"{sample_id}.wav"
        wav_path.write_bytes(b"generated")
        generated.append(
            {"sample_id": sample_id, "wav_path": str(wav_path), "is_success": True}
        )
    (tmp_path / "generated.json").write_text(json.dumps(generated), encoding="utf-8")
    scored_pairs: list[tuple[str, str]] = []

    class FakeSpeakerSimilarity:
        def __init__(self, **kwargs: object) -> None:
            pass

        def score_batch(
            self, ref_audio_paths: list[str], wav_paths: list[str]
        ) -> list[float]:
            scored_pairs.extend(zip(ref_audio_paths, wav_paths))
            return [0.5] * len(wav_paths)

    monkeypatch.setattr(
        "benchmarks.tasks.tts.load_seedtts_samples",
        lambda meta, max_samples, split: [
            SampleInput(
                sample_id=name, ref_text="r", ref_audio=str(path), target_text="t"
            )
            for name, path in list(reference_paths.items())[:max_samples]
        ],
    )
    monkeypatch.setattr(
        "benchmarks.tasks.tts.ensure_speaker_similarity_assets",
        lambda **kwargs: SimpleNamespace(finetune_checkpoint="ft", wavlm_base="wavlm"),
    )
    monkeypatch.setattr(
        "benchmarks.tasks.tts.WavLMSpeakerSimilarity", FakeSpeakerSimilarity
    )
    (tmp_path / "speed_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "total_requests": len(sample_ids),
                    "completed_requests": len(sample_ids),
                    "failed_requests": 0,
                },
                "per_request": [],
                "config": {"model": "tts", "meta": "unused"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--benchmark"):
        score(tmp_path, metrics=["similarity"], device="cpu")

    scored = score(
        tmp_path,
        metrics=["similarity"],
        device="cpu",
        benchmark_id="tts/seedtts-en",
        max_samples=max_samples,
    )

    summary = scored[0].details["similarity_summary"]
    assert scored[0].accuracy == {"speaker_similarity": 0.5}
    assert summary["evaluated"] == len(expected_ids)
    assert summary["total_samples"] == len(expected_ids)
    assert not (tmp_path / "results.json").exists()
    assert sorted(scored_pairs) == sorted(
        (
            str(reference_paths[sample_id.rsplit("#", 1)[0]]),
            str(tmp_path / f"{sample_id}.wav"),
        )
        for sample_id in expected_ids
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("save_audio", [False, True])
async def test_audio_persistence_is_outside_generation_timing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stream: bool,
    concurrency: int,
    save_audio: bool,
) -> None:
    """Writing WAVs previously delayed requests and inflated benchmark timing."""
    clock_seconds = 0.0
    received_requests = 0
    output_directory = tmp_path / "results"
    pcm_bytes = bytes(range(8))
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as audio_file:
        audio_file.setparams((1, 2, 4, 4, "NONE", "not compressed"))
        audio_file.writeframes(pcm_bytes)
    wav_bytes = wav_buffer.getvalue()

    def perf_counter() -> float:
        return clock_seconds

    clock = SimpleNamespace(perf_counter=perf_counter)
    monkeypatch.setattr(tts_tasks, "time", clock)
    monkeypatch.setattr(runner_module, "time", clock)
    real_flush = TtsAudioArtifacts.flush

    async def flush(artifacts: TtsAudioArtifacts) -> None:
        nonlocal clock_seconds
        assert received_requests == 4
        assert not (output_directory / "speed_results.json").exists()
        assert not (output_directory / "generated.json").exists()
        clock_seconds += 14.0
        await real_flush(artifacts)

    monkeypatch.setattr(TtsAudioArtifacts, "flush", flush)

    async def speech(request: web.Request) -> web.Response:
        nonlocal clock_seconds, received_requests
        payload = await request.json()
        assert payload["response_format"] == ("pcm" if stream else "wav")
        received_requests += 1
        clock_seconds += 1.0
        return web.Response(
            body=pcm_bytes if stream else wav_bytes,
            content_type="audio/pcm" if stream else "audio/wav",
            headers={"x-sample-rate": "4", "x-channels": "1", "x-bit-depth": "16"},
        )

    application = web.Application()
    application.router.add_post("/v1/audio/speech", speech)
    server = web.AppRunner(application)
    await server.setup()
    site = web.TCPSite(server, "127.0.0.1", 0)
    await site.start()
    config = TtsSeedttsBenchmarkConfig(
        model="tts",
        meta="unused",
        base_url=f"http://127.0.0.1:{server.addresses[0][1]}",
        output_dir=str(output_directory),
        stream=stream,
        collect_stream_outcomes=False,
        voice_clone=False,
        concurrency=concurrency,
        warmup=2,
        subtalker_dosample_ratio=0.5,
        disable_tqdm=True,
    )
    samples = [replace(SEEDTTS_SAMPLE, sample_id=str(index)) for index in range(2)]
    try:
        results = await tts.run_tts_seedtts_benchmark(
            config, samples=samples, save_audio=save_audio
        )
    finally:
        await server.cleanup()
    assert received_requests == 4
    assert results["summary"]["wall_clock_s"] == 2.0
    generated = json.loads((output_directory / "generated.json").read_text())
    for entry in generated:
        assert entry["is_success"]
        assert entry["latency_s"] <= 2.0
        if save_audio:
            assert Path(entry["wav_path"]).read_bytes() == wav_bytes
        else:
            assert not entry["wav_path"]
    for result in results["per_request"]:
        assert result["latency_s"] == result["rtf"]
    assert (output_directory / "speed_results.json").exists()


@pytest.mark.asyncio
async def test_artifact_write_failure_does_not_publish_benchmark_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An incomplete audio cohort must not publish speed or quality metadata."""

    async def iter_pcm_chunks() -> AsyncIterator[tuple[bytes, bool]]:
        yield bytes(8), True

    session = MagicMock()
    session.post.return_value.__aenter__.return_value = MagicMock(
        status=200,
        headers={"Content-Type": "audio/pcm", "x-sample-rate": "4"},
        content=MagicMock(iter_chunks=iter_pcm_chunks),
    )
    session_factory = MagicMock()
    session_factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(runner_module.aiohttp, "ClientSession", session_factory)
    real_open = wave.open

    def open_audio(path: str, mode: str) -> wave.Wave_write:
        if mode == "wb":
            raise OSError("disk full")
        else:
            return real_open(path, mode)

    config = TtsSeedttsBenchmarkConfig(
        model="tts",
        meta="unused",
        output_dir=str(tmp_path),
        stream=True,
        collect_stream_outcomes=False,
        warmup=0,
        disable_tqdm=True,
    )
    monkeypatch.setattr(wave, "open", open_audio)
    with pytest.raises(OSError, match="disk full"):
        await tts.run_tts_seedtts_benchmark(config, samples=[SEEDTTS_SAMPLE])
    assert not (tmp_path / "speed_results.json").exists()
    assert not (tmp_path / "generated.json").exists()
    assert not (tmp_path / "results.csv").exists()


@pytest.mark.asyncio
async def test_audio_artifact_writes_pcm_frame_boundaries(
    tmp_path: Path,
) -> None:
    """Split PCM frames survive asynchronous WAV persistence."""
    artifacts = TtsAudioArtifacts(output_directory=tmp_path)
    artifacts.stage("warmup", (b"a", b"bcd"), (4, 1, 2))
    artifacts.stage("second", (bytes(4),), (4, 1, 2))
    await artifacts.flush()
    with wave.open(str(tmp_path / "warmup.wav"), "rb") as audio_file:
        assert audio_file.getnframes() == 2
        assert audio_file.readframes(2) == b"abcd"


@pytest.mark.parametrize("stream", [False, True])
def test_request_latency_ends_at_body_completion(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """Response cleanup previously made latency disagree with the RTF timer."""
    clock_seconds = 10.0
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as audio_file:
        audio_file.setparams((1, 2, 4, 4, "NONE", "not compressed"))
        audio_file.writeframes(bytes(8))

    def perf_counter() -> float:
        return clock_seconds

    async def iter_pcm_chunks() -> AsyncIterator[tuple[bytes, bool]]:
        nonlocal clock_seconds
        clock_seconds = 11.0
        yield bytes(8), True
        clock_seconds = 12.0

    async def read() -> bytes:
        nonlocal clock_seconds
        clock_seconds = 12.0
        return wav_buffer.getvalue()

    async def exit_response(
        *exceptions: BaseException | type[BaseException] | None,
    ) -> None:
        nonlocal clock_seconds
        assert exceptions == (None, None, None)
        clock_seconds = 100.0

    session = MagicMock()
    session.post.return_value.__aenter__.return_value = MagicMock(
        status=200,
        headers={"Content-Type": "audio/pcm", "x-sample-rate": "4"},
        content=MagicMock(iter_chunks=iter_pcm_chunks),
        read=read,
    )
    session.post.return_value.__aexit__.side_effect = exit_response
    monkeypatch.setattr(tts_tasks, "time", SimpleNamespace(perf_counter=perf_counter))
    send = make_tts_send_fn("tts", "http://host/v1/audio/speech", stream=stream)
    result = asyncio.run(send(session, SEEDTTS_SAMPLE))
    assert result.is_success
    assert result.audio_duration_s == 1.0
    assert result.latency_s == 2.0
    assert result.rtf == 2.0


def write_saved_pass(
    directory: Path, *, config: dict[str, JsonValue], extra: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """One generated pass on disk, as the engine leaves it for score."""
    directory.mkdir()
    saved_pass: dict[str, JsonValue] = {
        "summary": {
            "total_requests": 2,
            "completed_requests": 2,
            "failed_requests": 0,
            "wall_clock_s": 1.0,
        },
        "per_request": [
            {"id": "first", "is_success": True},
            {"id": "second", "is_success": True},
        ],
        "config": {"model": "tts", "meta": "unused", **config},
        **extra,
    }
    (directory / "speed_results.json").write_text(json.dumps(saved_pass))
    (directory / "generated.json").write_text(
        json.dumps([{"sample_id": "sample-1", "wav_path": "sample-1.wav"}])
    )
    return saved_pass


def test_score_rebuilds_the_settings_a_pass_was_generated_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """wer_results.json records the generation settings, so score must read them from the pass and not fall back to defaults; a mixture's window counts stay as they were, and nothing transcribed is no error rate."""
    saved_pass = write_saved_pass(
        tmp_path / "ns1_s1",
        config={
            "concurrency": None,
            "stream": None,
            "seed": 7,
            "max_new_tokens": 512,
            "voice": "calm",
            "sample_offset": 100,
            "max_samples": 50,
            "response_format": "pcm",
            "mixture": {"non_streaming_clients": 1, "streaming_clients": 1},
        },
        extra={"mixture": {"load": "ns1_s1"}},
    )
    generated = speech_repeat(saved_pass, repeat=1, output_dir=tmp_path / "ns1_s1")[0]
    write_results(
        Results(
            benchmark="tts/seedtts-en",
            provenance={},
            options={},
            inputs=InputCounts(sent=2, unique=2),
            loads=[aggregate_repeats(2, [generated])],
        ),
        tmp_path,
    )
    seen: list[TtsSeedttsBenchmarkConfig] = []

    def transcribe(
        config: TtsSeedttsBenchmarkConfig, *, asr_router_port: int
    ) -> dict[str, JsonValue]:
        seen.append(config)
        return {
            "wer_summary": {
                "wer_corpus": 0.0,
                "wer_per_sample_max": 0.0,
                "wer_below_50_corpus": 0.0,
                "n_above_50_pct_wer": 0,
                "evaluated": 0,
            }
        }

    monkeypatch.setattr(tts_benchmark, "run_tts_seedtts_transcribe", transcribe)
    [repeat] = score(tmp_path, metrics=["wer"], asr_base_url="http://127.0.0.1:9000")
    [config] = seen
    assert (config.seed, config.max_new_tokens, config.voice) == (7, 512, "calm")
    assert (config.response_format, config.sample_offset) == ("pcm", 100)
    assert (config.max_samples, config.concurrency, config.stream) == (None, 0, False)
    assert config.output_dir == str(tmp_path / "ns1_s1")
    assert (repeat.scored, repeat.skipped) == (2, 0)
    assert repeat.accuracy["wer"] is None
    assert read_results(tmp_path).loads[0].repeats[0].details["wer_summary"]


def test_a_soak_is_complete_when_every_request_was_served_or_rejected() -> None:
    """A soak offers more than the server admits, so its rejections must not fail the run; anywhere else they do."""
    rejected = speech_repeat(
        {
            "summary": {
                "total_requests": 2,
                "completed_requests": 1,
                "failed_requests": 1,
                "wall_clock_s": 1.0,
            },
            "per_request": [
                {"id": "first", "is_success": True},
                {
                    "id": "second",
                    "is_success": False,
                    "error": QueueFullError.MESSAGE,
                },
            ],
            "config": {},
        },
        repeat=1,
        output_dir=Path("overshoot"),
    )[0]
    assert (rejected.failed, rejected.rejected) == (0, 1)

    def results(rejections_expected: bool) -> Results:
        return Results(
            benchmark="tts/seedtts-en",
            provenance={},
            options={},
            inputs=InputCounts(sent=2, unique=2),
            loads=[
                aggregate_repeats(
                    0, [rejected], rejections_expected=rejections_expected
                )
            ],
        )

    assert results(rejections_expected=True).is_complete
    assert not results(rejections_expected=False).is_complete


@pytest.mark.parametrize(
    ("accuracy", "exit_code"),
    [({"wer": 0.02}, 0), ({"wer": None}, 1), ({"cer": None}, 1)],
)
def test_score_exits_1_when_a_pass_transcribes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    accuracy: dict[str, float | None],
    exit_code: int,
) -> None:
    from benchmarks import __main__ as cli

    passes = [
        SimpleNamespace(accuracy={"wer": 0.01}),
        SimpleNamespace(accuracy=accuracy),
    ]
    monkeypatch.setattr(cli, "score", lambda *args, **kwargs: passes)
    monkeypatch.setattr(
        sys, "argv", ["benchmarks", "score", str(tmp_path), "--metrics", "wer"]
    )
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == exit_code
