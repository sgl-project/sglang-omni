# SPDX-License-Identifier: Apache-2.0
"""Production-mimic TTS serving benchmark CI through a two-worker router.

Note (Jiaxin Deng): one mixed stage carries two load generators at once. The
serving benchmark schedules non-streaming REST, batch, WebSocket and contract
traffic; the stream stress tool sends the HTTP streaming load at open-loop
Poisson arrivals over the same window and gates first audio, chunk gaps and
playback underrun. The streamed audio is scored for WER after the router stops.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.request import ProxyHandler, build_opener

import pytest

from benchmarks.tts_serving.audio_validation import validate_audio_response
from benchmarks.tts_serving.scenarios import shuffled_text_corpus
from benchmarks.tts_serving.spec import load_spec
from benchmarks.tts_serving.stream_stress import score_wer
from sglang_omni.utils import find_available_port
from tests.test_model.omni_router_utils import (
    CiRouterTopology,
    ManagedRouterHandle,
    assert_router_healthy,
    assert_workers_served_requests_since,
    launch_managed_router,
    print_router_diagnostics,
    router_get_json,
    worker_request_delta,
)
from tests.test_model.tts_ci_config import (
    THRESHOLD_SLACK_HIGHER,
    THRESHOLD_SLACK_LOWER,
    TTS_CI_PRESETS,
)
from tests.utils import (
    MetricCheckCollector,
    apply_wer_slack,
    no_proxy_env,
    wait_for_gpu_memory_release,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVING_SPEC = PROJECT_ROOT / "benchmarks/tts_serving/examples/stress.json"
REFERENCE_AUDIO_ROOT = PROJECT_ROOT / "docs/_static/audio"
OUTPUT_ROOT_ENV = "TTS_SERVING_STAGE_OUTPUT_ROOT"
MODEL_PRESET = TTS_CI_PRESETS["higgs"].model
MODEL_PATH = MODEL_PRESET.model_path
BENCHMARK_VALIDATION_FILE = "benchmark_validation.json"
CLEANUP_VALIDATION_FILE = "cleanup_validation.json"
BENCHMARK_TIMEOUT_S = 1800
BENCHMARK_TIMEOUT_RETURNCODE = 124
MIXED_STAGE = "mixed-production"
ROUTER_STAGE_SNAPSHOTS = "router_stage_snapshots.json"
ROUTER_REJECTION_METRIC = "sglang_omni_router_rejections_total"
STREAM_STRESS_DIR = "stream_stress"
STREAM_STRESS_SUMMARY_FILE = "summary.json"
STREAM_STRESS_AUDIO_DIR = "audio"
STREAM_STRESS_REQUESTS = 100
STREAM_STRESS_QPM = 20.0
STREAM_STRESS_START_TIMEOUT_S = 120
STREAM_WER_FILE = "stream_wer.json"
EXPECTED_WORKLOAD_SAMPLES = {
    "speech_normal": 50,
    "ws_normal": 50,
    "ws_stream_audio": 40,
    "batch_32_all_valid": 20,
    "long_prefill_decode": 20,
}
EXPECTED_COLLISION_EPOCHS = 20
EXPECTED_COVERAGE_REQUESTS = 103
EXPECTED_COVERAGE_ERRORS = 35
SERVING_MIXED_SPEECH_NORMAL_LATENCY_P95_S_REF: float | None = 0.908
SERVING_MIXED_SPEECH_NORMAL_RTF_P95_REF: float | None = 0.15084455716768624
SERVING_MIXED_STREAM_STRESS_TTFA_P95_S_REF: float | None = 0.145231
SERVING_MIXED_STREAM_STRESS_TTFA_P99_S_REF: float | None = 0.157998
SERVING_MIXED_STREAM_STRESS_INTER_CHUNK_P95_S_REF: float | None = 0.320518
SERVING_MIXED_STREAM_STRESS_LATENCY_P95_S_REF: float | None = 0.781725
SERVING_MIXED_STREAM_STRESS_RTF_P95_REF: float | None = 0.130001
SERVING_MIXED_STREAM_STRESS_UNDERRUN_P95_S_REF: float | None = 0.0
SERVING_MIXED_STREAM_STRESS_WER_CORPUS_REF: float | None = 0.014912280701754385
SERVING_MIXED_BATCH32_LATENCY_P95_S_REF: float | None = 8.731270658783615
SERVING_MIXED_WS_NORMAL_TTFA_P95_S_REF: float | None = 0.8481
SERVING_MIXED_WS_NORMAL_LATENCY_P95_S_REF: float | None = 0.8482245933264494
SERVING_MIXED_WS_STREAM_TTFA_P95_S_REF: float | None = 0.1637
SERVING_MIXED_WS_STREAM_INTER_CHUNK_P95_S_REF: float | None = 0.3279
SERVING_MIXED_WS_STREAM_LATENCY_P95_S_REF: float | None = 7.22
SERVING_MIXED_WS_STREAM_RTF_P95_REF: float | None = 0.11022233473281556
SERVING_MIXED_LONG_PROMPT_TOKENS_MIN_REF: float | None = 681.0
SERVING_MIXED_LONG_COMPLETION_TOKENS_MIN_REF: float | None = 95.0
SERVING_MIXED_LONG_LATENCY_P95_S_REF: float | None = 8.76738426182419
SERVING_MIXED_LONG_AUDIO_DURATION_MIN_S_REF: float | None = 3.52
SERVING_MIXED_LONG_OUTPUT_TOK_PER_REQ_S_REF: float | None = 237.8988757749329


def minimum(reference: float | None) -> float | None:
    return None if reference is None else round(reference * THRESHOLD_SLACK_HIGHER, 6)


def maximum(reference: float | None) -> float | None:
    return None if reference is None else round(reference * THRESHOLD_SLACK_LOWER, 6)


@dataclass(frozen=True)
class ServingRun:
    base_url: str
    run_dir: Path
    benchmark_dir: Path
    spec_path: Path
    stream_corpus_path: Path
    request_timeout_s: int
    router: ManagedRouterHandle
    router_before: dict
    router_rejections_before: int


@dataclass(frozen=True)
class MetricGate:
    key: str
    workload: str
    metric: str
    statistic: Literal["value", "min", "p95", "p99"]
    direction: Literal["min", "max"]
    threshold: float | None


METRIC_GATES = (
    MetricGate(
        "speech_normal.latency_p95_s_max",
        "speech_normal",
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_SPEECH_NORMAL_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "speech_normal.rtf_p95_max",
        "speech_normal",
        "rtf",
        "p95",
        "max",
        maximum(SERVING_MIXED_SPEECH_NORMAL_RTF_P95_REF),
    ),
    MetricGate(
        "batch32.latency_p95_s_max",
        "batch_32_all_valid",
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_BATCH32_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "ws_normal.ttfa_p95_s_max",
        "ws_normal",
        "ttfa_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_NORMAL_TTFA_P95_S_REF),
    ),
    MetricGate(
        "ws_normal.latency_p95_s_max",
        "ws_normal",
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_NORMAL_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "ws_stream.ttfa_p95_s_max",
        "ws_stream_audio",
        "ttfa_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_STREAM_TTFA_P95_S_REF),
    ),
    MetricGate(
        "ws_stream.inter_chunk_p95_s_max",
        "ws_stream_audio",
        "inter_chunk_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_STREAM_INTER_CHUNK_P95_S_REF),
    ),
    MetricGate(
        "ws_stream.latency_p95_s_max",
        "ws_stream_audio",
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_STREAM_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "ws_stream.rtf_p95_max",
        "ws_stream_audio",
        "rtf",
        "p95",
        "max",
        maximum(SERVING_MIXED_WS_STREAM_RTF_P95_REF),
    ),
    MetricGate(
        "long.prompt_tokens_min",
        "long_prefill_decode",
        "prompt_tokens",
        "min",
        "min",
        minimum(SERVING_MIXED_LONG_PROMPT_TOKENS_MIN_REF),
    ),
    MetricGate(
        "long.completion_tokens_min",
        "long_prefill_decode",
        "completion_tokens",
        "min",
        "min",
        minimum(SERVING_MIXED_LONG_COMPLETION_TOKENS_MIN_REF),
    ),
    MetricGate(
        "long.latency_p95_s_max",
        "long_prefill_decode",
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_LONG_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "long.audio_duration_s_min",
        "long_prefill_decode",
        "audio_duration_s",
        "min",
        "min",
        minimum(SERVING_MIXED_LONG_AUDIO_DURATION_MIN_S_REF),
    ),
    MetricGate(
        "long.output_tok_per_req_s_min",
        "long_prefill_decode",
        "output_tok_per_req_s",
        "value",
        "min",
        minimum(SERVING_MIXED_LONG_OUTPUT_TOK_PER_REQ_S_REF),
    ),
)


STREAM_STRESS_GATES = (
    MetricGate(
        "stream_stress.ttfa_p95_s_max",
        STREAM_STRESS_DIR,
        "ttfa_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_TTFA_P95_S_REF),
    ),
    MetricGate(
        "stream_stress.ttfa_p99_s_max",
        STREAM_STRESS_DIR,
        "ttfa_s",
        "p99",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_TTFA_P99_S_REF),
    ),
    MetricGate(
        "stream_stress.inter_chunk_p95_s_max",
        STREAM_STRESS_DIR,
        "inter_chunk_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_INTER_CHUNK_P95_S_REF),
    ),
    MetricGate(
        "stream_stress.latency_p95_s_max",
        STREAM_STRESS_DIR,
        "latency_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_LATENCY_P95_S_REF),
    ),
    MetricGate(
        "stream_stress.rtf_p95_max",
        STREAM_STRESS_DIR,
        "rtf",
        "p95",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_RTF_P95_REF),
    ),
    MetricGate(
        "stream_stress.underrun_p95_s_max",
        STREAM_STRESS_DIR,
        "max_playback_underrun_s",
        "p95",
        "max",
        maximum(SERVING_MIXED_STREAM_STRESS_UNDERRUN_P95_S_REF),
    ),
)
# Note (Jiaxin Deng): an inter-chunk gap is one sample per chunk pair, so its count is not the request count.
STREAM_STRESS_PER_REQUEST_METRICS = frozenset(
    {"ttfa_s", "latency_s", "rtf", "max_playback_underrun_s"}
)


def materialize_spec(run_dir: Path, base_url: str) -> Path:
    spec = json.loads(SERVING_SPEC.read_text(encoding="utf-8"))
    spec["base_url"] = base_url
    spec["run_id"] = "tts-serving-ci"
    path = run_dir / "spec.json"
    path.write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def materialize_stream_corpus(run_dir: Path) -> Path:
    spec = json.loads(SERVING_SPEC.read_text(encoding="utf-8"))
    stage = next(
        stage for stage in spec["params"]["load_stages"] if stage["id"] == MIXED_STAGE
    )
    shuffled = shuffled_text_corpus(spec["seed"], MIXED_STAGE, stage["text_corpus"])
    # Note (Jiaxin Deng): the mixed stage draws its texts from the head of this order, so the tail keeps the two generators from sharing a prompt and its cached prefix.
    texts = shuffled[-STREAM_STRESS_REQUESTS:]
    assert len(texts) == STREAM_STRESS_REQUESTS
    path = run_dir / "stream_corpus.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": f"seedtts-en-{index:04d}", "text": text}) + "\n"
            for index, text in enumerate(texts)
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("TTS serving CI requires two CUDA devices")

    configured_root = os.environ.get(OUTPUT_ROOT_ENV)
    if configured_root:
        resolved = Path(configured_root).resolve()
        retry_attempt = os.environ.get("OMNI_CI_ATTEMPT")
        if retry_attempt:
            resolved /= f"attempt-{retry_attempt}"
    else:
        resolved = tmp_path_factory.mktemp("tts-serving-ci")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


# Note (Jiaxin Deng): function scope stops the router when the load test returns, so the WER test gets both GPUs for its ASR server.
@pytest.fixture
def serving_run(
    tmp_path_factory: pytest.TempPathFactory, run_dir: Path
) -> Iterator[ServingRun]:
    benchmark_dir = run_dir / "benchmark"
    speaker_dir = tmp_path_factory.mktemp("tts-serving-speakers")
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    worker_args = [
        "--allowed-local-media-path",
        str(REFERENCE_AUDIO_ROOT),
        *shlex.split(MODEL_PRESET.worker_extra_args),
    ]
    worker_env = {
        "PYTHONPATH": str(PROJECT_ROOT),
        "SPEAKER_SAMPLES_DIR": str(speaker_dir),
        "SPEAKER_MAX_UPLOADED": "1000",
    }
    router: ManagedRouterHandle | None = None
    cleanup_error: Exception | None = None
    try:
        with launch_managed_router(
            tmp_path_factory=tmp_path_factory,
            model_path=MODEL_PRESET.resolved_model_path(),
            model_name=MODEL_PATH,
            worker_extra_args=shlex.join(worker_args),
            router_topology=CiRouterTopology.TTS_SERVING,
            num_workers=2,
            num_gpus_per_worker=1,
            wait_timeout=MODEL_PRESET.startup_timeout,
            force_log=True,
            worker_env=worker_env,
        ) as router:
            base_url = f"http://127.0.0.1:{router.port}"
            spec_path = materialize_spec(run_dir, base_url)
            stream_corpus_path = materialize_stream_corpus(run_dir)
            request_timeout_s = load_spec(spec_path).params.timeout_s
            assert_router_healthy(router)
            router_before = router_get_json(router.port, "/diagnostics")
            router_rejections_before = router_rejections_total(
                base_url,
                request_timeout_s,
            )
            yield ServingRun(
                base_url=base_url,
                run_dir=run_dir,
                benchmark_dir=benchmark_dir,
                spec_path=spec_path,
                stream_corpus_path=stream_corpus_path,
                request_timeout_s=request_timeout_s,
                router=router,
                router_before=router_before,
                router_rejections_before=router_rejections_before,
            )
    except Exception as exc:
        cleanup_error = exc
        raise
    finally:
        cleanup_payload = {
            "valid": False,
            "router_stopped": bool(router is None or router.stopped),
            "gpu_memory_released": False,
            "error": None,
        }
        try:
            wait_for_gpu_memory_release()
            cleanup_payload["gpu_memory_released"] = True
            cleanup_payload["valid"] = cleanup_payload["router_stopped"]
        except Exception as exc:
            cleanup_payload["error"] = f"{type(exc).__name__}: {exc}"
            if cleanup_error is None:
                cleanup_error = exc
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / CLEANUP_VALIDATION_FILE).write_text(
            json.dumps(cleanup_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        if cleanup_error is not None and sys.exc_info()[0] is None:
            raise cleanup_error


def stream_stress_command(run: ServingRun) -> list[str]:
    stream_dir = run.run_dir / STREAM_STRESS_DIR
    return [
        sys.executable,
        "-m",
        "benchmarks.tts_serving.stream_stress.run_stress",
        "--base-url",
        run.base_url,
        "--model",
        MODEL_PATH,
        "--seed",
        "0",
        "--timeout-s",
        str(run.request_timeout_s),
        "--text-jsonl",
        str(run.stream_corpus_path),
        "--total-requests",
        str(STREAM_STRESS_REQUESTS),
        "--qpm",
        str(STREAM_STRESS_QPM),
        "--arrival-mode",
        "poisson",
        "--output",
        str(stream_dir / "results.jsonl"),
        "--summary-json",
        str(stream_dir / STREAM_STRESS_SUMMARY_FILE),
        "--save-audio-dir",
        str(stream_dir / STREAM_STRESS_AUDIO_DIR),
        "--omit-chunks",
        "--run-id",
        "tts-serving-ci-stream",
    ]


def wait_for_mixed_stage_traffic(run: ServingRun, benchmark: subprocess.Popen) -> bool:
    """Return True once the router has routed a request of the benchmark's first stage."""
    deadline = time.perf_counter() + STREAM_STRESS_START_TIMEOUT_S
    while time.perf_counter() < deadline and benchmark.poll() is None:
        delta = worker_request_delta(
            run.router_before,
            router_get_json(run.router.port, "/diagnostics"),
        )
        if any(worker["routed_requests"] > 0 for worker in delta["workers"]):
            return True
        time.sleep(0.2)
    return False


def run_benchmark(run: ServingRun) -> tuple[int, int | None]:
    """Run the serving benchmark with the stream stress load inside its mixed stage.

    Returns the two exit codes; the stream one is None when the load never started.
    """
    command = [
        sys.executable,
        "-m",
        "benchmarks.eval.benchmark_tts_serving",
        "--spec",
        str(run.spec_path),
        "--out",
        str(run.benchmark_dir),
        "--router-stage-snapshots",
        str(run.benchmark_dir / ROUTER_STAGE_SNAPSHOTS),
    ]
    env = {**no_proxy_env(), "PYTHONPATH": str(PROJECT_ROOT)}
    started = time.perf_counter()
    benchmark = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env)
    stream: subprocess.Popen | None = None
    stream_returncode: int | None = None
    try:
        # Note (Jiaxin Deng): the benchmark snapshots an idle router before its mixed stage and waits for idle after it, so a stream load that starts on that stage's first routed request is counted in the stage's router delta.
        if wait_for_mixed_stage_traffic(run, benchmark):
            stream = subprocess.Popen(
                stream_stress_command(run), cwd=PROJECT_ROOT, env=env
            )
        try:
            returncode = benchmark.wait(
                timeout=max(1.0, BENCHMARK_TIMEOUT_S - (time.perf_counter() - started))
            )
        except subprocess.TimeoutExpired:
            print(f"benchmark killed after {BENCHMARK_TIMEOUT_S}s timeout", flush=True)
            returncode = BENCHMARK_TIMEOUT_RETURNCODE
        if stream is not None:
            try:
                stream_returncode = stream.wait(timeout=run.request_timeout_s)
            except subprocess.TimeoutExpired:
                print("stream stress load did not exit", flush=True)
                stream_returncode = BENCHMARK_TIMEOUT_RETURNCODE
    finally:
        for process in (benchmark, stream):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
    (run.run_dir / "benchmark.wall_time.json").write_text(
        json.dumps(
            {
                "returncode": returncode,
                "stream_stress_returncode": stream_returncode,
                "wall_time_s": time.perf_counter() - started,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return returncode, stream_returncode


def metric_value(summary: dict, gate: MetricGate) -> float | None:
    metric = summary.get(gate.metric)
    if gate.statistic == "value":
        return float(metric) if isinstance(metric, (int, float)) else None
    if not isinstance(metric, dict):
        return None
    value = metric.get(gate.statistic)
    return float(value) if isinstance(value, (int, float)) else None


def check_performance(
    report: dict,
    measurement_checks: MetricCheckCollector,
    threshold_checks: MetricCheckCollector,
) -> None:
    summaries = (
        report.get("metrics", {}).get("by_stage_and_workload", {}).get(MIXED_STAGE, {})
    )
    pending = sorted(gate.key for gate in METRIC_GATES if gate.threshold is None)
    threshold_checks.check(
        not pending,
        f"serving thresholds require calibration: {pending}",
    )
    workload_summaries: dict[str, dict] = {}
    for workload, expected_samples in EXPECTED_WORKLOAD_SAMPLES.items():
        summary = summaries.get(workload)
        if not isinstance(summary, dict):
            measurement_checks.fail(
                f"missing result summary for {MIXED_STAGE}/{workload}"
            )
            continue
        workload_summaries[workload] = summary
        samples = summary.get("successful_request_count")
        measurement_checks.check(
            samples == expected_samples,
            f"{MIXED_STAGE}/{workload} successful samples={samples!r}, "
            f"expected={expected_samples}",
        )

    for gate in METRIC_GATES:
        summary = workload_summaries.get(gate.workload)
        if summary is None:
            continue
        expected_samples = EXPECTED_WORKLOAD_SAMPLES[gate.workload]
        metric_samples = summary.get("metric_sample_counts", {}).get(gate.metric)
        measurement_checks.check(
            metric_samples == expected_samples,
            f"{gate.key} metric samples={metric_samples!r}, "
            f"expected={expected_samples}",
        )
        value = metric_value(summary, gate)
        measurement_checks.check(value is not None, f"{gate.key} is missing")
        if value is None or gate.threshold is None:
            continue
        if gate.direction == "min":
            threshold_checks.check(
                value >= gate.threshold,
                f"{gate.key}={value} < {gate.threshold}",
            )
        else:
            threshold_checks.check(
                value <= gate.threshold,
                f"{gate.key}={value} > {gate.threshold}",
            )


def check_stream_stress(
    run: ServingRun,
    stream_returncode: int | None,
    measurement_checks: MetricCheckCollector,
    threshold_checks: MetricCheckCollector,
) -> None:
    measurement_checks.check(
        stream_returncode == 0,
        f"stream stress load exited with return code {stream_returncode!r}",
    )
    summary_path = run.run_dir / STREAM_STRESS_DIR / STREAM_STRESS_SUMMARY_FILE
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))["summary"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        measurement_checks.fail(f"could not read stream stress summary: {exc}")
        return
    requests = summary["requests"]
    load = summary["load"]
    for key in ("dispatched", "succeeded"):
        measurement_checks.check(
            requests[key] == STREAM_STRESS_REQUESTS,
            f"stream stress {key}={requests[key]!r}, expected={STREAM_STRESS_REQUESTS}",
        )
    measurement_checks.check(
        summary["health"]["http_status_counts"] == {"200": STREAM_STRESS_REQUESTS},
        f"stream stress HTTP statuses: {summary['health']['http_status_counts']}",
    )
    measurement_checks.check(
        load.get("load_generator_lagged") is False,
        f"stream stress load generator lagged: {load}",
    )
    audio_paths = sorted(
        (run.run_dir / STREAM_STRESS_DIR / STREAM_STRESS_AUDIO_DIR).glob("*.wav")
    )
    measurement_checks.check(
        len(audio_paths) == STREAM_STRESS_REQUESTS,
        f"stream stress saved {len(audio_paths)} recordings, "
        f"expected={STREAM_STRESS_REQUESTS}",
    )
    for audio_path in audio_paths:
        validation = validate_audio_response(
            audio_path.read_bytes(),
            response_format="wav",
            require_content_type=False,
        )
        measurement_checks.check(
            validation.ok,
            f"stream stress recording {audio_path.name}: {validation.error}",
        )
    pending = sorted(gate.key for gate in STREAM_STRESS_GATES if gate.threshold is None)
    threshold_checks.check(
        not pending,
        f"stream stress thresholds require calibration: {pending}",
    )
    for gate in STREAM_STRESS_GATES:
        metric = summary["metrics"][gate.metric]
        if gate.metric in STREAM_STRESS_PER_REQUEST_METRICS:
            measurement_checks.check(
                metric["count"] == STREAM_STRESS_REQUESTS,
                f"{gate.key} metric samples={metric['count']!r}, "
                f"expected={STREAM_STRESS_REQUESTS}",
            )
        value = metric_value(summary["metrics"], gate)
        measurement_checks.check(value is not None, f"{gate.key} is missing")
        if value is None or gate.threshold is None:
            continue
        threshold_checks.check(
            value <= gate.threshold,
            f"{gate.key}={value} > {gate.threshold}",
        )


def mixed_result_summary(run: ServingRun) -> dict:
    events_path = run.benchmark_dir / "raw" / "events.jsonl"
    results = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mixed_results = [
        result
        for result in results
        if result.get("stage_id") == MIXED_STAGE and result.get("workload") is not None
    ]
    expected_count = sum(EXPECTED_WORKLOAD_SAMPLES.values())
    assert (
        len(mixed_results) == expected_count
    ), f"expected {expected_count} mixed results, got {len(mixed_results)}"
    scenario_ids = [result.get("scenario_id") for result in mixed_results]
    assert all(
        isinstance(value, str) for value in scenario_ids
    ), "mixed results contain an invalid scenario ID"
    assert len(set(scenario_ids)) == len(
        scenario_ids
    ), "mixed results contain duplicate scenario IDs"
    workload_counts: Counter[str] = Counter()
    for result in mixed_results:
        scenario_id = result["scenario_id"]
        workload = result.get("workload")
        assert (
            workload in EXPECTED_WORKLOAD_SAMPLES
        ), f"mixed scenario {scenario_id!r} has unexpected workload {workload!r}"
        assert (
            result.get("expected_success") is True and result.get("success") is True
        ), f"mixed scenario {scenario_id!r} did not pass"
        assert result.get("endpoint") in {
            "speech",
            "batch",
            "websocket",
        }, f"mixed scenario {scenario_id!r} has an unexpected endpoint"
        workload_counts[workload] += 1
    assert (
        dict(workload_counts) == EXPECTED_WORKLOAD_SAMPLES
    ), f"mixed workload counts changed: {dict(workload_counts)}"
    return {
        "total_samples": len(mixed_results),
        "by_workload": dict(workload_counts),
    }


def collect_measured_worker_minimums(mixed_delta: dict) -> tuple[list[int], list[str]]:
    measured_by_class = {
        "speech_http": (
            EXPECTED_WORKLOAD_SAMPLES["speech_normal"]
            + STREAM_STRESS_REQUESTS
            + EXPECTED_WORKLOAD_SAMPLES["long_prefill_decode"]
        ),
        "speech_batch": EXPECTED_WORKLOAD_SAMPLES["batch_32_all_valid"],
        "speech_websocket": (
            EXPECTED_WORKLOAD_SAMPLES["ws_normal"]
            + EXPECTED_WORKLOAD_SAMPLES["ws_stream_audio"]
        ),
    }
    workers = mixed_delta["workers"]
    minimums = [0] * len(workers)
    failures: list[str] = []
    for service_class, measured_requests in measured_by_class.items():
        dispatches = [
            int(worker["routed_requests_by_class"].get(service_class, 0))
            for worker in workers
        ]
        total_dispatches = sum(dispatches)
        if total_dispatches < measured_requests:
            failures.append(
                f"mixed stage served {total_dispatches} {service_class} requests; "
                f"expected at least {measured_requests}"
            )
            continue
        unmeasured_dispatches = total_dispatches - measured_requests
        for index, worker_dispatches in enumerate(dispatches):
            minimums[index] += max(0, worker_dispatches - unmeasured_dispatches)
    return minimums, failures


def check_router(run: ServingRun, checks: MetricCheckCollector) -> None:
    try:
        delta = assert_workers_served_requests_since(
            handle=run.router,
            before_snapshot=run.router_before,
            label="TTS serving",
            min_worker_share=0.0,
        )
        mixed_summary = mixed_result_summary(run)
        stage_snapshots = json.loads(
            (run.benchmark_dir / ROUTER_STAGE_SNAPSHOTS).read_text(encoding="utf-8")
        )
        mixed_snapshots = stage_snapshots[MIXED_STAGE]
        mixed_delta = worker_request_delta(
            mixed_snapshots["before"],
            mixed_snapshots["after"],
        )
        measured_worker_minimums, dispatch_failures = collect_measured_worker_minimums(
            mixed_delta
        )
        router_rejections_after = router_rejections_total(
            run.base_url,
            run.request_timeout_s,
        )
    except Exception as exc:
        checks.fail(f"router validation failed: {exc}")
        return
    workers = delta["workers"]
    class_counts = {
        service_class: sum(
            int(worker["routed_requests_by_class"].get(service_class, 0))
            for worker in workers
        )
        for service_class in (
            "speech_http",
            "speech_batch",
            "speech_websocket",
            "voice_control",
        )
    }
    rejected_delta = router_rejections_after - run.router_rejections_before
    (run.run_dir / "router_validation.json").write_text(
        json.dumps(
            {
                "workers_before": run.router_before,
                "worker_delta": delta,
                "mixed_worker_delta": mixed_delta,
                "mixed_measured_worker_minimums": measured_worker_minimums,
                "mixed_results": mixed_summary,
                "class_dispatches": class_counts,
                "router_rejections": {
                    "before": run.router_rejections_before,
                    "after": router_rejections_after,
                    "delta": rejected_delta,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for failure in dispatch_failures:
        checks.fail(failure)
    checks.check(
        rejected_delta == 0,
        f"router rejected valid scheduled traffic: delta={rejected_delta}",
    )
    checks.check(
        all(count > 0 for count in measured_worker_minimums),
        "both workers must provably serve measured mixed-production traffic: "
        f"minimums={measured_worker_minimums}",
    )
    owners = [
        worker["worker_id"] for worker in workers if worker.get("voice_owner") is True
    ]
    checks.check(
        owners == ["tts-serving-1"],
        f"unexpected voice owner: {owners}",
    )
    voice_counts = {
        worker["worker_id"]: int(
            worker["routed_requests_by_class"].get("voice_control", 0)
        )
        for worker in workers
    }
    checks.check(
        voice_counts.get("tts-serving-1", 0) > 0
        and all(
            count == 0
            for worker_id, count in voice_counts.items()
            if worker_id != "tts-serving-1"
        ),
        f"voice control did not remain on the exact owner: {voice_counts}",
    )


def get_json(url: str, timeout_s: int) -> dict:
    opener = build_opener(ProxyHandler({}))
    with opener.open(url, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"expected JSON object from {url}")
    return payload


def router_rejections_total(base_url: str, timeout_s: int) -> int:
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"{base_url}/metrics", timeout=timeout_s) as response:
        metrics = response.read().decode("utf-8")
    prefix = f"{ROUTER_REJECTION_METRIC}{{"
    samples = [
        int(line.rsplit(" ", 1)[1])
        for line in metrics.splitlines()
        if line.startswith(prefix)
    ]
    if not samples:
        raise AssertionError(f"router metrics omit {ROUTER_REJECTION_METRIC}")
    return sum(samples)


def write_benchmark_validation(
    run_dir: Path,
    benchmark_checks: MetricCheckCollector,
    measurement_checks: MetricCheckCollector,
    threshold_checks: MetricCheckCollector,
) -> None:
    failures = benchmark_checks.failures + measurement_checks.failures
    (run_dir / BENCHMARK_VALIDATION_FILE).write_text(
        json.dumps(
            {
                "valid": not failures,
                "failures": failures,
                "threshold_assertion_failed": bool(threshold_checks.failures),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.benchmark
def test_tts_serving_stress(serving_run: ServingRun) -> None:
    returncode, stream_returncode = run_benchmark(serving_run)
    benchmark_checks = MetricCheckCollector("TTS serving benchmark")
    measurement_checks = MetricCheckCollector("TTS serving measurements")
    threshold_checks = MetricCheckCollector("TTS serving thresholds")
    benchmark_checks.check(
        returncode == 0,
        f"benchmark exited with return code {returncode}",
    )

    results_path = serving_run.benchmark_dir / "results.json"
    benchmark_checks.check(
        results_path.is_file(),
        f"missing benchmark report: {results_path}",
    )
    if results_path.is_file():
        try:
            report = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            benchmark_checks.fail(f"could not read benchmark report: {exc}")
        else:
            overall = report.get("overall", {})
            metrics = report.get("metrics", {})
            mixed = metrics.get("mixed_arrival", {}).get(MIXED_STAGE, {})
            benchmark_checks.check(
                report.get("harness_status") == "ok",
                "benchmark harness failed",
            )
            benchmark_checks.check(
                report.get("schema_version") == 4,
                "unexpected benchmark report schema",
            )
            benchmark_checks.check(
                overall.get("passed") is True,
                "benchmark did not pass",
            )
            benchmark_checks.check(
                overall.get("failed") == 0,
                "benchmark contains failures",
            )
            for key in (
                "load_generation_valid",
                "coverage_contract_valid",
                "mixed_arrival_valid",
            ):
                benchmark_checks.check(
                    overall.get(key) is True,
                    f"{key} is false",
                )
            for key in (
                "failures",
                "unsupported_contracts",
                "coverage_failures",
                "mixed_arrival_failures",
            ):
                benchmark_checks.check(
                    not report.get(key),
                    f"{key} were reported",
                )
            benchmark_checks.check(
                not metrics.get("admission_status_counts"),
                "benchmark admission failures were reported",
            )
            benchmark_checks.check(
                mixed.get("configured_collision_epoch_count")
                == EXPECTED_COLLISION_EPOCHS,
                "configured collision epoch count changed",
            )
            benchmark_checks.check(
                mixed.get("observed_collision_epoch_count")
                == EXPECTED_COLLISION_EPOCHS,
                "not every collision epoch was observed",
            )
            benchmark_checks.check(
                mixed.get("coverage_request_count") == EXPECTED_COVERAGE_REQUESTS,
                "scheduled coverage population changed",
            )
            benchmark_checks.check(
                mixed.get("coverage_passed_count") == EXPECTED_COVERAGE_REQUESTS,
                "scheduled coverage traffic did not pass",
            )
            benchmark_checks.check(
                mixed.get("expected_error_request_count") == EXPECTED_COVERAGE_ERRORS,
                "scheduled expected-error population changed",
            )
            check_performance(report, measurement_checks, threshold_checks)

    check_stream_stress(
        serving_run, stream_returncode, measurement_checks, threshold_checks
    )
    check_router(serving_run, benchmark_checks)
    try:
        voices = get_json(
            f"{serving_run.base_url}/v1/audio/voices",
            serving_run.request_timeout_s,
        )
    except Exception as exc:
        benchmark_checks.fail(f"voice cleanup probe failed: {exc}")
    else:
        leaked_voices = sorted(
            item["name"]
            for item in voices.get("uploaded_voices", [])
            if isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item["name"].startswith("bench_voice_")
        )
        benchmark_checks.check(
            not leaked_voices,
            f"benchmark voices leaked: {leaked_voices}",
        )

    write_benchmark_validation(
        serving_run.run_dir,
        benchmark_checks,
        measurement_checks,
        threshold_checks,
    )
    if benchmark_checks.failures or measurement_checks.failures:
        print_router_diagnostics(serving_run.router)
    benchmark_checks.assert_all()
    measurement_checks.assert_all()
    threshold_checks.assert_all()


@pytest.mark.benchmark
def test_tts_serving_stream_wer(run_dir: Path) -> None:
    audio_dir = run_dir / STREAM_STRESS_DIR / STREAM_STRESS_AUDIO_DIR
    returncode = score_wer.main(
        [
            "--audio-dir",
            str(audio_dir),
            "--lang",
            "en",
            "--model",
            MODEL_PATH,
            "--port",
            str(find_available_port()),
        ]
    )
    assert returncode == 0, f"score_wer exited with {returncode}"
    summary = json.loads(
        (audio_dir / "wer_en" / "wer_results.json").read_text(encoding="utf-8")
    )["summary"]
    (run_dir / STREAM_WER_FILE).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    assert summary["evaluated"] == STREAM_STRESS_REQUESTS, summary
    assert (
        SERVING_MIXED_STREAM_STRESS_WER_CORPUS_REF is not None
    ), f"stream stress WER requires calibration: wer_corpus={summary['wer_corpus']}"
    threshold = apply_wer_slack(SERVING_MIXED_STREAM_STRESS_WER_CORPUS_REF)
    assert (
        summary["wer_corpus"] <= threshold
    ), f"stream stress corpus WER {summary['wer_corpus']} > {threshold}"
