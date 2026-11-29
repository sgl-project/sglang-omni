# SPDX-License-Identifier: Apache-2.0
"""The workloads a speculative sweep can run, and how each client's results become load measurements."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from benchmarks.benchmarker.results import read_results
from benchmarks.metrics.speculative import AccuracyMetric, LoadMeasurement

HOST = "127.0.0.1"
TTS_CLIENT = "benchmarks.eval.benchmark_tts_seedtts"


@dataclass(frozen=True, kw_only=True)
class AsrWorkload:
    """A registered ASR benchmark; one run covers every concurrency and repeat."""

    benchmark: str
    client_arguments: tuple[str, ...]
    error_rate: Literal["WER", "CER"]


@dataclass(frozen=True, kw_only=True)
class TranscribeDiarizeWorkload:
    """A registered transcribe-diarize benchmark; the sweep runs it once per concurrency, so each load warms up at its own size."""

    benchmark: str


@dataclass(frozen=True, kw_only=True)
class OmniWorkload:
    client: str
    results_file: str
    speed_field: Literal["speed", "speed_metrics"]


@dataclass(frozen=True, kw_only=True)
class TtsWorkload:
    """SeedTTS synthesis followed by transcription after the TTS server stops."""

    client: str
    client_arguments: tuple[str, ...]
    error_rate: Literal["WER", "CER"]


WORKLOADS: dict[
    str, AsrWorkload | TranscribeDiarizeWorkload | TtsWorkload | OmniWorkload
] = {
    "omni-mmmu": OmniWorkload(
        client="benchmarks.eval.benchmark_omni_mmmu",
        results_file="mmmu_results.json",
        speed_field="speed",
    ),
    "omni-mmsu": OmniWorkload(
        client="benchmarks.eval.benchmark_omni_mmsu",
        results_file="mmsu_results.json",
        speed_field="speed_metrics",
    ),
    "tts-seedtts-en": TtsWorkload(
        client=TTS_CLIENT,
        client_arguments=("--lang", "en"),
        error_rate="WER",
    ),
    "tts-seedtts-zh": TtsWorkload(
        client=TTS_CLIENT,
        client_arguments=("--lang", "zh"),
        error_rate="CER",
    ),
    # note (wilsonzheng0327): two copies of one clip sent together are prefilled as one batch, which hides the wait of a request that arrives alone. The names keep these runs apart from earlier ones over every SeedTTS row.
    "seedtts-en-unique-clips": AsrWorkload(
        benchmark="asr/seedtts-en",
        client_arguments=("--inputs", "unique"),
        error_rate="WER",
    ),
    "seedtts-zh-unique-clips": AsrWorkload(
        benchmark="asr/seedtts-zh",
        client_arguments=("--inputs", "unique"),
        error_rate="CER",
    ),
    "longlibriheavy-30": AsrWorkload(
        benchmark="asr/longlibriheavy-30",
        client_arguments=(),
        error_rate="WER",
    ),
    "longlibriheavy-60": AsrWorkload(
        benchmark="asr/longlibriheavy-60",
        client_arguments=(),
        error_rate="WER",
    ),
    "meanwhile": AsrWorkload(
        benchmark="asr/meanwhile",
        client_arguments=(),
        error_rate="WER",
    ),
    "pipecat-stt": AsrWorkload(
        benchmark="asr/pipecat-stt",
        client_arguments=(),
        error_rate="WER",
    ),
    "movies800times": TranscribeDiarizeWorkload(benchmark="asr/movies800times"),
    "aishell4-long": TranscribeDiarizeWorkload(benchmark="asr/aishell4-long"),
    "googletime": TranscribeDiarizeWorkload(benchmark="asr/googletime"),
}


@dataclass(frozen=True, kw_only=True)
class LoadSettings:
    """What every leg runs, whatever the workload."""

    concurrencies: list[int]
    repeats: int
    warmup: bool
    max_samples: int | None
    client_arguments: list[str]


def run_client(command: list[str], log_path: Path, *, check: bool) -> None:
    with open(log_path, "w") as client_log:
        subprocess.run(
            [sys.executable, "-m", *command],
            stdout=client_log,
            stderr=subprocess.STDOUT,
            check=check,
        )


def measure_asr(
    workload: AsrWorkload,
    settings: LoadSettings,
    *,
    port: int,
    model_path: str,
    leg_dir: Path,
) -> list[LoadMeasurement]:
    client_output = leg_dir / "client"
    # note (wilsonzheng0327): the run exits 1 when a request failed, and the comparison must still see that load.
    run_client(
        [
            "benchmarks",
            "run",
            workload.benchmark,
            "--base-url",
            f"http://{HOST}:{port}",
            "--model",
            model_path,
            "--output-dir",
            str(client_output),
            "--concurrency",
            ",".join(str(concurrency) for concurrency in settings.concurrencies),
            "--repeats",
            str(settings.repeats),
            *(["--cache", "warm"] if settings.warmup else []),
            *(
                ["--max-samples", str(settings.max_samples)]
                if settings.max_samples is not None
                else []
            ),
            *workload.client_arguments,
            *settings.client_arguments,
        ],
        leg_dir / "client.log",
        check=False,
    )
    error_rate = workload.error_rate.lower()
    measurements = []
    results = read_results(client_output)
    if results.partial:
        raise RuntimeError(f"{client_output} stopped before every load finished")
    else:
        pass
    for load in results.loads:
        aggregate = load.aggregate
        accuracy = aggregate.get(f"accuracy.{error_rate}")
        latency_p95 = aggregate.get("speed.latency_s.p95")
        first_output_p95 = aggregate.get("speed.first_output_s.p95")
        gpu_memory_peak = aggregate.get("resources.gpu_memory_used_mib.max")
        measurements.append(
            LoadMeasurement(
                concurrency=load.concurrency,
                total_requests=load.requests,
                # note (wilsonzheng0327): a load that shed requests is as incomplete as one that failed them.
                failed_requests=load.failed + load.rejected,
                throughput_requests_per_s=aggregate["speed.throughput_rps"].mean,
                latency_p95_s=latency_p95.mean if latency_p95 is not None else None,
                first_output_latency_p95_s=(
                    first_output_p95.mean if first_output_p95 is not None else None
                ),
                accuracy=(
                    {workload.error_rate: accuracy.mean} if accuracy is not None else {}
                ),
                gpu_memory_peak_mib=(
                    gpu_memory_peak.max if gpu_memory_peak is not None else None
                ),
            )
        )
    return measurements


def measure_transcribe_diarize(
    workload: TranscribeDiarizeWorkload,
    settings: LoadSettings,
    *,
    port: int,
    model_path: str,
    leg_dir: Path,
) -> list[LoadMeasurement]:
    loads = []
    for concurrency in settings.concurrencies:
        run_dir = leg_dir / f"c{concurrency}"
        # note (wilsonzheng0327): the run exits 1 after saving its files when any request failed, and the comparison counts failures itself.
        run_client(
            [
                "benchmarks",
                "run",
                workload.benchmark,
                "--base-url",
                f"http://{HOST}:{port}",
                "--model",
                model_path,
                "--output-dir",
                str(run_dir),
                "--concurrency",
                str(concurrency),
                "--repeats",
                str(settings.repeats),
                # note (wilsonzheng0327): the benchmark runner's own default, one warmup request per concurrent slot, before every repeat.
                "--warmup",
                str(concurrency if settings.warmup else 0),
                "--no-monitor",
                *(
                    ["--max-samples", str(settings.max_samples)]
                    if settings.max_samples is not None
                    else []
                ),
                *settings.client_arguments,
            ],
            run_dir.with_suffix(".log"),
            check=False,
        )
        results = read_results(run_dir)
        if results.partial:
            raise RuntimeError(f"{run_dir} stopped before every repeat finished")
        else:
            load = results.loads[0]
        aggregate = load.aggregate
        latency_p95 = aggregate.get("speed.latency_s.p95")
        first_output_p95 = aggregate.get("speed.first_output_s.p95")
        accuracy: dict[AccuracyMetric, float | None] = {
            "CER": (
                aggregate["accuracy.cer"].mean if "accuracy.cer" in aggregate else None
            ),
            "DER": (
                aggregate["accuracy.der"].mean if "accuracy.der" in aggregate else None
            ),
        }
        loads.append(
            LoadMeasurement(
                concurrency=concurrency,
                total_requests=load.requests,
                failed_requests=load.failed + load.rejected,
                throughput_requests_per_s=aggregate["speed.throughput_rps"].mean,
                latency_p95_s=latency_p95.mean if latency_p95 is not None else None,
                first_output_latency_p95_s=(
                    first_output_p95.mean if first_output_p95 is not None else None
                ),
                accuracy={
                    metric: value
                    for metric, value in accuracy.items()
                    if value is not None
                },
                gpu_memory_peak_mib=None,
            )
        )
    return loads
