# SPDX-License-Identifier: Apache-2.0
"""How each benchmark family runs as one side of an ab comparison, and how its results become load measurements."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import read_results
from benchmarks.metrics.speculative import AccuracyMetric, LoadMeasurement
from benchmarks.tasks.asr import CHARACTER_ERROR_LANGUAGES
from benchmarks.tasks.omni_understanding import VIDEO_LOADERS

HOST = "127.0.0.1"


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
    """A registered omni benchmark, run once per concurrency like transcribe-diarize, and streamed to time first text where its request can stream."""

    benchmark: str
    # note (wilsonzheng0327): the video requests have no streamed form, so their comparison has no first-output column.
    stream: bool = True


@dataclass(frozen=True, kw_only=True)
class TtsWorkload:
    """A registered TTS benchmark: synthesis, then transcription after the TTS server stops."""

    benchmark: str
    error_rate: Literal["WER", "CER"]


Workload = AsrWorkload | TranscribeDiarizeWorkload | TtsWorkload | OmniWorkload


def workload_for(benchmark_id: str, *, inputs: str | None = None) -> Workload:
    """How a registered benchmark is run and read as one side of a comparison."""
    benchmark = BENCHMARKS[benchmark_id]
    language = benchmark.dataset.language
    is_character_scored = language in CHARACTER_ERROR_LANGUAGES
    is_transcribe_diarize = benchmark.dataset.loader == "transcribe_diarize"
    if inputs is not None and (benchmark.family != "asr" or is_transcribe_diarize):
        raise ValueError(
            f"--inputs applies to the single-speaker ASR benchmarks, not {benchmark_id}"
        )
    elif benchmark.family == "tts":
        return TtsWorkload(
            benchmark=benchmark_id, error_rate="CER" if is_character_scored else "WER"
        )
    elif benchmark.family == "talker":
        raise ValueError(
            f"{benchmark_id} has no comparison yet; the TTS and understanding benchmarks do"
        )
    elif benchmark.family == "omni":
        return OmniWorkload(
            benchmark=benchmark_id,
            stream=benchmark.dataset.loader not in VIDEO_LOADERS,
        )
    elif is_transcribe_diarize:
        return TranscribeDiarizeWorkload(benchmark=benchmark_id)
    elif language is None:
        raise ValueError(
            f"{benchmark_id} needs a language per run, which a comparison cannot set"
        )
    else:
        # note (wilsonzheng0327): two copies of one clip sent together are prefilled as one batch, which hides the wait of a request that arrives alone; --inputs unique sends each clip once.
        return AsrWorkload(
            benchmark=benchmark_id,
            client_arguments=("--inputs", inputs) if inputs is not None else (),
            error_rate="CER" if is_character_scored else "WER",
        )


@dataclass(frozen=True, kw_only=True)
class LoadSettings:
    """What every leg runs, whatever the workload."""

    concurrencies: list[int]
    repeats: int
    warmup: bool
    max_samples: int | None
    client_arguments: list[str]


def run_client(command: list[str], log_path: Path, *, check: bool) -> int:
    with open(log_path, "w") as client_log:
        return subprocess.run(
            [sys.executable, "-m", *command],
            stdout=client_log,
            stderr=subprocess.STDOUT,
            check=check,
        ).returncode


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


def measure_each_concurrency(
    workload: TranscribeDiarizeWorkload | OmniWorkload,
    settings: LoadSettings,
    *,
    port: int,
    model_path: str,
    leg_dir: Path,
) -> list[LoadMeasurement]:
    is_omni = isinstance(workload, OmniWorkload)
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
                # note (wilsonzheng0327): omni loads are streamed for first text and sample GPU memory, as their sweep always did.
                *(
                    [*(["--stream"] if workload.stream else []), "--monitor"]
                    if is_omni
                    else ["--no-monitor"]
                ),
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
        gpu_memory_peak = aggregate.get("resources.gpu_memory_used_mib.max")
        accuracy: dict[AccuracyMetric, float | None] = {
            metric: aggregate[key].mean if key in aggregate else None
            for metric, key in (
                # note (wilsonzheng0327): omni accuracy is over every request sent, so a failed or unparseable answer counts as wrong.
                (("Accuracy", "accuracy.accuracy"),)
                if is_omni
                else (("CER", "accuracy.cer"), ("DER", "accuracy.der"))
            )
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
                gpu_memory_peak_mib=(
                    gpu_memory_peak.max if gpu_memory_peak is not None else None
                ),
                incomplete_reasons=(
                    (["No scored samples"] if load.scored == 0 else [])
                    + (
                        ["Missing streamed first-output latency"]
                        if first_output_p95 is None
                        or first_output_p95.n < len(load.repeats)
                        else []
                    )
                    if is_omni and workload.stream
                    else (["No scored samples"] if is_omni and load.scored == 0 else [])
                ),
            )
        )
    return loads
