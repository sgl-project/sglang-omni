# SPDX-License-Identifier: Apache-2.0
"""Run one registered benchmark: select inputs, set the cache state, measure each load and write the results."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import requests
from pydantic import JsonValue

from benchmarks.benchmarker.data import FinishReason, RequestResult
from benchmarks.benchmarker.fingerprint import (
    collect_environment_fingerprint,
    collect_server_identity,
)
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import (
    BENCHMARKS,
    SPEECH_FAMILIES,
    Benchmark,
    LoadedSamples,
    load_samples,
)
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
    append_request_records,
    write_results,
)
from benchmarks.benchmarker.runner import BenchmarkRunner, RunConfig, resolve_warmup
from benchmarks.benchmarker.speech import (
    check_speech_options,
    measure_speech_loads,
    speech_points,
)
from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.eval.asr_profiling import (
    UtilizationSampler,
    event_buffer_capacity_for_samples,
    run_profiled_pass,
)
from benchmarks.metrics.performance import compute_speed_metrics
from benchmarks.runtime_metrics import ResourceMonitor, collect_benchmark_provenance
from benchmarks.tasks.asr import (
    CHARACTER_ERROR_LANGUAGES,
    QWEN3_ASR_REQUEST_TIMEOUT_S,
    build_asr_eval_results,
    run_asr_transcription,
)
from benchmarks.tasks.omni_seedtts import TalkerOptions
from benchmarks.tasks.omni_understanding import (
    OmniOptions,
    OmniSample,
    make_omni_send_fn,
    score_omni,
)
from benchmarks.tasks.transcribe_diarize import (
    Movies800Sample,
    build_evaluation_payload,
    run_eval,
)
from benchmarks.tasks.tts_seedtts import TtsOptions, profile_for_model

logger = logging.getLogger(__name__)

PORT_RELEASE_TIMEOUT_S = 120


def evaluation_input_sha256(
    samples: list[SampleInput] | list[Movies800Sample] | list[OmniSample],
    *,
    namespace: str,
) -> str:
    """Fingerprint the evaluation input: ids, texts, and audio bytes."""
    digest = hashlib.sha256(f"{namespace}-evaluation-input-v1\0".encode())
    for sample in samples:
        if isinstance(sample, Movies800Sample):
            texts, audio_path = (
                sample.sample_id,
                sample.expected_text,
            ), sample.audio_path
        elif not isinstance(sample, SampleInput):
            # note (wilsonzheng0327): an omni question is fingerprinted by its id and text; its media, gigabytes of video for some sets, is not read.
            texts, audio_path = (sample.sample_id, sample.question), None
        else:
            texts, audio_path = (
                sample.sample_id,
                sample.ref_text,
                sample.target_text,
            ), sample.ref_audio
        for value in texts:
            encoded = value.encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        if audio_path is None:
            continue
        else:
            pass
        with open(audio_path, "rb") as audio:
            size = os.fstat(audio.fileno()).st_size
            digest.update(size.to_bytes(8, "big"))
            while chunk := audio.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def fetch_worker_snapshot(base_url: str) -> dict[str, int] | None:
    """Best-effort read of the router's per-worker request counts."""
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.get(f"{base_url}/diagnostics", timeout=10)
            response.raise_for_status()
            return {
                str(worker.get("worker_id")): sum(
                    int(entry.get("requests", 0))
                    for entry in worker.get("dispatches", [])
                )
                for worker in response.json().get("workers", [])
            }
        except (requests.RequestException, ValueError, TypeError, AttributeError):
            return None


def worker_delta(
    before: dict[str, int] | None, after: dict[str, int] | None
) -> dict[str, int | dict[str, int]]:
    """Requests each worker took between two snapshots."""
    if not before or not after:
        return {}
    else:
        routed = {
            worker_id: count - before.get(worker_id, 0)
            for worker_id, count in after.items()
        }
        return {
            "total_routed_requests": sum(routed.values()),
            "per_worker_routed": routed,
        }


def served_model(options: RunOptions) -> str:
    """The model name to request: --model, else the one --serve-config serves, else the first the server lists."""
    if options.model is not None:
        return options.model
    elif options.serve_config is not None:
        from sglang_omni.config.manager import ConfigManager

        configured = ConfigManager.from_file(options.serve_config).config.model_path
        if not configured:
            raise ValueError(
                f"{options.serve_config} names no model_path; pass --model"
            )
        else:
            # note (wilsonzheng0327): a config may pin a revision as repo@revision; requests carry the repo id.
            return configured.partition("@")[0]
    else:
        models = collect_server_identity(options.base_url)["models"]
        if not models:
            raise RuntimeError(
                f"{options.base_url}/v1/models lists no model; start the server, or pass --model or --serve-config"
            )
        else:
            return models[0]


@contextmanager
def managed_server(
    options: RunOptions,
    model: str,
    output_dir: Path,
    *,
    is_active: bool,
    max_running_requests: int | None = None,
) -> Iterator[None]:
    """Serve the model from --serve-config for the duration, or do nothing."""
    if is_active:
        address = urlsplit(options.base_url)
        # note (wilsonzheng0327): a server stopped for a cold restart can hold its port for a few seconds.
        deadline = time.monotonic() + PORT_RELEASE_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                with socket.socket() as probe:
                    probe.bind((address.hostname, address.port))
                break
            except OSError:
                time.sleep(1)
        log_index = len(list(output_dir.glob("server_*.log"))) + 1
        with managed_omni_server(
            model_path=model,
            port=address.port,
            host=address.hostname,
            log_file=output_dir / f"server_{log_index}.log",
            server_config=options.serve_config,
            max_running_requests=max_running_requests,
            # note (wilsonzheng0327): the transcribe-diarize script sized the CUDA graph batch to its slots; None for the others keeps their config's.
            cuda_graph_max_bs=max_running_requests,
            timeout=options.server_timeout_s,
            # note (wilsonzheng0327): waiting for the release also ends every other process on the GPU.
            wait_for_gpu_release=False,
        ):
            yield
    else:
        yield


def is_transcribe_diarize(benchmark: Benchmark) -> bool:
    return benchmark.dataset.loader == "transcribe_diarize"


def server_slots(benchmark: Benchmark, concurrencies: list[int]) -> int | None:
    """max_running_requests and cuda_graph_max_bs for a server this run starts: a transcribe-diarize server gets one slot per client slot, as its script gave it; others keep their config's."""
    return max(concurrencies) if is_transcribe_diarize(benchmark) else None


async def transcribe(
    samples: list[SampleInput] | list[Movies800Sample] | list[OmniSample],
    options: RunOptions,
    *,
    benchmark: Benchmark,
    model: str,
    language: str | None,
    concurrency: int,
    warmup: int,
    session: aiohttp.ClientSession | None = None,
) -> tuple[list[RequestResult], float]:
    """Send the samples once at one concurrency; the benchmark decides the request and its defaults."""
    if is_transcribe_diarize(benchmark):
        # note (wilsonzheng0327): this client opens its own connections per pass, as its script did.
        return await run_eval(
            samples,
            base_url=options.base_url,
            model_path=model,
            language=language,
            concurrency=concurrency,
            warmup=warmup,
            request_rate=options.request_rate or float("inf"),
            disable_tqdm=not options.progress,
            request_timeout_s=options.timeout_s or benchmark.timeout_s,
            max_new_tokens=options.max_tokens or benchmark.max_tokens,
            stream=options.stream,
        )
    elif benchmark.family == "omni":
        # note (wilsonzheng0327): the runner opens its own connections per pass and warms up on the first samples, as the omni scripts did.
        runner = BenchmarkRunner(
            RunConfig(
                max_concurrency=concurrency,
                request_rate=options.request_rate or float("inf"),
                warmup=warmup,
                disable_tqdm=not options.progress,
                timeout_s=options.timeout_s or benchmark.timeout_s,
            )
        )
        outputs = await runner.run(
            samples,
            make_omni_send_fn(
                benchmark.dataset.loader,
                model,
                f"{options.base_url}/v1/chat/completions",
                max_tokens=options.max_tokens or benchmark.max_tokens,
                temperature=(
                    benchmark.temperature
                    if options.temperature is None
                    else options.temperature
                ),
                seed=options.seed,
                stream=options.stream,
                prompt=options.omni.prompt or benchmark.prompt,
                options=options.omni,
            ),
        )
        return outputs, runner.wall_clock_s
    else:
        pass
    address = urlsplit(options.base_url)
    return await run_asr_transcription(
        samples,
        host=address.hostname,
        port=address.port,
        model_path=model,
        lang=language,
        concurrency=concurrency,
        warmup=warmup,
        request_timeout_s=options.timeout_s or QWEN3_ASR_REQUEST_TIMEOUT_S,
        disable_tqdm=not options.progress,
        stream=options.stream,
        fallback_percentage=options.asr.fallback_percentage,
        session=session,
    )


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


def request_status(record: dict[str, JsonValue], result: RequestResult | None) -> str:
    """One of ok, failed, rejected or skipped; each request counts under exactly one."""
    if result is not None and result.is_rejected:
        return "rejected"
    elif not record["is_transcribed"]:
        return "failed"
    elif record["is_success"]:
        return "ok"
    else:
        return "skipped"


async def measure_asr_repeat(
    loaded: LoadedSamples,
    options: RunOptions,
    *,
    benchmark: Benchmark,
    model: str,
    concurrency: int,
    warmup: int,
    repeat: int,
    session: aiohttp.ClientSession | None = None,
    output_dir: Path | None = None,
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """One timed pass at one concurrency, scored, with its per-request records."""
    monitor = (
        ResourceMonitor(
            gpu_index=options.monitor_gpu_index,
            interval_s=options.monitor_interval_s,
            gpu_process_pids=options.monitor_pids or None,
        ).start()
        if (benchmark.monitor if options.monitor is None else options.monitor)
        else None
    )
    sampler = None
    try:
        if options.monitor_utilization:
            sampler = UtilizationSampler(
                gpu_ids=options.monitor_utilization_gpus,
                interval_s=options.monitor_utilization_interval_s,
            )
            sampler.start()
        else:
            pass
        before = fetch_worker_snapshot(options.base_url)
        outputs, wall_clock_s = await transcribe(
            loaded.samples,
            options,
            benchmark=benchmark,
            model=model,
            language=loaded.language,
            concurrency=concurrency,
            warmup=warmup,
            session=session,
        )
        after = fetch_worker_snapshot(options.base_url)
    finally:
        resources = (
            monitor.stop()
            if monitor is not None
            else {"available": False, "error": "resource monitoring disabled"}
        )
        utilization = sampler.stop().to_dict() if sampler is not None else None
    if output_dir is not None and repeat > 0:
        # note (wilsonzheng0327): replies are saved before they are scored, so a scoring failure after an hour of long audio loses none of them.
        with open(output_dir / RAW_OUTPUTS_FILE, "a", encoding="utf-8") as raw_file:
            for output in outputs:
                raw_file.write(
                    json.dumps(
                        {
                            "concurrency": concurrency,
                            "repeat": repeat,
                            **dataclasses.asdict(output),
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )
    else:
        pass
    if is_transcribe_diarize(benchmark):
        score = score_transcribe_diarize
    elif benchmark.family == "omni":
        score = score_omni_understanding
    else:
        score = score_asr
    return score(
        loaded,
        outputs,
        wall_clock_s,
        benchmark=benchmark,
        model=model,
        concurrency=concurrency,
        repeat=repeat,
        workers=worker_delta(before, after),
        resources=resources,
        utilization=utilization,
    )


def score_asr(
    loaded: LoadedSamples,
    outputs: list[RequestResult],
    wall_clock_s: float,
    *,
    benchmark: Benchmark,
    model: str,
    concurrency: int,
    repeat: int,
    workers: dict[str, int | dict[str, int]],
    resources: dict[str, JsonValue],
    utilization: dict[str, JsonValue] | None,
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """Score one pass of a single-speaker benchmark: corpus WER or CER, with its per-request records."""
    report = build_asr_eval_results(
        loaded.samples,
        outputs,
        wall_clock_s,
        loaded.language,
        model_path=model,
        concurrency=concurrency,
    )
    summary, speed = report["summary"], report["speed"]
    is_scored = summary["evaluated"] > 0
    is_transcribed = speed["evaluated"] > 0
    error_rate = "cer" if loaded.language in CHARACTER_ERROR_LANGUAGES else "wer"
    result_by_id = {output.request_id: output for output in outputs}
    rejected = sum(output.is_rejected for output in outputs)
    result = RepeatResult(
        repeat=repeat,
        wall_s=wall_clock_s,
        requests=summary["total_samples"],
        failed=speed["failed_requests"] - rejected,
        rejected=rejected,
        scored=summary["evaluated"],
        skipped=summary["skipped"],
        max_token_hits=sum(
            output.finish_reason is FinishReason.LENGTH for output in outputs
        ),
        # note (wilsonzheng0327): the transcription endpoint leaves a normal stop off its reply, so how many replies reported a reason is unknowable.
        finish_reason_observed=None,
        speed=Speed(
            throughput_rps=speed["throughput_samples_per_s"],
            latency_s=distribution(speed, "latency", has_values=is_transcribed),
            first_output_s=distribution(speed, "text_ttft"),
            inter_chunk_s=distribution(speed, "inter_chunk"),
            rtf=distribution(speed, "rtf", has_values=speed["rtf_p95"] is not None),
            rtfx=speed["rtfx"],
        ),
        accuracy={
            error_rate: summary["corpus_wer"] if is_scored else None,
            "per_sample_max": summary["wer_per_sample_max"] if is_scored else None,
        },
        workers=workers,
        resources=resources,
        utilization=utilization,
        details={"summary": summary, "speed": speed},
    )
    records = []
    for record in report["per_sample"]:
        output = result_by_id.get(record["id"])
        records.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                **record,
                "status": request_status(record, output),
                "http_status": output.http_status if output is not None else None,
                "finish_reason": (
                    output.finish_reason if output is not None else FinishReason.UNKNOWN
                ).value,
            }
        )
    return result, records


def score_transcribe_diarize(
    loaded: LoadedSamples,
    outputs: list[RequestResult],
    wall_clock_s: float,
    *,
    benchmark: Benchmark,
    model: str,
    concurrency: int,
    repeat: int,
    workers: dict[str, int | dict[str, int]],
    resources: dict[str, JsonValue],
    utilization: dict[str, JsonValue] | None,
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """Score one pass of a transcribe-diarize benchmark: CER, cpCER and speaker-timestamp DER."""
    payload = build_evaluation_payload(
        samples=loaded.samples,
        outputs=outputs,
        wall_clock_s=wall_clock_s,
        model_path=model,
        concurrency=concurrency,
        repo_id=loaded.dataset_id,
        split=benchmark.dataset.split,
        # note (wilsonzheng0327): the script's dataset names, which the config block of details keeps.
        dataset=benchmark.id.partition("/")[2].replace("-", "_"),
    )
    summary, speed = payload["summary"], payload["speed"]
    metrics = payload["diarization_metrics"]
    result_by_id = {output.request_id: output for output in outputs}
    rejected = sum(output.is_rejected for output in outputs)
    failed = speed["failed_requests"] - rejected
    is_transcribed = summary["evaluated"] > 0
    result = RepeatResult(
        repeat=repeat,
        wall_s=wall_clock_s,
        requests=summary["total_samples"],
        failed=failed,
        rejected=rejected,
        scored=summary["evaluated"],
        skipped=summary["total_samples"] - summary["evaluated"] - failed - rejected,
        max_token_hits=sum(
            output.finish_reason is FinishReason.LENGTH for output in outputs
        ),
        finish_reason_observed=None,
        speed=Speed(
            # note (wilsonzheng0327): the speed block rounds throughput_qps to 3 decimals, which hides a 1% gap at the 0.03 requests/s of a long-audio load.
            throughput_rps=(
                speed["completed_requests"] / wall_clock_s if wall_clock_s > 0 else 0.0
            ),
            latency_s=distribution(speed, "latency", has_values=is_transcribed),
            first_output_s=distribution(speed, "text_ttft"),
            inter_chunk_s=distribution(speed, "inter_chunk"),
            rtf=distribution(speed, "rtf", has_values=speed.get("rtf_p95") is not None),
            rtfx=speed.get("audio_throughput_s_per_s"),
        ),
        # note (wilsonzheng0327): cer is the primary figure; der is the speaker-timestamp DER.
        accuracy={
            "cer": metrics.get("cer"),
            "cp_cer": metrics.get("cp_cer"),
            "cer_no_spk": metrics.get("cer_no_spk"),
            "delta_cer": metrics.get("delta_cer"),
            "der": metrics.get("speaker_timestamp_der"),
        },
        workers=workers,
        resources=resources,
        utilization=utilization,
        details={
            name: payload[name]
            for name in (
                "config",
                "summary",
                "speed",
                "diarization_metrics",
                "diarization_metrics_percent",
            )
        },
    )
    records = []
    for record in payload["per_sample"]:
        output = result_by_id.get(record["id"])
        if output is not None and output.is_rejected:
            status = "rejected"
        elif output is None or not output.is_success:
            status = "failed"
        else:
            status = "ok"
        records.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                **record,
                "status": status,
                "http_status": output.http_status if output is not None else None,
                "finish_reason": (
                    output.finish_reason if output is not None else FinishReason.UNKNOWN
                ).value,
            }
        )
    return result, records


def score_omni_understanding(
    loaded: LoadedSamples,
    outputs: list[RequestResult],
    wall_clock_s: float,
    *,
    benchmark: Benchmark,
    model: str,
    concurrency: int,
    repeat: int,
    workers: dict[str, int | dict[str, int]],
    resources: dict[str, JsonValue],
    utilization: dict[str, JsonValue] | None,
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """Score one pass of an omni understanding benchmark: accuracy over every request sent, an unparseable answer counting as wrong."""
    summary, per_sample, accuracy = score_omni(
        benchmark.dataset.loader, loaded.samples, outputs
    )
    speed = compute_speed_metrics(outputs, wall_clock_s=wall_clock_s)
    rejected = sum(output.is_rejected for output in outputs)
    completed = speed["completed_requests"]
    result = RepeatResult(
        repeat=repeat,
        wall_s=wall_clock_s,
        requests=len(outputs),
        failed=speed["failed_requests"] - rejected,
        rejected=rejected,
        scored=completed,
        skipped=0,
        max_token_hits=speed["max_token_hits"],
        finish_reason_observed=speed["finish_reason_observed"],
        speed=Speed(
            throughput_rps=completed / wall_clock_s if wall_clock_s > 0 else 0.0,
            latency_s=distribution(speed, "latency", has_values=completed > 0),
            first_output_s=distribution(speed, "text_ttft"),
        ),
        accuracy={
            "accuracy": accuracy,
            "unparseable": summary.get(
                "unparseable", summary.get("unparseable_samples")
            ),
        },
        workers=workers,
        resources=resources,
        utilization=utilization,
        details={"summary": summary, "speed": speed},
    )
    records = []
    for record, output in zip(per_sample, outputs, strict=True):
        if output.is_rejected:
            status = "rejected"
        elif not output.is_success:
            status = "failed"
        else:
            status = "ok"
        records.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                "id": output.request_id,
                **record,
                "status": status,
                "http_status": output.http_status,
                "finish_reason": output.finish_reason.value,
            }
        )
    return result, records


async def measure_loads(
    benchmark: Benchmark,
    loaded: LoadedSamples,
    options: RunOptions,
    *,
    model: str,
    output_dir: Path,
    loads: list[LoadResult],
    keep_records: Callable[[list[dict[str, JsonValue]]], None],
) -> None:
    """Measure every load, adding to loads and handing over request records as each repeat finishes."""
    concurrencies = options.concurrency or list(benchmark.concurrency)
    repeat_count = options.repeats or benchmark.repeats
    warmup = benchmark.warmup if options.warmup is None else options.warmup
    is_cold = options.cache == "cold"
    for concurrency in concurrencies:
        load_warmup = resolve_warmup(warmup, concurrency)
        # note (evanderfff123-boop): one HTTP session across the warm pass, the repeats and the profiled pass, so each reuses keep-alive connections instead of handshaking every slot at t0. A cold run restarts the server before each repeat, so it opens connections per pass.
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(
                total=options.timeout_s or QWEN3_ASR_REQUEST_TIMEOUT_S
            ),
            connector=aiohttp.TCPConnector(limit=0),
            trust_env=False,
        ) as shared_session:
            session = None if is_cold else shared_session
            if options.cache == "warm":
                print(f"[conc={concurrency}] warm pass ...")
                await transcribe(
                    loaded.samples,
                    options,
                    benchmark=benchmark,
                    model=model,
                    language=loaded.language,
                    concurrency=concurrency,
                    warmup=0,
                    session=session,
                )
            else:
                pass
            repeats: list[RepeatResult] = []
            for repeat in range(1, repeat_count + 1):
                with managed_server(
                    options,
                    model,
                    output_dir,
                    is_active=is_cold,
                    max_running_requests=server_slots(benchmark, [concurrency]),
                ):
                    if is_cold and load_warmup > 0:
                        # note (wilsonzheng0327): a cold run warms up on an input outside the measured set, so graphs compile while the caches stay empty for what is timed.
                        await transcribe(
                            [loaded.extra_sample] * load_warmup,
                            options,
                            benchmark=benchmark,
                            model=model,
                            language=loaded.language,
                            concurrency=concurrency,
                            warmup=0,
                        )
                    else:
                        pass
                    result, repeat_records = await measure_asr_repeat(
                        loaded,
                        options,
                        benchmark=benchmark,
                        model=model,
                        concurrency=concurrency,
                        warmup=0 if is_cold else load_warmup,
                        repeat=repeat,
                        session=session,
                        output_dir=output_dir,
                    )
                repeats.append(result)
                keep_records(repeat_records)
                print(repeat_line(concurrency, result))
                # note (wilsonzheng0327): loads is current after every repeat, so a run that stops early keeps what it finished.
                load = aggregate_repeats(concurrency, repeats)
                if repeat == 1:
                    loads.append(load)
                else:
                    loads[-1] = load
            if options.profile_events:
                print(f"[conc={concurrency}] profiled pass ...")
                run_id = f"asrbench-c{concurrency}-{int(time.time())}"

                async def profiled_pass() -> dict[str, JsonValue]:
                    with managed_server(
                        options,
                        model,
                        output_dir,
                        is_active=is_cold,
                        max_running_requests=server_slots(benchmark, [concurrency]),
                    ):
                        result, _ = await measure_asr_repeat(
                            loaded,
                            options,
                            benchmark=benchmark,
                            model=model,
                            concurrency=concurrency,
                            warmup=0,
                            repeat=0,
                            session=session,
                        )
                    return result.model_dump(mode="json")

                load.profile = await run_profiled_pass(
                    run_id=run_id,
                    event_dir=os.path.join(options.profile_dir, run_id),
                    profile_urls=options.profile_urls or [options.base_url],
                    event_buffer_capacity=(
                        options.profile_event_buffer_capacity
                        if options.profile_event_buffer_capacity is not None
                        else event_buffer_capacity_for_samples(len(loaded.samples))
                    ),
                    run_pass=profiled_pass,
                    log_prefix=f"[conc={concurrency}]",
                )
            else:
                pass


def metric(value: float | None, digits: int, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def repeat_line(concurrency: int, result: RepeatResult) -> str:
    latency = result.speed.latency_s or Distribution()
    rtf = result.speed.rtf or Distribution()
    error_rate, corpus_error = next(iter(result.accuracy.items()))
    line = (
        f"[conc={concurrency} rep={result.repeat}] wall={result.wall_s:.3f}s "
        f"thrpt={result.speed.throughput_rps:.3f}/s rtfx={metric(result.speed.rtfx, 3)} "
        f"lat_mean={metric(latency.mean, 3, 's')} lat_p95={metric(latency.p95, 3, 's')} "
        f"rtf_mean={metric(rtf.mean, 4)} "
    )
    if result.speed.first_output_s is not None:
        line += f"ttft_mean={metric(result.speed.first_output_s.mean, 4, 's')} "
    else:
        pass
    line += f"corpus_{error_rate}={metric(corpus_error, 4)} scored={result.scored}/{result.requests}"
    if result.workers:
        line += f"\n    routed per worker: {result.workers['per_worker_routed']}"
    else:
        pass
    return line


def print_table(loads: list[LoadResult]) -> None:
    def mean(load: LoadResult, name: str) -> float | None:
        return load.aggregate[name].mean if name in load.aggregate else None

    def peak(load: LoadResult, name: str) -> float | None:
        return load.aggregate[name].max if name in load.aggregate else None

    is_streamed = any("speed.first_output_s.mean" in load.aggregate for load in loads)
    error_rate = next(iter(loads[0].repeats[0].accuracy))
    header = (
        "| conc | scored/requests | failed | rejected | wall(s) mean | req/s mean | req/s best | RTFx mean | "
        "lat mean(s) | lat p50(s) | lat p95(s) | RTF mean | RTF p95 | "
    )
    if is_streamed:
        header += "TTFT mean(s) | TTFT p95(s) | ITL mean(s) | "
    else:
        pass
    header += f"corpus {error_rate.upper()} | max {error_rate.upper()} |"
    print("\n" + header)
    print("|---:" * header.count("|", 1) + "|")
    for load in loads:
        row = (
            f"| {load.concurrency} | {load.scored}/{load.requests} | {load.failed} | {load.rejected} "
            f"| {metric(mean(load, 'wall_s'), 3)} "
            f"| {metric(mean(load, 'speed.throughput_rps'), 3)} "
            f"| {metric(peak(load, 'speed.throughput_rps'), 3)} "
            f"| {metric(mean(load, 'speed.rtfx'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.mean'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.p50'), 3)} "
            f"| {metric(mean(load, 'speed.latency_s.p95'), 3)} "
            f"| {metric(mean(load, 'speed.rtf.mean'), 4)} "
            f"| {metric(mean(load, 'speed.rtf.p95'), 4)} "
        )
        if is_streamed:
            row += (
                f"| {metric(mean(load, 'speed.first_output_s.mean'), 4)} "
                f"| {metric(mean(load, 'speed.first_output_s.p95'), 4)} "
                f"| {metric(mean(load, 'speed.inter_chunk_s.mean'), 4)} "
            )
        else:
            pass
        # note (wilsonzheng0327): the worst repeat of an error rate, and the mean of an accuracy.
        primary = mean if error_rate == "accuracy" else peak
        row += (
            f"| {metric(primary(load, f'accuracy.{error_rate}'), 4)} "
            f"| {metric(peak(load, 'accuracy.per_sample_max'), 4)} |"
        )
        print(row)


def run(benchmark_id: str, options: RunOptions) -> Results:
    """Run a registered benchmark and write results.json and requests.jsonl."""
    benchmark = BENCHMARKS[benchmark_id]
    address = urlsplit(options.base_url)
    if address.scheme != "http" or address.hostname is None or address.port is None:
        raise ValueError(
            f"--base-url must be http://host:port, got {options.base_url!r}"
        )
    elif options.cache == "cold" and options.serve_config is None:
        raise ValueError("--cache cold restarts the server, so it needs --serve-config")
    elif not (
        is_transcribe_diarize(benchmark)
        or benchmark.family in ("omni", *SPEECH_FAMILIES)
    ) and (options.request_rate is not None or options.max_tokens is not None):
        raise ValueError(
            f"{benchmark_id} takes no --request-rate or --max-tokens yet; the transcribe-diarize, omni and TTS benchmarks do"
        )
    elif benchmark.family not in ("omni", *SPEECH_FAMILIES) and (
        options.temperature is not None or options.seed is not None
    ):
        raise ValueError(
            f"{benchmark_id} takes no --temperature or --seed; the omni and TTS benchmarks do"
        )
    elif benchmark.family != "omni" and options.omni != OmniOptions():
        raise ValueError(f"{benchmark_id} takes no omni option")
    elif benchmark.family != "tts" and (
        options.tts != TtsOptions()
        or options.sample_offset
        or options.arrival_seed is not None
        or options.duration_s is not None
        or options.top_p is not None
        or options.top_k is not None
        or options.repetition_penalty is not None
    ):
        raise ValueError(
            f"{benchmark_id} takes no TTS option, --sample-offset, --arrival-seed, --duration, --top-p, --top-k or --repetition-penalty"
        )
    elif benchmark.family == "omni" and (
        options.asr.fallback_percentage or options.profile_events
    ):
        raise ValueError(
            f"{benchmark_id} takes no --fallback-percentage or --profile-events"
        )
    elif is_transcribe_diarize(benchmark) and (
        options.inputs is not None or options.asr.fallback_percentage
    ):
        raise ValueError(
            f"{benchmark_id} takes no --inputs or --fallback-percentage: every row is its own clip, and its request has no fallback"
        )
    else:
        pass
    if benchmark.family != "talker" and options.talker != TalkerOptions():
        raise ValueError(f"{benchmark_id} takes no talker option")
    else:
        pass
    if benchmark.family in SPEECH_FAMILIES:
        check_speech_options(benchmark, options)
    elif 0 in (options.concurrency or []):
        raise ValueError(f"{benchmark_id} needs a --concurrency above 0")
    else:
        pass
    # note (wilsonzheng0327): the server is asked for its model before a dataset of several gigabytes loads.
    model = served_model(options)
    loaded = load_samples(benchmark, options)
    warmup = benchmark.warmup if options.warmup is None else options.warmup
    if not loaded.samples:
        raise RuntimeError(f"No samples loaded for {benchmark_id}")
    elif options.cache == "cold" and warmup != 0 and loaded.extra_sample is None:
        raise ValueError(
            "a cold run warms up on the row after the measured ones: set --max-samples below the dataset size, or --warmup 0"
        )
    else:
        pass
    if benchmark.family in SPEECH_FAMILIES:
        concurrencies = [
            clients for clients, _, _ in speech_points(benchmark, options, model=model)
        ]
    else:
        concurrencies = options.concurrency or list(benchmark.concurrency)
    repeat_count = options.repeats or benchmark.repeats
    output_dir = options.output_dir or Path("results") / benchmark_id / time.strftime(
        "%Y%m%d-%H%M%S"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RAW_OUTPUTS_FILE).unlink(missing_ok=True)
    counts = InputCounts(sent=len(loaded.samples), unique=loaded.unique_count)
    print(
        f"{benchmark_id}: {counts.sent} requests per pass over {counts.unique} distinct inputs "
        f"({loaded.dataset_id}), inputs={options.inputs or 'every row'} cache={options.cache}, against {options.base_url} ({model})"
    )
    if counts.unique < counts.sent:
        logger.warning(
            f"{counts.sent - counts.unique} requests repeat an input already sent"
            + (
                ""
                if benchmark.family == "omni"
                else "; --inputs unique sends each once"
            )
        )
    else:
        pass
    input_sha256 = evaluation_input_sha256(
        loaded.samples, namespace=benchmark.dataset.fingerprint_namespace
    )

    loads: list[LoadResult] = []
    records: list[dict[str, JsonValue]] = []

    async def measure() -> None:
        is_one_server = options.serve_config is not None and options.cache != "cold"
        with managed_server(
            options,
            model,
            output_dir,
            is_active=is_one_server,
            max_running_requests=server_slots(benchmark, concurrencies),
        ):
            if benchmark.family in SPEECH_FAMILIES:
                await measure_speech_loads(
                    benchmark,
                    options,
                    model=model,
                    samples=loaded.samples,
                    output_dir=output_dir,
                    loads=loads,
                    keep_records=keep_records,
                )
            else:
                await measure_loads(
                    benchmark,
                    loaded,
                    options,
                    model=model,
                    output_dir=output_dir,
                    loads=loads,
                    keep_records=keep_records,
                )

    def summarize() -> Results:
        provenance = collect_benchmark_provenance(
            model_id=model,
            model_revision=options.model_revision,
            dataset_id=loaded.dataset_id,
            dataset_revision=loaded.revision,
            launch_command=options.launch_command,
            server_config={"serve_config": options.serve_config, **options.server_info},
            evaluation_input_sha256=input_sha256,
        )
        if options.fingerprint:
            # note (wilsonzheng0327): the client fingerprint equals the server's only when both share one host and checkout.
            provenance["environment_fingerprint"] = {
                "client": collect_environment_fingerprint(model),
                "server": collect_server_identity(options.base_url),
            }
        else:
            pass
        # note (wilsonzheng0327): a TTS model's profile fills the warmup, seed and token budget a run leaves unset.
        profile = profile_for_model(model) if benchmark.family == "tts" else None
        profile_defaults = profile.argument_defaults if profile is not None else {}
        planned = dataclasses.replace(
            options,
            model=model,
            language=loaded.language,
            concurrency=concurrencies,
            repeats=repeat_count,
            # note (wilsonzheng0327): None is one warmup request per concurrent slot, which differs by load.
            warmup=(
                resolve_warmup(
                    profile_defaults.get("warmup") if warmup is None else warmup,
                    concurrencies[0],
                )
                if len(concurrencies) == 1
                else warmup
            ),
            seed=(
                options.seed
                if options.seed is not None
                else profile_defaults.get("seed")
            ),
            # note (wilsonzheng0327): what a request carried, the benchmark's own default included.
            max_tokens=options.max_tokens
            or (
                profile.max_new_tokens if profile is not None else benchmark.max_tokens
            ),
            timeout_s=options.timeout_s or benchmark.timeout_s,
            temperature=(
                benchmark.temperature
                if options.temperature is None
                else options.temperature
            ),
            output_dir=None,
        )
        finished = sum(len(load.repeats) for load in loads)
        return Results(
            benchmark=benchmark_id,
            provenance=provenance,
            options=dataclasses.asdict(planned),
            inputs=counts,
            partial=finished < len(concurrencies) * repeat_count,
            loads=loads,
            requests=records,
        )

    with open(output_dir / REQUESTS_FILE, "w", encoding="utf-8") as requests_file:

        def keep_records(repeat_records: list[dict[str, JsonValue]]) -> None:
            records.extend(repeat_records)
            append_request_records(requests_file, repeat_records)

        try:
            asyncio.run(measure())
        finally:
            # note (wilsonzheng0327): a run that is interrupted or fails still writes every repeat it finished, marked partial.
            if loads and loads[0].repeats[0].accuracy:
                print_table(loads)
            else:
                pass
            if loads:
                results = summarize()
                write_results(results, output_dir)
                print(
                    f"\nWrote {'partial ' if results.partial else ''}results to {output_dir.resolve()}"
                )
            else:
                pass
    return results
