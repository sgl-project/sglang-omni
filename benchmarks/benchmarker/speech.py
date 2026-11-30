# SPDX-License-Identifier: Apache-2.0
"""The speech benchmarks: run generates and saves audio one pass per directory, and score transcribes and rates the saved audio afterwards.

Generation and scoring are two commands because scoring needs the GPU the TTS server holds: `run` measures speed, `score` adds WER, speaker similarity and UTMOS to the same results.json.
"""

from __future__ import annotations

import json
import logging
import socket
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import JsonValue

from benchmarks.benchmarker.data import FinishReason
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import BENCHMARKS, Benchmark
from benchmarks.benchmarker.results import (
    RESULTS_FILE,
    Distribution,
    LoadResult,
    RepeatResult,
    Speed,
    aggregate_repeats,
    read_results,
    write_results,
)
from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.metrics.mixture import MixtureLoad, mixture_failed_requests
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from benchmarks.tasks.omni_seedtts import (
    OmniSeedttsBenchmarkConfig,
    evaluate_generated_audio,
    run_omni_seedtts_benchmark,
)
from benchmarks.tasks.tts import run_seedtts_similarity, run_seedtts_utmos
from benchmarks.tasks.tts_seedtts import (
    DEFAULT_MIXTURE_DURATION_S,
    MixtureFailedError,
    TtsSeedttsBenchmarkConfig,
    plan_sustained_overshoot,
    profile_for_model,
    run_tts_mixture_sweep,
    run_tts_seedtts_benchmark,
    run_tts_seedtts_transcribe,
    run_tts_sustained_overshoot,
)
from sglang_omni.admission import QueueFullError

logger = logging.getLogger(__name__)

SCORE_METRICS = ("wer", "similarity", "utmos")


def tts_config(
    benchmark: Benchmark,
    options: RunOptions,
    *,
    model: str,
    concurrency: int,
    output_dir: Path,
) -> TtsSeedttsBenchmarkConfig:
    """The engine's settings for one pass: what the run names, else the model's profile, else the benchmark's default."""
    profile = profile_for_model(model).argument_defaults
    tts = options.tts
    return TtsSeedttsBenchmarkConfig(
        model=model,
        meta=options.dataset_source or benchmark.dataset.source,
        base_url=options.base_url,
        lang=benchmark.dataset.language,
        output_dir=str(output_dir),
        max_samples=options.max_samples,
        sample_offset=options.sample_offset,
        max_new_tokens=options.max_tokens,
        temperature=options.temperature,
        top_p=options.top_p,
        top_k=options.top_k,
        repetition_penalty=options.repetition_penalty,
        seed=options.seed if options.seed is not None else profile.get("seed"),
        warmup=(
            options.warmup if options.warmup is not None else profile.get("warmup")
        ),
        concurrency=concurrency,
        request_rate=options.request_rate or float("inf"),
        arrival_seed=options.arrival_seed,
        stream=options.stream,
        # note (wilsonzheng0327): a streamed reply is raw PCM whatever container was asked for.
        response_format="pcm" if options.stream else tts.response_format,
        disable_tqdm=not options.progress,
        measure_gpu_memory=bool(options.monitor),
        voice=tts.voice,
        task_type=tts.task_type,
        instructions=tts.instructions,
        voice_clone=not tts.no_ref_audio,
        ref_format=tts.ref_format,
        inline_ref_audio=tts.inline_ref_audio,
        no_ref_text=tts.no_ref_text,
        token_count=tts.token_count,
        subtalker_dosample_ratio=tts.subtalker_dosample_ratio,
        collect_stream_outcomes=tts.collect_stream_outcomes,
        initial_codec_chunk_frames=tts.initial_codec_chunk_frames,
        server_process_id=tts.server_pid,
        max_running_requests=tts.max_running_requests,
        max_queued_requests=tts.max_queued_requests,
        overshoot_duration_s=options.duration_s or 10.0,
        mixture_duration_s=options.duration_s or DEFAULT_MIXTURE_DURATION_S,
        mixture_settle_s=tts.mixture_settle_s,
        server_config=options.serve_config,
    )


def talker_config(
    benchmark: Benchmark,
    options: RunOptions,
    *,
    model: str,
    concurrency: int,
    output_dir: Path,
) -> OmniSeedttsBenchmarkConfig:
    """The talker engine's settings for one pass: what the run names, else the benchmark's default."""
    talker = options.talker
    return OmniSeedttsBenchmarkConfig(
        model=model,
        meta=options.dataset_source or benchmark.dataset.source,
        base_url=options.base_url,
        lang=benchmark.dataset.language,
        output_dir=str(output_dir),
        max_samples=options.max_samples,
        max_new_tokens=options.max_tokens or benchmark.max_tokens,
        temperature=(
            benchmark.temperature
            if options.temperature is None
            else options.temperature
        ),
        seed=options.seed,
        warmup=options.warmup,
        warmup_meta=talker.warmup_source,
        max_concurrency=concurrency,
        request_rate=options.request_rate or float("inf"),
        stream=options.stream,
        disable_tqdm=not options.progress,
        speaker=talker.speaker,
        voice_clone=talker.voice_clone,
        reference_audio_field=talker.reference_audio_field,
        system_prompt=talker.system_prompt,
        talker_temperature=talker.talker_temperature,
        talker_top_p=talker.talker_top_p,
        talker_top_k=talker.talker_top_k,
        talker_repetition_penalty=talker.talker_repetition_penalty,
    )


def check_speech_options(benchmark: Benchmark, options: RunOptions) -> None:
    """Refuse what a speech benchmark cannot run; the talker shares the TTS rules and has no mixture, soak or uncapped load."""
    if benchmark.family == "talker" and (
        options.monitor or 0 in (options.concurrency or [])
    ):
        raise ValueError(f"{benchmark.id} takes no --monitor or --concurrency 0")
    else:
        check_tts_options(benchmark, options)


def check_tts_options(benchmark: Benchmark, options: RunOptions) -> None:
    """Refuse a combination the engine cannot run, before anything is sent."""
    tts = options.tts
    is_soak = options.duration_s is not None and tts.mixture is None
    if options.inputs is not None or options.cache != "shared":
        raise ValueError(f"{benchmark.id} takes no --inputs or --cache")
    elif options.revision or options.subset or options.split or options.language:
        raise ValueError(
            f"{benchmark.id} takes no --revision, --subset, --split or --language; the language is the benchmark id"
        )
    elif options.profile_events or options.asr.fallback_percentage:
        raise ValueError(
            f"{benchmark.id} takes no --profile-events or --fallback-percentage"
        )
    elif options.timeout_s is not None or options.monitor_utilization:
        raise ValueError(f"{benchmark.id} takes no --timeout or --monitor-utilization")
    elif tts.subtalker_dosample_ratio is not None and not (
        0.0 <= tts.subtalker_dosample_ratio <= 1.0
    ):
        raise ValueError("--subtalker-dosample-ratio must be between 0 and 1")
    elif is_soak and tts.max_queued_requests is None:
        raise ValueError(
            "--duration without --mixture is a soak, which needs --max-queued-requests"
        )
    elif is_soak and options.serve_config is not None:
        raise ValueError(
            "a soak is sized from --max-running-requests and --max-queued-requests, which must be the limits of a server already running; it takes no --serve-config"
        )
    elif 0 in (options.concurrency or []) and options.request_rate is None:
        raise ValueError(
            "--concurrency 0 lifts the client cap, so it needs --request-rate"
        )
    elif is_soak and (options.concurrency or (options.repeats or 1) > 1):
        raise ValueError("a soak has no --concurrency or --repeats")
    elif tts.mixture is not None and (
        options.concurrency
        or options.stream
        or options.request_rate
        or options.arrival_seed is not None
        or options.warmup not in (None, 0)
        or tts.subtalker_dosample_ratio is not None
        or tts.inline_ref_audio
        or tts.server_pid is not None
    ):
        raise ValueError(
            "--mixture sets its own clients: it takes no --concurrency, --stream, --request-rate, --arrival-seed, --subtalker-dosample-ratio, --inline-ref-audio, --server-pid, or --warmup other than 0"
        )
    elif (
        tts.mixture is not None
        and tts.max_queued_requests is not None
        and options.warmup != 0
        and max(load.total_clients for load in tts.mixture)
        > tts.max_running_requests + tts.max_queued_requests
    ):
        raise ValueError(
            "--mixture above --max-running-requests plus --max-queued-requests needs --warmup 0: the warmup sends one request per client at once and the server rejects the excess"
        )
    elif (
        tts.mixture_settle_s < 0
        or tts.max_running_requests <= 0
        or (tts.max_queued_requests is not None and tts.max_queued_requests < 1)
        or (
            tts.initial_codec_chunk_frames is not None
            and tts.initial_codec_chunk_frames < 0
        )
    ):
        raise ValueError(
            "--mixture-settle and --initial-codec-chunk-frames must not be negative, and --max-running-requests and --max-queued-requests must be at least 1"
        )
    else:
        pass
    if is_soak:
        # note (wilsonzheng0327): raises when the rate does not exceed running plus queued, before anything is sent.
        plan_sustained_overshoot(
            max_running_requests=tts.max_running_requests,
            max_queued_requests=tts.max_queued_requests,
            duration_s=options.duration_s,
            request_rate=options.request_rate,
        )
    else:
        pass


def speech_repeat(
    results: dict[str, JsonValue], *, repeat: int, output_dir: Path
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """One generation pass in the shared shape. Every reply with audio counts as scored until `score` rates it."""
    summary, per_request = results["summary"], results["per_request"]
    completed = summary["completed_requests"]
    rejected = sum(
        not request["is_success"] and QueueFullError.matches(request.get("error"))
        for request in per_request
    )
    wall_s = summary.get("wall_clock_s") or 0.0
    gpu_peak = summary.get("gpu_memory_peak_mib")

    def distribution(prefix: str) -> Distribution | None:
        names = {
            "mean": f"{prefix}_mean_s",
            "p50": f"{prefix}_median_s",
            "p95": f"{prefix}_p95_s",
            "p99": f"{prefix}_p99_s",
        }
        if any(summary.get(name) is not None for name in names.values()):
            return Distribution(
                **{field: summary.get(name) for field, name in names.items()}
            )
        else:
            return None

    result = RepeatResult(
        repeat=repeat,
        wall_s=wall_s,
        requests=summary["total_requests"],
        failed=summary["failed_requests"] - rejected,
        rejected=rejected,
        scored=completed,
        skipped=0,
        max_token_hits=summary.get("max_token_hits", 0),
        finish_reason_observed=summary.get("finish_reason_observed"),
        speed=Speed(
            throughput_rps=completed / wall_s if wall_s > 0 else 0.0,
            latency_s=distribution("latency"),
            first_output_s=distribution("audio_ttfp"),
            inter_chunk_s=distribution("inter_chunk"),
            rtf=(
                Distribution(
                    mean=summary.get("rtf_mean"),
                    p50=summary.get("rtf_median"),
                    p95=summary.get("rtf_p95"),
                    p99=summary.get("rtf_p99"),
                )
                if summary.get("rtf_mean") is not None
                else None
            ),
            rtfx=summary.get("audio_throughput_s_per_s"),
        ),
        accuracy={},
        resources=(
            {"available": True, "gpu_memory_used_mib": {"max": gpu_peak}}
            if gpu_peak is not None
            else {"available": False}
        ),
        details={
            # note (wilsonzheng0327): where this pass saved its audio and its own files, which score reads.
            "output_dir": output_dir.name,
            **{
                name: results[name]
                for name in ("summary", "config", "summary_by_class", "mixture")
                if name in results
            },
        },
    )
    records = []
    for request in per_request:
        if request["is_success"]:
            status = "ok"
        elif QueueFullError.matches(request.get("error")):
            status = "rejected"
        else:
            status = "failed"
        records.append(
            {
                "repeat": repeat,
                **request,
                "status": status,
                "finish_reason": request.get(
                    "finish_reason", FinishReason.UNKNOWN.value
                ),
            }
        )
    return result, records


def speech_points(
    benchmark: Benchmark, options: RunOptions, *, model: str
) -> list[tuple[int, str, MixtureLoad | None]]:
    """The loads of a run as (clients in flight, directory name, mixture): each mixture, one soak, or each concurrency."""
    profile = (
        profile_for_model(model).argument_defaults if benchmark.family == "tts" else {}
    )
    if options.tts.mixture is not None and profile:
        raise ValueError(
            f"the profile of {model} sets its concurrency and warmup, so --mixture is not supported for it"
        )
    elif options.tts.mixture is not None:
        return [(load.total_clients, load.name, load) for load in options.tts.mixture]
    elif options.duration_s is not None:
        # note (wilsonzheng0327): a soak has no client cap, which the runner writes as concurrency 0.
        return [(0, "overshoot", None)]
    else:
        # note (wilsonzheng0327): concurrency 0 is an open-loop load with no client cap.
        concurrencies = options.concurrency or (
            [profile["concurrency"]]
            if "concurrency" in profile
            else list(benchmark.concurrency)
        )
        return [(level, f"c{level}", None) for level in concurrencies]


async def measure_speech_loads(
    benchmark: Benchmark,
    options: RunOptions,
    *,
    model: str,
    samples: list[SampleInput],
    output_dir: Path,
    loads: list[LoadResult],
    keep_records: Callable[[list[dict[str, JsonValue]]], None],
) -> None:
    """Generate every load and repeat, each pass in its own directory under output_dir."""
    repeat_count = options.repeats or benchmark.repeats
    points = speech_points(benchmark, options, model=model)
    if options.tts.mixture is not None:
        # note (wilsonzheng0327): the mixture sweep runs every load and repeat itself and writes mixture_sweep.json; it raises after saving when a request failed, and the counts below carry that.
        try:
            await run_tts_mixture_sweep(
                tts_config(
                    benchmark,
                    options,
                    model=model,
                    concurrency=points[0][0],
                    output_dir=output_dir,
                ),
                options.tts.mixture,
                repeats=repeat_count,
            )
        except MixtureFailedError as failure:
            logger.error(f"{failure}")
    else:
        pass
    for concurrency, name, mixture in points:
        repeats: list[RepeatResult] = []
        for repeat in range(1, repeat_count + 1):
            # note (wilsonzheng0327): the directory names the TTS script's sweeps used, which the speculative sweep reads.
            point_dir = output_dir / (
                name if repeat_count == 1 else f"{name}_r{repeat}"
            )
            if mixture is not None:
                results = json.loads((point_dir / "speed_results.json").read_text())
            elif name == "overshoot":
                soak = await run_tts_sustained_overshoot(
                    tts_config(
                        benchmark,
                        options,
                        model=model,
                        concurrency=concurrency,
                        output_dir=output_dir,
                    )
                )
                results = {
                    "summary": soak["summary"],
                    "config": soak["config"],
                    "per_request": json.loads(
                        (point_dir / "speed_results.json").read_text()
                    )["per_request"],
                }
            elif benchmark.family == "talker":
                results = await run_omni_seedtts_benchmark(
                    talker_config(
                        benchmark,
                        options,
                        model=model,
                        concurrency=concurrency,
                        output_dir=point_dir,
                    )
                )
            else:
                results = await run_tts_seedtts_benchmark(
                    tts_config(
                        benchmark,
                        options,
                        model=model,
                        concurrency=concurrency,
                        output_dir=point_dir,
                    ),
                    samples=samples,
                )
            result, records = speech_repeat(
                results, repeat=repeat, output_dir=point_dir
            )
            if mixture is not None:
                # note (wilsonzheng0327): a failed request stops its mixture client, in or outside the measured window.
                result.failed = max(
                    result.failed, mixture_failed_requests(results) - result.rejected
                )
            else:
                pass
            repeats.append(result)
            keep_records([{"concurrency": concurrency, **row} for row in records])
            load = aggregate_repeats(concurrency, repeats)
            if repeat == 1:
                loads.append(load)
            else:
                loads[-1] = load
            latency = result.speed.latency_s or Distribution()
            first_audio = result.speed.first_output_s or Distribution()
            print(
                f"[{name} rep={repeat}] wall={result.wall_s:.1f}s ok={result.scored}/{result.requests} "
                f"failed={result.failed} rejected={result.rejected} thrpt={result.speed.throughput_rps:.3f}/s "
                f"lat_p95={latency.p95} first_audio_p95={first_audio.p95} rtfx={result.speed.rtfx}"
            )


def has_saved_audio(directory: Path) -> bool:
    """Whether a pass kept any generated clip; a soak lists its requests without one."""
    generated = directory / "generated.json"
    return generated.is_file() and any(
        entry.get("wav_path") for entry in json.loads(generated.read_text())
    )


def free_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def score(
    results_dir: Path,
    *,
    metrics: list[str],
    asr_base_url: str | None = None,
    asr_model: str = QWEN3_ASR_MODEL_PATH,
    asr_concurrency: int = DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    device: str = "cuda:0",
    similarity_checkpoint: str | None = None,
    server_timeout_s: int = 1200,
    benchmark_id: str | None = None,
    max_samples: int | None = None,
) -> list[RepeatResult]:
    """Score the saved audio of a run and add each metric to its results.json.

    wer transcribes through an ASR server, one this starts unless asr_base_url names a running one; similarity and utmos load their models in this process. A directory that is one pass with no results.json, as a CI test saves, is scored in place under benchmark_id.
    """
    is_run = (results_dir / RESULTS_FILE).is_file()
    if is_run:
        results = read_results(results_dir)
        benchmark = BENCHMARKS[results.benchmark]
        passes = [
            (repeat, results_dir / repeat.details["output_dir"])
            for load in results.loads
            for repeat in load.repeats
        ]
    elif benchmark_id is None:
        raise ValueError(
            f"{results_dir} has no {RESULTS_FILE}; name its benchmark with --benchmark to score it as one pass"
        )
    else:
        benchmark = BENCHMARKS[benchmark_id]
        saved_pass = json.loads((results_dir / "speed_results.json").read_text())
        passes = [
            (
                speech_repeat(saved_pass, repeat=1, output_dir=results_dir)[0],
                results_dir,
            )
        ]
    unsaved = [
        str(directory) for _, directory in passes if not has_saved_audio(directory)
    ]
    if unsaved:
        raise ValueError(f"no saved audio to score in {unsaved}; a soak saves none")
    else:
        pass

    is_talker = benchmark.family == "talker"

    def pass_config(
        directory: Path,
    ) -> TtsSeedttsBenchmarkConfig | OmniSeedttsBenchmarkConfig:
        """The settings the pass was generated with, read back from what it saved, plus how to score it."""
        saved = json.loads((directory / "speed_results.json").read_text())["config"]
        if is_talker:
            talker_fields = OmniSeedttsBenchmarkConfig.__dataclass_fields__
            return OmniSeedttsBenchmarkConfig(
                **{
                    name: value
                    for name, value in saved.items()
                    if name in talker_fields
                    and name not in ("max_samples", "lang", "warmup")
                },
                lang=benchmark.dataset.language,
                output_dir=str(directory),
                max_samples=max_samples,
                asr_model_path=asr_model,
                asr_concurrency=asr_concurrency,
                device=device,
                similarity_checkpoint=similarity_checkpoint,
            )
        else:
            pass
        fields = TtsSeedttsBenchmarkConfig.__dataclass_fields__
        generated_with = {
            name: value
            for name, value in saved.items()
            if name in fields and name not in ("mixture", "max_samples")
        }
        return TtsSeedttsBenchmarkConfig(
            **{
                **generated_with,
                # note (wilsonzheng0327): a mixture or uncapped pass saves no single concurrency.
                "concurrency": saved.get("concurrency") or 0,
                "stream": bool(saved.get("stream")),
                "request_rate": saved.get("request_rate") or float("inf"),
            },
            lang=benchmark.dataset.language,
            output_dir=str(directory),
            # note (wilsonzheng0327): None rates every clip the pass generated; a number rates only the first rows of the dataset.
            max_samples=max_samples,
            asr_model_path=asr_model,
            asr_concurrency=asr_concurrency,
            device=device,
            similarity_checkpoint=similarity_checkpoint,
        )

    def save() -> None:
        """Rewrite results.json, so a metric that fails later loses none of the ones before it."""
        if is_run:
            results.loads = [
                aggregate_repeats(load.concurrency, load.repeats)
                for load in results.loads
            ]
            write_results(results, results_dir)
        else:
            pass

    def transcribe_all(port: int) -> None:
        for repeat, directory in passes:
            if is_talker:
                # note (wilsonzheng0327): the talker's transcription reads the ASR port from its config.
                summary = evaluate_generated_audio(
                    replace(pass_config(directory), port=port)
                )["wer_summary"]
            else:
                summary = run_tts_seedtts_transcribe(
                    pass_config(directory), asr_router_port=port
                )["wer_summary"]
            is_rated = summary["evaluated"] > 0
            error_rate = "cer" if benchmark.dataset.language == "zh" else "wer"
            repeat.accuracy.update(
                {
                    # note (wilsonzheng0327): a pass with no transcribed clip has no error rate, not a perfect one.
                    error_rate: summary["wer_corpus"] if is_rated else None,
                    "per_sample_max": (
                        summary["wer_per_sample_max"] if is_rated else None
                    ),
                    "wer_below_50_corpus": (
                        summary["wer_below_50_corpus"] if is_rated else None
                    ),
                    "n_above_50_pct_wer": summary["n_above_50_pct_wer"],
                }
            )
            # note (wilsonzheng0327): a clip that generated but could not be transcribed is skipped, not scored.
            if "mixture" in repeat.details:
                # note (wilsonzheng0327): a mixture counts the requests of its measured window, and its saved audio also covers the settle and drain around it, so the two do not add up.
                pass
            else:
                repeat.scored = summary["evaluated"]
                repeat.skipped = (
                    repeat.requests - repeat.failed - repeat.rejected - repeat.scored
                )
            repeat.details["wer_summary"] = summary
            save()

    if "wer" in metrics and asr_base_url is not None:
        address = urlsplit(asr_base_url)
        if address.hostname not in ("127.0.0.1", "localhost") or address.port is None:
            raise ValueError(
                "--asr-base-url must be http://127.0.0.1:<port>: the transcription client only reaches a local server"
            )
        else:
            transcribe_all(address.port)
    elif "wer" in metrics:
        port = free_local_port()
        with managed_omni_server(
            model_path=asr_model,
            port=port,
            host="127.0.0.1",
            log_file=results_dir / "asr_server.log",
            timeout=server_timeout_s,
            wait_for_gpu_release=False,
        ):
            transcribe_all(port)
    else:
        pass
    for repeat, directory in passes:
        if "similarity" in metrics:
            summary = run_seedtts_similarity(pass_config(directory))["summary"]
            repeat.accuracy["speaker_similarity"] = summary["speaker_similarity_mean"]
            repeat.details["similarity_summary"] = summary
            save()
        else:
            pass
        if "utmos" in metrics:
            summary = run_seedtts_utmos(pass_config(directory), log_per_sample=True)[
                "summary"
            ]
            repeat.accuracy["utmos"] = summary["utmos_mean"]
            repeat.details["utmos_summary"] = summary
            save()
        else:
            pass
    for repeat, directory in passes:
        print(
            f"[{directory.name} rep={repeat.repeat}] scored={repeat.scored}/{repeat.requests} "
            + " ".join(f"{name}={value}" for name, value in repeat.accuracy.items())
        )
    return [repeat for repeat, _ in passes]
