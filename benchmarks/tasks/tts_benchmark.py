# SPDX-License-Identifier: Apache-2.0
"""The SeedTTS speech benchmarks as a task: every load and repeat is one pass that generates and saves audio in a directory of its own.

A pass is not scored here. Scoring needs the GPU the TTS server holds, so python -m benchmarks score rates the saved audio afterwards (benchmarks/benchmarker/speech.py).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

from pydantic import JsonValue

from benchmarks.benchmarker.cache import (
    CacheSnapshot,
    cache_delta,
    observe_repeat_cache,
)
from benchmarks.benchmarker.data import FinishReason
from benchmarks.benchmarker.fingerprint import collect_server_identity
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.results import (
    Distribution,
    LoadResult,
    RepeatResult,
    Speed,
    aggregate_repeats,
)
from benchmarks.benchmarker.runner import resolve_warmup
from benchmarks.benchmarker.task import Benchmark, LoadedSamples
from benchmarks.dataset.seedtts import SampleInput, load_seedtts_samples
from benchmarks.metrics.mixture import MixtureLoad, mixture_failed_requests
from benchmarks.tasks.asr_benchmark import AsrTask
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


def speech_repeat(
    results: dict[str, JsonValue], *, repeat: int, output_dir: Path
) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
    """One generation pass in the shared shape. Every reply with audio counts as scored until score rates it."""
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
    profile = profile_for_model(model).argument_defaults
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


class TtsSeedttsTask:
    """Generate one clip per request through /v1/audio/speech and save it. It plans its own loads: each concurrency, each mixture of clients, or one soak.

    The omni talker's task subclasses this for what it shares: the rows, the ladder of passes and their directories.
    """

    accepts = frozenset(
        {
            "request_rate",
            "max_tokens",
            "temperature",
            "seed",
            "sample_offset",
            "arrival_seed",
            "duration_s",
            "top_p",
            "top_k",
            "repetition_penalty",
            "tts",
        }
    )
    # note (wilsonzheng0327): the rows are the SeedTTS set the ASR benchmarks transcribe, so they are fingerprinted the same way: ids, texts and reference audio bytes.
    input_sha256 = AsrTask.input_sha256

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        """Refuse a combination the engine cannot run, before anything is sent."""
        tts = options.tts
        is_soak = options.duration_s is not None and tts.mixture is None
        if options.cache != "shared":
            raise ValueError(f"{benchmark.id} takes no --cache")
        elif options.revision or options.subset or options.split or options.language:
            raise ValueError(
                f"{benchmark.id} takes no --revision, --subset, --split or --language; the language is the benchmark id"
            )
        elif options.profile_events:
            raise ValueError(f"{benchmark.id} takes no --profile-events")
        elif options.timeout_s is not None or options.monitor_utilization:
            raise ValueError(
                f"{benchmark.id} takes no --timeout or --monitor-utilization"
            )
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

    def load(
        self, benchmark: Benchmark, options: RunOptions
    ) -> LoadedSamples[SampleInput]:
        """Every row is a text to speak; rows that share a reference clip are still distinct requests."""
        spec = benchmark.dataset
        source = options.dataset_source or spec.source
        head = (
            options.sample_offset + options.max_samples
            if options.max_samples is not None
            else None
        )
        samples = load_seedtts_samples(source, head, split=spec.split)[
            options.sample_offset :
        ]
        return LoadedSamples(
            samples=samples,
            unique_count=len({sample.sample_id for sample in samples}),
            dataset_id=source,
            revision=None,
            language=spec.language,
        )

    def points(
        self, benchmark: Benchmark, options: RunOptions, *, model: str
    ) -> list[tuple[int, str, MixtureLoad | None]]:
        return speech_points(benchmark, options, model=model)

    def concurrencies(
        self, benchmark: Benchmark, options: RunOptions, *, model: str
    ) -> list[int]:
        return [
            clients for clients, _, _ in self.points(benchmark, options, model=model)
        ]

    async def generate(
        self,
        benchmark: Benchmark,
        loaded: LoadedSamples[SampleInput],
        options: RunOptions,
        *,
        model: str,
        concurrency: int,
        output_dir: Path,
    ) -> dict[str, JsonValue]:
        """One closed-loop or open-loop pass: the engine's results, with the audio and its files saved under output_dir."""
        return await run_tts_seedtts_benchmark(
            tts_config(
                benchmark,
                options,
                model=model,
                concurrency=concurrency,
                output_dir=output_dir,
            ),
            samples=loaded.samples,
        )

    def scoring_config(
        self,
        benchmark: Benchmark,
        directory: Path,
        *,
        max_samples: int | None,
        asr_model: str,
        asr_concurrency: int,
        device: str,
        similarity_checkpoint: str | None,
    ) -> TtsSeedttsBenchmarkConfig:
        """The settings a pass was generated with, read back from what it saved, plus how to score it."""
        saved = json.loads((directory / "speed_results.json").read_text())["config"]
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

    def transcribe(
        self, config: TtsSeedttsBenchmarkConfig, *, port: int
    ) -> dict[str, JsonValue]:
        """Transcribe a pass's saved audio through the local ASR server on port; the WER summary."""
        return run_tts_seedtts_transcribe(config, asr_router_port=port)["wer_summary"]

    def planned(
        self,
        benchmark: Benchmark,
        options: RunOptions,
        *,
        model: str,
        concurrencies: list[int],
    ) -> dict[str, JsonValue]:
        """A TTS model's profile fills the warmup, seed and token budget a run leaves unset."""
        profile = profile_for_model(model)
        defaults = profile.argument_defaults
        return {
            # note (wilsonzheng0327): None is one warmup request per concurrent slot, which differs by load.
            "warmup": (
                resolve_warmup(
                    (
                        defaults.get("warmup")
                        if options.warmup is None
                        else options.warmup
                    ),
                    concurrencies[0],
                )
                if len(concurrencies) == 1
                else options.warmup
            ),
            "seed": options.seed if options.seed is not None else defaults.get("seed"),
            "max_tokens": options.max_tokens or profile.max_new_tokens,
        }

    async def measure_loads(
        self,
        benchmark: Benchmark,
        loaded: LoadedSamples[SampleInput],
        options: RunOptions,
        *,
        model: str,
        output_dir: Path,
        loads: list[LoadResult],
        keep_records: Callable[[list[dict[str, JsonValue]]], None],
        server_identity: dict[str, JsonValue],
    ) -> None:
        """Generate every load and repeat, each pass in its own directory under output_dir."""
        repeat_count = options.repeats or benchmark.repeats
        points = self.points(benchmark, options, model=model)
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
                snapshots: list[CacheSnapshot | None] = []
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
                else:
                    async with observe_repeat_cache(options.base_url) as snapshots:
                        results = await self.generate(
                            benchmark,
                            loaded,
                            options,
                            model=model,
                            concurrency=concurrency,
                            output_dir=point_dir,
                        )
                result, records = speech_repeat(
                    results, repeat=repeat, output_dir=point_dir
                )
                if len(snapshots) == 2:
                    result.cache_stats, result.prefix_cache_stats = cache_delta(
                        *snapshots
                    )
                else:
                    pass
                if mixture is not None:
                    # note (wilsonzheng0327): a failed request stops its mixture client, in or outside the measured window.
                    result.failed = max(
                        result.failed,
                        mixture_failed_requests(results) - result.rejected,
                    )
                else:
                    pass
                if options.fingerprint and not server_identity:
                    # note (wilsonzheng0327): read while the server is up; a managed one is stopped by the time results are summarized.
                    server_identity.update(collect_server_identity(options.base_url))
                else:
                    pass
                repeats.append(result)
                keep_records([{"concurrency": concurrency, **row} for row in records])
                load = aggregate_repeats(
                    concurrency,
                    repeats,
                    name=None if name == f"c{concurrency}" else name,
                    rejections_expected=name == "overshoot",
                )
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


TTS_SEEDTTS_TASK = TtsSeedttsTask()
