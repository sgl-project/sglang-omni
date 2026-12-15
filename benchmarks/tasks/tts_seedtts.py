# SPDX-License-Identifier: Apache-2.0
"""SeedTTS speech generation for TTS models over /v1/audio/speech: one pass, a mixed streaming and non-streaming load, a soak above admission capacity, and the transcription of saved audio.

`python -m benchmarks run tts/seedtts-en` drives these; see benchmarks/tasks/tts_benchmark.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from benchmarks.benchmarker.conditions import warn_if_tail_percentile_is_thin
from benchmarks.benchmarker.data import RequestClass, RequestResult
from benchmarks.benchmarker.runner import (
    BenchmarkRunner,
    ClientGroup,
    RunConfig,
    SendFn,
    resolve_warmup,
    run_fixed_duration,
)
from benchmarks.benchmarker.utils import save_json_results
from benchmarks.dataset.seedtts import SampleInput, load_seedtts_samples
from benchmarks.metrics.mixture import (
    MixtureLoad,
    MixtureRepeatResult,
    aggregate_mixture_sweep,
    compute_mixture_summaries,
    mixture_failed_requests,
    print_mixture_summary,
)
from benchmarks.metrics.performance import (
    build_speed_results,
    compute_speed_metrics,
    load_tts_speed_results,
    print_speed_summary,
)
from benchmarks.runtime_metrics import ProcessTreeMemoryMonitor, ResourceMonitor
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from benchmarks.tasks.audio_artifacts import TtsAudioArtifacts
from benchmarks.tasks.tts import (
    MOSS_TTS_TOKEN_COUNT_AUTO,
    build_base_url,
    make_tts_send_fn,
    preload_reference_audio,
    run_seedtts_transcribe,
    save_generated_audio_metadata,
    save_speed_results,
    stream_outcome_collector,
)
from sglang_omni.admission import QueueFullError

logger = logging.getLogger(__name__)

DEFAULT_TTS_BENCHMARK_CONCURRENCY = int(os.getenv("TTS_BENCHMARK_CONCURRENCY", "16"))


DEFAULT_MAX_NEW_TOKENS = 2048
DEFAULT_MIXTURE_DURATION_S = 120.0
DEFAULT_MIXTURE_SETTLE_S = 10.0
MIXTURE_LOAD_PATTERN = re.compile(r"([0-9]+)\+([0-9]+)")


@dataclass(frozen=True)
class _ModelBenchmarkProfile:
    """Per-checkpoint defaults a run applies where it names none."""

    argument_defaults: dict[str, Any] = field(default_factory=dict)
    # note (Yucheng Hu): None omits max_new_tokens so the server's own default applies.
    max_new_tokens: int | None = DEFAULT_MAX_NEW_TOKENS


_AUK_BENCHMARK_PROFILE = _ModelBenchmarkProfile(
    argument_defaults={
        "concurrency": 1,
        "warmup": 1,
        "seed": 1234,
    },
    # note (Xuchen Wei): AuK sets its length with gen_seconds, and the native
    # server rejects max_new_tokens.
    max_new_tokens=None,
)
_MODEL_BENCHMARK_PROFILES: dict[str, _ModelBenchmarkProfile] = {
    **{
        checkpoint: _ModelBenchmarkProfile(max_new_tokens=None)
        for checkpoint in (
            "qwen3-tts-12hz-0.6b-base",
            "qwen3-tts-12hz-0.6b-customvoice",
            "qwen3-tts-12hz-1.7b-base",
            "qwen3-tts-12hz-1.7b-customvoice",
            "qwen3-tts-12hz-1.7b-voicedesign",
        )
    },
    "auk": _AUK_BENCHMARK_PROFILE,
    "auk-flash": _AUK_BENCHMARK_PROFILE,
    # note (Yucheng Hu): Fun-CosyVoice3 caps generation at min(2048, 20x target
    # text tokens) unless the request sets max_new_tokens; a flat 2048 lets a
    # runaway run 82 s.
    "fun-cosyvoice3-0.5b-2512": _ModelBenchmarkProfile(max_new_tokens=None),
}


def _model_checkpoint_name(model: str) -> str:
    return Path(model.split("@", 1)[0]).name.lower()


def profile_for_model(model: str) -> _ModelBenchmarkProfile:
    return _MODEL_BENCHMARK_PROFILES.get(
        _model_checkpoint_name(model), _ModelBenchmarkProfile()
    )


@dataclass(kw_only=True)
class TtsOptions:
    """Options only the TTS benchmarks take. None leaves the server's or the model profile's default."""

    voice: str | None = None
    task_type: str | None = None
    instructions: str | None = None
    no_ref_audio: bool = False
    no_ref_text: bool = False
    ref_format: str = "flat"
    inline_ref_audio: bool = False
    response_format: str = "wav"
    token_count: int | str | None = None
    subtalker_dosample_ratio: float | None = None
    collect_stream_outcomes: bool = True
    initial_codec_chunk_frames: int | None = None
    server_pid: int | None = None
    mixture: list[MixtureLoad] | None = None
    mixture_settle_s: float = DEFAULT_MIXTURE_SETTLE_S
    max_running_requests: int = 64
    max_queued_requests: int | None = None


def add_tts_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--voice", default=None, help="Server-side speaker preset.")
    group.add_argument("--task-type", default=None)
    group.add_argument("--instructions", default=None)
    group.add_argument(
        "--no-ref-audio",
        action="store_true",
        help="Send no reference clip: plain TTS instead of voice cloning.",
    )
    group.add_argument("--no-ref-text", action="store_true")
    group.add_argument(
        "--ref-format",
        choices=["flat", "references"],
        default="flat",
        help="references sends references[{audio_path, text}] (Higgs, MOSS, Zonos).",
    )
    group.add_argument(
        "--inline-ref-audio",
        action="store_true",
        help="Send the reference clip as a data URI, for native servers.",
    )
    group.add_argument("--response-format", default="wav")
    group.add_argument(
        "--token-count",
        type=_parse_token_count,
        default=None,
        help="A positive integer, or auto to estimate it per sample (MOSS-TTS).",
    )
    group.add_argument("--subtalker-dosample-ratio", type=float, default=None)
    group.add_argument(
        "--collect-stream-outcomes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After each streamed request, fetch its outcome from the server.",
    )
    group.add_argument("--initial-codec-chunk-frames", type=int, default=None)
    group.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="A macOS server process whose memory footprint goes to memory.json.",
    )
    group.add_argument(
        "--mixture",
        type=parse_mixture_loads,
        default=None,
        metavar="NS+S[,NS+S...]",
        help="Closed-loop non-streaming plus streaming clients at once, held for --duration (default 120 s); the loads replace --concurrency.",
    )
    group.add_argument(
        "--mixture-settle",
        dest="mixture_settle_s",
        type=float,
        default=DEFAULT_MIXTURE_SETTLE_S,
        help="Seconds of load before the measured window of a mixture.",
    )
    group.add_argument(
        "--max-running-requests",
        type=int,
        default=64,
        help="The server's running limit, which with --max-queued-requests sizes a soak.",
    )
    group.add_argument(
        "--max-queued-requests",
        type=int,
        default=None,
        help="The server's queue limit. With --duration and no --mixture, the run is a soak: open-loop arrivals above running plus queued (twice that unless --request-rate says otherwise), and queue-full replies counted as rejected.",
    )


@dataclass
class TtsSeedttsBenchmarkConfig:
    model: str
    meta: str
    base_url: str | None = None
    host: str = "localhost"
    port: int = 8000
    voice: str | None = None
    task_type: str | None = None
    instructions: str | None = None
    voice_clone: bool = True
    ref_format: str = "flat"
    # Note (Xuchen Wei): native servers read ref_audio only as a data URI.
    inline_ref_audio: bool = False
    no_ref_text: bool = False
    response_format: str = "wav"
    output_dir: str = "results/tts_seedtts"
    max_samples: int | None = None
    # Note (Yueying Li): skip this many samples before taking max_samples — lets N concurrent
    # clients replay DISJOINT dataset shards (offset i*max_samples) so shared
    # radix/fingerprint caches don't inflate multi-client throughput.
    sample_offset: int = 0
    max_new_tokens: int | None = None
    token_count: int | str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    # Note (Shulei He): Fraction of requests sent with subtalker_dosample=True (rest use False),
    # deterministically alternated by sample index so runs are reproducible.
    # None leaves subtalker_dosample unset, i.e. the server-side default applies.
    subtalker_dosample_ratio: float | None = None
    warmup: int | None = None
    concurrency: int = DEFAULT_TTS_BENCHMARK_CONCURRENCY
    request_rate: float = float("inf")
    arrival_seed: int | None = None
    stream: bool = False
    collect_stream_outcomes: bool = True
    # A macOS server PID whose process-tree footprint goes to memory.json.
    server_process_id: int | None = None
    initial_codec_chunk_frames: int | None = None
    disable_tqdm: bool = False
    max_running_requests: int = 64
    max_queued_requests: int | None = None
    overshoot_duration_s: float = 10.0
    # note (luojiaxuan): optional sglang-omni pipeline config yaml forwarded
    # to the managed TTS server as --config e.g.
    # examples/configs/dots_tts.yaml to run the canonical optimized
    # deployment.
    server_config: str | None = None
    lang: str = "en"
    device: str = "cuda:0"
    similarity_checkpoint: str | None = None
    asr_model_path: str = QWEN3_ASR_MODEL_PATH
    asr_concurrency: int = DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
    measure_gpu_memory: bool = False
    mixture: MixtureLoad | None = None
    mixture_duration_s: float = DEFAULT_MIXTURE_DURATION_S
    mixture_settle_s: float = DEFAULT_MIXTURE_SETTLE_S


def resolve_max_new_tokens(config: TtsSeedttsBenchmarkConfig) -> int | None:
    # note (Yucheng Hu): resolved here rather than in _parse_args so a config built
    # without the CLI, as tests/test_model/test_tts_ci.py does, follows the profile.
    if config.max_new_tokens is not None:
        return config.max_new_tokens
    else:
        return profile_for_model(config.model).max_new_tokens


def _build_generation_kwargs(config: TtsSeedttsBenchmarkConfig) -> dict:
    generation_kwargs: dict = {}
    max_new_tokens = resolve_max_new_tokens(config)
    if max_new_tokens is not None:
        generation_kwargs["max_new_tokens"] = max_new_tokens
    else:
        pass
    if config.token_count is not None:
        generation_kwargs["token_count"] = config.token_count
    if config.temperature is not None:
        generation_kwargs["temperature"] = config.temperature
    if config.top_p is not None:
        generation_kwargs["top_p"] = config.top_p
    if config.top_k is not None:
        generation_kwargs["top_k"] = config.top_k
    if config.repetition_penalty is not None:
        generation_kwargs["repetition_penalty"] = config.repetition_penalty
    if config.seed is not None:
        generation_kwargs["seed"] = config.seed
    return generation_kwargs


def _resolve_warmup(config: TtsSeedttsBenchmarkConfig) -> int:
    return resolve_warmup(config.warmup, config.concurrency)


def _subtalker_dosample_flags(
    samples: list[SampleInput],
    ratio: float,
) -> dict[str, bool]:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"--subtalker-dosample-ratio must be in [0, 1], got {ratio}")
    flags: dict[str, bool] = {}
    for index, sample in enumerate(samples):
        dosample = math.floor((index + 1) * ratio) > math.floor(index * ratio)
        flags[sample.sample_id] = dosample
    return flags


def _build_results_config(
    config: TtsSeedttsBenchmarkConfig,
    *,
    base_url: str,
) -> dict:
    recorded = {
        "model": config.model,
        "base_url": base_url,
        "meta": config.meta,
        "voice_clone": config.voice_clone,
        "ref_format": config.ref_format,
        "no_ref_text": config.no_ref_text,
        "response_format": config.response_format,
        "voice": config.voice,
        "task_type": config.task_type,
        "instructions": config.instructions,
        "stream": config.stream,
        "collect_stream_outcomes": config.stream and config.collect_stream_outcomes,
        "max_samples": config.max_samples,
        "sample_offset": config.sample_offset,
        "max_new_tokens": resolve_max_new_tokens(config),
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "repetition_penalty": config.repetition_penalty,
        "seed": config.seed,
        "subtalker_dosample_ratio": config.subtalker_dosample_ratio,
        "token_count": config.token_count,
        "warmup": _resolve_warmup(config),
        "concurrency": config.concurrency,
        "request_rate": config.request_rate,
        "arrival_seed": config.arrival_seed,
        "initial_codec_chunk_frames": config.initial_codec_chunk_frames,
        "max_running_requests": config.max_running_requests,
        "max_queued_requests": config.max_queued_requests,
        "overshoot_duration_s": config.overshoot_duration_s,
        "server_config": config.server_config,
        "mixture": None,
    }
    if config.mixture is not None:
        recorded["mixture"] = {
            "non_streaming_clients": config.mixture.non_streaming_clients,
            "streaming_clients": config.mixture.streaming_clients,
            "settle_s": config.mixture_settle_s,
            "duration_s": config.mixture_duration_s,
        }
        recorded["stream"] = None
        recorded["collect_stream_outcomes"] = (
            config.mixture.streaming_clients > 0 and config.collect_stream_outcomes
        )
        recorded["concurrency"] = config.mixture.total_clients
        recorded["warmup"] = 0 if config.warmup == 0 else config.mixture.total_clients
    else:
        pass
    return recorded


def _load_benchmark_samples(config: TtsSeedttsBenchmarkConfig) -> list[SampleInput]:
    # Note (Jiaxin Deng): a negative offset would silently slice from the end
    # instead of skipping the first N, contaminating the shard it claims to take.
    if config.sample_offset < 0:
        raise ValueError(
            f"--sample-offset must be non-negative, got {config.sample_offset}"
        )
    if config.sample_offset:
        head = config.sample_offset + (config.max_samples or 0)
        return load_seedtts_samples(
            config.meta, head if config.max_samples else None, split=config.lang
        )[config.sample_offset :]
    return load_seedtts_samples(config.meta, config.max_samples, split=config.lang)


def _make_subtalker_dosample_send_fn(
    config: TtsSeedttsBenchmarkConfig,
    api_url: str,
    common_send_kwargs: dict,
    generation_kwargs: dict,
    samples: list[SampleInput],
) -> SendFn:
    # Note (Shulei He): Qwen3-TTS-only: alternate subtalker_dosample per request for mixed
    # sampled/greedy predictor traffic.
    dosample_by_id = _subtalker_dosample_flags(samples, config.subtalker_dosample_ratio)
    send_fn_true = make_tts_send_fn(
        config.model,
        api_url,
        **common_send_kwargs,
        **generation_kwargs,
        stage_params={"tts_engine": {"subtalker_dosample": True}},
    )
    send_fn_false = make_tts_send_fn(
        config.model,
        api_url,
        **common_send_kwargs,
        **generation_kwargs,
        stage_params={"tts_engine": {"subtalker_dosample": False}},
    )
    send_fn_by_id = {
        sample_id: (send_fn_true if dosample else send_fn_false)
        for sample_id, dosample in dosample_by_id.items()
    }

    async def send_fn(session, sample):
        return await send_fn_by_id[sample.sample_id](session, sample)

    return send_fn


async def run_tts_seedtts_benchmark(
    config: TtsSeedttsBenchmarkConfig,
    *,
    samples: list[SampleInput] | None = None,
    save_audio: bool = True,
) -> dict:
    """Generate audio and measure speed.

    Saves audio by default so the transcribe phase can reuse it.
    """
    if config.mixture is not None:
        return await run_tts_mixture_benchmark(
            config, samples=samples, save_audio=save_audio
        )
    else:
        pass
    base_url = build_base_url(config)
    api_url = f"{base_url}/v1/audio/speech"
    if samples is None:
        samples = _load_benchmark_samples(config)
    else:
        pass
    if config.inline_ref_audio and config.voice_clone:
        reference_audio_by_path = preload_reference_audio(samples)
        samples = [
            replace(sample, ref_audio=reference_audio_by_path[sample.ref_audio])
            for sample in samples
        ]
    else:
        pass
    logger.info(f"Prepared {len(samples)} requests (offset {config.sample_offset})")

    audio_artifacts = None
    if save_audio:
        save_audio_dir = os.path.abspath(os.path.join(config.output_dir, "audio"))
        audio_artifacts = TtsAudioArtifacts(
            output_directory=Path(save_audio_dir),
        )
        os.makedirs(save_audio_dir, exist_ok=True)
    else:
        os.makedirs(config.output_dir, exist_ok=True)

    generation_kwargs = _build_generation_kwargs(config)
    common_send_kwargs = dict(
        response_format=config.response_format,
        stream=config.stream,
        initial_codec_chunk_frames=config.initial_codec_chunk_frames,
        no_ref_audio=not config.voice_clone,
        ref_format=config.ref_format,
        no_ref_text=config.no_ref_text,
        voice=config.voice,
        task_type=config.task_type,
        instructions=config.instructions,
        audio_artifacts=audio_artifacts,
    )
    if config.subtalker_dosample_ratio is None:
        send_fn = make_tts_send_fn(
            config.model, api_url, **common_send_kwargs, **generation_kwargs
        )
    else:
        send_fn = _make_subtalker_dosample_send_fn(
            config, api_url, common_send_kwargs, generation_kwargs, samples
        )

    runner = BenchmarkRunner(
        RunConfig(
            max_concurrency=config.concurrency,
            request_rate=config.request_rate,
            warmup=_resolve_warmup(config),
            disable_tqdm=config.disable_tqdm,
            arrival_seed=config.arrival_seed,
        )
    )
    monitor = ResourceMonitor().start() if config.measure_gpu_memory else None
    memory_monitor = (
        ProcessTreeMemoryMonitor(config.server_process_id).start()
        if config.server_process_id is not None
        else None
    )
    try:
        if config.stream and config.collect_stream_outcomes:
            async with stream_outcome_collector(api_url) as collect:
                outputs = await runner.run(samples, send_fn, after_send=collect)
        else:
            outputs = await runner.run(samples, send_fn)
    except BaseException:
        if audio_artifacts is not None:
            try:
                await audio_artifacts.flush()
            except BaseException:
                pass
        else:
            pass
        raise
    finally:
        resources = monitor.stop() if monitor is not None else None
        if memory_monitor is not None:
            save_json_results(memory_monitor.stop(), config.output_dir, "memory.json")
        else:
            pass
    if audio_artifacts is not None:
        await audio_artifacts.flush()
    else:
        pass
    warn_if_tail_percentile_is_thin(len(outputs))

    metrics = compute_speed_metrics(outputs, wall_clock_s=runner.wall_clock_s)
    metrics["wall_clock_s"] = runner.wall_clock_s
    if resources is None:
        pass
    elif resources["available"]:
        metrics["gpu_memory_peak_mib"] = resources["gpu_memory_used_mib"]["max"]
    else:
        metrics["gpu_memory_peak_mib"] = None
        logger.warning(f"TTS GPU memory unavailable: {resources['error']}")
    results_config = _build_results_config(config, base_url=base_url)
    benchmark_results = build_speed_results(outputs, metrics, results_config)
    save_speed_results(outputs, metrics, results_config, config.output_dir)
    save_generated_audio_metadata(outputs, samples, config.output_dir)
    return benchmark_results


async def run_tts_mixture_benchmark(
    config: TtsSeedttsBenchmarkConfig,
    *,
    samples: list[SampleInput] | None = None,
    save_audio: bool = True,
) -> dict:
    """Run one NS+S load closed loop for a fixed window and save its speed results."""
    unsupported_settings = [
        name
        for name, is_set in (
            ("warmup other than 0", config.warmup not in (None, 0)),
            ("stream", config.stream),
            ("request_rate", config.request_rate != float("inf")),
            ("arrival_seed", config.arrival_seed is not None),
            ("subtalker_dosample_ratio", config.subtalker_dosample_ratio is not None),
            ("inline_ref_audio", config.inline_ref_audio),
            ("server_process_id", config.server_process_id is not None),
        )
        if is_set
    ]
    if unsupported_settings:
        raise ValueError(
            f"a mixture load does not support {', '.join(unsupported_settings)}"
        )
    else:
        pass
    load = config.mixture
    base_url = build_base_url(config)
    api_url = f"{base_url}/v1/audio/speech"
    if samples is None:
        samples = _load_benchmark_samples(config)
    else:
        pass
    logger.info(f"Mixture {load.name} walks a pool of {len(samples)} samples")
    if (
        config.max_queued_requests is not None
        and load.total_clients
        > config.max_running_requests + config.max_queued_requests
    ):
        logger.warning(
            f"{load.total_clients} clients exceed running plus queued requests, "
            "so a rejected request stops its client and fails the run"
        )
    else:
        pass

    audio_artifacts = None
    if save_audio:
        save_audio_dir = os.path.abspath(os.path.join(config.output_dir, "audio"))
        audio_artifacts = TtsAudioArtifacts(
            output_directory=Path(save_audio_dir),
        )
        os.makedirs(save_audio_dir, exist_ok=True)
    else:
        os.makedirs(config.output_dir, exist_ok=True)
    generation_kwargs = _build_generation_kwargs(config)
    common_send_kwargs = dict(
        initial_codec_chunk_frames=config.initial_codec_chunk_frames,
        no_ref_audio=not config.voice_clone,
        ref_format=config.ref_format,
        no_ref_text=config.no_ref_text,
        voice=config.voice,
        task_type=config.task_type,
        instructions=config.instructions,
        audio_artifacts=audio_artifacts,
    )
    send_fns: dict[RequestClass, SendFn] = {
        "non_streaming": make_tts_send_fn(
            config.model,
            api_url,
            response_format=config.response_format,
            **common_send_kwargs,
            **generation_kwargs,
        ),
        "streaming": make_tts_send_fn(
            config.model,
            api_url,
            stream=True,
            **common_send_kwargs,
            **generation_kwargs,
        ),
    }
    first_sample_indexes: dict[RequestClass, int] = {
        "non_streaming": 0,
        "streaming": len(samples) // 2,
    }
    groups = [
        ClientGroup(
            request_class=request_class,
            clients=clients,
            send_fn=send_fns[request_class],
            first_sample_index=first_sample_indexes[request_class],
        )
        for request_class, clients in load.clients_by_class.items()
    ]
    if load.streaming_clients > 0 and config.collect_stream_outcomes:
        collector = stream_outcome_collector(api_url)
    else:
        collector = nullcontext(None)
    monitor = ResourceMonitor().start() if config.measure_gpu_memory else None
    try:
        async with collector as after_send:
            run = await run_fixed_duration(
                groups,
                samples,
                settle_s=config.mixture_settle_s,
                duration_s=config.mixture_duration_s,
                should_warm_up=config.warmup != 0,
                timeout_s=RunConfig().timeout_s,
                after_send=after_send,
            )
    except BaseException:
        if audio_artifacts is not None:
            try:
                await audio_artifacts.flush()
            except BaseException:
                pass
        else:
            pass
        raise
    finally:
        resources = monitor.stop() if monitor is not None else None

    if audio_artifacts is not None:
        await audio_artifacts.flush()
    else:
        pass

    summaries = compute_mixture_summaries(
        run.results,
        load=load,
        settle_s=config.mixture_settle_s,
        duration_s=config.mixture_duration_s,
        pool_size=len(samples),
    )
    for class_summary in summaries["summary_by_class"].values():
        warn_if_tail_percentile_is_thin(class_summary["total_requests"])
    metrics = summaries["summary"]
    if resources is None:
        pass
    elif resources["available"]:
        metrics["gpu_memory_peak_mib"] = resources["gpu_memory_used_mib"]["max"]
    else:
        metrics["gpu_memory_peak_mib"] = None
        logger.warning(f"TTS GPU memory unavailable: {resources['error']}")
    results_config = _build_results_config(config, base_url=base_url)
    benchmark_results = build_speed_results(
        run.results,
        metrics,
        results_config,
        summary_by_class=summaries["summary_by_class"],
        mixture=summaries["mixture"],
    )
    save_speed_results(
        run.results,
        metrics,
        results_config,
        config.output_dir,
        summary_by_class=summaries["summary_by_class"],
        mixture=summaries["mixture"],
    )
    save_generated_audio_metadata(run.results, run.issued_samples, config.output_dir)
    return benchmark_results


def run_tts_seedtts_transcribe(
    config: TtsSeedttsBenchmarkConfig,
    *,
    asr_router_port: int | None = None,
) -> dict:
    """Transcribe saved audio and compute WER + ASR speed metrics."""
    speed_results = load_tts_speed_results(config.output_dir)
    saved_config = {} if speed_results is None else speed_results["config"]
    wer_config = {
        "model": config.model,
        "tts_model": config.model,
        "asr_model": config.asr_model_path,
        "meta": config.meta,
        "voice_clone": config.voice_clone,
        "ref_format": config.ref_format,
        "no_ref_text": config.no_ref_text,
        "response_format": config.response_format,
        "voice": config.voice,
        "task_type": config.task_type,
        "instructions": config.instructions,
        "max_new_tokens": resolve_max_new_tokens(config),
        "token_count": config.token_count,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "repetition_penalty": config.repetition_penalty,
        "seed": config.seed,
        "max_samples": config.max_samples,
        "stream": config.stream,
        "collect_stream_outcomes": config.stream and config.collect_stream_outcomes,
        "initial_codec_chunk_frames": config.initial_codec_chunk_frames,
        "concurrency": config.concurrency,
        "asr_concurrency": config.asr_concurrency,
        "mixture": None,
    }
    if saved_config.get("mixture") is not None:
        # note (db-ol): --transcribe-only after a mixture run has no --mixture, so the saved speed results tell how the audio was generated.
        generation_mode = "mixture"
        for name in ("stream", "collect_stream_outcomes", "concurrency", "mixture"):
            wer_config[name] = saved_config[name]
    elif config.stream:
        generation_mode = "streaming-audio"
    else:
        generation_mode = "non-streaming"
    return run_seedtts_transcribe(
        config,
        wer_config=wer_config,
        generation_mode=generation_mode,
        asr_router_port=asr_router_port,
    )


def _parse_token_count(value: str) -> int | str:
    normalized = value.strip().lower()
    if normalized == MOSS_TTS_TOKEN_COUNT_AUTO:
        return MOSS_TTS_TOKEN_COUNT_AUTO
    try:
        token_count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "token count must be a positive integer or 'auto'"
        ) from exc
    if token_count <= 0:
        raise argparse.ArgumentTypeError("token count must be positive")
    return token_count


def parse_mixture_loads(value: str) -> list[MixtureLoad]:
    tokens = [token for token in value.replace(" ", "").split(",") if token]
    if not tokens:
        raise argparse.ArgumentTypeError(
            "mixture loads must be a comma separated list with at least one load"
        )
    else:
        pass
    loads: list[MixtureLoad] = []
    for token in tokens:
        match = MIXTURE_LOAD_PATTERN.fullmatch(token)
        if match is None:
            raise argparse.ArgumentTypeError(
                f"invalid mixture load {token!r}, expected NS+S such as 48+16"
            )
        else:
            pass
        load = MixtureLoad(
            non_streaming_clients=int(match[1]), streaming_clients=int(match[2])
        )
        if load.total_clients == 0:
            raise argparse.ArgumentTypeError("a mixture load needs at least one client")
        elif load in loads:
            raise argparse.ArgumentTypeError(f"duplicate mixture load {token!r}")
        else:
            loads.append(load)
    return loads


@dataclass(frozen=True)
class SustainedOvershootPlan:
    capacity: int
    request_rate: float
    duration_s: float
    request_count: int
    concurrency: int
    overshoot_ratio: float


def plan_sustained_overshoot(
    *,
    max_running_requests: int,
    max_queued_requests: int,
    duration_s: float,
    request_rate: float | None = None,
    overshoot_factor: float = 2.0,
) -> SustainedOvershootPlan:
    """Open-loop arrivals above running + queued for duration_s."""
    if max_running_requests < 1 or max_queued_requests < 1:
        raise ValueError("max_running_requests and max_queued_requests must be >= 1")
    if duration_s <= 0 or overshoot_factor <= 1:
        raise ValueError("overshoot duration_s must be positive and factor > 1")
    capacity = max_running_requests + max_queued_requests
    rate = overshoot_factor * capacity if request_rate is None else float(request_rate)
    if rate <= capacity:
        raise ValueError(
            "sustained overshoot requires request_rate > admission capacity "
            f"({rate} <= {capacity})"
        )
    return SustainedOvershootPlan(
        capacity=capacity,
        request_rate=rate,
        duration_s=float(duration_s),
        request_count=max(1, math.ceil(rate * duration_s)),
        concurrency=0,
        overshoot_ratio=rate / capacity,
    )


def expand_samples_for_overshoot(
    samples: list[SampleInput], request_count: int
) -> list[SampleInput]:
    if not samples or request_count < 1:
        raise ValueError("sustained overshoot requires samples and request_count >= 1")
    n = len(samples)
    expanded: list[SampleInput] = []
    for index in range(request_count):
        source = samples[index % n]
        expanded.append(replace(source, sample_id=f"{source.sample_id}#{index}"))
    return expanded


def classify_overshoot_outcomes(records: list[Any]) -> dict[str, Any]:
    success_ttfa: list[float] = []
    reject_latency: list[float] = []
    success = queue_full = other_failed = 0
    for record in records:
        if isinstance(record, RequestResult):
            ok, error, ttfa, latency = (
                record.is_success,
                record.error,
                record.audio_ttfp_s,
                record.latency_s,
            )
        else:
            ok = bool(record.get("is_success"))
            error = record.get("error")
            ttfa = record.get("audio_ttfp_s")
            latency = float(record.get("latency_s") or 0.0)
        if ok:
            success += 1
            if ttfa is not None:
                success_ttfa.append(float(ttfa))
        elif QueueFullError.matches(error):
            queue_full += 1
            reject_latency.append(float(latency))
        else:
            other_failed += 1
    return {
        "total_requests": len(records),
        "success": success,
        "queue_full": queue_full,
        "other_failed": other_failed,
        "success_ttfa_p95_s": _percentile(success_ttfa, 95),
        "queue_full_latency_p95_s": _percentile(reject_latency, 95),
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[rank]


class MixtureFailedError(RuntimeError):
    """A mixture load had failed requests; its results are already saved."""


def raise_if_mixture_failed(failed_requests_by_output_dir: dict[str, int]) -> None:
    """Fail after the results are saved when a load had failed requests, since each one stopped its client."""
    failed_points = [
        f"{output_dir} ({failed_requests} failed)"
        for output_dir, failed_requests in failed_requests_by_output_dir.items()
        if failed_requests > 0
    ]
    if failed_points:
        raise MixtureFailedError(
            "these mixture loads had failed requests, and a failed request stops "
            f"its client: {', '.join(failed_points)}. per_request in "
            "speed_results.json has the errors"
        )
    else:
        pass


async def run_tts_mixture_sweep(
    config: TtsSeedttsBenchmarkConfig,
    loads: list[MixtureLoad],
    *,
    repeats: int,
) -> dict:
    """Run every mixture load in order on one server, each pass in its own directory."""
    repeat_results_by_load: dict[MixtureLoad, list[MixtureRepeatResult]] = {}
    for load in loads:
        repeat_results: list[MixtureRepeatResult] = []
        for repeat_index in range(1, repeats + 1):
            if repeats == 1:
                point_name = load.name
            else:
                point_name = f"{load.name}_r{repeat_index}"
            point_output_dir = os.path.join(config.output_dir, point_name)
            point = replace(
                config,
                mixture=load,
                concurrency=load.total_clients,
                output_dir=point_output_dir,
            )
            print(f"[load={load.name} repeat={repeat_index}/{repeats}] generate pass")
            results = await run_tts_seedtts_benchmark(point)
            print_mixture_summary(results, config.model)
            repeat_results.append(
                {
                    "repeat": repeat_index,
                    "output_dir": point_output_dir,
                    "summary": results["summary"],
                    "summary_by_class": results["summary_by_class"],
                    "mixture": results["mixture"],
                }
            )
        repeat_results_by_load[load] = repeat_results

    leg_config = _build_results_config(config, base_url=build_base_url(config))
    leg_config["mixture"] = {
        "loads": [load.name for load in loads],
        "settle_s": config.mixture_settle_s,
        "duration_s": config.mixture_duration_s,
    }
    # note (db-ol): concurrency and the default warmup change with the load, so the leg records None and each point's speed_results.json has its own.
    leg_config["stream"] = None
    leg_config["concurrency"] = None
    leg_config["warmup"] = 0 if config.warmup == 0 else None
    leg_config["collect_stream_outcomes"] = config.collect_stream_outcomes and any(
        load.streaming_clients > 0 for load in loads
    )
    payload = {
        "config": leg_config,
        "loads": [load.name for load in loads],
        "repeats": repeats,
        "rows": aggregate_mixture_sweep(repeat_results_by_load),
    }
    out_path = os.path.join(config.output_dir, "mixture_sweep.json")
    os.makedirs(config.output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    logger.info(f"Wrote mixture sweep to {out_path}")
    raise_if_mixture_failed(
        {
            result["output_dir"]: mixture_failed_requests(result)
            for repeat_results in repeat_results_by_load.values()
            for result in repeat_results
        }
    )
    return payload


async def run_tts_sustained_overshoot(
    config: TtsSeedttsBenchmarkConfig,
) -> dict[str, Any]:
    """Hold offered load above admission capacity instead of stepping concurrency."""
    if config.max_queued_requests is None:
        raise ValueError("--sustained-overshoot requires --max-queued-requests")
    request_rate = None if config.request_rate == float("inf") else config.request_rate
    plan = plan_sustained_overshoot(
        max_running_requests=config.max_running_requests,
        max_queued_requests=config.max_queued_requests,
        duration_s=config.overshoot_duration_s,
        request_rate=request_rate,
    )
    point = replace(
        config,
        concurrency=plan.concurrency,
        request_rate=plan.request_rate,
        output_dir=os.path.join(config.output_dir, "overshoot"),
    )
    print(
        f"[overshoot] open-loop rate={plan.request_rate:.3f}/s "
        f"capacity={plan.capacity} duration={plan.duration_s}s "
        f"n={plan.request_count}"
    )
    corpus = _load_benchmark_samples(config)
    samples = expand_samples_for_overshoot(corpus, plan.request_count)
    results = await run_tts_seedtts_benchmark(point, samples=samples, save_audio=False)
    outcomes = classify_overshoot_outcomes(results["per_request"])
    payload = {
        "plan": asdict(plan),
        "outcomes": outcomes,
        "summary": results["summary"],
        "config": results["config"],
    }
    out_path = os.path.join(point.output_dir, "sustained_overshoot.json")
    os.makedirs(point.output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    logger.info("Wrote sustained overshoot to %s", out_path)
    print_speed_summary(results["summary"], config.model, concurrency=plan.concurrency)
    print(
        f"  success={outcomes['success']} queue_full={outcomes['queue_full']} "
        f"other_failed={outcomes['other_failed']} "
        f"ttfa_p95={outcomes['success_ttfa_p95_s']} "
        f"reject_p95={outcomes['queue_full_latency_p95_s']}"
    )
    return payload
