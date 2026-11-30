# SPDX-License-Identifier: Apache-2.0
"""SeedTTS speech generation through an omni model's talker over /v1/chat/completions: one pass, its separate warmup set, and the transcription of saved audio.

python -m benchmarks run omni/seedtts-en drives these; see benchmarks/tasks/omni_seedtts_benchmark.py.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from dataclasses import asdict, dataclass
from functools import partial
from typing import Protocol, TypedDict

import aiohttp

from benchmarks.benchmarker.conditions import (
    add_talker_sampling_arguments,
    warn_if_tail_percentile_is_thin,
)
from benchmarks.benchmarker.data import RequestResult
from benchmarks.benchmarker.runner import (
    BenchmarkRunner,
    RunConfig,
    SendFn,
    resolve_warmup,
)
from benchmarks.benchmarker.utils import get_wav_duration, save_json_results
from benchmarks.dataset.seedtts import SampleInput, load_seedtts_samples
from benchmarks.metrics.performance import build_speed_results, compute_speed_metrics
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from benchmarks.tasks.tts import (
    ReferenceAudioField,
    TalkerSamplingParams,
    VoiceCloneOmni,
    build_base_url,
    preload_reference_audio,
    run_seedtts_transcribe,
    save_generated_audio_metadata,
    save_speed_results,
    talker_sampling_params,
)

logger = logging.getLogger(__name__)

TEXT_PREVIEW_LENGTH = 60
DEFAULT_TTS_BENCHMARK_CONCURRENCY = int(os.getenv("TTS_BENCHMARK_CONCURRENCY", "16"))


class SampleRequestSend(Protocol):
    async def __call__(
        self, session: aiohttp.ClientSession, sample: SampleInput
    ) -> RequestResult: ...


@dataclass(kw_only=True)
class TalkerOptions:
    """Options only the talker benchmarks take. None leaves the server's default."""

    voice_clone: bool = False
    reference_audio_field: ReferenceAudioField = "audios"
    speaker: str = "Ethan"
    system_prompt: str | None = None
    talker_temperature: float | None = None
    talker_top_p: float | None = None
    talker_top_k: int | None = None
    talker_repetition_penalty: float | None = None
    warmup_source: str | None = None


def add_talker_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--voice-clone",
        action="store_true",
        help="Send each row's reference clip, so the talker speaks in its voice.",
    )
    group.add_argument(
        "--reference-audio-field",
        choices=["audios", "audio.ref_audio"],
        default="audios",
        help="Where the reference clip goes: audios (Qwen3-Omni) or audio.ref_audio as a data URI (MiniCPM-o).",
    )
    group.add_argument(
        "--speaker", choices=["Ethan", "Chelsie", "Aiden"], default="Ethan"
    )
    group.add_argument(
        "--system-prompt",
        default=None,
        help="A system message before each request, for models that need to be told to read the text verbatim.",
    )
    add_talker_sampling_arguments(group)
    group.add_argument(
        "--warmup-source",
        default=None,
        help="A SeedTTS set to warm up on in place of the first measured row, so no measured input is cached; a failed warmup request aborts the run.",
    )


@dataclass
class OmniSeedttsBenchmarkConfig:
    model: str
    meta: str
    base_url: str | None = None
    host: str = "localhost"
    port: int = 8000
    lang: str = "en"
    speaker: str = "Ethan"
    voice_clone: bool = False
    reference_audio_field: ReferenceAudioField = "audios"
    stream: bool = False
    output_dir: str = "results/omni_seedtts"
    max_samples: int | None = None
    max_new_tokens: int = 256
    temperature: float = 0.7
    seed: int | None = None
    talker_temperature: float | None = None
    talker_top_p: float | None = None
    talker_top_k: int | None = None
    talker_repetition_penalty: float | None = None
    warmup: int | None = None
    warmup_meta: str | None = None
    max_concurrency: int = DEFAULT_TTS_BENCHMARK_CONCURRENCY
    request_rate: float = float("inf")
    disable_tqdm: bool = False
    # Transcribe phase
    device: str = "cuda:0"
    asr_model_path: str = QWEN3_ASR_MODEL_PATH
    asr_concurrency: int = DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
    similarity_checkpoint: str | None = None
    # Optional system prompt prepended to chat messages. Default ``None``
    # preserves the legacy Qwen3-Omni behavior (no system role). Pass a
    # strict TTS-only prompt to suppress chat-mode leakage on models that
    # were not fine-tuned to robustly interpret "please read aloud" as a
    # verbatim-TTS command (e.g. Ming-Omni).
    system_prompt: str | None = None


class OmniSeedttsResultsConfig(TypedDict):
    model: str
    base_url: str
    meta: str
    voice_clone: bool
    reference_audio_field: ReferenceAudioField
    stream: bool
    lang: str
    speaker: str
    max_samples: int | None
    max_new_tokens: int
    temperature: float
    seed: int | None
    talker_temperature: float | None
    talker_top_p: float | None
    talker_top_k: int | None
    talker_repetition_penalty: float | None
    warmup: int
    warmup_meta: str | None
    max_concurrency: int
    request_rate: float


def _resolve_warmup(config: OmniSeedttsBenchmarkConfig) -> int:
    return resolve_warmup(config.warmup, config.max_concurrency)


def _build_results_config(
    config: OmniSeedttsBenchmarkConfig,
    *,
    base_url: str,
) -> OmniSeedttsResultsConfig:
    results_config: OmniSeedttsResultsConfig = {
        "model": config.model,
        "base_url": base_url,
        "meta": config.meta,
        "voice_clone": config.voice_clone,
        "reference_audio_field": config.reference_audio_field,
        "stream": config.stream,
        "lang": config.lang,
        "speaker": config.speaker,
        "max_samples": config.max_samples,
        "max_new_tokens": config.max_new_tokens,
        "temperature": config.temperature,
        "seed": config.seed,
        "talker_temperature": config.talker_temperature,
        "talker_top_p": config.talker_top_p,
        "talker_top_k": config.talker_top_k,
        "talker_repetition_penalty": config.talker_repetition_penalty,
        "warmup": _resolve_warmup(config),
        "warmup_meta": config.warmup_meta,
        "max_concurrency": config.max_concurrency,
        "request_rate": config.request_rate,
    }
    return results_config


def make_send_fn(
    model_name: str,
    api_url: str,
    *,
    lang: str,
    voice_clone: bool,
    speaker: str,
    max_tokens: int,
    temperature: float,
    seed: int | None,
    talker_params: TalkerSamplingParams,
    reference_audio_data: dict[str, str],
    stream: bool,
    save_audio_dir: str,
    system_prompt: str | None = None,
    reference_audio_field: ReferenceAudioField = "audios",
) -> SendFn:
    """Return a SendFn that calls the Omni chat API and saves WAV."""
    task = VoiceCloneOmni()

    async def send_fn(
        session: aiohttp.ClientSession, sample: SampleInput
    ) -> RequestResult:
        result = RequestResult(
            request_id=sample.sample_id,
            text=sample.target_text[:TEXT_PREVIEW_LENGTH],
        )
        chunk_times: list[float] = []
        text_first_time_holder: list[float] = []
        start_time = time.perf_counter()
        try:
            wav_bytes, _, usage = await task.generate_speech(
                session,
                api_url,
                model_name,
                sample,
                lang,
                speaker=speaker,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                talker_params=talker_params,
                voice_clone=voice_clone,
                stream=stream,
                system_prompt=system_prompt,
                reference_audio_field=reference_audio_field,
                reference_audio_data=reference_audio_data.get(sample.ref_audio),
                chunk_times_out=chunk_times if stream else None,
                text_first_time_holder=text_first_time_holder if stream else None,
            )
            result.audio_duration_s = get_wav_duration(wav_bytes)
            elapsed = time.perf_counter() - start_time
            if result.audio_duration_s > 0:
                result.is_success = True
                result.rtf = elapsed / result.audio_duration_s
            else:
                result.error = f"Invalid audio ({len(wav_bytes)} bytes)"

            if usage:
                result.prompt_tokens = usage.get("prompt_tokens", 0)
                result.completion_tokens = usage.get("completion_tokens", 0)

            # note (Chenyang): engine_time_s should be the time taken by
            # the engine. Current omni chat completions has no X-Engine-Time
            # header, so we use request elapsed time as engine_time_s proxy.
            # This shall largely affect the results at high concurrency,
            # since the wait time is included in the request elapsed time.

            result.engine_time_s = elapsed
            if result.completion_tokens > 0 and result.engine_time_s > 0:
                result.tok_per_s = result.completion_tokens / result.engine_time_s

            wav_path = os.path.join(save_audio_dir, f"{result.request_id}.wav")
            with open(wav_path, "wb") as f:
                f.write(wav_bytes)
            result.wav_path = wav_path

            if chunk_times:
                result.audio_ttfp_s = chunk_times[0] - start_time
                result.inter_chunk_s = [
                    chunk_times[i + 1] - chunk_times[i]
                    for i in range(len(chunk_times) - 1)
                ]
            if text_first_time_holder:
                result.text_ttft_s = text_first_time_holder[0] - start_time
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            result.error = str(exc)
        finally:
            result.latency_s = time.perf_counter() - start_time
        return result

    return send_fn


def load_warmup_samples(
    config: OmniSeedttsBenchmarkConfig, warmup_count: int
) -> list[SampleInput]:
    if config.warmup_meta is None or warmup_count <= 0:
        return []
    warmup_samples = load_seedtts_samples(
        config.warmup_meta, warmup_count, split=config.lang
    )
    if len(warmup_samples) != warmup_count:
        raise ValueError(
            f"Requested {warmup_count} warmup samples, found {len(warmup_samples)}"
        )
    return warmup_samples


def configured_talker_params(
    config: OmniSeedttsBenchmarkConfig,
) -> TalkerSamplingParams:
    return talker_sampling_params(
        talker_temperature=config.talker_temperature,
        talker_top_p=config.talker_top_p,
        talker_top_k=config.talker_top_k,
        talker_repetition_penalty=config.talker_repetition_penalty,
    )


async def run_separate_warmup(
    config: OmniSeedttsBenchmarkConfig,
    *,
    base_url: str,
    warmup_samples: list[SampleInput],
    warmup_count: int,
    send_request: SampleRequestSend,
) -> None:
    """Run a separate warmup set and abort when any request fails."""

    async def send_warmup(
        session: aiohttp.ClientSession, sample: SampleInput
    ) -> RequestResult:
        try:
            return await send_request(session, sample)
        except (
            ValueError,
            RuntimeError,
            OSError,
            aiohttp.ClientError,
            asyncio.TimeoutError,
        ) as exc:
            # note (wilsonzheng0327): write results.json before aborting.
            logger.exception(f"Warmup request {sample.sample_id} failed")
            return RequestResult(request_id=sample.sample_id, error=str(exc))

    # note (wenyao): separate inputs warm the path without caching measured samples.
    warmup_runner = BenchmarkRunner(
        RunConfig(
            max_concurrency=config.max_concurrency,
            warmup=0,
            disable_tqdm=config.disable_tqdm,
        )
    )
    warmup_outputs = await warmup_runner.run(warmup_samples, send_warmup)
    completed_count = sum(warmup_output.is_success for warmup_output in warmup_outputs)
    warmup_dir = os.path.join(config.output_dir, "warmup")
    save_json_results(
        {
            "config": _build_results_config(config, base_url=base_url),
            "completed": completed_count,
            "requested": warmup_count,
            "wall_clock_s": warmup_runner.wall_clock_s,
            "results": [asdict(warmup_output) for warmup_output in warmup_outputs],
        },
        warmup_dir,
        "results.json",
    )
    if completed_count != warmup_count:
        raise RuntimeError(
            f"Benchmark warmup completed {completed_count}/{warmup_count}"
        )


async def run_omni_seedtts_benchmark(
    config: OmniSeedttsBenchmarkConfig,
) -> dict:
    """Generate audio and measure speed. Always saves audio for WER use.

    Returns a dict with keys: summary, per_request, config.
    """
    base_url = build_base_url(config)
    api_url = f"{base_url}/v1/chat/completions"

    samples = load_seedtts_samples(config.meta, config.max_samples, split=config.lang)
    logger.info(f"Prepared {len(samples)} requests")

    warmup_count = _resolve_warmup(config)
    warmup_samples = load_warmup_samples(config, warmup_count)

    # note (wilsonzheng0327): encode references once, outside per-request latency.
    if config.voice_clone and config.reference_audio_field == "audio.ref_audio":
        reference_audio_data = preload_reference_audio(samples + warmup_samples)
    else:
        reference_audio_data = {}

    save_audio_dir = os.path.abspath(os.path.join(config.output_dir, "audio"))
    os.makedirs(save_audio_dir, exist_ok=True)

    build_send_fn = partial(
        make_send_fn,
        config.model,
        api_url,
        lang=config.lang,
        voice_clone=config.voice_clone,
        speaker=config.speaker,
        max_tokens=config.max_new_tokens,
        temperature=config.temperature,
        seed=config.seed,
        talker_params=configured_talker_params(config),
        reference_audio_data=reference_audio_data,
        stream=config.stream,
        system_prompt=config.system_prompt,
        reference_audio_field=config.reference_audio_field,
    )

    if warmup_samples:
        warmup_audio_dir = os.path.abspath(
            os.path.join(config.output_dir, "warmup", "audio")
        )
        os.makedirs(warmup_audio_dir, exist_ok=True)
        await run_separate_warmup(
            config,
            base_url=base_url,
            warmup_samples=warmup_samples,
            warmup_count=warmup_count,
            send_request=build_send_fn(save_audio_dir=warmup_audio_dir),
        )
        measured_warmup_count = 0
    else:
        measured_warmup_count = warmup_count

    runner = BenchmarkRunner(
        RunConfig(
            max_concurrency=config.max_concurrency,
            request_rate=config.request_rate,
            warmup=measured_warmup_count,
            disable_tqdm=config.disable_tqdm,
        )
    )
    outputs = await runner.run(samples, build_send_fn(save_audio_dir=save_audio_dir))
    warn_if_tail_percentile_is_thin(len(outputs))

    metrics = compute_speed_metrics(outputs, wall_clock_s=runner.wall_clock_s)
    # note (wilsonzheng0327): the unrounded wall time, which the run's throughput is computed from, as the TTS engine records it.
    metrics["wall_clock_s"] = runner.wall_clock_s
    results_config = _build_results_config(config, base_url=base_url)
    benchmark_results = build_speed_results(outputs, metrics, results_config)
    save_speed_results(outputs, metrics, results_config, config.output_dir)
    save_generated_audio_metadata(outputs, samples, config.output_dir)
    return benchmark_results


def evaluate_generated_audio(
    config: OmniSeedttsBenchmarkConfig,
) -> dict:
    """Transcribe previously saved audio with ASR and compute WER + ASR speed.

    note (Chenyang): Stop the TTS server first; the ASR server is expected on
    ``config.port``.

    Returns a dict with keys: wer_summary, asr_speed, per_sample.
    """
    wer_config = {
        "model": config.model,
        "tts_model": config.model,
        "asr_model": config.asr_model_path,
        "speaker": config.speaker,
        "voice_clone": config.voice_clone,
        "meta": config.meta,
        "max_samples": config.max_samples,
        "asr_concurrency": config.asr_concurrency,
    }
    return run_seedtts_transcribe(
        config,
        wer_config=wer_config,
        log_per_sample=True,
        asr_router_port=config.port,
    )
