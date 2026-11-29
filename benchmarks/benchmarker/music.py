# SPDX-License-Identifier: Apache-2.0
"""HTTP measurements and sample-parity checks for music generation benchmarks."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import statistics
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.metrics.playback_continuity import compute_max_playback_underrun_s
from benchmarks.tts_serving.audio_validation import validate_pcm_chunk

logger = logging.getLogger(__name__)
WAV_HEADER_BYTES = 44
PCM_SAMPLE_BYTES = 2
MAX_RESPONSE_BYTES = 256 * 1024**2


class MusicCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    payload: dict[str, object]
    audio_format: Literal["wav", "pcm"] = "wav"
    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(ge=1, le=2)
    exact_duration_seconds: float | None = Field(default=None, gt=0)
    max_duration_seconds: float | None = Field(default=None, gt=0)
    parity_group: str | None = None
    expected_status: int = 200
    cancel_after_first_audio: bool = False


class MusicPhase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    cases: list[str] = Field(min_length=1)
    concurrency: int = Field(ge=1)
    repeats: int = Field(default=3, ge=1)
    warmup: int = Field(default=1, ge=0)


class MusicPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cases: list[MusicCase] = Field(min_length=1)
    phases: list[MusicPhase] = Field(min_length=1)


@dataclass(kw_only=True)
class AudioStats:
    pcm_sha256: str
    frames: int
    duration_seconds: float
    peak_amplitude: float
    rms_amplitude: float


@dataclass(kw_only=True)
class MusicResult:
    phase: str
    repeat: int
    case: str
    status: int = 0
    succeeded: bool = False
    cancelled: bool = False
    latency_seconds: float = 0.0
    round_elapsed_seconds: float = 0.0
    first_audio_seconds: float | None = None
    response_bytes: int = 0
    response_sha256: str | None = None
    audio: AudioStats | None = None
    chunk_arrival_seconds: list[float] = field(default_factory=list)
    chunk_audio_bytes: list[int] = field(default_factory=list)
    max_playback_underrun_seconds: float | None = None
    error: str | None = None


@dataclass(kw_only=True)
class MusicTransfer:
    result: MusicResult
    body: bytearray


@dataclass(kw_only=True)
class PhaseSummary:
    phase: str
    requests: int
    latency_p50_seconds: float
    latency_p95_seconds: float
    first_audio_p50_seconds: float
    generated_audio_seconds_per_second: float


@dataclass(kw_only=True)
class ParitySummary:
    cases: list[str]
    observations: int
    pcm_sha256: list[str]
    passed: bool


@dataclass(kw_only=True)
class MusicSummary:
    passed: bool
    phases: list[PhaseSummary]
    parity: dict[str, ParitySummary]


def audio_stats(body: bytes, case: MusicCase) -> AudioStats:
    """Validate PCM geometry and hash the heard samples, excluding WAV size fields."""
    if case.audio_format == "wav":
        with wave.open(io.BytesIO(body), "rb") as waveform:
            if (
                waveform.getframerate(),
                waveform.getnchannels(),
                waveform.getsampwidth(),
            ) != (case.sample_rate_hz, case.channels, PCM_SAMPLE_BYTES):
                raise ValueError(
                    "WAV sample rate, channels or sample width differs from the case"
                )
            else:
                pcm = waveform.readframes(
                    len(body) // (case.channels * PCM_SAMPLE_BYTES)
                )
    else:
        pcm = body
        validation = validate_pcm_chunk(pcm, sample_rate=case.sample_rate_hz)
        if not validation.ok:
            raise ValueError(validation.error)
        else:
            pass
    frame_bytes = case.channels * PCM_SAMPLE_BYTES
    if not pcm or len(pcm) % frame_bytes:
        raise ValueError("Empty or incomplete PCM frames")
    else:
        frames = len(pcm) // frame_bytes
    if case.exact_duration_seconds is not None and frames != int(
        case.exact_duration_seconds * case.sample_rate_hz
    ):
        raise ValueError(
            f"Expected {case.exact_duration_seconds}s, received {frames} frames"
        )
    elif (
        case.max_duration_seconds is not None
        and frames / case.sample_rate_hz > case.max_duration_seconds + 0.1
    ):
        raise ValueError("Audio exceeds the requested duration cap")
    else:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    if not np.any(samples):
        raise ValueError("Audio contains only silence")
    else:
        return AudioStats(
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            frames=frames,
            duration_seconds=frames / case.sample_rate_hz,
            peak_amplitude=float(np.abs(samples).max()),
            rms_amplitude=float(np.sqrt(np.mean(samples**2))),
        )


def run_request(
    client: httpx.Client, base_url: str, case: MusicCase, phase: str, repeat: int
) -> MusicTransfer:
    result = MusicResult(phase=phase, repeat=repeat, case=case.name)
    body = bytearray()
    header_remaining_bytes = WAV_HEADER_BYTES if case.audio_format == "wav" else 0
    started_seconds = time.perf_counter()
    try:
        with client.stream(
            "POST", f"{base_url}/v1/audio/speech", json=case.payload
        ) as response:
            result.status = response.status_code
            if result.status != 200:
                response.read()
                if result.status != case.expected_status:
                    raise ValueError(f"HTTP {result.status}: {response.text[:1000]}")
                else:
                    result.succeeded = True
            else:
                for chunk in response.iter_raw():
                    arrival_seconds = time.perf_counter() - started_seconds
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise ValueError("Response exceeded the benchmark byte limit")
                    else:
                        skipped_bytes = min(header_remaining_bytes, len(chunk))
                        header_remaining_bytes -= skipped_bytes
                    audio_bytes = len(chunk) - skipped_bytes
                    if audio_bytes:
                        result.chunk_arrival_seconds.append(arrival_seconds)
                        result.chunk_audio_bytes.append(audio_bytes)
                        if result.first_audio_seconds is None:
                            result.first_audio_seconds = arrival_seconds
                        else:
                            pass
                    else:
                        pass
                    if (
                        case.cancel_after_first_audio
                        and result.first_audio_seconds is not None
                    ):
                        result.cancelled = True
                        break
                    else:
                        pass
                if case.expected_status != 200:
                    raise ValueError(
                        f"Expected HTTP {case.expected_status}, received 200"
                    )
                elif result.cancelled:
                    result.succeeded = True
                else:
                    result.succeeded = True
    except (httpx.HTTPError, ValueError) as error:
        result.error = f"{type(error).__name__}: {error}"
    finally:
        result.latency_seconds = time.perf_counter() - started_seconds
        result.response_bytes = len(body)
    return MusicTransfer(result=result, body=body)


def validate_response(transfer: MusicTransfer, case: MusicCase) -> MusicResult:
    """Check samples after the measured request round has finished."""
    result = transfer.result
    result.response_sha256 = hashlib.sha256(transfer.body).hexdigest()
    if result.succeeded and result.status == 200 and not result.cancelled:
        try:
            result.audio = audio_stats(bytes(transfer.body), case)
        except (ValueError, wave.Error) as error:
            result.succeeded = False
            result.error = f"{type(error).__name__}: {error}"
    else:
        pass
    chunk_durations_seconds = [
        size / (case.sample_rate_hz * case.channels * PCM_SAMPLE_BYTES)
        for size in result.chunk_audio_bytes
    ]
    result.max_playback_underrun_seconds = compute_max_playback_underrun_s(
        result.chunk_arrival_seconds, chunk_durations_seconds
    )
    return result


def run_phase(
    client: httpx.Client,
    base_url: str,
    phase: MusicPhase,
    cases: dict[str, MusicCase],
    output_dir: Path,
) -> list[MusicResult]:
    for warmup_index in range(phase.warmup):
        warmup_case = cases[phase.cases[0]]
        warmup = validate_response(
            run_request(client, base_url, warmup_case, phase.name, -warmup_index - 1),
            warmup_case,
        )
        with (output_dir / "warmup.jsonl").open("a", encoding="utf-8") as artifact:
            artifact.write(json.dumps(asdict(warmup), allow_nan=False) + "\n")
        if not warmup.succeeded:
            raise RuntimeError(f"Warmup failed: {warmup.error}")
        else:
            pass
    results: list[MusicResult] = []
    for repeat in range(phase.repeats):
        started_seconds = time.perf_counter()
        with ThreadPoolExecutor(max_workers=phase.concurrency) as pool:
            pending = [
                pool.submit(
                    run_request, client, base_url, cases[name], phase.name, repeat
                )
                for name in phase.cases
            ]
            transfers = [future.result() for future in pending]
        elapsed_seconds = time.perf_counter() - started_seconds
        batch_results = [
            validate_response(transfer, cases[transfer.result.case])
            for transfer in transfers
        ]
        for result in batch_results:
            result.round_elapsed_seconds = elapsed_seconds
        results.extend(batch_results)
        with (output_dir / "requests.jsonl").open("a", encoding="utf-8") as artifact:
            for result in batch_results:
                artifact.write(json.dumps(asdict(result), allow_nan=False) + "\n")
        logger.info(
            f"{phase.name} repeat {repeat + 1}/{phase.repeats}: {sum(result.succeeded for result in batch_results)}/{len(batch_results)} succeeded in {elapsed_seconds:.3f}s"
        )
    return results


def summarize(results: list[MusicResult], cases: dict[str, MusicCase]) -> MusicSummary:
    parity: dict[str, ParitySummary] = {}
    for case in cases.values():
        if case.parity_group is None:
            continue
        else:
            matching = [
                result
                for result in results
                if cases[result.case].parity_group == case.parity_group
                and result.audio is not None
            ]
        expected_cases = {
            candidate.name
            for candidate in cases.values()
            if candidate.parity_group == case.parity_group
        }
        observed_cases = {result.case for result in matching}
        digests = sorted(
            {result.audio.pcm_sha256 for result in matching if result.audio is not None}
        )
        parity[case.parity_group] = ParitySummary(
            cases=sorted(observed_cases),
            observations=len(matching),
            pcm_sha256=digests,
            passed=expected_cases == observed_cases and len(digests) == 1,
        )
    phase_summaries: list[PhaseSummary] = []
    for phase_name in dict.fromkeys(result.phase for result in results):
        measured = [
            result
            for result in results
            if result.phase == phase_name and result.audio is not None
        ]
        if not measured:
            continue
        else:
            latencies = [result.latency_seconds for result in measured]
        round_rates = [
            sum(
                result.audio.duration_seconds
                for result in measured
                if result.repeat == repeat and result.audio is not None
            )
            / next(
                result.round_elapsed_seconds
                for result in measured
                if result.repeat == repeat
            )
            for repeat in dict.fromkeys(result.repeat for result in measured)
        ]
        phase_summaries.append(
            PhaseSummary(
                phase=phase_name,
                requests=len(measured),
                latency_p50_seconds=statistics.median(latencies),
                latency_p95_seconds=sorted(latencies)[
                    max(0, math.ceil(len(latencies) * 0.95) - 1)
                ],
                first_audio_p50_seconds=statistics.median(
                    result.first_audio_seconds
                    for result in measured
                    if result.first_audio_seconds is not None
                ),
                generated_audio_seconds_per_second=statistics.median(round_rates),
            )
        )
    return MusicSummary(
        passed=bool(results)
        and all(result.succeeded for result in results)
        and all(group.passed for group in parity.values()),
        phases=phase_summaries,
        parity=parity,
    )
