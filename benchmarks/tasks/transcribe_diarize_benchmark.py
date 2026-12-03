# SPDX-License-Identifier: Apache-2.0
"""The transcribe-diarize benchmarks as a Task: one clip per row, sent with the benchmark's token budget and timeout, scored for CER, cpCER and speaker-timestamp DER."""

from __future__ import annotations

import hashlib
import os

import aiohttp
from pydantic import JsonValue

from benchmarks.benchmarker.data import FinishReason, RequestResult
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.results import RepeatResult, Speed, distribution
from benchmarks.benchmarker.task import Benchmark, LoadedSamples
from benchmarks.tasks.transcribe_diarize import (
    Movies800Sample,
    build_evaluation_payload,
    load_movies800_samples,
    run_eval,
)


class TranscribeDiarizeTask:
    """Transcribe a multi-speaker clip per request and score who said what, and when."""

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        if options.subset is not None or options.revision is not None:
            raise ValueError(f"{benchmark.id} takes no --subset or --revision")
        elif options.inputs is not None or options.asr.fallback_percentage:
            raise ValueError(
                f"{benchmark.id} takes no --inputs or --fallback-percentage: every row is its own clip, and its request has no fallback"
            )
        else:
            pass

    def load(
        self, benchmark: Benchmark, options: RunOptions
    ) -> LoadedSamples[Movies800Sample]:
        """One clip per row, each with its speaker-and-timestamp reference; every row is a distinct input."""
        spec = benchmark.dataset
        source = options.dataset_source or spec.source
        split = options.split or spec.split
        needs_extra = options.cache == "cold" and options.max_samples is not None
        limit = options.max_samples + 1 if needs_extra else options.max_samples
        is_full_pinned_load = (
            options.max_samples is None
            and source == spec.source
            and split == spec.split
        )
        selected = load_movies800_samples(
            repo_id=source,
            split=split,
            audio_column="audio",
            expected_column="transcription",
            max_samples=limit,
            expected_sample_count=(
                spec.expected_sample_count if is_full_pinned_load else None
            ),
        )
        if needs_extra and len(selected) > options.max_samples:
            samples, extra_sample = (
                selected[: options.max_samples],
                selected[options.max_samples],
            )
        else:
            samples, extra_sample = selected, None
        return LoadedSamples(
            samples=samples,
            unique_count=len({sample.audio_path for sample in samples}),
            dataset_id=source,
            revision=None,
            language=options.language,
            extra_sample=extra_sample,
        )

    def input_sha256(
        self, benchmark: Benchmark, loaded: LoadedSamples[Movies800Sample]
    ) -> str:
        """Fingerprint the exact evaluation input: ids, references, and audio bytes."""
        digest = hashlib.sha256(
            f"{benchmark.dataset.fingerprint_namespace}-evaluation-input-v1\0".encode()
        )
        for sample in loaded.samples:
            for value in (sample.sample_id, sample.expected_text):
                encoded = value.encode()
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
            with open(sample.audio_path, "rb") as audio:
                size = os.fstat(audio.fileno()).st_size
                digest.update(size.to_bytes(8, "big"))
                while chunk := audio.read(1024 * 1024):
                    digest.update(chunk)
        return digest.hexdigest()

    async def send(
        self,
        samples: list[Movies800Sample],
        loaded: LoadedSamples[Movies800Sample],
        options: RunOptions,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        warmup: int,
        session: aiohttp.ClientSession | None,
    ) -> tuple[list[RequestResult], float]:
        # note (wilsonzheng0327): this client opens its own connections per pass, as its script did, so the shared session is not used.
        return await run_eval(
            samples,
            base_url=options.base_url,
            model_path=model,
            language=loaded.language,
            concurrency=concurrency,
            warmup=warmup,
            request_rate=options.request_rate or float("inf"),
            disable_tqdm=not options.progress,
            request_timeout_s=options.timeout_s or benchmark.timeout_s,
            max_new_tokens=options.max_tokens or benchmark.max_tokens,
            stream=options.stream,
        )

    def score(
        self,
        loaded: LoadedSamples[Movies800Sample],
        outputs: list[RequestResult],
        wall_clock_s: float,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        repeat: int,
    ) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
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
                    speed["completed_requests"] / wall_clock_s
                    if wall_clock_s > 0
                    else 0.0
                ),
                latency_s=distribution(speed, "latency", has_values=is_transcribed),
                first_output_s=distribution(speed, "text_ttft"),
                inter_chunk_s=distribution(speed, "inter_chunk"),
                rtf=distribution(
                    speed, "rtf", has_values=speed.get("rtf_p95") is not None
                ),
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
                        output.finish_reason
                        if output is not None
                        else FinishReason.UNKNOWN
                    ).value,
                }
            )
        return result, records


TRANSCRIBE_DIARIZE_TASK = TranscribeDiarizeTask()
