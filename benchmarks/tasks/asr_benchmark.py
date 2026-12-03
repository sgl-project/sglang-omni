# SPDX-License-Identifier: Apache-2.0
"""The single-speaker ASR benchmarks as a Task: which rows a run selects, the transcription request, and WER or CER scoring."""

from __future__ import annotations

import hashlib
import os
from urllib.parse import urlsplit

import aiohttp
from pydantic import JsonValue

from benchmarks.benchmarker.data import FinishReason, RequestResult
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.results import RepeatResult, Speed, distribution
from benchmarks.benchmarker.task import Benchmark, DatasetSpec, LoadedSamples
from benchmarks.dataset.asr_longform import (
    ASR_LONGFORM_DATASETS,
    load_asr_longform_samples,
)
from benchmarks.dataset.seedtts import SampleInput, load_seedtts_samples
from benchmarks.dataset.stt_benchmark import (
    STT_BENCHMARK_SPLIT,
    load_stt_benchmark_samples,
)
from benchmarks.tasks.asr import (
    ASR_LANGUAGES,
    CHARACTER_ERROR_LANGUAGES,
    QWEN3_ASR_REQUEST_TIMEOUT_S,
    build_asr_eval_results,
    run_asr_transcription,
)


def first_row_per_audio(samples: list[SampleInput]) -> list[SampleInput]:
    first_rows: dict[str, SampleInput] = {}
    for sample in samples:
        first_rows.setdefault(sample.ref_audio, sample)
    return list(first_rows.values())


def check_sample_count(
    benchmark: Benchmark, options: RunOptions, *, revision: str | None, row_count: int
) -> None:
    """Refuse a full load of the pinned dataset that is not the size the registry records.

    Scored against sent cannot catch it: a dataset that loads short still scores every request it sends.
    """
    spec = benchmark.dataset
    is_pinned_dataset = (
        options.dataset_source in (None, spec.source)
        and revision == spec.revision
        and options.subset in (None, spec.subset)
        and options.split in (None, spec.split)
    )
    if spec.expected_sample_count is None or not is_pinned_dataset:
        pass
    elif row_count != spec.expected_sample_count:
        raise ValueError(
            f"{benchmark.id} expects {spec.expected_sample_count} rows at revision {spec.revision}, loaded {row_count}"
        )
    else:
        pass


def selected_revision(spec: DatasetSpec, options: RunOptions) -> str | None:
    """The revision a run loads: the one it names, else the pin when the source is the registered one, else none."""
    if options.revision is not None:
        return options.revision
    elif options.dataset_source in (None, spec.source):
        return spec.revision
    else:
        return None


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


class AsrTask:
    """Transcribe one clip per request through /v1/audio/transcriptions and score the corpus error rate."""

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        language = options.language or benchmark.dataset.language
        if options.request_rate is not None or options.max_tokens is not None:
            raise ValueError(
                f"{benchmark.id} takes no --request-rate or --max-tokens yet; the transcribe-diarize benchmarks do"
            )
        elif language is None:
            raise ValueError(f"{benchmark.id} needs --language")
        elif language not in ASR_LANGUAGES:
            raise ValueError(
                f"--language must be one of {ASR_LANGUAGES}, got {language!r}"
            )
        else:
            pass

    def load(
        self, benchmark: Benchmark, options: RunOptions
    ) -> LoadedSamples[SampleInput]:
        spec = benchmark.dataset
        source = options.dataset_source or spec.source
        language = options.language or spec.language
        unique = options.inputs == "unique"
        dataset_id = source
        # note (wilsonzheng0327): a cold run warms up on the first later row whose clip the timed pass never sends, so it loads every row to find one.
        needs_extra = options.cache == "cold" and options.max_samples is not None
        limit = None if needs_extra else options.max_samples

        if spec.loader == "seedtts":
            is_local = os.path.isfile(source) or source.endswith(".lst")
            revision = None if is_local else selected_revision(spec, options)
            split = options.split or spec.split or language
            selected = load_seedtts_samples(
                source,
                max_samples=limit,
                split=split,
                revision=revision,
                unique_audio=unique,
            )
        elif spec.loader == "stt":
            revision = selected_revision(spec, options)
            selected = load_stt_benchmark_samples(
                source,
                max_samples=None if unique else limit,
                config_name=options.subset or spec.subset,
                split=options.split or spec.split or STT_BENCHMARK_SPLIT,
                revision=revision,
            )
        else:
            if options.dataset_source is not None:
                raise ValueError(f"{benchmark.id} takes no --dataset-source")
            else:
                pass
            revision = options.revision or spec.revision
            dataset_id = ASR_LONGFORM_DATASETS[source].repo_id
            selected = load_asr_longform_samples(
                source, max_samples=None if unique else limit, revision=revision
            )
        # note (wilsonzheng0327): the SeedTTS loader drops repeated audio itself, so its row count is unknown under unique.
        is_every_row = options.max_samples is None and not (
            unique and spec.loader == "seedtts"
        )
        if is_every_row:
            check_sample_count(
                benchmark, options, revision=revision, row_count=len(selected)
            )
        else:
            pass
        if unique and spec.loader != "seedtts":
            selected = first_row_per_audio(selected)[:limit]
        else:
            pass
        if needs_extra:
            samples = selected[: options.max_samples]
            measured_audio = {sample.ref_audio for sample in samples}
            extra_sample = next(
                (
                    sample
                    for sample in selected[options.max_samples :]
                    if sample.ref_audio not in measured_audio
                ),
                None,
            )
        else:
            samples, extra_sample = selected, None
        return LoadedSamples(
            samples=samples,
            unique_count=len({sample.ref_audio for sample in samples}),
            dataset_id=dataset_id,
            revision=revision,
            language=language,
            extra_sample=extra_sample,
        )

    def input_sha256(
        self, benchmark: Benchmark, loaded: LoadedSamples[SampleInput]
    ) -> str:
        """Fingerprint the exact evaluation input: ids, texts, and audio bytes."""
        digest = hashlib.sha256(
            f"{benchmark.dataset.fingerprint_namespace}-evaluation-input-v1\0".encode()
        )
        for sample in loaded.samples:
            for value in (sample.sample_id, sample.ref_text, sample.target_text):
                encoded = value.encode()
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
            with open(sample.ref_audio, "rb") as audio:
                size = os.fstat(audio.fileno()).st_size
                digest.update(size.to_bytes(8, "big"))
                while chunk := audio.read(1024 * 1024):
                    digest.update(chunk)
        return digest.hexdigest()

    async def send(
        self,
        samples: list[SampleInput],
        loaded: LoadedSamples[SampleInput],
        options: RunOptions,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        warmup: int,
        session: aiohttp.ClientSession | None,
    ) -> tuple[list[RequestResult], float]:
        address = urlsplit(options.base_url)
        return await run_asr_transcription(
            samples,
            host=address.hostname,
            port=address.port,
            model_path=model,
            lang=loaded.language,
            concurrency=concurrency,
            warmup=warmup,
            request_timeout_s=options.timeout_s or QWEN3_ASR_REQUEST_TIMEOUT_S,
            disable_tqdm=not options.progress,
            stream=options.stream,
            fallback_percentage=options.asr.fallback_percentage,
            session=session,
        )

    def score(
        self,
        loaded: LoadedSamples[SampleInput],
        outputs: list[RequestResult],
        wall_clock_s: float,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        repeat: int,
    ) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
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
            # note (wilsonzheng0327): the WER summary counts every unscored row as skipped, and the failed ones already have their own count.
            skipped=summary["skipped"] - speed["failed_requests"],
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
            # note (wilsonzheng0327): the first key is the benchmark's primary metric, which the printed table shows.
            accuracy={
                error_rate: summary["corpus_wer"] if is_scored else None,
                "per_sample_max": summary["wer_per_sample_max"] if is_scored else None,
            },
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
                        output.finish_reason
                        if output is not None
                        else FinishReason.UNKNOWN
                    ).value,
                }
            )
        return result, records


ASR_TASK = AsrTask()
