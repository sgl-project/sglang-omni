# SPDX-License-Identifier: Apache-2.0
"""The omni understanding benchmarks as a Task: a multiple-choice question per request over audio, images or video, scored as accuracy over every request sent."""

from __future__ import annotations

import hashlib
import os

import aiohttp
from pydantic import JsonValue

from benchmarks.benchmarker.data import RequestResult
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.results import RepeatResult, Speed, distribution
from benchmarks.benchmarker.runner import BenchmarkRunner, RunConfig
from benchmarks.benchmarker.task import Benchmark, LoadedSamples
from benchmarks.metrics.performance import compute_speed_metrics
from benchmarks.tasks.omni_understanding import (
    OmniSample,
    check_omni_options,
    load_omni_samples,
    make_omni_send_fn,
    score_omni,
)


class OmniUnderstandingTask:
    """Ask one question per request through /v1/chat/completions and match the answer letter."""

    accepts = frozenset({"request_rate", "max_tokens", "temperature", "seed", "omni"})

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        spec = benchmark.dataset
        if (
            options.revision is not None
            or options.language is not None
            or options.cache == "cold"
            or options.profile_events
        ):
            raise ValueError(
                f"{benchmark.id} takes no --revision, --language, --cache cold or --profile-events"
            )
        elif options.split is not None and spec.loader in ("mmsu", "mmmu"):
            raise ValueError(f"{benchmark.id} has one split; it takes no --split")
        else:
            check_omni_options(spec.loader, options.omni, stream=options.stream)

    def load(
        self, benchmark: Benchmark, options: RunOptions
    ) -> LoadedSamples[OmniSample]:
        """The questions of one omni understanding set; every row is a distinct input."""
        spec = benchmark.dataset
        source = options.dataset_source or spec.source
        samples = load_omni_samples(
            spec.loader,
            source=source,
            split=options.split or spec.split,
            max_samples=options.max_samples,
            seed=options.seed,
            subset=options.subset,
            prompt=options.omni.prompt,
        )
        return LoadedSamples(
            samples=samples,
            unique_count=len({sample.sample_id for sample in samples}),
            # note (wilsonzheng0327): a directory source is MMAR audio; its questions still come from the registered repository.
            dataset_id=spec.source if os.path.isdir(source) else source,
            revision=None,
            language=None,
        )

    def input_sha256(
        self, benchmark: Benchmark, loaded: LoadedSamples[OmniSample]
    ) -> str:
        """Fingerprint the questions by id and text; their media, gigabytes of video for some sets, is not read."""
        digest = hashlib.sha256(
            f"{benchmark.dataset.fingerprint_namespace}-evaluation-input-v1\0".encode()
        )
        for sample in loaded.samples:
            for value in (sample.sample_id, sample.question):
                encoded = value.encode()
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
        return digest.hexdigest()

    async def send(
        self,
        samples: list[OmniSample],
        loaded: LoadedSamples[OmniSample],
        options: RunOptions,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        warmup: int,
        session: aiohttp.ClientSession | None,
    ) -> tuple[list[RequestResult], float]:
        # note (wilsonzheng0327): the runner opens its own connections per pass and warms up on the first samples, as the omni scripts did, so the shared session is not used.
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

    def score(
        self,
        loaded: LoadedSamples[OmniSample],
        outputs: list[RequestResult],
        wall_clock_s: float,
        *,
        benchmark: Benchmark,
        model: str,
        concurrency: int,
        repeat: int,
    ) -> tuple[RepeatResult, list[dict[str, JsonValue]]]:
        """Accuracy over every request sent, an unparseable answer counting as wrong."""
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


OMNI_UNDERSTANDING_TASK = OmniUnderstandingTask()
