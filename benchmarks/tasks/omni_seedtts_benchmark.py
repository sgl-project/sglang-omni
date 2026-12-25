# SPDX-License-Identifier: Apache-2.0
"""The omni talker's SeedTTS benchmarks as a task: the rows and passes of the TTS benchmarks, spoken through /v1/chat/completions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from pydantic import JsonValue

from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.task import Benchmark, LoadedSamples
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.metrics.mixture import MixtureLoad
from benchmarks.tasks.omni_seedtts import (
    OmniSeedttsBenchmarkConfig,
    evaluate_generated_audio,
    run_omni_seedtts_benchmark,
)
from benchmarks.tasks.tts_benchmark import TtsSeedttsTask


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


class OmniSeedttsTask(TtsSeedttsTask):
    """Generate one clip per request through the talker and save it. A load is a concurrency: the talker has no mixture, soak, uncapped load or model profile."""

    accepts = frozenset({"request_rate", "max_tokens", "temperature", "seed", "talker"})

    def check(self, benchmark: Benchmark, options: RunOptions) -> None:
        if options.monitor or 0 in (options.concurrency or []):
            raise ValueError(f"{benchmark.id} takes no --monitor or --concurrency 0")
        else:
            super().check(benchmark, options)

    def points(
        self, benchmark: Benchmark, options: RunOptions, *, model: str
    ) -> list[tuple[int, str, MixtureLoad | None]]:
        return [
            (level, f"c{level}", None)
            for level in options.concurrency or benchmark.concurrency
        ]

    def planned(
        self,
        benchmark: Benchmark,
        options: RunOptions,
        *,
        model: str,
        concurrencies: list[int],
    ) -> dict[str, JsonValue]:
        """Nothing beyond the benchmark's own defaults, which run() records."""
        return {}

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
        # note (wilsonzheng0327): the talker engine loads the rows itself, so it can also load the separate warmup set.
        return await run_omni_seedtts_benchmark(
            talker_config(
                benchmark,
                options,
                model=model,
                concurrency=concurrency,
                output_dir=output_dir,
            )
        )

    def scoring_config(
        self,
        benchmark: Benchmark,
        directory: Path,
        *,
        max_samples: int | None,
        asr_model: str,
        asr_concurrency: int,
        asr_resample_to_16_khz: bool = False,
        device: str,
        similarity_checkpoint: str | None,
    ) -> OmniSeedttsBenchmarkConfig:
        saved = json.loads((directory / "speed_results.json").read_text())["config"]
        fields = OmniSeedttsBenchmarkConfig.__dataclass_fields__
        return OmniSeedttsBenchmarkConfig(
            **{
                name: value
                for name, value in saved.items()
                if name in fields and name not in ("max_samples", "lang", "warmup")
            },
            lang=benchmark.dataset.language,
            output_dir=str(directory),
            max_samples=max_samples,
            asr_model_path=asr_model,
            asr_concurrency=asr_concurrency,
            asr_resample_to_16_khz=asr_resample_to_16_khz,
            device=device,
            similarity_checkpoint=similarity_checkpoint,
        )

    def transcribe(
        self, config: OmniSeedttsBenchmarkConfig, *, port: int
    ) -> dict[str, JsonValue]:
        # note (wilsonzheng0327): the talker's transcription reads the ASR port from its config.
        return evaluate_generated_audio(replace(config, port=port))["wer_summary"]


OMNI_SEEDTTS_TASK = OmniSeedttsTask()
