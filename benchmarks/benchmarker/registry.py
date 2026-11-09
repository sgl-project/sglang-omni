# SPDX-License-Identifier: Apache-2.0
"""The registered benchmarks: each id names a dataset and the defaults it runs with."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from benchmarks.benchmarker.options import RunOptions
from benchmarks.dataset.asr_longform import (
    ASR_LONGFORM_DATASETS,
    ASR_LONGFORM_LANG,
    load_asr_longform_samples,
)
from benchmarks.dataset.prepare import (
    SEEDTTS_DATASET_ID,
    SEEDTTS_DATASET_REVISION,
    STT_BENCHMARK_DATASET_ID,
    STT_BENCHMARK_DATASET_REVISION,
)
from benchmarks.dataset.seedtts import SampleInput, load_seedtts_samples
from benchmarks.dataset.stt_benchmark import (
    FLEURS_DATASET_ID,
    FLEURS_PARQUET_REVISION,
    STT_BENCHMARK_SPLIT,
    load_stt_benchmark_samples,
)
from benchmarks.tasks.asr import ASR_LANGUAGES

LIBRISPEECH_DATASET_ID = "openslr/librispeech_asr"
LIBRISPEECH_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"

AsrLoader = Literal["seedtts", "stt", "longform"]


@dataclass(frozen=True, kw_only=True)
class DatasetSpec:
    loader: AsrLoader
    # note (wilsonzheng0327): a repository id, or for long-form the registered dataset name.
    source: str
    revision: str | None
    subset: str | None = None
    split: str | None = None
    language: str | None = None
    # note (wilsonzheng0327): the rows of the pinned revision; None when a run picks the subset.
    expected_sample_count: int | None = None
    fingerprint_namespace: str


@dataclass(frozen=True, kw_only=True)
class Benchmark:
    id: str
    family: Literal["asr"]
    dataset: DatasetSpec
    concurrency: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    repeats: int = 3
    warmup: int = 0


@dataclass(kw_only=True)
class LoadedSamples:
    samples: list[SampleInput]
    unique_count: int
    dataset_id: str
    revision: str | None
    language: str
    # note (wilsonzheng0327): one input outside the measured set, for warming a cold server up.
    extra_sample: SampleInput | None


def stt_benchmark(
    name: str,
    *,
    source: str,
    revision: str,
    subset: str | None = None,
    split: str = STT_BENCHMARK_SPLIT,
    language: str | None = "en",
    expected_sample_count: int | None,
) -> Benchmark:
    return Benchmark(
        id=f"asr/{name}",
        family="asr",
        dataset=DatasetSpec(
            loader="stt",
            source=source,
            revision=revision,
            subset=subset,
            split=split,
            language=language,
            expected_sample_count=expected_sample_count,
            fingerprint_namespace="stt-benchmark",
        ),
    )


BENCHMARKS: dict[str, Benchmark] = {
    benchmark.id: benchmark
    for benchmark in (
        *(
            Benchmark(
                id=f"asr/seedtts-{language}",
                family="asr",
                dataset=DatasetSpec(
                    loader="seedtts",
                    source=SEEDTTS_DATASET_ID,
                    revision=SEEDTTS_DATASET_REVISION,
                    split=language,
                    language=language,
                    expected_sample_count=expected_sample_count,
                    fingerprint_namespace="seedtts",
                ),
            )
            for language, expected_sample_count in (("en", 1088), ("zh", 2020))
        ),
        stt_benchmark(
            "pipecat-stt",
            source=STT_BENCHMARK_DATASET_ID,
            revision=STT_BENCHMARK_DATASET_REVISION,
            expected_sample_count=1000,
        ),
        stt_benchmark(
            "librispeech-clean",
            source=LIBRISPEECH_DATASET_ID,
            revision=LIBRISPEECH_DATASET_REVISION,
            subset="clean",
            split="test",
            expected_sample_count=2620,
        ),
        stt_benchmark(
            "librispeech-other",
            source=LIBRISPEECH_DATASET_ID,
            revision=LIBRISPEECH_DATASET_REVISION,
            subset="other",
            split="test",
            expected_sample_count=2939,
        ),
        # note (wilsonzheng0327): FLEURS has one folder per language, so a run names both, e.g. --subset ja_jp --language ja.
        stt_benchmark(
            "fleurs",
            source=FLEURS_DATASET_ID,
            revision=FLEURS_PARQUET_REVISION,
            split="test",
            language=None,
            expected_sample_count=None,
        ),
        *(
            Benchmark(
                id=f"asr/{name}",
                family="asr",
                dataset=DatasetSpec(
                    loader="longform",
                    source=name,
                    revision=config.revision,
                    split=config.split,
                    language=ASR_LONGFORM_LANG,
                    expected_sample_count=config.expected_sample_count,
                    fingerprint_namespace=f"asr-longform-{name}",
                ),
            )
            for name, config in ASR_LONGFORM_DATASETS.items()
        ),
    )
}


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


def load_samples(benchmark: Benchmark, options: RunOptions) -> LoadedSamples:
    """Load the samples a run measures, as the options select them."""
    spec = benchmark.dataset
    source = options.dataset_source or spec.source
    language = options.language or spec.language
    if language is None:
        raise ValueError(f"{benchmark.id} needs --language")
    elif language not in ASR_LANGUAGES:
        raise ValueError(f"--language must be one of {ASR_LANGUAGES}, got {language!r}")
    else:
        pass
    unique = options.inputs == "unique"
    dataset_id = source
    # note (wilsonzheng0327): a cold run warms up on the row after the measured ones.
    needs_extra = options.cache == "cold" and options.max_samples is not None
    limit = options.max_samples + 1 if needs_extra else options.max_samples

    if spec.loader == "seedtts":
        is_local = os.path.isfile(source) or source.endswith(".lst")
        if is_local:
            revision = None
        elif options.revision is not None:
            revision = options.revision
        elif source == spec.source:
            revision = spec.revision
        else:
            revision = None
        split = options.split or spec.split or language
        selected = load_seedtts_samples(
            source,
            max_samples=limit,
            split=split,
            revision=revision,
            unique_audio=unique,
        )
    elif spec.loader == "stt":
        if options.revision is not None:
            revision = options.revision
        elif source == spec.source:
            revision = spec.revision
        else:
            revision = None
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
    if needs_extra and len(selected) > options.max_samples:
        samples, extra_sample = (
            selected[: options.max_samples],
            selected[options.max_samples],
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
