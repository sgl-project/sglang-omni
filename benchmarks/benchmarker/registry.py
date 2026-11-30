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
    DATASETS,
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
from benchmarks.tasks.audio_understanding import DEFAULT_PROMPT as MMSU_PROMPT
from benchmarks.tasks.omni_understanding import (
    OmniLoader,
    OmniSample,
    check_omni_options,
    load_omni_samples,
)
from benchmarks.tasks.transcribe_diarize import (
    AISHELL4_REPO_ID,
    GOOGLETIME_REPO_ID,
    LONG_AUDIO_MAX_NEW_TOKENS,
    MOVIES800_REPO_ID,
    REQUEST_TIMEOUT_S,
    Movies800Sample,
    load_movies800_samples,
)
from benchmarks.tasks.tts_seedtts import DEFAULT_TTS_BENCHMARK_CONCURRENCY

LIBRISPEECH_DATASET_ID = "openslr/librispeech_asr"
LIBRISPEECH_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"

AsrLoader = Literal["seedtts", "stt", "longform", "transcribe_diarize"]
# note (wilsonzheng0327): SeedTTS as text to speak with a reference clip, loaded by the TTS engine itself.
TtsLoader = Literal["seedtts_speech"]
# note (wilsonzheng0327): the benchmarks that generate speech: run saves audio and score rates it.
SPEECH_FAMILIES = ("tts", "talker")
TALKER_MAX_TOKENS = 256
TALKER_TEMPERATURE = 0.7
TRANSCRIBE_DIARIZE_SPLIT = "validation"
OMNI_TIMEOUT_S = 300
MMAU_MMAR_PROMPT = (
    "Listen to the audio and answer the multiple-choice question. "
    "Reply with only the option letter."
)


@dataclass(frozen=True, kw_only=True)
class DatasetSpec:
    loader: AsrLoader | OmniLoader | TtsLoader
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
    family: Literal["asr", "omni", "tts", "talker"]
    dataset: DatasetSpec
    concurrency: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    repeats: int = 3
    # note (wilsonzheng0327): None warms up with as many requests as the load's concurrency.
    warmup: int | None = 0
    # note (wilsonzheng0327): the token budget and timeout a benchmark sends when the run names none; None leaves them to the server and the family.
    max_tokens: int | None = None
    timeout_s: int | None = None
    temperature: float | None = None
    prompt: str | None = None
    # note (wilsonzheng0327): whether a run samples GPU memory unless told otherwise; each family keeps what its scripts did.
    monitor: bool = True


@dataclass(kw_only=True)
class LoadedSamples:
    samples: list[SampleInput] | list[Movies800Sample] | list[OmniSample]
    unique_count: int
    dataset_id: str
    revision: str | None
    # note (wilsonzheng0327): None sends no language, which only the transcribe-diarize benchmarks allow.
    language: str | None
    # note (wilsonzheng0327): one input outside the measured set, for warming a cold server up.
    extra_sample: SampleInput | Movies800Sample | None = None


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
        # note (wilsonzheng0327): the MOSS-Transcribe-Diarize sets are private and unpinned; a full load is still checked against its row count.
        *(
            Benchmark(
                id=f"asr/{name}",
                family="asr",
                dataset=DatasetSpec(
                    loader="transcribe_diarize",
                    source=source,
                    revision=None,
                    split=TRANSCRIBE_DIARIZE_SPLIT,
                    expected_sample_count=expected_sample_count,
                    fingerprint_namespace=f"transcribe-diarize-{name}",
                ),
                concurrency=(16,),
                repeats=1,
                max_tokens=max_tokens,
                timeout_s=REQUEST_TIMEOUT_S,
            )
            for name, source, expected_sample_count, max_tokens in (
                ("movies800times", MOVIES800_REPO_ID, 800, None),
                ("aishell4-long", AISHELL4_REPO_ID, 20, LONG_AUDIO_MAX_NEW_TOKENS),
                ("googletime", GOOGLETIME_REPO_ID, 25, LONG_AUDIO_MAX_NEW_TOKENS),
            )
        ),
        # note (wilsonzheng0327): one pass generates and saves audio; `score` rates it afterwards. The rows are the SeedTTS set the ASR benchmarks transcribe, unpinned here as the script left it.
        *(
            Benchmark(
                id=f"tts/seedtts-{language}",
                family="tts",
                dataset=DatasetSpec(
                    loader="seedtts_speech",
                    source=SEEDTTS_DATASET_ID,
                    revision=None,
                    split=language,
                    language=language,
                    fingerprint_namespace="tts-seedtts",
                ),
                concurrency=(DEFAULT_TTS_BENCHMARK_CONCURRENCY,),
                repeats=1,
                warmup=None,
                monitor=False,
            )
            for language in ("en", "zh")
        ),
        # note (wilsonzheng0327): the same rows spoken by an omni model's talker through chat completions.
        *(
            Benchmark(
                id=f"omni/seedtts-{language}",
                family="talker",
                dataset=DatasetSpec(
                    loader="seedtts_speech",
                    source=SEEDTTS_DATASET_ID,
                    revision=None,
                    split=language,
                    language=language,
                    fingerprint_namespace="omni-seedtts",
                ),
                concurrency=(DEFAULT_TTS_BENCHMARK_CONCURRENCY,),
                repeats=1,
                warmup=None,
                max_tokens=TALKER_MAX_TOKENS,
                temperature=TALKER_TEMPERATURE,
                monitor=False,
            )
            for language in ("en", "zh")
        ),
        # note (wilsonzheng0327): the omni understanding sets keep their scripts' defaults and are unpinned, as they were.
        *(
            Benchmark(
                id=f"omni/{name}",
                family="omni",
                dataset=DatasetSpec(
                    loader=loader,
                    source=DATASETS[name].partition(":")[0],
                    revision=None,
                    split=split,
                    fingerprint_namespace=f"omni-{name}",
                ),
                concurrency=(concurrency,),
                repeats=1,
                warmup=None,
                max_tokens=max_tokens,
                timeout_s=OMNI_TIMEOUT_S,
                temperature=0.0,
                prompt=prompt,
                monitor=False,
            )
            for name, loader, split, concurrency, max_tokens, prompt in (
                ("mmsu", "mmsu", None, 32, 32, MMSU_PROMPT),
                ("mmsu-ci-2000", "mmsu", None, 32, 32, MMSU_PROMPT),
                # note (wilsonzheng0327): MMAU's full test split has no answers, so the benchmark is its test_mini split.
                ("mmau", "mmau", "test_mini", 32, 32, MMAU_MMAR_PROMPT),
                ("mmar", "mmar", "test", 32, 32, MMAU_MMAR_PROMPT),
                ("mmmu", "mmmu", "validation", 1, 2048, None),
                ("mmmu-ci-50", "mmmu", "validation", 1, 2048, None),
                ("videomme", "videomme", "test", 1, 256, None),
                ("videomme-ci-50", "videomme", "test", 1, 256, None),
                ("videoamme-ci-50", "videoamme", "test", 1, 256, None),
            )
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


def load_transcribe_diarize_samples(
    benchmark: Benchmark, options: RunOptions
) -> LoadedSamples:
    """One clip per row, each with its speaker-and-timestamp reference; every row is a distinct input."""
    spec = benchmark.dataset
    if options.subset is not None or options.revision is not None:
        raise ValueError(f"{benchmark.id} takes no --subset or --revision")
    else:
        pass
    source = options.dataset_source or spec.source
    split = options.split or spec.split
    needs_extra = options.cache == "cold" and options.max_samples is not None
    limit = options.max_samples + 1 if needs_extra else options.max_samples
    is_full_pinned_load = (
        options.max_samples is None and source == spec.source and split == spec.split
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


def load_omni_understanding_samples(
    benchmark: Benchmark, options: RunOptions
) -> LoadedSamples:
    """The questions of one omni understanding set; every row is a distinct input."""
    spec = benchmark.dataset
    if (
        options.revision is not None
        or options.language is not None
        or options.inputs is not None
        or options.cache == "cold"
    ):
        raise ValueError(
            f"{benchmark.id} takes no --revision, --language, --inputs or --cache cold"
        )
    elif options.split is not None and spec.loader in ("mmsu", "mmmu"):
        raise ValueError(f"{benchmark.id} has one split; it takes no --split")
    else:
        check_omni_options(spec.loader, options.omni, stream=options.stream)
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


def load_samples(benchmark: Benchmark, options: RunOptions) -> LoadedSamples:
    """Load the samples a run measures, as the options select them."""
    spec = benchmark.dataset
    source = options.dataset_source or spec.source
    language = options.language or spec.language
    if spec.loader == "transcribe_diarize":
        return load_transcribe_diarize_samples(benchmark, options)
    elif benchmark.family == "omni":
        return load_omni_understanding_samples(benchmark, options)
    elif benchmark.family in SPEECH_FAMILIES:
        # note (wilsonzheng0327): every row is a text to speak; rows that share a reference clip are still distinct requests.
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
    elif language is None:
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
