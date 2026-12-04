# SPDX-License-Identifier: Apache-2.0
"""The registered benchmarks: each id names a dataset and the defaults it runs with."""

from __future__ import annotations

from benchmarks.benchmarker.task import Benchmark, DatasetSpec
from benchmarks.dataset.asr_longform import ASR_LONGFORM_DATASETS, ASR_LONGFORM_LANG
from benchmarks.dataset.prepare import (
    SEEDTTS_DATASET_ID,
    SEEDTTS_DATASET_REVISION,
    STT_BENCHMARK_DATASET_ID,
    STT_BENCHMARK_DATASET_REVISION,
)
from benchmarks.dataset.stt_benchmark import (
    FLEURS_DATASET_ID,
    FLEURS_PARQUET_REVISION,
    STT_BENCHMARK_SPLIT,
)
from benchmarks.tasks.asr_benchmark import ASR_TASK
from benchmarks.tasks.transcribe_diarize import (
    AISHELL4_REPO_ID,
    GOOGLETIME_REPO_ID,
    LONG_AUDIO_MAX_NEW_TOKENS,
    MOVIES800_REPO_ID,
    REQUEST_TIMEOUT_S,
)
from benchmarks.tasks.transcribe_diarize_benchmark import TRANSCRIBE_DIARIZE_TASK

LIBRISPEECH_DATASET_ID = "openslr/librispeech_asr"
LIBRISPEECH_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
TRANSCRIBE_DIARIZE_SPLIT = "validation"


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
        task=ASR_TASK,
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
                task=ASR_TASK,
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
                task=ASR_TASK,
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
                task=TRANSCRIBE_DIARIZE_TASK,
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
                sizes_server_to_load=True,
            )
            for name, source, expected_sample_count, max_tokens in (
                ("movies800times", MOVIES800_REPO_ID, 800, None),
                ("aishell4-long", AISHELL4_REPO_ID, 20, LONG_AUDIO_MAX_NEW_TOKENS),
                ("googletime", GOOGLETIME_REPO_ID, 25, LONG_AUDIO_MAX_NEW_TOKENS),
            )
        ),
    )
}
