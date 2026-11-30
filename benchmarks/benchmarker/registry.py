# SPDX-License-Identifier: Apache-2.0
"""The registered benchmarks: each id names a dataset and the defaults it runs with."""

from __future__ import annotations

from benchmarks.benchmarker.task import Benchmark, DatasetSpec
from benchmarks.dataset.asr_longform import ASR_LONGFORM_DATASETS, ASR_LONGFORM_LANG
from benchmarks.dataset.prepare import (
    DATASETS,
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
from benchmarks.tasks.audio_understanding import DEFAULT_PROMPT as MMSU_PROMPT
from benchmarks.tasks.omni_benchmark import OMNI_UNDERSTANDING_TASK
from benchmarks.tasks.omni_seedtts_benchmark import OMNI_SEEDTTS_TASK
from benchmarks.tasks.transcribe_diarize import (
    AISHELL4_REPO_ID,
    GOOGLETIME_REPO_ID,
    LONG_AUDIO_MAX_NEW_TOKENS,
    MOVIES800_REPO_ID,
    REQUEST_TIMEOUT_S,
)
from benchmarks.tasks.transcribe_diarize_benchmark import TRANSCRIBE_DIARIZE_TASK
from benchmarks.tasks.tts_benchmark import TTS_SEEDTTS_TASK
from benchmarks.tasks.tts_seedtts import DEFAULT_TTS_BENCHMARK_CONCURRENCY

LIBRISPEECH_DATASET_ID = "openslr/librispeech_asr"
LIBRISPEECH_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
TRANSCRIBE_DIARIZE_SPLIT = "validation"
TALKER_MAX_TOKENS = 256
TALKER_TEMPERATURE = 0.7
OMNI_TIMEOUT_S = 300
MMAU_MMAR_PROMPT = (
    "Listen to the audio and answer the multiple-choice question. "
    "Reply with only the option letter."
)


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
        # note (wilsonzheng0327): one pass generates and saves audio; `score` rates it afterwards. The rows are the SeedTTS set the ASR benchmarks transcribe, unpinned here as the script left it.
        *(
            Benchmark(
                id=f"tts/seedtts-{language}",
                family="tts",
                task=TTS_SEEDTTS_TASK,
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
                task=OMNI_SEEDTTS_TASK,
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
                task=OMNI_UNDERSTANDING_TASK,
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
