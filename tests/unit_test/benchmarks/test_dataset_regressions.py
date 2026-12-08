"""Dataset download pins, sample staging, path safety and input fingerprints."""

from __future__ import annotations

import argparse
import io
import struct
import sys
import types
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import soundfile as sf

from benchmarks.benchmarker import run as benchmark_run
from benchmarks.benchmarker.options import RunOptions, add_run_arguments
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.task import Benchmark, LoadedSamples
from benchmarks.dataset import asr_longform, prepare, seedtts, stt_benchmark
from benchmarks.tasks import asr, asr_benchmark
from benchmarks.tasks.asr_benchmark import AsrTask
from tests.utils.npu_ci import load_full_seedtts_samples


def load_samples(benchmark: Benchmark, options: RunOptions) -> LoadedSamples:
    """What run() does before it sends: refuse what the benchmark cannot honor, then load."""
    benchmark.task.check(benchmark, options)
    return benchmark.task.load(benchmark, options)


def evaluation_input_sha256(samples: list[SampleInput], *, namespace: str) -> str:
    benchmark = next(
        entry
        for entry in BENCHMARKS.values()
        if entry.dataset.fingerprint_namespace == namespace
    )
    return benchmark.task.input_sha256(
        benchmark,
        LoadedSamples(
            samples=samples,
            unique_count=len(samples),
            dataset_id="example",
            revision=None,
            language="en",
            extra_sample=None,
        ),
    )


class FakeDataset:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.column_names = list(rows[0].keys()) if rows else []
        self.selected_indices: list[int] | None = None

    def cast_column(self, _name: str, _audio_spec) -> "FakeDataset":
        return self

    def select(self, indices: list[int]) -> "FakeDataset":
        self.selected_indices = list(indices)
        return FakeDataset([self.rows[i] for i in indices])

    def rename_columns(self, aliases: dict[str, str]) -> "FakeDataset":
        return FakeDataset(
            [
                {aliases.get(key, key): value for key, value in row.items()}
                for row in self.rows
            ]
        )

    def map(self, function, remove_columns: list[str]) -> "FakeDataset":
        return FakeDataset(
            [
                {
                    **{
                        key: value
                        for key, value in row.items()
                        if key not in remove_columns
                    },
                    **function(row),
                }
                for row in self.rows
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, column: str) -> list[str]:
        return [row[column] for row in self.rows]

    def __iter__(self):
        return iter(self.rows)


def test_download_dataset_prewarms_all_mmmu_configs(monkeypatch) -> None:
    calls: list[tuple[str, str | None, str | None]] = []

    def fake_get_dataset_config_names(repo_id: str) -> list[str]:
        assert repo_id == "MMMU/MMMU"
        return ["Accounting", "Math"]

    def fake_load_dataset(
        repo_id: str, config_name: str | None = None, split: str | None = None
    ):
        calls.append((repo_id, config_name, split))
        return object()

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            get_dataset_config_names=fake_get_dataset_config_names,
            load_dataset=fake_load_dataset,
        ),
    )

    prepare.download_dataset("MMMU/MMMU", quiet=True)

    assert calls == [
        ("MMMU/MMMU", "Accounting", "validation"),
        ("MMMU/MMMU", "Math", "validation"),
    ]


def test_download_seedtts_uses_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict = {}

    def fake_load_dataset(repo_id: str, **kwargs):
        observed["repo_id"] = repo_id
        observed.update(kwargs)
        return object()

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            get_dataset_config_names=lambda *args, **_kwargs: [],
            load_dataset=fake_load_dataset,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(hf_hub_download=lambda *args, **_kwargs: None),
    )

    prepare.download_dataset(prepare.SEEDTTS_DATASET_ID, quiet=True)

    assert observed == {
        "repo_id": prepare.SEEDTTS_DATASET_ID,
        "revision": prepare.SEEDTTS_DATASET_REVISION,
    }


def test_load_seedtts_samples_accepts_local_meta_lst(tmp_path: Path) -> None:
    meta_dir = tmp_path / "en"
    meta_dir.mkdir()
    ref_audio = meta_dir / "ref.wav"
    ref_audio.write_bytes(b"wav")
    meta_path = meta_dir / "meta.lst"
    meta_path.write_text(
        "sample-1|hello|ref.wav|target one\nsample-2|world|ref.wav|target two\n"
    )

    samples = seedtts.load_seedtts_samples(str(meta_path), max_samples=1)

    assert len(samples) == 1
    assert samples[0].sample_id == "sample-1"
    assert samples[0].ref_text == "hello"
    assert samples[0].ref_audio == str(ref_audio)
    assert samples[0].target_text == "target one"


@pytest.mark.parametrize(("language", "sample_count"), [("en", 1088), ("zh", 2020)])
@pytest.mark.parametrize("contents", ["full", "subset", "duplicate"])
def test_npu_seedtts_requires_full_unique_splits(
    monkeypatch: pytest.MonkeyPatch,
    language: Literal["en", "zh"],
    sample_count: int,
    contents: Literal["full", "subset", "duplicate"],
) -> None:
    count = 50 if contents == "subset" else sample_count
    dataset = FakeDataset(
        [
            {
                "sample_id": "duplicate" if contents == "duplicate" else f"sample-{i}",
                "ref_text": "reference",
                "ref_audio_path": "shared.wav",
                "target_text": "target",
                "ref_audio": {"bytes": b"audio"},
            }
            for i in range(count)
        ]
    )

    def fake_load_dataset(repo_id: str, split: str, revision: str) -> FakeDataset:
        assert repo_id == prepare.SEEDTTS_DATASET_ID
        assert split == language
        assert revision == prepare.SEEDTTS_DATASET_REVISION
        return dataset

    monkeypatch.setattr(seedtts, "_STAGED_CACHE", {})
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            Audio=lambda **kwargs: ("Audio", kwargs),
            load_dataset=fake_load_dataset,
        ),
    )
    if contents == "full":
        samples = load_full_seedtts_samples(language)
        assert samples[-1].sample_id == f"sample-{sample_count - 1}"
        assert Path(samples[-1].ref_audio).read_bytes() == b"audio"
        assert dataset.selected_indices is None
    else:
        with pytest.raises(AssertionError):
            load_full_seedtts_samples(language)


def test_load_seedtts_samples_unique_audio_counts_clips_in_meta_lst(
    tmp_path: Path,
) -> None:
    """SeedTTS lists a clip once per target text; unique_audio keeps each clip's first row and caps clips, not rows."""
    meta_path = tmp_path / "meta.lst"
    meta_path.write_text(
        "a-1|ref a|a.wav|one\na-2|ref a|a.wav|two\nb-1|ref b|b.wav|three\nc-1|ref c|c.wav|four\n"
    )

    samples = seedtts.load_seedtts_samples(
        str(meta_path), max_samples=2, unique_audio=True
    )

    assert [sample.sample_id for sample in samples] == ["a-1", "b-1"]


def test_evaluation_input_fingerprint_tracks_audio_content(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"first")
    samples = [
        seedtts.SampleInput(
            sample_id="sample-1",
            ref_text="reference",
            ref_audio=str(audio_path),
            target_text="target",
        )
    ]

    before = evaluation_input_sha256(samples, namespace="seedtts")
    audio_path.write_bytes(b"second")
    after = evaluation_input_sha256(samples, namespace="seedtts")

    assert before != after


@pytest.mark.parametrize(
    ("clips", "unique_audio", "selected_indices"),
    [
        pytest.param(["0", "1", "2", "3", "4"], False, [0, 1], id="rows"),
        pytest.param(["a", "a", "b", "c"], True, [0, 2], id="unique-clips"),
    ],
)
def test_load_seedtts_samples_stages_only_selected_rows(
    monkeypatch,
    tmp_path: Path,
    clips: list[str],
    unique_audio: bool,
    selected_indices: list[int],
) -> None:
    """Only the selected rows are staged, so the last row's missing audio never fails the load; under unique_audio, max_samples counts clips."""
    seedtts._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name

    rows = [
        {
            "sample_id": f"sample-{idx}",
            "ref_text": f"ref-{clip}",
            "ref_audio_path": f"audio/{clip}.wav",
            "target_text": f"target-{idx}",
            "ref_audio": {
                "bytes": f"audio-{clip}".encode() if idx < len(clips) - 1 else b""
            },
        }
        for idx, clip in enumerate(clips)
    ]
    dataset = FakeDataset(rows)
    stage_dir = tmp_path / "seedtts_stage"
    stage_dir.mkdir()

    def fake_load_dataset(repo_id: str, split: str, revision: str | None = None):
        assert repo_id == "zhaochenyang20/seed-tts-eval-arrow"
        assert split == "en"
        assert revision == prepare.SEEDTTS_DATASET_REVISION
        return dataset

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            Audio=lambda **kwargs: ("Audio", kwargs),
            load_dataset=fake_load_dataset,
        ),
    )
    monkeypatch.setattr(seedtts.tempfile, "mkdtemp", lambda prefix: str(stage_dir))
    monkeypatch.setattr(seedtts.atexit, "register", lambda *args, **kwargs: None)

    samples = seedtts.load_seedtts_samples(
        "zhaochenyang20/seed-tts-eval-arrow",
        max_samples=2,
        split="en",
        unique_audio=unique_audio,
    )

    assert dataset.selected_indices == selected_indices
    assert [sample.sample_id for sample in samples] == [
        f"sample-{idx}" for idx in selected_indices
    ]
    assert sorted(
        path.relative_to(stage_dir).as_posix() for path in stage_dir.rglob("*.wav")
    ) == [f"audio/{clips[idx]}.wav" for idx in selected_indices]

    seedtts._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


@pytest.mark.parametrize(
    ("ref_audio_path", "outside_name"),
    [
        ("../escape.wav", "escape.wav"),
        (None, "absolute.wav"),
    ],
)
def test_load_seedtts_samples_rejects_unsafe_audio_paths(
    monkeypatch, tmp_path: Path, ref_audio_path: str | None, outside_name: str
) -> None:
    seedtts._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name

    stage_dir = tmp_path / "seedtts_stage"
    stage_dir.mkdir()
    outside_path = tmp_path / outside_name
    rows = [
        {
            "sample_id": "sample-0",
            "ref_text": "ref-0",
            "ref_audio_path": (
                ref_audio_path if ref_audio_path is not None else str(outside_path)
            ),
            "target_text": "target-0",
            "ref_audio": {"bytes": b"audio-0"},
        }
    ]

    def fake_load_dataset(repo_id: str, split: str, revision: str):
        assert repo_id == prepare.SEEDTTS_DATASET_ID
        assert split == "en"
        assert revision == prepare.SEEDTTS_DATASET_REVISION
        return FakeDataset(rows)

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            Audio=lambda **kwargs: ("Audio", kwargs),
            load_dataset=fake_load_dataset,
        ),
    )
    monkeypatch.setattr(seedtts.tempfile, "mkdtemp", lambda prefix: str(stage_dir))
    monkeypatch.setattr(seedtts.atexit, "register", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="Invalid ref_audio_path"):
        seedtts.load_seedtts_samples(
            "zhaochenyang20/seed-tts-eval-arrow",
            max_samples=1,
            split="en",
        )

    assert not outside_path.exists()
    assert list(stage_dir.rglob("*.wav")) == []

    seedtts._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_download_stt_benchmark_uses_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict = {}

    def fake_load_dataset(repo_id: str, **kwargs):
        observed["repo_id"] = repo_id
        observed.update(kwargs)
        return object()

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            get_dataset_config_names=lambda *args, **_kwargs: [],
            load_dataset=fake_load_dataset,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(hf_hub_download=lambda *args, **_kwargs: None),
    )

    prepare.download_dataset(prepare.DATASETS["stt-benchmark"], quiet=True)

    assert observed == {
        "repo_id": prepare.STT_BENCHMARK_DATASET_ID,
        "revision": prepare.STT_BENCHMARK_DATASET_REVISION,
    }


def stt_wav_bytes(idx: int) -> bytes:
    """A valid minimal 16 kHz mono PCM WAV whose frames vary with *idx*."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(struct.pack("<4h", idx, -idx, idx + 1, 0))
    return buffer.getvalue()


def stt_rows(count: int) -> list[dict]:
    return [
        {
            "sample_id": f"sample-{idx}",
            "audio": {"bytes": stt_wav_bytes(idx), "path": None},
            "duration_seconds": 1.0 + idx,
            "transcription": f"Transcript {idx}.",
        }
        for idx in range(count)
    ]


def install_fake_datasets(monkeypatch: pytest.MonkeyPatch, load_dataset) -> None:
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            Audio=lambda **kwargs: ("Audio", kwargs),
            load_dataset=load_dataset,
            get_dataset_config_names=lambda repo_id: pytest.fail(
                f"Unexpected config enumeration for {repo_id}"
            ),
        ),
    )


def stage_stt_into(monkeypatch: pytest.MonkeyPatch, stage_dir: Path) -> None:
    monkeypatch.setattr(
        stt_benchmark.tempfile, "mkdtemp", lambda prefix: str(stage_dir)
    )
    monkeypatch.setattr(stt_benchmark.atexit, "register", lambda *a, **k: None)


def test_load_stt_benchmark_samples_stages_selected_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name

    dataset = FakeDataset(stt_rows(5))
    stage_dir = tmp_path / "stt_stage"
    stage_dir.mkdir()

    def fake_load_dataset(repo_id: str, split: str, revision: str | None = None):
        assert repo_id == prepare.STT_BENCHMARK_DATASET_ID
        assert split == "train"
        assert revision == prepare.STT_BENCHMARK_DATASET_REVISION
        return dataset

    install_fake_datasets(monkeypatch, fake_load_dataset)
    stage_stt_into(monkeypatch, stage_dir)

    samples = stt_benchmark.load_stt_benchmark_samples(max_samples=2)

    assert dataset.selected_indices == [0, 1]
    assert [sample.sample_id for sample in samples] == ["sample-0", "sample-1"]
    assert samples[0].ref_text == "Transcript 0."
    assert samples[0].target_text == "Transcript 0."
    assert Path(samples[0].ref_audio) == stage_dir / "sample-0.wav"
    assert (stage_dir / "sample-0.wav").read_bytes() == stt_wav_bytes(0)
    assert sorted(path.name for path in stage_dir.glob("*.wav")) == [
        "sample-0.wav",
        "sample-1.wav",
    ]

    # A repeat call with the same arguments comes from the staged cache.
    monkeypatch.setattr(
        stt_benchmark.tempfile,
        "mkdtemp",
        lambda prefix: pytest.fail("reloaded instead of using the cache"),
    )
    again = stt_benchmark.load_stt_benchmark_samples(max_samples=2)
    assert [sample.sample_id for sample in again] == ["sample-0", "sample-1"]

    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_custom_stt_benchmark_repo_loads_default_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    observed: dict = {}

    def fake_load_dataset(repo_id: str, split: str, **kwargs):
        observed["repo_id"] = repo_id
        observed["split"] = split
        observed.update(kwargs)
        return FakeDataset(stt_rows(1))

    install_fake_datasets(monkeypatch, fake_load_dataset)
    stage_stt_into(monkeypatch, tmp_path)

    samples = stt_benchmark.load_stt_benchmark_samples(
        "example/custom-stt", split="validation"
    )

    assert len(samples) == 1
    assert observed == {"repo_id": "example/custom-stt", "split": "validation"}

    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_custom_stt_config_uses_dataset_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    calls: list[dict] = []

    def load_dataset(repo_id: str, **kwargs):
        calls.append({"repo_id": repo_id, **kwargs})
        return FakeDataset(stt_rows(1))

    install_fake_datasets(monkeypatch, load_dataset)
    stage_stt_into(monkeypatch, tmp_path)
    for config_name in ("english", "chinese", "english"):
        samples = stt_benchmark.load_stt_benchmark_samples(
            "example/custom-stt", config_name=config_name, split="validation"
        )
        assert len(samples) == 1

    assert calls == [
        {
            "repo_id": "example/custom-stt",
            "split": "validation",
            "name": name,
        }
        for name in ("english", "chinese")
    ]
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_librispeech_stages_flac_with_column_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    audio = io.BytesIO()
    waveform = np.array([0.0, 0.25, -0.25, 0.5], dtype=np.float32)
    sf.write(audio, waveform, 16000, format="FLAC")

    def load_dataset(repo_id: str, **kwargs):
        assert repo_id == "openslr/librispeech_asr"
        assert kwargs == {
            "split": "test",
            "data_files": {"test": "clean/test/*.parquet"},
            "verification_mode": "no_checks",
            "revision": "example-revision",
        }
        return FakeDataset(
            [
                {
                    "id": "sample-0",
                    "text": "Transcript.",
                    "audio": {"bytes": audio.getvalue()},
                }
            ]
        )

    install_fake_datasets(monkeypatch, load_dataset)
    stage_stt_into(monkeypatch, tmp_path)
    samples = stt_benchmark.load_stt_benchmark_samples(
        "openslr/librispeech_asr",
        config_name="clean",
        split="test",
        revision="example-revision",
    )

    assert samples[0].sample_id == "sample-0"
    assert samples[0].ref_text == "Transcript."
    staged = sf.info(samples[0].ref_audio)
    assert staged.format == "WAV"
    assert staged.samplerate == 16000
    decoded, _ = sf.read(samples[0].ref_audio)
    np.testing.assert_array_equal(decoded, waveform)
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_fleurs_loads_a_language_folder_with_one_id_per_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """FLEURS repeats a sentence id for each speaker, which the loader rejected as a duplicate."""
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name

    def load_dataset(repo_id: str, **kwargs):
        assert repo_id == "google/fleurs"
        assert kwargs == {
            "split": "test",
            "data_files": {"test": "ja_jp/test/*.parquet"},
            "verification_mode": "no_checks",
            "revision": stt_benchmark.FLEURS_PARQUET_REVISION,
        }
        return FakeDataset(
            [
                {
                    "id": 1767,
                    "path": f"/conversion/cache/test/{recording}.wav",
                    "audio": {"bytes": stt_wav_bytes(index)},
                    "transcription": "インターネットで検索する",
                }
                for index, recording in enumerate(("1001", "1002"))
            ]
        )

    install_fake_datasets(monkeypatch, load_dataset)
    stage_stt_into(monkeypatch, tmp_path)
    samples = stt_benchmark.load_stt_benchmark_samples(
        "google/fleurs", config_name="ja_jp", split="test"
    )

    assert [sample.sample_id for sample in samples] == ["1001", "1002"]
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        ("インターネット、で。", "ja", "イ ン タ ー ネ ッ ト で"),
        ("在 短 短 兩 週", "yue", "在 短 短 兩 週"),
    ],
)
def test_japanese_and_cantonese_score_per_character(
    text: str, lang: str, expected: str
) -> None:
    assert asr.normalize_text(text, lang) == expected


def test_stt_column_aliases_preserve_canonical_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    rows = stt_rows(1)
    rows[0].update(id="alternate-id", text="Alternate transcript.")
    install_fake_datasets(monkeypatch, lambda *args, **kwargs: FakeDataset(rows))
    stage_stt_into(monkeypatch, tmp_path)

    samples = stt_benchmark.load_stt_benchmark_samples()

    assert samples[0].sample_id == "sample-0"
    assert samples[0].ref_text == "Transcript 0."
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


@pytest.mark.parametrize("config_name", ["clean", "other"])
def test_download_librispeech_selects_only_test_files(
    monkeypatch: pytest.MonkeyPatch, config_name: str
) -> None:
    calls: list[dict] = []
    install_fake_datasets(
        monkeypatch,
        lambda repo_id, **kwargs: calls.append({"repo_id": repo_id, **kwargs}),
    )

    prepare.download_dataset(f"openslr/librispeech_asr:{config_name}", quiet=True)

    assert calls == [
        {
            "repo_id": "openslr/librispeech_asr",
            "data_files": {"test": f"{config_name}/test/*.parquet"},
            "split": "test",
            "verification_mode": "no_checks",
        }
    ]


@pytest.mark.parametrize("sample_id", ["../escape", "nested/id", "", ".."])
def test_load_stt_benchmark_samples_rejects_unsafe_sample_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sample_id: str
) -> None:
    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name

    stage_dir = tmp_path / "stt_stage"
    stage_dir.mkdir()
    rows = stt_rows(1)
    rows[0]["sample_id"] = sample_id

    install_fake_datasets(monkeypatch, lambda *a, **k: FakeDataset(rows))
    stage_stt_into(monkeypatch, stage_dir)

    with pytest.raises(ValueError, match="Invalid sample_id"):
        stt_benchmark.load_stt_benchmark_samples(max_samples=1)

    assert list(tmp_path.rglob("*.wav")) == []

    stt_benchmark._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def one_stt_sample(tmp_path: Path) -> list[seedtts.SampleInput]:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"audio")
    return [
        seedtts.SampleInput(
            sample_id="sample-1",
            ref_text="Transcript.",
            ref_audio=str(audio_path),
            target_text="Transcript.",
        )
    ]


def test_evaluation_input_fingerprint_is_namespaced(tmp_path: Path) -> None:
    samples = one_stt_sample(tmp_path)
    assert evaluation_input_sha256(
        samples, namespace="seedtts"
    ) != evaluation_input_sha256(samples, namespace="stt-benchmark")


@pytest.mark.parametrize(
    ("dataset_name", "repo_id", "split", "revision"),
    [
        (
            "longlibriheavy-30",
            prepare.LONGLIBRIHEAVY_DATASET_ID,
            "llh_test_30",
            prepare.LONGLIBRIHEAVY_DATASET_REVISION,
        ),
        (
            "longlibriheavy-60",
            prepare.LONGLIBRIHEAVY_DATASET_ID,
            "llh_test_60",
            prepare.LONGLIBRIHEAVY_DATASET_REVISION,
        ),
        (
            "meanwhile",
            prepare.MEANWHILE_DATASET_ID,
            "test",
            prepare.MEANWHILE_DATASET_REVISION,
        ),
    ],
)
def test_download_asr_longform_dataset_uses_split_and_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
    dataset_name: str,
    repo_id: str,
    split: str,
    revision: str,
) -> None:
    observed: dict = {}

    def fake_load_dataset(observed_repo_id: str, **kwargs):
        observed["repo_id"] = observed_repo_id
        observed.update(kwargs)
        return object()

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            get_dataset_config_names=lambda *args, **_kwargs: [],
            load_dataset=fake_load_dataset,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(hf_hub_download=lambda *args, **_kwargs: None),
    )

    prepare.download_dataset(prepare.DATASETS[dataset_name], quiet=True)

    assert observed == {
        "repo_id": repo_id,
        "split": split,
        "revision": revision,
    }


def longform_rows(count: int) -> list[dict]:
    return [
        {
            "audio": {"bytes": f"encoded-{index}".encode(), "path": None},
            "text": f"Transcript {index}.",
        }
        for index in range(count)
    ]


def stage_longform_into(monkeypatch: pytest.MonkeyPatch, staging_dir: Path) -> None:
    monkeypatch.setattr(
        asr_longform.tempfile, "mkdtemp", lambda prefix: str(staging_dir)
    )
    monkeypatch.setattr(asr_longform.atexit, "register", lambda *a, **k: None)


def test_load_asr_longform_samples_selects_before_decode_and_stages_pcm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asr_longform._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    dataset = FakeDataset(longform_rows(5))
    staging_dir = tmp_path / "longform_stage"
    staging_dir.mkdir()
    decoded_sources: list[bytes | str] = []

    def fake_load_audio(source, **kwargs):
        decoded_sources.append(source)
        assert kwargs["target_sample_rate"] == 16000
        assert kwargs["mono"] is True
        return np.array([0.0, 0.25, -0.25, 0.0], dtype=np.float32)

    monkeypatch.setattr(asr_longform, "load_dataset", lambda *a, **k: dataset)
    monkeypatch.setattr(asr_longform, "Audio", lambda **kwargs: ("Audio", kwargs))
    monkeypatch.setattr(asr_longform, "load_audio", fake_load_audio)
    stage_longform_into(monkeypatch, staging_dir)

    samples = asr_longform.load_asr_longform_samples("meanwhile", max_samples=2)

    assert dataset.selected_indices == [0, 1]
    assert decoded_sources == [b"encoded-0", b"encoded-1"]
    assert [sample.sample_id for sample in samples] == [
        "meanwhile-000000",
        "meanwhile-000001",
    ]
    assert samples[0].ref_text == "Transcript 0."
    assert samples[0].target_text == "Transcript 0."
    with wave.open(samples[0].ref_audio, "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        assert wav_file.getnframes() == 4

    monkeypatch.setattr(
        asr_longform,
        "load_dataset",
        lambda *a, **k: pytest.fail("reloaded instead of using staged cache"),
    )
    again = asr_longform.load_asr_longform_samples("meanwhile", max_samples=2)
    assert [sample.sample_id for sample in again] == [
        "meanwhile-000000",
        "meanwhile-000001",
    ]

    asr_longform._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name


def test_load_asr_longform_full_split_checks_canonical_sample_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asr_longform._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    monkeypatch.setattr(
        asr_longform,
        "load_dataset",
        lambda *a, **k: FakeDataset(longform_rows(1)),
    )

    with pytest.raises(ValueError, match="Expected 64 samples"):
        asr_longform.load_asr_longform_samples("meanwhile")


def test_load_asr_longform_rejects_empty_reference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asr_longform._STAGED_CACHE.clear()  # noqa: leading-underscore  # production name
    rows = longform_rows(1)
    rows[0]["text"] = "  "
    staging_dir = tmp_path / "longform_stage"
    staging_dir.mkdir()
    monkeypatch.setattr(asr_longform, "load_dataset", lambda *a, **k: FakeDataset(rows))
    monkeypatch.setattr(asr_longform, "Audio", lambda **kwargs: ("Audio", kwargs))
    stage_longform_into(monkeypatch, staging_dir)

    with pytest.raises(ValueError, match="Empty text"):
        asr_longform.load_asr_longform_samples("meanwhile", max_samples=1)


@pytest.mark.parametrize(
    (
        "benchmark_id",
        "options",
        "loader_name",
        "loader_call",
        "dataset_id",
        "revision",
        "language",
    ),
    [
        pytest.param(
            "asr/seedtts-en",
            RunOptions(dataset_source="example/custom-seedtts"),
            "load_seedtts_samples",
            {
                "source": "example/custom-seedtts",
                "max_samples": None,
                "split": "en",
                "revision": None,
                "unique_audio": False,
            },
            "example/custom-seedtts",
            None,
            "en",
            id="custom-seedtts-repo-is-unpinned",
        ),
        pytest.param(
            "asr/pipecat-stt",
            RunOptions(),
            "load_stt_benchmark_samples",
            {
                "source": prepare.STT_BENCHMARK_DATASET_ID,
                "max_samples": None,
                "config_name": None,
                "split": "train",
                "revision": prepare.STT_BENCHMARK_DATASET_REVISION,
            },
            prepare.STT_BENCHMARK_DATASET_ID,
            prepare.STT_BENCHMARK_DATASET_REVISION,
            "en",
            id="pipecat-is-pinned",
        ),
        pytest.param(
            "asr/pipecat-stt",
            RunOptions(
                dataset_source="example/custom-stt",
                max_samples=3,
                subset="mandarin",
                language="zh",
            ),
            "load_stt_benchmark_samples",
            {
                "source": "example/custom-stt",
                "max_samples": 3,
                "config_name": "mandarin",
                "split": "train",
                "revision": None,
            },
            "example/custom-stt",
            None,
            "zh",
            id="custom-stt-repo-is-unpinned",
        ),
        pytest.param(
            "asr/meanwhile",
            RunOptions(),
            "load_asr_longform_samples",
            {
                "source": "meanwhile",
                "max_samples": None,
                "revision": prepare.MEANWHILE_DATASET_REVISION,
            },
            prepare.MEANWHILE_DATASET_ID,
            prepare.MEANWHILE_DATASET_REVISION,
            "en",
            id="long-form-records-its-repository",
        ),
    ],
)
def test_benchmark_loads_its_dataset_at_the_revision_it_records(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    benchmark_id: str,
    options: RunOptions,
    loader_name: str,
    loader_call: dict,
    dataset_id: str,
    revision: str | None,
    language: str,
) -> None:
    """A custom source must not be recorded at the registered source's pinned revision."""
    seen: dict = {}

    def capture_load(source: str, **settings):
        seen.update(source=source, **settings)
        return one_stt_sample(tmp_path)

    monkeypatch.setattr(asr_benchmark, loader_name, capture_load)
    # note (wilsonzheng0327): the stand-in loader returns one row, far from the registered size.
    monkeypatch.setattr(
        asr_benchmark, "check_sample_count", lambda *args, **settings: None
    )

    loaded = load_samples(BENCHMARKS[benchmark_id], options)

    assert seen == loader_call
    assert (loaded.dataset_id, loaded.revision, loaded.language) == (
        dataset_id,
        revision,
        language,
    )


def numbered_samples(tmp_path: Path, count: int) -> list[seedtts.SampleInput]:
    return [
        seedtts.SampleInput(
            f"sample-{index}", "text", str(tmp_path / f"{index}.wav"), "text"
        )
        for index in range(count)
    ]


def test_full_load_of_the_pinned_dataset_must_have_the_registered_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A dataset that loads short still scores every request it sends, so only the size shows it."""
    monkeypatch.setattr(
        asr_benchmark,
        "load_stt_benchmark_samples",
        lambda source, **settings: numbered_samples(tmp_path, 999),
    )

    with pytest.raises(ValueError, match="expects 1000 rows.*loaded 999"):
        load_samples(BENCHMARKS["asr/pipecat-stt"], RunOptions())


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(RunOptions(max_samples=999), id="a-row-limit"),
        pytest.param(RunOptions(revision="another-revision"), id="another-revision"),
        pytest.param(RunOptions(dataset_source="example/other"), id="another-source"),
        pytest.param(RunOptions(split="validation"), id="another-split"),
    ],
)
def test_size_check_covers_only_a_full_load_of_the_pinned_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: RunOptions
) -> None:
    monkeypatch.setattr(
        asr_benchmark,
        "load_stt_benchmark_samples",
        lambda source, **settings: numbered_samples(tmp_path, 999),
    )

    loaded = load_samples(BENCHMARKS["asr/pipecat-stt"], options)

    assert len(loaded.samples) == 999


def test_unique_inputs_are_checked_on_the_rows_loaded_before_deduplication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = numbered_samples(tmp_path, 500) * 2
    monkeypatch.setattr(
        asr_benchmark, "load_stt_benchmark_samples", lambda source, **settings: rows
    )

    loaded = load_samples(BENCHMARKS["asr/pipecat-stt"], RunOptions(inputs="unique"))

    assert len(loaded.samples) == 500


def test_local_seedtts_source_records_no_revision(tmp_path: Path) -> None:
    meta_path = tmp_path / "meta.lst"
    meta_path.write_text("sample-1|hello|ref.wav|target one\n")
    (tmp_path / "ref.wav").write_bytes(b"audio")

    loaded = load_samples(
        BENCHMARKS["asr/seedtts-en"], RunOptions(dataset_source=str(meta_path))
    )

    assert loaded.revision is None
    assert [sample.sample_id for sample in loaded.samples] == ["sample-1"]


def test_unique_inputs_keep_the_first_row_of_each_audio_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loaders without their own selection load every row, so --max-samples still counts distinct inputs."""
    rows = [
        seedtts.SampleInput(sample_id, "text", str(tmp_path / f"{clip}.wav"), "text")
        for sample_id, clip in [("a-1", "a"), ("a-2", "a"), ("b-1", "b"), ("c-1", "c")]
    ]
    limits: list[int | None] = []

    def capture_load(source: str, max_samples: int | None, **settings):
        limits.append(max_samples)
        return rows

    monkeypatch.setattr(asr_benchmark, "load_stt_benchmark_samples", capture_load)

    loaded = load_samples(
        BENCHMARKS["asr/pipecat-stt"], RunOptions(inputs="unique", max_samples=2)
    )

    assert limits == [None]
    assert [sample.sample_id for sample in loaded.samples] == ["a-1", "b-1"]


def test_cold_run_warms_up_on_a_clip_the_timed_pass_never_sends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A later row that repeats a measured clip would warm that clip's caches, so the warmup skips past it."""
    rows = [
        seedtts.SampleInput(sample_id, "text", str(tmp_path / f"{clip}.wav"), "text")
        for sample_id, clip in [("a-1", "a"), ("b-1", "b"), ("a-2", "a"), ("c-1", "c")]
    ]
    monkeypatch.setattr(
        asr_benchmark,
        "load_stt_benchmark_samples",
        lambda source, max_samples, **settings: rows[:max_samples],
    )

    loaded = load_samples(
        BENCHMARKS["asr/pipecat-stt"], RunOptions(cache="cold", max_samples=2)
    )

    assert [sample.sample_id for sample in loaded.samples] == ["a-1", "b-1"]
    assert loaded.extra_sample.sample_id == "c-1"


def test_run_rejects_an_empty_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        AsrTask,
        "load",
        lambda task, benchmark, options: LoadedSamples(
            samples=[],
            unique_count=0,
            dataset_id="example/empty",
            revision=None,
            language="en",
            extra_sample=None,
        ),
    )

    with pytest.raises(RuntimeError, match="No samples"):
        benchmark_run.run("asr/seedtts-en", RunOptions(model="model"))


@pytest.mark.parametrize(
    "extra_arguments",
    [["--concurrency", ""], ["--concurrency", "0"], ["--repeats", "0"]],
)
def test_run_arguments_reject_empty_work(extra_arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args(extra_arguments)
