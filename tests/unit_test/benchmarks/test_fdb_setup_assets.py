# SPDX-License-Identifier: Apache-2.0
"""FDB setup preserves a prepared serving environment."""

from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.duplex.fdb import setup_assets


@pytest.fixture
def requirements(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(
        setup_assets,
        "requires",
        lambda name: [
            "numpy>=1.24.0",
            'einops>=0.8.1; extra == "minicpm-o"',
            'onnx>=1.18.0; extra == "minicpm-o"',
        ],
    )
    install = Mock()
    monkeypatch.setattr(setup_assets.subprocess, "run", install)
    return install


def test_setup_preserves_satisfied_model_extra(
    monkeypatch: pytest.MonkeyPatch, requirements: Mock
) -> None:
    monkeypatch.setattr(
        setup_assets,
        "version",
        lambda name: {
            "einops": "0.8.2",
            "onnx": "1.22.0",
        }[name],
        raising=False,
    )
    setup_assets.setup_model_extra()
    requirements.assert_not_called()


@pytest.mark.parametrize("installed", [None, "1.17.0"])
def test_setup_installs_a_missing_or_outdated_model_extra(
    monkeypatch: pytest.MonkeyPatch, requirements: Mock, installed: str | None
) -> None:
    def installed_version(name: str) -> str:
        if name == "einops":
            return "0.8.2"
        elif installed is None:
            raise PackageNotFoundError(name)
        else:
            return installed

    monkeypatch.setattr(setup_assets, "version", installed_version, raising=False)
    setup_assets.setup_model_extra()
    requirements.assert_called_once()
    command = requirements.call_args.args[0]
    assert "onnx>=1.18.0" in command
    assert "einops>=0.8.1" not in command
    assert requirements.call_args.kwargs["check"] is True


def populate_candor_subset(
    snapshot_root: Path, subset: str, sample_count: int, include_audio: bool = True
) -> None:
    annotation_name = setup_assets.ANNOTATION_FILES[setup_assets.SUBSET_TASKS[subset]]
    for index in range(sample_count):
        sample_directory = snapshot_root / subset / str(index)
        sample_directory.mkdir(parents=True, exist_ok=True)
        (sample_directory / annotation_name).write_text("[]", encoding="utf-8")
        if include_audio:
            (sample_directory / "input.wav").write_bytes(b"audio")
        else:
            pass


def test_setup_dataset_uses_cached_candor_snapshot_without_remote_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cached_snapshot = tmp_path / "cached-candor"
    populate_candor_subset(cached_snapshot, "candor_pause_handling", 216)
    recorded_calls: list[dict[str, object]] = []

    def fake_snapshot_download(repo_id: str, **keyword_arguments: object) -> str:
        recorded_calls.append({"repo_id": repo_id, **keyword_arguments})
        if keyword_arguments.get("local_files_only"):
            return str(cached_snapshot)
        else:
            raise AssertionError("remote Hub call must not run when CANDOR is cached")

    monkeypatch.setattr(setup_assets, "snapshot_download", fake_snapshot_download)
    dataset_directory = tmp_path / "v10"
    revision_file = tmp_path / "v10.revision"

    setup_assets.setup_dataset(
        "[4/9]", dataset_directory, revision_file, ("candor_pause_handling",)
    )

    assert len(recorded_calls) == 1
    assert recorded_calls[0]["local_files_only"] is True
    assert (dataset_directory / "candor_pause_handling" / "215" / "input.wav").is_file()
    assert revision_file.read_text().startswith("sha256:")


def test_setup_dataset_falls_back_to_remote_when_cached_candor_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    incomplete_snapshot = tmp_path / "incomplete-candor"
    populate_candor_subset(
        incomplete_snapshot, "candor_turn_taking", 1, include_audio=False
    )
    complete_snapshot = tmp_path / "complete-candor"
    populate_candor_subset(complete_snapshot, "candor_turn_taking", 119)
    recorded_calls: list[dict[str, object]] = []

    def fake_snapshot_download(repo_id: str, **keyword_arguments: object) -> str:
        recorded_calls.append({"repo_id": repo_id, **keyword_arguments})
        if keyword_arguments.get("local_files_only"):
            return str(incomplete_snapshot)
        else:
            return str(complete_snapshot)

    monkeypatch.setattr(setup_assets, "snapshot_download", fake_snapshot_download)
    dataset_directory = tmp_path / "v10"
    revision_file = tmp_path / "v10.revision"

    setup_assets.setup_dataset(
        "[4/9]", dataset_directory, revision_file, ("candor_turn_taking",)
    )

    assert len(recorded_calls) == 2
    assert recorded_calls[0]["local_files_only"] is True
    assert "local_files_only" not in recorded_calls[1]
    assert (dataset_directory / "candor_turn_taking" / "118" / "input.wav").is_file()


def test_setup_dataset_replaces_incomplete_existing_candor_target_from_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cached_snapshot = tmp_path / "cached-candor"
    populate_candor_subset(cached_snapshot, "candor_turn_taking", 119)
    dataset_directory = tmp_path / "v10"
    populate_candor_subset(dataset_directory, "candor_turn_taking", 1)
    revision_file = tmp_path / "v10.revision"
    recorded_calls: list[dict[str, object]] = []

    def fake_snapshot_download(repo_id: str, **keyword_arguments: object) -> str:
        recorded_calls.append({"repo_id": repo_id, **keyword_arguments})
        if keyword_arguments.get("local_files_only"):
            return str(cached_snapshot)
        else:
            raise AssertionError("remote Hub call must not run when CANDOR is cached")

    monkeypatch.setattr(setup_assets, "snapshot_download", fake_snapshot_download)

    setup_assets.setup_dataset(
        "[4/9]", dataset_directory, revision_file, ("candor_turn_taking",)
    )

    assert len(recorded_calls) == 1
    assert recorded_calls[0]["local_files_only"] is True
    assert (
        dataset_directory / "candor_turn_taking" / "118" / "input.wav"
    ).is_file(), "incomplete target directory must be replaced from verified cache"
    assert not list(dataset_directory.glob(".candor_turn_taking.*"))
    assert revision_file.read_text().startswith("sha256:")


def test_setup_dataset_rejects_incomplete_remote_candor_snapshot_without_overwriting_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    incomplete_remote = tmp_path / "incomplete-remote"
    populate_candor_subset(
        incomplete_remote, "candor_turn_taking", 1, include_audio=False
    )
    dataset_directory = tmp_path / "v10"
    populate_candor_subset(dataset_directory, "candor_turn_taking", 1)
    existing_audio = dataset_directory / "candor_turn_taking" / "0" / "input.wav"
    revision_file = tmp_path / "v10.revision"
    monkeypatch.setattr(
        setup_assets,
        "snapshot_download",
        lambda repo_id, **keyword_arguments: str(incomplete_remote),
    )

    with pytest.raises(SystemExit, match="incomplete"):
        setup_assets.setup_dataset(
            "[4/9]", dataset_directory, revision_file, ("candor_turn_taking",)
        )

    assert (
        existing_audio.is_file()
    ), "existing target audio must stay intact on incomplete download"
    assert (
        not revision_file.exists()
    ), "revision marker must not be written on incomplete download"
