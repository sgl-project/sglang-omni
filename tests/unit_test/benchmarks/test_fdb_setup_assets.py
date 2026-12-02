# SPDX-License-Identifier: Apache-2.0
"""FDB setup preserves a prepared serving environment."""

from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from benchmarks.duplex.fdb import setup_assets
from benchmarks.duplex.fdb.common import Settings
from benchmarks.duplex.fdb.engines import ENGINES, EngineName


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


@pytest.mark.parametrize("engine_name", ["cascade", "qwen3-omni"])
def test_setup_models_downloads_smart_turn_only_for_cascade(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    engine_name: EngineName,
) -> None:
    engine = ENGINES[engine_name]
    snapshot_download = Mock(return_value=str(tmp_path))
    download_file = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(setup_assets, "snapshot_download", snapshot_download)
    monkeypatch.setattr(setup_assets, "hf_hub_download", download_file)
    monkeypatch.setattr(setup_assets, "setup_aligner_venv", Mock())
    monkeypatch.setattr(setup_assets, "setup_inkling_venv", Mock())
    settings = Settings(
        fdb_work=tmp_path,
        engine=engine,
        scoring_venv=tmp_path / "scoring-venv",
        model_revision=engine.model_revision,
        model_path=tmp_path / "model",
        server_port=8000,
        judge="gpt",
        judge_model_path=tmp_path / "judge",
        judge_port=30000,
        gpu="0",
        session_timeout_s="120",
        v10_session_timeout_s="120",
        run_name="assets-test",
    )

    setup_assets.setup_models(settings)

    assert snapshot_download.call_args_list == [
        call(
            model_id,
            revision=(settings.model_revision if model_id == engine.model_id else None),
        )
        for model_id in engine.hf_model_ids
    ]
    if engine_name == "cascade":
        download_file.assert_called_once_with(
            repo_id="pipecat-ai/smart-turn-v3",
            filename="smart-turn-v3.2-gpu.onnx",
        )
    else:
        download_file.assert_not_called()
