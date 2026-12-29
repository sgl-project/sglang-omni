# SPDX-License-Identifier: Apache-2.0
"""Validation of a converted GPT-SoVITS checkpoint directory and the converter's routing per SoVITS version, on tiny synthetic files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.gpt_sovits import convert
from sglang_omni.models.gpt_sovits.convert import (
    REQUIRED_FILES,
    validate_checkpoint_directory,
    version_files,
)
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE
from sglang_omni.models.gpt_sovits.sovits.config import SoVITSVersion


def write_checkpoint(directory: Path, version: SoVITSVersion) -> None:
    """Every file the pipeline loads for version, each a tiny valid file of its kind."""
    for file_name in REQUIRED_FILES + version_files(version):
        path = directory / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".safetensors":
            save_file({"weight": torch.zeros(2)}, path)
        elif file_name == "config.json":
            path.write_text(json.dumps({"architectures": [ARCHITECTURE]}))
        elif file_name == "sovits/config.json":
            path.write_text(json.dumps({"version": version}))
        elif path.suffix == ".json":
            path.write_text("{}")
        else:
            path.write_text("entry\n")


@pytest.mark.parametrize("version", ["v2", "v2ProPlus", "v5dev", "v5turbo"])
def test_a_complete_directory_passes(tmp_path: Path, version: SoVITSVersion) -> None:
    write_checkpoint(tmp_path, version)
    validate_checkpoint_directory(tmp_path, version)


@pytest.mark.parametrize(
    "version,file_name,content,message",
    [
        ("v2ProPlus", "frontend/english_cmudict.json", None, "missing"),
        ("v2ProPlus", "speaker_verification/model.safetensors", None, "missing"),
        ("v5dev", "vocoder/model.safetensors", None, "missing"),
        ("v5turbo", "vocoder/config.json", None, "missing"),
        ("v2ProPlus", "bert/model.safetensors", b"truncated header", "does not load"),
        ("v2ProPlus", "g2pw/config.json", b"{", "not valid JSON"),
        ("v2ProPlus", "hubert/pytorch_model.bin", b"pickle", "pickle files"),
        ("v5dev", "vocoder/vocoder.pth", b"pickle", "pickle files"),
        (
            "v2ProPlus",
            "sovits/config.json",
            b'{"version": "v2Pro"}',
            "sovits/config.json is v2Pro",
        ),
        (
            "v5dev",
            "sovits/config.json",
            b'{"version": "v5turbo"}',
            "sovits/config.json is v5turbo",
        ),
    ],
)
def test_an_incomplete_or_unsafe_directory_is_rejected(
    tmp_path: Path,
    version: SoVITSVersion,
    file_name: str,
    content: bytes | None,
    message: str,
) -> None:
    """content None deletes the file; bytes replace or add it."""
    write_checkpoint(tmp_path, version)
    if content is None:
        (tmp_path / file_name).unlink()
    else:
        (tmp_path / file_name).write_bytes(content)
    with pytest.raises(ValueError, match=message):
        validate_checkpoint_directory(tmp_path, version)


class RecordingExporters:
    """Stands in for the per-part exporters, recording which SoVITS exporter ran with what."""

    def __init__(self) -> None:
        self.sovits_exports: list[tuple[Path, SoVITSVersion]] = []
        self.sovits_v5_exports: list[tuple[Path, Path, SoVITSVersion]] = []

    def export_sovits(
        self, checkpoint_path: Path, version: SoVITSVersion, output_directory: Path
    ) -> None:
        self.sovits_exports.append((checkpoint_path, version))

    def export_sovits_v5(
        self,
        checkpoint_path: Path,
        vocoder_path: Path,
        version: SoVITSVersion,
        output_directory: Path,
    ) -> None:
        self.sovits_v5_exports.append((checkpoint_path, vocoder_path, version))


@pytest.fixture
def exporters(monkeypatch: pytest.MonkeyPatch) -> RecordingExporters:
    recording_exporters = RecordingExporters()
    monkeypatch.setattr(
        convert,
        "export_text_to_semantic_checkpoint",
        lambda checkpoint_path, output_directory: None,
    )
    monkeypatch.setattr(
        convert,
        "export_encoder_checkpoints",
        lambda pretrained_directory, version, output_directory: None,
    )
    monkeypatch.setattr(
        convert,
        "export_frontend_assets",
        lambda gpt_sovits_directory, g2pw_directory, output_directory: None,
    )
    monkeypatch.setattr(
        convert, "export_sovits_checkpoint", recording_exporters.export_sovits
    )
    monkeypatch.setattr(
        convert, "export_sovits_v5_checkpoint", recording_exporters.export_sovits_v5
    )
    return recording_exporters


def converter_arguments(
    tmp_path: Path, version: SoVITSVersion, vocoder_checkpoint: Path | None
) -> list[str]:
    arguments = [
        "--gpt-sovits-directory",
        str(tmp_path),
        "--text-to-semantic-checkpoint",
        str(tmp_path / "s1v3.ckpt"),
        "--sovits-checkpoint",
        str(tmp_path / "s2G.pth"),
        "--sovits-version",
        version,
        "--g2pw-directory",
        str(tmp_path),
        "--output-directory",
        str(tmp_path / "converted"),
    ]
    if vocoder_checkpoint is not None:
        arguments += ["--vocoder-checkpoint", str(vocoder_checkpoint)]
    else:
        pass
    return arguments


@pytest.mark.parametrize("version", ["v2ProPlus", "v5dev"])
def test_the_sovits_version_selects_its_exporter_and_readme(
    tmp_path: Path, exporters: RecordingExporters, version: SoVITSVersion
) -> None:
    """V5 checkpoints convert with their vocoder through the V5 exporter, the v2 family through the VITS one; the README names what was converted."""
    for checkpoint_name in ("s1v3.ckpt", "s2G.pth", "vocoder.pth"):
        (tmp_path / checkpoint_name).write_bytes(checkpoint_name.encode())
    write_checkpoint(tmp_path / "converted", version)
    is_flow_matching = version == "v5dev"

    convert.main(
        converter_arguments(
            tmp_path, version, tmp_path / "vocoder.pth" if is_flow_matching else None
        )
    )

    readme = (tmp_path / "converted" / "README.md").read_text()
    vocoder_digest = hashlib.sha256(b"vocoder.pth").hexdigest()
    if is_flow_matching:
        assert exporters.sovits_exports == []
        assert exporters.sovits_v5_exports == [
            (tmp_path / "s2G.pth", tmp_path / "vocoder.pth", "v5dev")
        ]
        assert f"vocoder.pth, sha256 {vocoder_digest}" in readme
        assert "| vocoder/ |" in readme and "| speaker_verification/ |" not in readme
    else:
        assert exporters.sovits_exports == [(tmp_path / "s2G.pth", "v2ProPlus")]
        assert exporters.sovits_v5_exports == []
        assert vocoder_digest not in readme
        assert "| speaker_verification/ |" in readme and "| vocoder/ |" not in readme


@pytest.mark.parametrize(
    "version,has_vocoder_checkpoint", [("v5turbo", False), ("v2ProPlus", True)]
)
def test_a_vocoder_checkpoint_comes_with_v5_and_only_with_v5(
    tmp_path: Path,
    exporters: RecordingExporters,
    version: SoVITSVersion,
    has_vocoder_checkpoint: bool,
) -> None:
    """A V5 directory without its vocoder cannot serve, and a vocoder given to a v2 conversion would be silently dropped."""
    with pytest.raises(SystemExit):
        convert.main(
            converter_arguments(
                tmp_path,
                version,
                tmp_path / "vocoder.pth" if has_vocoder_checkpoint else None,
            )
        )
    assert exporters.sovits_exports == [] and exporters.sovits_v5_exports == []
