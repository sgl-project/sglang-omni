# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS entry repositories must reproduce a local checkpoint at pinned revisions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from sglang_omni.models.gpt_sovits import checkpoint


def write_entry(directory: Path, version: str, components: dict[str, str]) -> None:
    (directory / "sovits").mkdir(exist_ok=True)
    (directory / "sovits/config.json").write_text(json.dumps({"version": version}))
    (directory / "config.json").write_text(
        json.dumps({"gpt_sovits_components": components})
    )


@pytest.mark.parametrize(
    "version,extra",
    [
        ("v2", None),
        ("v2Pro", "speaker_verification"),
        ("v2ProPlus", "speaker_verification"),
        ("v5turbo", "vocoder"),
        ("v5dev", "vocoder"),
    ],
)
def test_pinned_components_share_one_view_across_stages(
    tmp_path: Path, version: str, extra: str | None
) -> None:
    names = ["text_to_semantic", "bert", "hubert", "g2pw", "frontend"]
    if extra:
        names.append(extra)
    references = {
        name: f"org/{name}@{index:040x}" for index, name in enumerate(names, 1)
    }
    entry = tmp_path / "entry"
    entry.mkdir()
    write_entry(entry, version, references)
    for name in names:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        (directory / "model.safetensors").write_bytes(name.encode())

    def download(repo_id: str, revision: str, allow_patterns: list[str]) -> str:
        name = repo_id.split("/")[1]
        assert f"{repo_id}@{revision}" == references[name]
        return str(tmp_path / name)

    with patch.object(checkpoint, "snapshot_download", side_effect=download) as fetch:
        root = Path(checkpoint.resolve_checkpoint(str(entry)))
        assert checkpoint.resolve_checkpoint(str(entry)) == str(root)
        assert fetch.call_count == len(names)
    assert (root / "sovits").samefile(entry / "sovits")
    for filename in ("config.json", "model.safetensors"):
        assert (root / filename).samefile(tmp_path / "text_to_semantic" / filename)
    for name in names[1:]:
        assert (root / name).samefile(tmp_path / name)
    assert not (entry / "model.safetensors").exists()


def test_complete_local_checkpoint_needs_no_hub(tmp_path: Path) -> None:
    directory = tmp_path / "local@revision"
    directory.mkdir()
    (directory / "config.json").write_text('{"model_type":"gpt_sovits"}')
    with patch.object(checkpoint, "snapshot_download") as fetch:
        assert checkpoint.resolve_checkpoint(str(directory)) == str(directory)
        fetch.assert_not_called()


@pytest.mark.parametrize(
    "key,reference",
    [
        ("../outside", "org/extra@" + "a" * 40),
        ("speaker_verification", "org/speaker@" + "a" * 40),
        ("vocoder", "org/vocoder@main"),
        ("vocoder", "org/vocoder"),
        ("vocoder", "../local@" + "b" * 40),
    ],
)
def test_invalid_manifest_is_rejected_before_download(
    tmp_path: Path, key: str, reference: str
) -> None:
    names = ("text_to_semantic", "bert", "hubert", "g2pw", "frontend", "vocoder")
    components = {name: f"org/{name}@" + "a" * 40 for name in names}
    components[key] = reference
    write_entry(tmp_path, "v5dev", components)
    with patch.object(checkpoint, "snapshot_download") as fetch:
        with pytest.raises(ValueError):
            checkpoint.resolve_checkpoint(str(tmp_path))
        fetch.assert_not_called()
