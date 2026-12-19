# SPDX-License-Identifier: Apache-2.0
"""Offline discovery and strict loading of both Irodori checkpoint layouts."""

import json
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from sglang_omni.config import manager
from sglang_omni.models.irodori_tts import checkpoint
from sglang_omni.models.irodori_tts.checkpoint import parse_header
from sglang_omni.models.irodori_tts.config import IrodoriTTSPipelineConfig
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.utils import hf

REPO = "mirror/irodori"
MARKER = "tokenizer/tokenizer_config.json"


@pytest.fixture
def header(snapshot: Path) -> tuple[dict[str, str], set[str]]:
    with safe_open(snapshot / "model.safetensors", framework="pt") as weights:
        return weights.metadata(), set(weights.keys())


def test_local_checkpoints_load_exact_weights(
    snapshot: Path, meanflow_snapshot: Path
) -> None:
    for directory, flow in ((snapshot, "rf_velocity"), (meanflow_snapshot, "meanflow")):
        config = manager.resolve_config_cls_for_model_path(str(directory))
        assert config is IrodoriTTSPipelineConfig
        model = IrodoriModel.load(directory, torch.device("cpu"))
        assert model.model_config.flow_parameterization == flow
        assert not model.training
        expected = load_file(directory / "model.safetensors")
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


@pytest.fixture
def remote_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    marker = tmp_path / MARKER
    marker.parent.mkdir()
    marker.write_text("{}")
    tokenizer_json = tmp_path / "tokenizer" / "tokenizer.json"
    tokenizer_json.write_text("{}")

    def download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        if (repo_id, filename, revision) == (REPO, MARKER, "fixed"):
            return str(marker)
        elif (repo_id, filename, revision) == (
            REPO,
            "tokenizer/tokenizer.json",
            "fixed",
        ):
            return str(tokenizer_json)
        elif filename == "model.safetensors" and not local_files_only:
            pytest.fail("Architecture discovery must not download model weights")
        else:
            raise OSError(filename)

    fetch = Mock()
    missing_config = Mock(side_effect=OSError)
    monkeypatch.setattr(manager.AutoConfig, "from_pretrained", missing_config)
    monkeypatch.setattr(
        hf, "hf_hub_download", Mock(side_effect=OSError("not other layout"))
    )
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(checkpoint.HfApi, "parse_safetensors_file_metadata", fetch)
    return fetch


def test_pinned_mirror_resolution(
    remote_header: Mock, header: tuple[dict[str, str], set[str]]
) -> None:
    """Pin the marker and header probes without fetching weights."""
    metadata, names = header
    remote_header.return_value = SimpleNamespace(metadata=metadata, tensors=names)
    config = manager.resolve_config_cls_for_model_path(f"{REPO}@fixed")
    assert config is IrodoriTTSPipelineConfig
    with pytest.raises(ValueError, match="check that revision missing exists"):
        manager.resolve_config_cls_for_model_path(f"{REPO}@missing")
    remote_header.assert_called_once_with(REPO, "model.safetensors", revision="fixed")


def test_remote_header_must_identify_irodori(
    remote_header: Mock, header: tuple[dict[str, str], set[str]]
) -> None:
    metadata, names = header
    incomplete = names - {"caption_encoder.projector.weight"}
    for response in (
        SimpleNamespace(metadata=None, tensors=names),
        SimpleNamespace(metadata=metadata, tensors=incomplete),
        OSError("unavailable"),
    ):
        remote_header.side_effect = [response]
        assert checkpoint.try_resolve_arch_from_irodori_layout(REPO, "fixed") is None


def test_cached_weights_avoid_remote_probes(
    meanflow_snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    download = Mock(return_value=str(meanflow_snapshot / "model.safetensors"))
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("offline"))
    )
    architecture = checkpoint.try_resolve_arch_from_irodori_layout(REPO, "pinned")
    assert architecture == "IrodoriTTSForConditionalGeneration"
    download.assert_called_once_with(
        repo_id=REPO,
        filename="model.safetensors",
        revision="pinned",
        local_files_only=True,
    )


@pytest.mark.parametrize(
    "defect", ["config.json", "tokenizer/tokenizer.json", MARKER, "corrupt"]
)
def test_invalid_local_layouts(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """Local directories must pass all file and header checks without network calls."""
    directory = copytree(snapshot, tmp_path / "invalid")
    weights = directory / "model.safetensors"
    if defect == "corrupt":
        weights.write_bytes(b"invalid")
    elif defect == "config.json":
        (directory / defect).write_text("{}")
    else:
        (directory / defect).unlink()
    download = Mock(side_effect=AssertionError("local path must not query hub"))
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("offline"))
    )
    assert checkpoint.try_resolve_arch_from_irodori_layout(str(directory)) is None
    download.assert_not_called()


@pytest.mark.parametrize("defect", ["config.json", "corrupt"])
def test_invalid_cached_weights_avoid_remote_probes(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """Foreign or corrupt cached weights fail immediately without remote probes."""
    directory = copytree(snapshot, tmp_path / "invalid-cache")
    weights = directory / "model.safetensors"
    if defect == "corrupt":
        weights.write_bytes(b"invalid")
    else:
        (directory / defect).write_text("{}")
    download = Mock(return_value=str(weights))
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("offline"))
    )
    assert checkpoint.try_resolve_arch_from_irodori_layout(REPO) is None
    download.assert_called_once()


@pytest.mark.parametrize("missing", ["tokenizer/tokenizer.json", MARKER])
def test_partial_cache_completes_missing_tokenizer_files_online(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Valid cached weights without tokenizer files fetch missing files when online."""
    directory = copytree(snapshot, tmp_path / "partial-cache")
    weights = directory / "model.safetensors"
    missing_path = directory / missing
    saved_bytes = missing_path.read_bytes()
    missing_path.unlink()

    def online_download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        assert repo_id == REPO
        assert revision == "pinned"
        if filename == "model.safetensors":
            assert local_files_only is True
            return str(weights)
        else:
            assert local_files_only is False
            assert filename == missing
            target = directory / filename
            target.write_bytes(saved_bytes)
            return str(target)

    download = Mock(side_effect=online_download)
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("local header"))
    )
    assert (
        checkpoint.try_resolve_arch_from_irodori_layout(REPO, "pinned")
        == "IrodoriTTSForConditionalGeneration"
    )
    assert download.call_count == 2


@pytest.mark.parametrize("missing", ["tokenizer/tokenizer.json", MARKER])
def test_partial_cache_returns_none_when_offline(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Valid cached weights without tokenizer files return None when offline."""
    directory = copytree(snapshot, tmp_path / "partial-offline")
    weights = directory / "model.safetensors"
    (directory / missing).unlink()

    def offline_download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        if filename == "model.safetensors" and local_files_only:
            return str(weights)
        else:
            raise OSError("offline")

    download = Mock(side_effect=offline_download)
    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("local header"))
    )
    assert checkpoint.try_resolve_arch_from_irodori_layout(REPO) is None
    assert download.call_count == 2


@pytest.mark.parametrize("filename", ["config.json", "model.safetensors"])
def test_marker_with_foreign_or_incomplete_snapshot(
    remote_header: Mock, tmp_path: Path, filename: str
) -> None:
    (tmp_path / filename).touch()
    assert checkpoint.try_resolve_arch_from_irodori_layout(REPO, "fixed") is None
    remote_header.assert_not_called()


@pytest.mark.parametrize(
    "defect,error,message",
    [
        ("missing", RuntimeError, "Missing key.*out_norm.weight"),
        ("shape", RuntimeError, "size mismatch for out_proj.weight"),
        ("extra", RuntimeError, "Unexpected key.*unused.weight"),
        ("precision", ValueError, "unquantized float32"),
    ],
)
def test_strict_weight_loading(
    snapshot: Path,
    tmp_path: Path,
    header: tuple[dict[str, str], set[str]],
    defect: str,
    error: type[RuntimeError] | type[ValueError],
    message: str,
) -> None:
    state = load_file(snapshot / "model.safetensors")
    if defect == "missing":
        state.pop("out_norm.weight")
    elif defect == "shape":
        state["out_proj.weight"] = torch.zeros(1)
    elif defect == "extra":
        state["unused.weight"] = torch.zeros(1)
    else:
        state["out_proj.weight"] = state["out_proj.weight"].half()
    save_file(state, tmp_path / "model.safetensors", metadata=header[0])
    with pytest.raises(error, match=message):
        IrodoriModel.load(tmp_path, torch.device("cpu"))


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("num_heads", 1, "head or embedding"),
        ("model_dim", 15, "head or embedding"),
        ("model_dim", 12, "head or embedding"),
        ("speaker_heads", 0, "positive integers"),
        ("speaker_dim", 6, "head or embedding"),
        ("speaker_patch_size", True, "positive integers"),
        ("timestep_embed_dim", 7, "head or embedding"),
        ("max_text_len", 0, "positive integers"),
        ("max_caption_len", 0, "positive integers"),
        ("ref_max_seconds", 0.0, "positive numbers"),
        ("norm_eps", float("nan"), "positive numbers"),
        ("text_add_bos", False, "Unsupported"),
        ("flow_parameterization", "other", "flow or conditioning"),
        ("flow_parameterization", "meanflow", "flow or conditioning"),
    ],
)
def test_header_invariants(
    header: tuple[dict[str, str], set[str]],
    field: str,
    value: int | float | str,
    message: str,
) -> None:
    metadata, names = header
    config = json.loads(metadata["config_json"])
    config[field] = value
    metadata["config_json"] = json.dumps(config)
    with pytest.raises(ValueError, match=message):
        parse_header(metadata, names)


def test_incompatible_metadata_and_unexpected_delta(
    header: tuple[dict[str, str], set[str]],
) -> None:
    metadata, names = header
    with pytest.raises(ValueError, match="configuration objects"):
        parse_header(dict(metadata, config_json="[]"), names)
    foreign = dict(metadata, text_encoder_config_json='{"model_type":"bert"}')
    with pytest.raises(ValueError, match="Unsupported"):
        parse_header(foreign, names)
    with pytest.raises(ValueError, match="flow or conditioning"):
        parse_header(metadata, names | {"delta_cond_module.0.weight"})


def test_partial_cache_pins_snapshot_commit_and_rejects_drift(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completing missing tokenizer files pins the cached snapshot SHA and rejects cross-snapshot hits."""
    commit_sha = "a" * 40
    other_sha = "b" * 40
    cached = copytree(snapshot, tmp_path / "snapshots" / commit_sha)
    other = copytree(snapshot, tmp_path / "snapshots" / other_sha)
    (cached / "tokenizer/tokenizer.json").unlink()
    seen_revisions: list[str | None] = []

    def drifted_download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        seen_revisions.append(revision)
        if filename == "model.safetensors" and local_files_only:
            return str(cached / "model.safetensors")
        else:
            return str(other / filename)

    monkeypatch.setattr(checkpoint, "hf_hub_download", drifted_download)
    monkeypatch.setattr(
        checkpoint, "HfApi", Mock(side_effect=AssertionError("local header"))
    )
    assert checkpoint.try_resolve_arch_from_irodori_layout(REPO, "main") is None
    assert seen_revisions == ["main", commit_sha]


def test_cold_discovery_requires_tokenizer_json_and_pins_snapshot_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    header: tuple[dict[str, str], set[str]],
) -> None:
    """Cold discovery verifies tokenizer/tokenizer.json and header against the marker snapshot SHA."""
    commit_sha = "c" * 40
    snapshot_dir = tmp_path / "snapshots" / commit_sha
    (snapshot_dir / "tokenizer").mkdir(parents=True)
    marker = snapshot_dir / MARKER
    marker.write_text("{}")
    tokenizer_json = snapshot_dir / "tokenizer/tokenizer.json"

    seen_downloads: list[tuple[str, str | None]] = []

    def missing_tok_download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        seen_downloads.append((filename, revision))
        if filename == MARKER:
            return str(marker)
        else:
            raise OSError(filename)

    metadata, names = header
    fetch = Mock(return_value=SimpleNamespace(metadata=metadata, tensors=names))
    monkeypatch.setattr(checkpoint, "hf_hub_download", missing_tok_download)
    monkeypatch.setattr(checkpoint.HfApi, "parse_safetensors_file_metadata", fetch)
    assert checkpoint.try_resolve_arch_from_irodori_layout(REPO, "main") is None
    fetch.assert_not_called()
    assert ("tokenizer/tokenizer.json", commit_sha) in seen_downloads

    tokenizer_json.write_text("{}")
    seen_downloads.clear()

    def complete_download(
        repo_id: str,
        filename: str,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        seen_downloads.append((filename, revision))
        if filename == MARKER:
            return str(marker)
        elif filename == "tokenizer/tokenizer.json" and revision == commit_sha:
            return str(tokenizer_json)
        else:
            raise OSError(filename)

    monkeypatch.setattr(checkpoint, "hf_hub_download", complete_download)
    assert (
        checkpoint.try_resolve_arch_from_irodori_layout(REPO, "main")
        == "IrodoriTTSForConditionalGeneration"
    )
    fetch.assert_called_once_with(REPO, "model.safetensors", revision=commit_sha)
