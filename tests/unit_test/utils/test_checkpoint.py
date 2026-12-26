# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict

import huggingface_hub
import pytest

import sglang_omni.config.manager as config_manager
from sglang_omni.models.cosmos3.umm_config import Cosmos3UMMPipelineConfig
from sglang_omni.models.dots_tts.config import DotsTTSPipelineConfig
from sglang_omni.native_generation.stage import native_server_kwargs
from sglang_omni.scheduling.native_chat_scheduler import native_chat_server_kwargs
from sglang_omni.utils.checkpoint import resolve_checkpoint


class NativeStageOverrides(TypedDict, total=False):
    revision: str
    served_model_name: str


def test_resolve_checkpoint_returns_local_directory(tmp_path) -> None:
    assert resolve_checkpoint(str(tmp_path)) == str(tmp_path)


def test_resolve_checkpoint_downloads_latest_without_pin(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_snapshot_download(repo_id, revision=None):
        captured.update({"repo_id": repo_id, "revision": revision})
        return "/snapshots/latest"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    assert resolve_checkpoint("org/model") == "/snapshots/latest"
    assert captured == {"repo_id": "org/model", "revision": None}


def test_resolve_checkpoint_honors_pinned_revision(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_snapshot_download(repo_id, revision=None):
        captured.update({"repo_id": repo_id, "revision": revision})
        return "/snapshots/pinned"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    assert resolve_checkpoint("org/model@abc123") == "/snapshots/pinned"
    assert captured == {"repo_id": "org/model", "revision": "abc123"}


def test_pinned_spec_resolves_architecture_without_snapshot(
    monkeypatch, tmp_path
) -> None:
    def fail_snapshot(*args, **kwargs):
        raise AssertionError("architecture discovery must not download weights")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_snapshot)
    captured: dict[str, object] = {}

    def fake_auto_config(path, revision=None, **kwargs):
        captured["auto"] = (path, revision)
        raise OSError("metadata offline in this test")

    monkeypatch.setattr(
        config_manager,
        "AutoConfig",
        SimpleNamespace(from_pretrained=fake_auto_config),
    )

    def fake_hub_download(repo_id, filename, revision=None, **kwargs):
        captured["raw"] = (repo_id, filename, revision)
        path = tmp_path / filename
        path.write_text('{"architectures": ["DotsTTSForConditionalGeneration"]}')
        return str(path)

    monkeypatch.setattr("sglang_omni.utils.hf.hf_hub_download", fake_hub_download)

    config_cls = config_manager.resolve_config_cls_for_model_path(
        "dots-studio/dots.tts-mf@c28105adc8228143392b4e346994ff613ee48a06"
    )

    assert config_cls is DotsTTSPipelineConfig
    revision = "c28105adc8228143392b4e346994ff613ee48a06"
    assert captured["auto"] == ("dots-studio/dots.tts-mf", revision)
    assert captured["raw"] == ("dots-studio/dots.tts-mf", "config.json", revision)


def test_unresolvable_pinned_spec_names_the_revision(monkeypatch) -> None:
    def fail_metadata(*args, **kwargs):
        raise OSError("metadata offline in this test")

    monkeypatch.setattr(config_manager.AutoConfig, "from_pretrained", fail_metadata)
    monkeypatch.setattr("sglang_omni.utils.hf.hf_hub_download", fail_metadata)

    with pytest.raises(ValueError, match="check that revision c28105ad"):
        config_manager.resolve_config_cls_for_model_path("org/model@c28105ad")
    with pytest.raises(ValueError) as unpinned:
        config_manager.resolve_config_cls_for_model_path("org/model")
    assert "revision" not in str(unpinned.value)


@pytest.mark.parametrize(
    "architecture, config_cls_path",
    [
        (
            "DotsTTSForConditionalGeneration",
            "sglang_omni.models.dots_tts.config.DotsTTSPipelineConfig",
        ),
        (
            "NEOChatModel",
            "sglang_omni.models.sensenova_u1.config.SenseNovaU1PipelineConfig",
        ),
    ],
)
def test_local_model_path_skips_snapshot_resolution(
    monkeypatch, tmp_path, architecture: str, config_cls_path: str
) -> None:
    def fail_snapshot(*args, **kwargs):
        raise AssertionError("local paths must not resolve a snapshot")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_snapshot)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda *args: prompts.append(args) or "n")
    (tmp_path / "config.json").write_text(
        f'{{"architectures": ["{architecture}"], "model_type": "custom",'
        ' "auto_map": {"AutoConfig": "configuration_custom.CustomConfig"}}'
    )

    config_cls = config_manager.resolve_config_cls_for_model_path(str(tmp_path))

    assert f"{config_cls.__module__}.{config_cls.__qualname__}" == config_cls_path
    assert prompts == []


@pytest.mark.parametrize(
    "model_path, overrides, expected_name",
    [
        ("org/edge@v1", {}, "org/edge"),
        ("org/edge", {"revision": "v1"}, "org/edge"),
        ("org/edge@v1", {"revision": "v1", "served_model_name": "edge"}, "edge"),
    ],
)
def test_native_stages_resolve_pins_before_reading_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_path: str,
    overrides: NativeStageOverrides,
    expected_name: str,
) -> None:
    """Native stage builders resolve Hub pins even when a colliding local repo@rev exists."""
    monkeypatch.chdir(tmp_path)
    if "@" not in model_path:
        (tmp_path / "org" / "edge@v1").mkdir(parents=True)
    else:
        pass
    snapshot_directory = tmp_path / "snapshot"
    snapshot_directory.mkdir()
    downloads: list[tuple[str, str | None]] = []

    def download(repo_id: str, revision: str | None = None) -> str:
        downloads.append((repo_id, revision))
        return str(snapshot_directory)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    original_overrides = dict(overrides)
    generation_kwargs = native_server_kwargs(model_path, 0, dict(overrides))
    chat_kwargs = native_chat_server_kwargs(model_path, 0, dict(overrides))
    assert downloads == [("org/edge", "v1"), ("org/edge", "v1")]
    for server_kwargs in (generation_kwargs, chat_kwargs):
        assert server_kwargs["model_path"] == str(snapshot_directory)
        assert server_kwargs["revision"] == "v1"
        assert server_kwargs["served_model_name"] == expected_name
    assert overrides == original_overrides


def test_native_stages_only_download_explicit_unambiguous_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpinned repos and local directories containing @ skip Hub downloads."""

    def unexpected_download(repo_id: str, revision: str | None = None) -> str:
        pytest.fail(f"Unexpected snapshot download for {repo_id}@{revision}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected_download)
    local_directory = tmp_path / "edge@v1"
    local_directory.mkdir()
    for path in ("org/edge", str(local_directory)):
        for server_kwargs in (
            native_server_kwargs(path, 0, {}),
            native_chat_server_kwargs(path, 0, {}),
        ):
            assert server_kwargs["model_path"] == path
            assert (
                "revision" not in server_kwargs
                and "served_model_name" not in server_kwargs
            )
    for invalid_path, invalid_overrides, expected_match in (
        ("org/edge@v1", {"revision": "v2"}, "different checkpoint revisions"),
        ("org/edge", {"revision": "  "}, "nonempty string"),
        ("org/edge@", {}, "must not be empty"),
    ):
        with pytest.raises(ValueError, match=expected_match):
            native_server_kwargs(invalid_path, 0, dict(invalid_overrides))
        with pytest.raises(ValueError, match=expected_match):
            native_chat_server_kwargs(invalid_path, 0, dict(invalid_overrides))


def test_pinned_edge_umm_path_resolves_same_revision_across_discovery_and_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Architecture discovery and both UMM native stages share one pinned revision."""
    downloads: list[tuple[str, str | None]] = []
    config_file = tmp_path / "config.json"
    config_file.write_text('{"architectures": ["Cosmos3EdgeForConditionalGeneration"]}')

    def fake_hub_download(
        repo_id: str, filename: str, revision: str | None = None
    ) -> str:
        assert (repo_id, filename, revision) == ("org/edge", "config.json", "v1")
        return str(config_file)

    def fake_auto_config(
        repo_id: str, trust_remote_code: bool = False, revision: str | None = None
    ) -> SimpleNamespace:
        architecture = (
            "Cosmos3EdgeForConditionalGeneration"
            if revision == "v1"
            else "UnsupportedArchitecture"
        )
        return SimpleNamespace(architectures=[architecture])

    def download(repo_id: str, revision: str | None = None) -> str:
        downloads.append((repo_id, revision))
        return str(tmp_path)

    monkeypatch.setattr("sglang_omni.utils.hf.hf_hub_download", fake_hub_download)
    monkeypatch.setattr(
        config_manager, "AutoConfig", SimpleNamespace(from_pretrained=fake_auto_config)
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    pipeline_config = config_manager.ConfigManager.from_model_path(
        "org/edge@v1", "umm"
    ).config
    assert type(pipeline_config) is Cosmos3UMMPipelineConfig
    assert downloads == []
    generation_kwargs = native_server_kwargs(pipeline_config.model_path, 0, {})
    reasoner_kwargs = native_chat_server_kwargs(pipeline_config.model_path, 1, {})
    assert downloads == [("org/edge", "v1"), ("org/edge", "v1")]
    for stage_kwargs in (generation_kwargs, reasoner_kwargs):
        assert stage_kwargs["model_path"] == str(tmp_path)
        assert stage_kwargs["revision"] == "v1"
        assert stage_kwargs["served_model_name"] == "org/edge"
