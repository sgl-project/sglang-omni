# SPDX-License-Identifier: Apache-2.0
"""Manifest-selected D2 session contracts at the serving entry point."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import constants
from typer.testing import CliRunner

from sglang_omni.cli import app
from sglang_omni.client.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import (
    resolve_stage_factory_args,
    resolve_stage_factory_kwargs,
)
from sglang_omni.models.qwen3_omni_d2.config import Qwen3OmniD2PipelineConfig
from sglang_omni.models.qwen3_omni_d2.runtime import Qwen3OmniD2Runtime
from sglang_omni.models.qwen3_omni_d2.stages import create_scheduler
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.imports import import_string


@pytest.mark.parametrize(
    ("arguments", "expected_language"),
    [
        ([], "zh"),
        (["--language=zh"], "zh"),
        (["language=zh"], "zh"),
        (["--language", "auto"], "auto"),
        (["--language=fr"], None),
    ],
)
def test_serve_selects_d2_output_language(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    expected_language: str | None,
) -> None:
    (tmp_path / "d2.json").write_text(
        json.dumps({"format": "d2.release.v1", "family": "qwen", "latency_ms": 80})
    )
    launch = Mock()
    monkeypatch.setattr("sglang_omni.cli.serve.launch_server", launch)
    result = CliRunner().invoke(
        app, ["serve", "--model-path", str(tmp_path), "--enable-realtime", *arguments]
    )
    if expected_language is None:
        assert result.exit_code == 2, result.output
        assert "language" in result.output
        launch.assert_not_called()
    else:
        assert result.exit_code == 0, result.output
        config = launch.call_args.args[0]
        assert config.language == expected_language
        kwargs = resolve_stage_factory_kwargs(config.stage_named("duplex"), config)
        assert kwargs["language"] == expected_language


def test_manifest_selects_the_80ms_realtime_session(tmp_path: Path) -> None:
    (tmp_path / "d2.json").write_text(
        json.dumps({"format": "d2.release.v1", "family": "qwen", "latency_ms": 80})
    )
    config = ConfigManager.from_model_path(str(tmp_path)).config
    assert isinstance(config, Qwen3OmniD2PipelineConfig)
    client = Client(Mock())
    deployment = import_string(config.realtime_deployment_factory)(client, config)
    assert deployment.max_connections == 1
    with TestClient(
        create_app(client, model_name="d2", realtime_deployment=deployment)
    ) as http:
        capabilities = http.get("/v1/realtime/capabilities").json()
        assert capabilities["native_full_duplex"]
        assert capabilities["native_unit_ms"] == 80
        assert capabilities["input_audio_format"] == {
            "type": "audio/pcm",
            "rate": 16000,
        }
        assert capabilities["output_audio_format"] == {
            "type": "audio/pcm",
            "rate": 24000,
        }
        assert capabilities["supports_server_interrupt"]
        assert not capabilities["supports_cancel"]
        assert not capabilities["supports_custom_instructions"]
        with http.websocket_connect("/v1/realtime") as websocket:
            assert websocket.receive_json()["type"] == "session.created"
            websocket.send_json(
                {
                    "event_id": "custom-prompt",
                    "type": "session.update",
                    "session": {"instructions": "Read aloud."},
                }
            )
            rejection = websocket.receive_json()
            assert rejection["type"] == "error"
            assert rejection["error"]["code"] == "not_applicable"


def test_slot_capacity_reaches_both_the_runtime_factory_and_realtime_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "d2.json").write_text(
        json.dumps({"format": "d2.release.v1", "family": "qwen", "latency_ms": 80})
    )
    launch = Mock()
    monkeypatch.setattr("sglang_omni.cli.serve.launch_server", launch)
    result = CliRunner().invoke(
        app,
        [
            "serve",
            "--model-path",
            str(tmp_path),
            "--enable-realtime",
            "--duplex.factory.max_sessions=2",
        ],
    )
    assert result.exit_code == 0, result.output
    config = launch.call_args.args[0]
    kwargs = resolve_stage_factory_args(config.stage_named("duplex"), config)
    assert kwargs["max_sessions"] == 2
    deployment = import_string(config.realtime_deployment_factory)(
        Client(Mock()), config
    )
    assert deployment.max_connections == 2


@pytest.mark.parametrize(
    ("family", "interval_ms", "message"),
    [
        ("llama", 80, "Could not resolve model architecture"),
        ("qwen", 100, "Only the 80 ms Qwen3-Omni D2 release"),
        ("qwen", 320, "Only the 80 ms Qwen3-Omni D2 release"),
    ],
)
def test_other_release_formats_do_not_select_qwen_d2(
    tmp_path: Path, family: str, interval_ms: int, message: str
) -> None:
    (tmp_path / "d2.json").write_text(
        json.dumps(
            {"format": "d2.release.v1", "family": family, "latency_ms": interval_ms}
        )
    )
    with pytest.raises(ValueError, match=message):
        ConfigManager.from_model_path(str(tmp_path))


def test_cached_release_serves_without_repository_metadata_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline startup used to fetch .gitattributes despite both weights being cached."""
    revision = "1" * 40
    repository = tmp_path / "models--example--d2"
    snapshot = repository / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "d2.json").write_text(
        json.dumps({"format": "d2.release.v1", "family": "qwen", "latency_ms": 80})
    )
    for weight_filename in ("d2.safetensors", "encoder.safetensors"):
        (snapshot / weight_filename).write_bytes(b"weights")
    tree_files = {
        path.name: {"size": path.stat().st_size, "blob_id": None}
        for path in snapshot.iterdir()
    }
    tree_files[".gitattributes"] = {"size": 100, "blob_id": None}
    (repository / "trees").mkdir()
    (repository / "trees" / f"{revision}.json").write_text(
        json.dumps({"format_version": 1, "files": tree_files})
    )
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    runtime = Mock(spec=Qwen3OmniD2Runtime)
    load_runtime = Mock(return_value=runtime)
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni_d2.stages.Qwen3OmniD2Runtime", load_runtime
    )

    scheduler = create_scheduler(
        f"example/d2@{revision}",
        device="cpu",
        kv_budget=128,
        seed=1,
        language="auto",
    )
    assert load_runtime.call_args.kwargs["model_path"] == str(snapshot)
    assert load_runtime.call_args.kwargs["language"] == "auto"
    scheduler.warm_up_serving_thread()
    runtime.warm_up.assert_called_once_with()
