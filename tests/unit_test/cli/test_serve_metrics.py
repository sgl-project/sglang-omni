# SPDX-License-Identifier: Apache-2.0
"""Service and engine metrics share the public Prometheus endpoint."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from sglang_omni.cli import app
from sglang_omni.cli.config import config_app
from sglang_omni.config import PipelineConfig
from sglang_omni.config.runtime import apply_engine_writes
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.serve import launcher


class RunnerStarted(Exception):
    """Stops the launcher at the pipeline or HTTP server boundary."""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_metrics", "writes", "labels"),
    [
        (False, {}, {}),
        (True, {}, {}),
        (
            False,
            {"stages.thinker.engine.enable_metrics": True},
            {"thinker": {"stage": "thinker"}},
        ),
        (
            True,
            {
                "stages.thinker.engine.enable_metrics": True,
                "stages.talker.engine.enable_metrics": True,
            },
            {"thinker": {"stage": "thinker"}, "talker": {"stage": "talker"}},
        ),
        (
            False,
            {
                f"stages.{name}.engine.{key}": value
                for name in ("thinker", "talker")
                for key, value in (
                    ("enable_metrics", True),
                    ("extra_metric_labels", {"stage": "shared", "team": "a"}),
                )
            },
            {
                "thinker": {"stage": "thinker", "team": "a"},
                "talker": {"stage": "talker", "team": "a"},
            },
        ),
    ],
    ids=["off", "service-only", "thinker", "service-and-engines", "shared-stage-label"],
)
async def test_run_server_labels_each_metrics_stage_with_its_name(
    monkeypatch: pytest.MonkeyPatch,
    service_metrics: bool,
    writes: dict[str, object],
    labels: dict[str, dict[str, str]],
) -> None:
    """MiniCPM-o's thinker and talker share a model path, so only the stage label tells their series apart."""
    started: list[PipelineConfig] = []
    setup_directory = Mock()
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)

    def start_runner(pipeline_config: PipelineConfig) -> None:
        assert setup_directory.call_count == int(service_metrics or bool(labels))
        started.append(pipeline_config)
        raise RunnerStarted

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "export_server_port", lambda port: None)
    monkeypatch.setattr(launcher, "set_prometheus_multiproc_dir", setup_directory)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", start_runner)
    config = apply_engine_writes(
        MiniCPMOSpeechPipelineConfig(model_path="openbmb/MiniCPM-o-4_5"), writes
    )
    with pytest.raises(RunnerStarted):
        await launcher.run_server(config, enable_metrics=service_metrics)
    (launched,) = started
    for stage_name in ("thinker", "talker"):
        assert launched.stage_named(stage_name).engine.overrides().get(
            "extra_metric_labels"
        ) == labels.get(stage_name)


def scrape_image_service(config_path: str, expected_status: int) -> None:
    arguments = ["serve", "--config", config_path, "--enable-metrics", "--port", "0"]
    outcome = {400: "client_error", 503: "server_error"}[expected_status]

    def start_worker(*, timeout: float) -> None:
        pipeline_config = runner.call_args.args[0]
        runner.return_value.stage_http_routes = [
            (stage.name, stage.http_routes, config_path + ".sock")
            for stage in pipeline_config.stages
            if stage.http_routes
        ]
        worker = (
            "from prometheus_client import Counter\n"
            "Counter('test_worker', 'Child requests').inc()"
        )
        subprocess.run([sys.executable, "-c", worker], check=True, timeout=timeout)

    with (
        patch.object(launcher, "MultiProcessPipelineRunner", autospec=True) as runner,
        patch.object(
            launcher, "PipelineUvicornServer", side_effect=RunnerStarted
        ) as server,
        patch(
            "sglang_omni.cli.serve.exit_without_teardown", side_effect=AssertionError
        ),
    ):
        runner.return_value.start.side_effect = start_worker
        for expected_count in (1, 2):
            with pytest.raises(RunnerStarted):
                app(arguments, standalone_mode=False)

            with TestClient(server.call_args.args[0].app) as client:
                generated = client.post(
                    "/v1/images/generations", json={"prompt": "Draw", "n": 2}
                )
                assert generated.status_code == expected_status
                for _ in range(2):
                    response = client.get("/metrics", follow_redirects=False)
                    assert response.status_code == 200
                    assert (
                        f'sglang_omni:image_requests_total{{outcome="{outcome}"}} {expected_count}.0'
                        in response.text
                    )
                    assert f"test_worker_total {expected_count}.0" in response.text


@pytest.mark.parametrize(
    ("config_class", "expected_status"),
    [("SenseNovaU1PipelineConfig", 503), ("LLaDA2UniOmniPipelineConfig", 400)],
)
def test_image_cli_scrapes_frontend_and_worker_metrics(
    tmp_path: Path, pytestconfig: pytest.Config, config_class: str, expected_status: int
) -> None:
    """Restarting the server in one interpreter keeps frontend and worker counters available."""
    config_path = tmp_path / "model.yaml"
    config_path.write_text(f"config_cls: {config_class}\nmodel_path: test\n")
    environment = os.environ.copy()
    environment.pop("PROMETHEUS_MULTIPROC_DIR", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.unit_test.cli.test_serve_metrics import scrape_image_service; "
            "import sys; scrape_image_service(sys.argv[1], int(sys.argv[2]))",
            str(config_path),
            str(expected_status),
        ],
        cwd=pytestconfig.rootpath,
        env=environment,
        check=True,
        timeout=90,
    )


def test_config_resolve_and_explain_show_the_stage_label(tmp_path: Path) -> None:
    config_path = tmp_path / "minicpm_o.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "MiniCPMOSpeechPipelineConfig",
                "model_path": "openbmb/MiniCPM-o-4_5",
            }
        )
    )
    source_args = [
        "--config",
        str(config_path),
        "--thinker.engine.enable_metrics",
        "true",
    ]
    resolved = CliRunner().invoke(config_app, ["resolve", *source_args])
    assert resolved.exit_code == 0, resolved.output
    thinker = yaml.safe_load(resolved.stdout)["stages"]["thinker"]
    assert thinker["engine"]["extra_metric_labels"] == {"stage": "thinker"}
    explained = CliRunner().invoke(
        config_app,
        ["explain", "stages.thinker.engine.extra_metric_labels", *source_args],
    )
    assert explained.exit_code == 0, explained.output
    assert "the stage's name as its metrics label, added at launch" in explained.stdout
