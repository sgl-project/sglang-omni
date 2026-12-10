# SPDX-License-Identifier: Apache-2.0
"""Worker Prometheus metrics exposed on the Omni service port."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from httpx import Response
from prometheus_client import CollectorRegistry, multiprocess
from prometheus_client.parser import text_string_to_metric_families
from typer.testing import CliRunner

from sglang_omni.cli import app
from sglang_omni.cli.config import config_app
from sglang_omni.config import PipelineConfig
from sglang_omni.config.runtime import apply_engine_writes
from sglang_omni.config.schema import FactoryArgs
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.models.sensenova_u1.config import SenseNovaU1PipelineConfig
from sglang_omni.serve import launcher


class RunnerStarted(Exception):
    """Stops the launcher before starting stage processes or serving HTTP."""


@pytest.fixture(autouse=True)
def isolate_server_environment() -> Iterator[None]:
    with patch.dict(os.environ):
        os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("writes", "labels"),
    [
        ({}, {}),
        (
            {"stages.thinker.engine.enable_metrics": True},
            {"thinker": {"stage": "thinker"}},
        ),
        (
            {
                "stages.thinker.engine.enable_metrics": True,
                "stages.talker.engine.enable_metrics": True,
            },
            {"thinker": {"stage": "thinker"}, "talker": {"stage": "talker"}},
        ),
        (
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
    ids=["off", "thinker", "thinker-and-talker", "shared-stage-label"],
)
async def test_run_server_labels_each_metrics_stage_with_its_name(
    monkeypatch: pytest.MonkeyPatch,
    writes: dict[str, object],
    labels: dict[str, dict[str, str]],
) -> None:
    """MiniCPM-o's thinker and talker share a model path, so only the stage label tells their series apart."""
    started: list[PipelineConfig] = []

    def start_runner(pipeline_config: PipelineConfig) -> None:
        started.append(pipeline_config)
        raise RunnerStarted

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "export_server_port", lambda port: None)
    monkeypatch.setattr(launcher, "set_prometheus_multiproc_dir", lambda: None)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", start_runner)
    config = apply_engine_writes(
        MiniCPMOSpeechPipelineConfig(model_path="openbmb/MiniCPM-o-4_5"), writes
    )
    with pytest.raises(RunnerStarted):
        await launcher.run_server(config)
    (launched,) = started
    for stage_name in ("thinker", "talker"):
        assert launched.stage_named(stage_name).engine.overrides().get(
            "extra_metric_labels"
        ) == labels.get(stage_name)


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


@pytest.fixture
def metrics_server() -> Iterator[tuple[MagicMock, list[Response]]]:
    """Scrape the live ASGI app with model processes and the network listener replaced."""
    responses: list[Response] = []

    async def scrape(server: launcher.PipelineUvicornServer) -> None:
        with TestClient(server.config.app) as client:
            responses.append(client.get("/metrics", follow_redirects=False))

    async def wait_for_failure() -> None:
        await asyncio.Event().wait()

    with (
        patch.object(launcher, "MultiProcessPipelineRunner", autospec=True) as runner,
        patch.object(launcher.uvicorn.Config, "configure_logging"),
        patch.object(launcher.PipelineUvicornServer, "serve", scrape),
    ):
        runner.return_value.wait_failed.side_effect = wait_for_failure
        yield runner, responses


@pytest.mark.parametrize(
    ("engine_metrics", "diffusion_metrics", "directory_settings"),
    [
        (False, False, {}),
        (True, False, {}),
        (False, True, {"PROMETHEUS_MULTIPROC_DIR": "."}),
        (True, True, {"PROMETHEUS_MULTIPROC_DIR": "."}),
        (False, True, {}),
    ],
    ids=["off", "engine", "diffusion", "both", "diffusion-default-directory"],
)
def test_scrape_configured_worker_metrics(
    tmp_path: Path,
    metrics_server: tuple[MagicMock, list[Response]],
    engine_metrics: bool,
    diffusion_metrics: bool,
    directory_settings: dict[str, str],
) -> None:
    """The public port must expose native worker samples even with no SRT metrics."""
    runner, responses = metrics_server
    config_path = tmp_path / "cosmos3.yaml"
    config_path.write_text(
        f"""config_cls: Cosmos3UMMPipelineConfig
model_path: test
stages:
  reasoner:
    engine: {{enable_metrics: {engine_metrics}}}
  generation:
    factory: {{server_args_overrides: {{enable_metrics: {diffusion_metrics}}}}}
"""
    )
    directory_environment = {
        key: str(tmp_path / name) for key, name in directory_settings.items()
    }
    for directory in directory_environment.values():
        Path(directory).mkdir(exist_ok=True)
    os.environ.update(directory_environment)

    def start_workers(*, timeout: float) -> None:
        launched_config = runner.call_args.args[0]
        if launched_config.stage_named("generation").factory.server_args_overrides[
            "enable_metrics"
        ]:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics, configure_metrics\n"
                    "configure_metrics()\n"
                    "metrics = DiffusionMetrics(role='monolithic', replica='local')\n"
                    "metrics.enqueue('request', is_warmup=False)\n"
                    "metrics.finish('request', error=False)",
                ],
                check=True,
                timeout=timeout,
            )
        engine_args = launched_config.stage_named("reasoner").engine.overrides()
        if engine_args["enable_metrics"]:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys\nfrom sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector\n"
                    "RadixCacheMetricsCollector({'stage': sys.argv[1]}).increment_eviction_num_tokens(1)",
                    engine_args["extra_metric_labels"]["stage"],
                ],
                check=True,
                timeout=timeout,
            )

    runner.return_value.start.side_effect = start_workers
    with (
        patch("sglang_omni.cli.serve.logging"),
        patch("sglang_omni.cli.serve.configure_dependency_loggers"),
        patch("sglang_omni.cli.serve.exit_without_teardown"),
    ):
        app(
            [
                "serve",
                "--config",
                str(config_path),
                "--port",
                "0",
                "--skip-server-warmup",
            ],
            standalone_mode=False,
        )
    (response,) = responses
    if not (engine_metrics or diffusion_metrics):
        assert response.status_code == 404
        return
    assert response.status_code == 200
    diffusion_labels = {
        "role": "monolithic",
        "replica": "local",
        "status": "success",
        "is_warmup": "false",
    }

    def samples_named(name: str) -> list[tuple[dict[str, str], float]]:
        return [
            (sample.labels, sample.value)
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
            if sample.name == name
        ]

    assert samples_named("sglang:evicted_tokens_total") == (
        [({"stage": "reasoner"}, 1)] if engine_metrics else []
    )
    diffusion_counter = "sglang:diffusion_requests_total"
    assert samples_named(diffusion_counter) == (
        [(diffusion_labels, 1)] if diffusion_metrics else []
    )
    if directory_settings:
        assert config_path.is_file()
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=tmp_path)
        assert registry.get_sample_value(diffusion_counter, diffusion_labels) == 1
    else:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factory_path", "overrides", "expected"),
    [
        (None, {"num_gpus": 1}, True),
        (None, {"enable_metrics": False}, False),
        (None, None, False),
        (
            "tests.unit_test.fixtures.pipeline_fakes.runtime_factory",
            {"enable_metrics": True},
            False,
        ),
    ],
    ids=["inherit", "disable", "clear", "other-factory"],
)
async def test_native_metrics_respect_factory_defaults(
    factory_path: str | None,
    overrides: dict[str, int | bool] | None,
    expected: bool,
) -> None:
    """Launcher metrics must follow the settings used to build the diffusion worker."""
    config = SenseNovaU1PipelineConfig(model_path="test")
    stage = config.stage_named("generation")
    stage.factory_path = factory_path or stage.factory_path
    stage.factory = FactoryArgs(server_args_overrides=overrides)

    def start_runner(pipeline_config: PipelineConfig) -> None:
        assert ("PROMETHEUS_MULTIPROC_DIR" in os.environ) is expected
        raise RunnerStarted

    with (
        patch.object(
            SenseNovaU1PipelineConfig,
            "stage_factory_kwargs",
            return_value={"server_args_overrides": {"enable_metrics": True}},
        ),
        patch.object(launcher, "MultiProcessPipelineRunner", start_runner),
        pytest.raises(RunnerStarted),
    ):
        await launcher.run_server(config, port=0)
