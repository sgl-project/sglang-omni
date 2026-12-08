# SPDX-License-Identifier: Apache-2.0
"""Each engine stage that exports Prometheus metrics is labeled with its stage name."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from sglang_omni.cli.config import config_app
from sglang_omni.config import PipelineConfig
from sglang_omni.config.runtime import apply_engine_writes
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.serve import launcher


class RunnerStarted(Exception):
    """Stops run_server where the stage processes would start."""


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
