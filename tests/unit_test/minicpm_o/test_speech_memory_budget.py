# SPDX-License-Identifier: Apache-2.0
"""The speech pipeline's thinker and talker size their KV pools from fixed shares of the card."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from sglang_omni.cli import app
from sglang_omni.config.runtime import resolve_stage_factory_arg_defaults
from sglang_omni.models.minicpm_o import config as minicpm_o_config
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)


def serve_speech(monkeypatch: pytest.MonkeyPatch, *arguments: str):
    monkeypatch.setattr(
        "sglang_omni.config.manager.resolve_config_cls_for_model_path",
        lambda model_path, variant=None: MiniCPMOSpeechPipelineConfig,
    )
    launch_server = Mock()
    monkeypatch.setattr("sglang_omni.cli.serve.launch_server", launch_server)
    result = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb"}).invoke(
        app, ["serve", "--model-path", "unused", *arguments]
    )
    assert result.exit_code == 0, result.output
    return launch_server.call_args.args[0]


def test_speech_engines_get_a_budget_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = serve_speech(monkeypatch)

    thinker = config.stage_named("thinker")
    talker = config.stage_named("talker")
    # Without a budget each engine sizes its KV pool from the memory free when it loads.
    assert thinker.gpu_memory_fraction is not None
    assert talker.gpu_memory_fraction is not None
    assert (
        thinker.gpu_memory_fraction
        == minicpm_o_config.SPEECH_THINKER_GPU_MEMORY_FRACTION
    )
    assert (
        talker.gpu_memory_fraction == minicpm_o_config.SPEECH_TALKER_GPU_MEMORY_FRACTION
    )
    # The engine factory receives the budget as its total_gpu_memory_fraction.
    assert (
        resolve_stage_factory_arg_defaults(thinker, config)["total_gpu_memory_fraction"]
        == minicpm_o_config.SPEECH_THINKER_GPU_MEMORY_FRACTION
    )


@pytest.mark.parametrize(
    "arguments",
    [
        # The omni CI fixture's speech flags.
        (
            "--thinker.engine.mem_fraction_static",
            "0.55",
            "--talker.engine.mem_fraction_static",
            "0.15",
        ),
        # The XPU recipe's flags.
        (
            "--thinker.engine.mem_fraction_static",
            "0.80",
            "--talker.engine.max_total_tokens",
            "8192",
        ),
        (
            "--thinker.engine.kv_cache_bytes",
            "32GiB",
            "--talker.engine.kv_cache_bytes",
            "8GiB",
        ),
    ],
)
def test_written_engine_memory_keeps_its_meaning(
    monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...]
) -> None:
    config = serve_speech(monkeypatch, *arguments)

    assert config.stage_named("thinker").gpu_memory_fraction is None
    assert config.stage_named("talker").gpu_memory_fraction is None


def test_written_budget_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    config = serve_speech(monkeypatch, "--thinker.gpu_memory_fraction", "0.4")

    assert config.stage_named("thinker").gpu_memory_fraction == 0.4
    assert (
        config.stage_named("talker").gpu_memory_fraction
        == minicpm_o_config.SPEECH_TALKER_GPU_MEMORY_FRACTION
    )


def test_text_pipeline_keeps_free_memory_sizing() -> None:
    config = MiniCPMOPipelineConfig(model_path="unused")

    assert config.stage_named("thinker").gpu_memory_fraction is None
