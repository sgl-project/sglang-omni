import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from sglang_omni.config.manager import ConfigManager

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples/streaming_cascade/inkling_chat_service.sh"
)


def test_musa_install_preserves_existing_venv(tmp_path):
    marker = tmp_path / ".sglang-commit"
    marker.write_text("existing MUSA environment")
    env = dict(os.environ, INKLING_VENV=str(tmp_path), INKLING_MUSA_PYTHON="prebuilt")
    result = subprocess.run(["bash", SCRIPT, "install"], env=env, capture_output=True)
    assert result.returncode == 1
    assert b"install only builds the CUDA venv" in result.stderr
    assert marker.read_text() == "existing MUSA environment"


def test_musa_serve_preserves_checkpoint_and_speculation_arguments(tmp_path):
    probe = tmp_path / "interpreter"
    probe.write_text('#!/bin/sh\nshift 2\nprintf "%s\\0" "$@"\n')
    probe.chmod(0o700)
    args = ["--model-path", "Inkling path", "--speculative-algorithm", "DSPARK"]
    result = subprocess.run(
        ["bash", SCRIPT, "serve", *args],
        env=dict(os.environ, INKLING_MUSA_PYTHON=str(probe)),
        check=True,
        capture_output=True,
    )
    assert result.stdout.decode().split("\0") == [*args, ""]


@pytest.mark.parametrize("mode", ["speech", "tool"])
@pytest.mark.parametrize("identify_by", ["checkpoint", "name", "qwen"])
def test_qwen_profile_only_renders_compatible_chat(tmp_path, mode, identify_by):
    model_name = (
        "thinkingmachines/Inkling-2-Mini" if identify_by == "name" else "local-chat"
    )
    architecture = (
        "Inkling2LoopForConditionalGeneration"
        if identify_by == "checkpoint"
        else "Qwen3ForCausalLM"
    )
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    output = tmp_path / "launch.yaml"
    renderer = SCRIPT.parent / "s5000" / "render_profile.py"
    command = [sys.executable, str(renderer), mode, "--chat-model-name", model_name]
    for service in ("chat", "asr", "tts"):
        command.extend([f"--{service}", str(tmp_path)])
    result = subprocess.run(
        [*command, "--output", str(output)], capture_output=True, text=True
    )
    if identify_by == "qwen":
        assert result.returncode == 0, result.stderr
        graph = ConfigManager.from_file(str(output)).config.component_graph()
        assert graph.node("llm").component.model == model_name
        assert (
            yaml.safe_load(output.read_text())["session_nodes"]["llm"]["model"]
            == model_name
        )
    else:
        assert result.returncode == 2
        assert "inkling_chat_service.sh" in result.stderr
        assert not output.exists()
