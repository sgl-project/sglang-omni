"""Exercise the generated profile, without starting its external model servers."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("mode", ["speech", "tool"])
@pytest.mark.parametrize("identify_by", ["checkpoint", "name"])
def test_qwen_profile_rejects_inkling_before_writing(tmp_path, mode, identify_by):
    checkpoint = (
        {"architectures": ["Inkling2LoopForConditionalGeneration"]}
        if identify_by == "checkpoint"
        else {}
    )
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    output = tmp_path / "launch.yaml"
    script = Path("examples/streaming_cascade/s5000/render_profile.py")
    command = [sys.executable, str(script), mode, "--output", str(output)]
    for service in ("chat", "asr", "tts"):
        command.extend([f"--{service}", str(tmp_path)])
    if identify_by == "name":
        command.extend(["--chat-model-name", "thinkingmachines/Inkling-2-Mini"])
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert "inkling_chat_service.sh" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("method", ["asr", "forced"])
def test_dialog_prefill_and_caption_alignment_are_independent(tmp_path, method):
    (tmp_path / "config.json").write_text("{}")
    output = tmp_path / "speech.yaml"
    script = Path("examples/streaming_cascade/s5000/render_profile.py")
    for prefill in (True, False):
        command = [sys.executable, str(script), "speech", "--output", str(output)]
        for service in ("chat", "asr", "tts"):
            command.extend([f"--{service}", str(tmp_path)])
        if prefill:
            command.append("--prefill-history")
        if method == "forced":
            command.extend(["--alignment-url", "http://alignment.test"])
        subprocess.run(command, check=True)
        nodes = yaml.safe_load(output.read_text())["session_nodes"]
        assert nodes["dialog"].get("prefill_history", False) is prefill
        assert nodes["aligner"]["method"] == method
