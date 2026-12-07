"""Exercise the generated profile, without starting its external model servers."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml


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
