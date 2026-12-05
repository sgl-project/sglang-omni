import os
import subprocess
from pathlib import Path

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
