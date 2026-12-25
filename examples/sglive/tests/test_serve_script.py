import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "serve_models.sh"
SCRIPT = SCRIPT_PATH.read_text()


def test_router_server_runs_with_priority_and_its_own_python() -> None:
    launch = next(
        line for line in SCRIPT.splitlines() if "sglang.launch_server" in line
    )
    assert "--enable-priority-scheduling" in launch
    assert "$LLM_PY " in launch and "LLM_PY=${LLM_PYTHON:-$V/bin/python}" in SCRIPT


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
@pytest.mark.parametrize("own_python", [True, False])
def test_router_server_drafts_with_the_mtp_head_on_its_own_python_only(
    tmp_path: Path, own_python: bool
) -> None:
    (tmp_path / "src" / "sglang-omni").mkdir(parents=True)
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    for name in ("python", "sgl-omni"):
        program = tmp_path / "venv" / "bin" / name
        program.write_text('#!/bin/bash\necho "$@"\n', newline="\n")
        program.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "LLM_PYTHON"}
    env["WORK_DIR"] = tmp_path.as_posix()
    if own_python:
        env["LLM_PYTHON"] = str(tmp_path / "venv" / "bin" / "python")
    subprocess.run(["bash", str(SCRIPT_PATH)], env=env, check=True, timeout=60)
    launch = (tmp_path / "logs" / "llm.log").read_text()
    assert "sglang.launch_server" in launch
    assert ("--speculative-algorithm EAGLE" in launch) is own_python
