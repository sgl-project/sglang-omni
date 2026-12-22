from pathlib import Path

SCRIPT = (Path(__file__).parent.parent / "scripts" / "serve_models.sh").read_text()


def test_router_server_runs_with_priority_and_its_own_python() -> None:
    launch = next(
        line for line in SCRIPT.splitlines() if "sglang.launch_server" in line
    )
    assert "--enable-priority-scheduling" in launch
    assert "$LLM_PY " in launch and "LLM_PY=${LLM_PYTHON:-$V/bin/python}" in SCRIPT
