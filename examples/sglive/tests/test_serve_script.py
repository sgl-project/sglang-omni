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
@pytest.mark.parametrize(
    "own_python, peer_access", [(True, True), (True, False), (False, True)]
)
def test_router_server_gets_the_flags_for_newer_sglang_on_its_own_python_only(
    tmp_path: Path, own_python: bool, peer_access: bool
) -> None:
    (tmp_path / "src" / "sglang-omni").mkdir(parents=True)
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    for name in ("python", "sgl-omni"):
        program = tmp_path / "venv" / "bin" / name
        program.write_text(
            f'#!/bin/bash\n[ "$1" = -c ] && exit {int(not peer_access)}\n'
            'echo "$SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND" "$@"\n',
            newline="\n",
        )
        program.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LLM_PYTHON", "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND")
    }
    env["WORK_DIR"] = tmp_path.as_posix()
    if own_python:
        env["LLM_PYTHON"] = str(tmp_path / "venv" / "bin" / "python")
    subprocess.run(["bash", str(SCRIPT_PATH)], env=env, check=True, timeout=60)
    launch = (tmp_path / "logs" / "llm.log").read_text()
    assert "sglang.launch_server" in launch
    assert ("--speculative-algorithm EAGLE" in launch) is own_python
    assert ("--linear-attn-prefill-backend triton" in launch) is own_python
    assert launch.startswith("1 ") is own_python
    assert ("cuda_ipc" in launch) is (own_python and peer_access)


STUB = """#!/bin/bash
if [ "$1" = -c ]; then echo ${STUB_XPU_CARDS:?}; exit 0; fi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK-unset} $*" >> "$STUB_CALLS"
"""


def run(
    tmp_path: Path, **env: str
) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    launchers = tmp_path / "venv" / "bin"
    launchers.mkdir(parents=True)
    (tmp_path / "src" / "sglang-omni").mkdir(parents=True)
    for name in ("python", "sgl-omni"):
        (launchers / name).write_text(STUB)
        (launchers / name).chmod(0o755)
    calls = tmp_path / "calls"
    calls.touch()
    done = subprocess.run(
        ["bash", str(SCRIPT_PATH)],
        env={
            "PATH": os.environ["PATH"],
            "WORK_DIR": str(tmp_path),
            "STUB_CALLS": str(calls),
            **env,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    by_port = {
        line.split("--port ")[1].split()[0]: line
        for line in calls.read_text().splitlines()
    }
    return done, by_port


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
def test_cuda_placement_is_default(tmp_path: Path) -> None:
    done, calls = run(tmp_path)
    assert done.returncode == 0
    assert calls["28903"].startswith("CUDA_VISIBLE_DEVICES=2,3,4,5 ")
    assert calls["28902"].startswith("CUDA_VISIBLE_DEVICES=6 ")
    assert calls["28900"].startswith("CUDA_VISIBLE_DEVICES=0,1 ")
    assert "--perception.gpu 1 --talker.gpu 1 --speech.gpu 1" in calls["28900"]
    for call in calls.values():
        assert "xpu" not in call
        assert "--base-gpu-id" not in call
        assert ".gpu 5" not in call


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
def test_xpu_placement_uses_launcher_flags(tmp_path: Path) -> None:
    done, calls = run(
        tmp_path, SGLIVE_DEVICE="xpu", STUB_XPU_CARDS="6", ZE_AFFINITY_MASK=""
    )
    assert done.returncode == 0
    for call in calls.values():
        assert call.startswith("CUDA_VISIBLE_DEVICES=unset ZE_AFFINITY_MASK= ")
    assert "--tp 4 --base-gpu-id 0 " in calls["28903"]
    assert "--attention-backend intel_xpu" in calls["28903"]
    assert "--enable-priority-scheduling --disable-radix-cache" in calls["28903"]
    assert "--speculative-algorithm" not in calls["28903"]
    assert "--cuda-graph-backend-decode full" in calls["28903"]
    assert (
        "--asr.gpu 5 --asr.engine.disable_speculative_decoding true" in calls["28902"]
    )
    assert (
        "--thinker.gpu 4 --perception.gpu 5 --talker.gpu 5 --speech.gpu 5"
        in calls["28900"]
    )
    assert "--thinker.engine.attention_backend intel_xpu" in calls["28900"]
    assert "--talker.engine.attention_backend intel_xpu" in calls["28900"]


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
def test_xpu_placement_follows_card_overrides(tmp_path: Path) -> None:
    done, calls = run(
        tmp_path,
        SGLIVE_DEVICE="xpu",
        STUB_XPU_CARDS="8",
        LLM_BASE_GPU="2",
        FRONT_GPU="6",
        SHARED_GPU="7",
        ASR_GPU="1",
    )
    assert done.returncode == 0
    assert "--base-gpu-id 2 " in calls["28903"]
    assert "--asr.gpu 1 " in calls["28902"]
    assert (
        "--thinker.gpu 6 --perception.gpu 7 --talker.gpu 7 --speech.gpu 7"
        in calls["28900"]
    )


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
def test_xpu_keeps_the_prefix_cache_on_a_newer_sglang(tmp_path: Path) -> None:
    done, calls = run(
        tmp_path,
        SGLIVE_DEVICE="xpu",
        STUB_XPU_CARDS="6",
        LLM_PYTHON=str(tmp_path / "venv" / "bin" / "python"),
    )
    assert done.returncode == 0
    assert "--disable-radix-cache" not in calls["28903"]
    assert "--speculative-algorithm EAGLE" in calls["28903"]
    assert "--hybrid-cache-checkpoints-level 3" in calls["28903"]
    assert "--linear-attn-prefill-backend" not in calls["28903"]


@pytest.mark.skipif(sys.platform == "win32", reason="the script runs in a container")
@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"SGLIVE_DEVICE": "rocm"}, "SGLIVE_DEVICE must be cuda or xpu, got 'rocm'"),
        (
            {"SGLIVE_DEVICE": "xpu", "STUB_XPU_CARDS": "4"},
            "card 4 is not among the 4 visible XPU cards",
        ),
        (
            {
                "SGLIVE_DEVICE": "xpu",
                "STUB_XPU_CARDS": "6",
                "LLM_BASE_GPU": "3",
                "FRONT_GPU": "0",
                "SHARED_GPU": "1",
            },
            "Qwen3.8-27B needs cards 3-6, but only 6 XPU cards are visible",
        ),
        (
            {"SGLIVE_DEVICE": "xpu", "STUB_XPU_CARDS": "6", "SHARED_GPU": "3"},
            "card 3 overlaps Qwen3.8-27B on cards 0-3",
        ),
        (
            {"SGLIVE_DEVICE": "xpu", "STUB_XPU_CARDS": "6", "FRONT_GPU": "card4"},
            "card index 'card4' is not a non-negative integer",
        ),
    ],
)
def test_invalid_placement_starts_nothing(
    tmp_path: Path, env: dict[str, str], message: str
) -> None:
    done, calls = run(tmp_path, **env)
    assert done.returncode == 1
    assert message in done.stderr
    assert calls == {}
