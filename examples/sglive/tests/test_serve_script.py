import os
import subprocess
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


def test_cuda_placement_is_default(tmp_path):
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


def test_xpu_placement_uses_launcher_flags(tmp_path):
    done, calls = run(
        tmp_path, SGLIVE_DEVICE="xpu", STUB_XPU_CARDS="6", ZE_AFFINITY_MASK=""
    )
    assert done.returncode == 0
    for call in calls.values():
        assert call.startswith("CUDA_VISIBLE_DEVICES=unset ZE_AFFINITY_MASK= ")
    assert "--tp 4 --base-gpu-id 0 " in calls["28903"]
    assert "--attention-backend intel_xpu --disable-radix-cache" in calls["28903"]
    assert "--enable-priority-scheduling" in calls["28903"]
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


def test_xpu_placement_follows_card_overrides(tmp_path):
    done, calls = run(
        tmp_path,
        SGLIVE_DEVICE="xpu",
        STUB_XPU_CARDS="8",
        LLM_BASE_GPU="2",
        FRONT_GPU="6",
        SHARED_GPU="7",
    )
    assert done.returncode == 0
    assert "--base-gpu-id 2 " in calls["28903"]
    assert "--asr.gpu 7 " in calls["28902"]
    assert (
        "--thinker.gpu 6 --perception.gpu 7 --talker.gpu 7 --speech.gpu 7"
        in calls["28900"]
    )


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
def test_invalid_placement_starts_nothing(tmp_path, env, message):
    done, calls = run(tmp_path, **env)
    assert done.returncode == 1
    assert message in done.stderr
    assert calls == {}
