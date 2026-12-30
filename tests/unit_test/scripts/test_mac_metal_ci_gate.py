# SPDX-License-Identifier: Apache-2.0
"""Mac Metal CI runs on the upstream nightly schedule and reports every golden."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"
METAL = yaml.safe_load((WORKFLOWS / "mac-metal-ci.yaml").read_text())
NIGHTLY = yaml.safe_load((WORKFLOWS / "voxt-nightly.yaml").read_text())


def test_only_the_upstream_nightly_schedule_runs_metal() -> None:
    caller = NIGHTLY["jobs"]["metal-tests"]
    assert "schedule" in NIGHTLY[True]
    assert caller["uses"] == "./.github/workflows/mac-metal-ci.yaml"
    assert "metal-tests" not in NIGHTLY["jobs"]["nightly"]["needs"]
    assert set(METAL[True]) == {"workflow_call"}
    job = METAL["jobs"]["mac-metal"]
    assert job["if"] == (
        "github.event_name == 'schedule' && github.repository == 'sgl-project/sglang-omni'"
    )
    assert METAL["permissions"] == {"contents": "read"}


@pytest.mark.parametrize("first_result", [0, 1])
def test_golden_failure_still_runs_the_other_models(
    tmp_path: Path, first_result: int
) -> None:
    """A core failure must reach the job result even after both extended checkers succeed."""
    step = next(
        step
        for step in METAL["jobs"]["mac-metal"]["steps"]
        if step.get("name") == "Run all golden checks"
    )
    ci = tmp_path / "sglang_omni_mlx/native/ci"
    for name in (
        "golden/core.json",
        "model_golden/ming3-audio-tiny.json",
        "model_golden/other.json",
    ):
        path = ci / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    python = tmp_path / "bin/python"
    python.parent.mkdir()
    python.write_text(
        '#!/bin/bash\ngolden=${!#}\necho "${1##*/} ${golden##*/}"\n'
        f'if [[ "$golden" == */core.json ]]; then exit {first_result}; fi\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env=dict(
            os.environ,
            TEST_VENV=str(tmp_path),
            NATIVE_RUNTIME_BIN="runtime",
            CI_DATA_ROOT="data",
            MAC_METAL_REPORT_DIR=str(tmp_path),
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == first_result, result.stdout + result.stderr
    assert "check_golden.py core.json" in result.stdout
    assert "ming3_audio_golden.py ming3-audio-tiny.json" in result.stdout
    assert "check_model_golden.py other.json" in result.stdout
