# SPDX-License-Identifier: Apache-2.0
"""Mac Metal CI only evaluates Voxt speech recognition on the upstream nightly schedule."""

from pathlib import Path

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


def test_metal_runs_only_the_voxt_asr_evaluation() -> None:
    steps = METAL["jobs"]["mac-metal"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    assert "^TestEvalFinal$" in commands
    assert "pytest" not in commands
    assert "golden" not in commands
    assert "qwen3_asr_auto_language_test" not in commands
    assert "fishaudio_drama3_voice" not in commands
