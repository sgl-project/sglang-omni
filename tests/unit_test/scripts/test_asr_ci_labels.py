# SPDX-License-Identifier: Apache-2.0
"""An ASR model label must select only the ASR jobs that test its model, on that model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LABEL_RESOLVER = REPO_ROOT / ".github/scripts/resolve_ci_labels.py"


def run_label_resolver(
    labels: list[str], output_path: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(LABEL_RESOLVER),
            "resolve",
            "--labels-json",
            json.dumps(labels),
            "--seed",
            "arkasr-ci",
            "--github-output",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "labels, expected_status, expected_output",
    [
        (
            ["run-ark-asr-3b"],
            0,
            [
                "run_asr_multi_speaker=false",
                "run_asr_seedtts=true",
                "asr_seedtts_ci_model=ark",
                "run_asr_realtime=false",
                "run_self_hosted=true",
            ],
        ),
        (
            ["run-asr-ci", "run-ark-asr-3b"],
            0,
            [
                "run_asr_multi_speaker=true",
                "run_asr_seedtts=true",
                "asr_seedtts_ci_model=ark",
                "run_asr_realtime=true",
            ],
        ),
        (
            ["run-asr-ci", "run-ark-asr-3b", "run-fun-asr-nano-2512"],
            1,
            ["run-ark-asr-3b", "run-fun-asr-nano-2512"],
        ),
    ],
)
def test_arkasr_label_selects_only_the_requested_asr_preset(
    labels: list[str],
    expected_status: int,
    expected_output: list[str],
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "github-output"
    result = run_label_resolver(labels, output_path)
    assert result.returncode == expected_status, result.stdout + result.stderr
    for expected in expected_output:
        assert expected in result.stdout
    if expected_status == 0:
        assert "asr_seedtts_ci_model=ark" in output_path.read_text().splitlines()
    else:
        assert not output_path.exists()


def test_qwen3_asr_label_runs_seedtts_and_realtime_jobs_on_qwen3(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "github-output"
    result = run_label_resolver(["run-qwen3-asr-1.7b"], output_path)
    assert result.returncode == 0, result.stdout + result.stderr
    output_lines = output_path.read_text().splitlines()
    for expected in (
        "run_asr_multi_speaker=false",
        "run_asr_seedtts=true",
        "asr_seedtts_ci_model=qwen3",
        "run_asr_realtime=true",
        "asr_realtime_ci_model=qwen3",
    ):
        assert expected in output_lines
