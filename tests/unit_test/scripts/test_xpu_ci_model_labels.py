# SPDX-License-Identifier: Apache-2.0
"""With run-intel-xpu-ci, a model label also runs that model's tests in XPU CI."""

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load(
    (REPO_ROOT / ".github/workflows/omni-xpu-ci.yaml").read_text()
)
PREFLIGHT_STEPS = {
    step["name"]: step for step in WORKFLOW["jobs"]["preflight"]["steps"]
}
XPU_CI_STEPS = {step["name"]: step for step in WORKFLOW["jobs"]["xpu-ci"]["steps"]}
XPU_PATH_FILTER_PATTERNS = tuple(
    yaml.safe_load(
        next(
            step["with"]["filters"]
            for step in WORKFLOW["jobs"]["check-changes"]["steps"]
            if step.get("id") == "filter"
        )
    )["xpu"]
)


def starts_xpu_ci(changed_path: str) -> bool:
    """fnmatchcase matches the filter's dir/** and exact paths as paths-filter does."""
    return any(
        fnmatchcase(changed_path, pattern) for pattern in XPU_PATH_FILTER_PATTERNS
    )


@pytest.fixture(scope="module")
def resolver() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
        yield importlib.import_module("resolve_ci_labels")
        sys.modules.pop("resolve_ci_labels")


@pytest.mark.parametrize(
    "model_target,stage_name,preset,test_path",
    [
        ("ark-asr", "asr_seedtts", "ark", "tests/unit_test/arkasr"),
        ("qwen3-asr", "asr_seedtts", "qwen3", "tests/unit_test/qwen3_asr"),
        ("whisper-asr", "asr_seedtts", "whisper", "tests/unit_test/whisper_asr"),
        ("qwen3-tts", "tts", "qwen3-tts", "tests/unit_test/qwen3_tts"),
        (
            "qwen3-tts-custom-voice",
            "tts",
            "qwen3-tts-custom-voice",
            "tests/unit_test/qwen3_tts",
        ),
    ],
)
def test_intel_xpu_and_a_listed_model_target_test_that_model_on_h100_and_xpu(
    resolver: ModuleType,
    model_target: str,
    stage_name: str,
    preset: str,
    test_path: str,
) -> None:
    labels_by_target = resolver.build_labels_by_target()
    labels = labels_by_target["intel-xpu"] | labels_by_target[model_target]
    plan = resolver.resolve_ci_plan(labels, seed="1")
    assert resolver.select_workflows(labels) == frozenset({"Omni CI", "XPU CI"})
    assert plan.preset_by_stage_name[stage_name] == preset
    assert plan.intel_xpu_test_paths == (test_path,)


@pytest.mark.parametrize(
    "labels",
    [
        ["run-qwen3-asr-1.7b"],
        ["run-whisper-large-v3"],
        ["run-qwen3-tts-12hz-1.7b-base"],
        ["run-qwen3-tts-12hz-1.7b-customvoice"],
        ["run-intel-xpu-ci"],
        ["run-intel-xpu-ci", "run-fun-asr-nano-2512"],
        ["run-intel-xpu-ci", "run-higgs-tts-3-4b"],
    ],
)
def test_xpu_ci_runs_model_tests_only_for_a_listed_model_with_the_xpu_label(
    resolver: ModuleType, labels: list[str]
) -> None:
    plan = resolver.resolve_ci_plan(frozenset(labels), seed="1")
    assert plan.intel_xpu_test_paths == ()


def test_every_listed_model_label_has_xpu_tests_on_disk_that_start_xpu_ci(
    resolver: ModuleType,
) -> None:
    model_labels = {
        model_label
        for stage in resolver.CI_STAGES
        for model_label in stage.preset_by_model_label
    }
    for model_label, test_path in resolver.XPU_TEST_PATH_BY_MODEL_LABEL.items():
        assert model_label in model_labels
        assert (REPO_ROOT / test_path).is_dir()
        assert starts_xpu_ci(f"{test_path}/test_a_model_change.py")
        assert starts_xpu_ci(f"{test_path}/nested/test_a_model_change.py")


def test_xpu_ci_runs_the_test_paths_its_resolve_step_writes(tmp_path: Path) -> None:
    output_path = tmp_path / "github_output"
    output_path.write_text("")
    environment = dict(
        os.environ,
        LABELS_JSON=json.dumps(["run-intel-xpu-ci", "run-qwen3-asr-1.7b"]),
        GITHUB_RUN_ID="1",
        GITHUB_OUTPUT=str(output_path),
    )
    result = subprocess.run(
        ["bash", "-e", "-c", PREFLIGHT_STEPS["Resolve CI stages"]["run"]],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "intel_xpu_test_paths=tests/unit_test/qwen3_asr"
        in output_path.read_text().splitlines()
    )
    assert (
        WORKFLOW["jobs"]["preflight"]["outputs"]["intel_xpu_test_paths"]
        == "${{ steps.plan.outputs.intel_xpu_test_paths }}"
    )
    assert (
        XPU_CI_STEPS["Run model tests"]["env"]["INTEL_XPU_TEST_PATHS"]
        == "${{ needs.preflight.outputs.intel_xpu_test_paths }}"
    )
