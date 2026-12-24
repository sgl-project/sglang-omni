# SPDX-License-Identifier: Apache-2.0
"""End-to-end coverage checks with real pytest collection and synthetic devices."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci.utils.verify_gpu_coverage import main, verify


def test_manifest_precedes_deselection(tmp_path: Path) -> None:
    """A collection hook can silently remove a failing parameter before execution."""
    (tmp_path / "torch.py").write_text(
        "class cuda:\n    def device_count(): return 2\n"
    )
    (tmp_path / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    items[:] = [item for item in items if 'lost' not in item.name]\n"
    )
    (tmp_path / "test_gpu.py").write_text(
        "import pytest\n"
        "pytestmark = [pytest.mark.accelerator, pytest.mark.multi_gpu]\n"
        "@pytest.mark.parametrize('case', ['good', 'lost'])\n"
        "def test_case(case): assert case == 'good'\n"
        "@pytest.mark.benchmark\n"
        "def test_benchmark(): assert False\n"
    )
    directory = tmp_path / "attempt-1"
    directory.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "scripts.ci.utils.pytest_gpu_trace",
            "--gpu-trace",
            str(directory / "multi.json"),
            "--gpu-manifest",
            "-m",
            "accelerator and multi_gpu and not benchmark",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        check=True,
    )
    for card in range(2):
        for lane in ("serial", "parallel"):
            (directory / f"{card}-{lane}.json").write_text(
                '{"exit":5,"events":[],"elapsed":0}'
            )
    with pytest.raises(ValueError, match="Missing 1 tests.*lost"):
        verify(directory, {})


def test_full_serial_retry_preserves_identity_and_skip_policy(tmp_path: Path) -> None:
    """Equal counts cannot hide a duplicate, a skip, or a missing call phase."""
    directory = tmp_path / "attempt-2"
    directory.mkdir()
    manifest = dict(
        devices=2,
        expected=[["a", "serial"], ["b", "parallel"]],
        exit=5,
        elapsed=0,
        events=[],
        collection_skips=[],
    )
    (directory / "multi.json").write_text(json.dumps(manifest))
    for card, node in enumerate(["a", "b"]):
        events = [
            [node, phase, "passed", 1, "local", False, ""]
            for phase in ("setup", "call", "teardown")
        ]
        path = directory / f"{card}-serial_full.json"
        path.write_text(json.dumps(dict(exit=0, elapsed=3, events=events)))
    verify(directory, {})
    report = json.loads(path.read_text())
    for event in report["events"]:
        event[0] = "a"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Duplicate"):
        verify(directory, {})
    events.pop(1)
    path.write_text(json.dumps(dict(exit=0, elapsed=2, events=events)))
    with pytest.raises(ValueError, match="Incomplete"):
        verify(directory, {})
    events[0][2] = "skipped"
    events[0][-1] = "device missing"
    path.write_text(json.dumps(dict(exit=0, elapsed=2, events=events)))
    with pytest.raises(ValueError, match="Unexpected skip"):
        verify(directory, {})
    verify(directory, {"b": ["setup", "skipped", "normal", "device missing"]})
    path.unlink()
    with pytest.raises(FileNotFoundError):
        verify(directory, {})


def test_attempt_name_rejects_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(
        sys, "argv", ["verify_gpu_coverage", str(root), "--mode", "record"]
    )
    (root / "completed").write_text("attempt-1/../../etc")
    with pytest.raises(ValueError, match="Unverifiable GPU coverage attempt name"):
        main()


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_gpu_timing_workflow_is_manual_main_only() -> None:
    """Dispatch inputs and the H100 pair must not enter pull-request CI."""
    workflow = (REPOSITORY_ROOT / ".github/workflows/gpu-timing-ab.yaml").read_text()
    assert "workflow_dispatch:" in workflow and "pull_request" not in workflow
    assert "secrets." not in workflow and "vars." not in workflow
    for required in (
        "github.repository == 'sgl-project/sglang-omni'",
        "github.ref == 'refs/heads/main'",
        "ref: ${{ github.sha }}",
        "persist-credentials: false",
        "contents: read",
        "run_parallel_accelerator_pytest",
        "unit_test_accelerator_durations.json",
        "upload-artifact@v4",
        "prepare_rust_router.sh build",
        "omni-cleanup-host",
    ):
        assert required in workflow
    command = workflow.split("run_gpu_timing_ab.sh --", 1)[1].split(
        "- name: Upload instrumented trace", 1
    )[0]
    assert "inputs." not in command and "${{" not in command


def run_timing_pair(
    tmp_path: Path, order: str, fail_arm: str
) -> subprocess.CompletedProcess[str]:
    fixture = tmp_path / "fixture"
    attempt = fixture / "attempt-1"
    attempt.mkdir(parents=True)
    empty = json.dumps({"exit": 5, "elapsed": 0, "events": []})
    for card in (0, 1):
        for lane in ("serial", "parallel"):
            (attempt / f"{card}-{lane}.json").write_text(empty)
    (attempt / "multi.json").write_text(
        json.dumps(
            {
                "devices": 2,
                "expected": [["case", "multi"]],
                "collection_skips": [],
                "exit": 0,
                "elapsed": 1,
                "events": [
                    ["case", phase, "passed", 0.1, "local", False, ""]
                    for phase in ("setup", "call", "teardown")
                ],
            }
        )
    )
    (fixture / "completed").write_text("attempt-1")
    stub = tmp_path / "stub.sh"
    stub.write_text(
        "#!/bin/bash\n"
        'printf "%s max=%s trace=%s\\n" "$OMNI_CI_STAGE_LABEL" '
        '"$OMNI_CI_MAX_ATTEMPTS" "${OMNI_GPU_TRACE_ROOT-}" >> "$ARM_LOG"\n'
        '[[ "${OMNI_CI_STAGE_LABEL#gpu-timing-}" == "$FAIL_ARM" ]] && exit 3\n'
        'if [[ "${OMNI_CI_STAGE_LABEL#gpu-timing-}" == B && "$FAIL_ARM" != verify ]]; then\n'
        '  cp -R "$FIXTURE/." "$OMNI_GPU_TRACE_ROOT/"\n'
        "fi\n"
        "exit 0\n"
    )
    return subprocess.run(
        [
            "bash",
            str(REPOSITORY_ROOT / ".github/scripts/run_gpu_timing_ab.sh"),
            "--",
            "bash",
            str(stub),
        ],
        cwd=REPOSITORY_ROOT,
        env={
            **os.environ,
            "GPU_TIMING_ORDER": order,
            "GPU_COVERAGE_MODE": "record",
            "GITHUB_SHA": "abc123",
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "1",
            "RUNNER_TEMP": str(tmp_path / "runner"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.txt"),
            "GITHUB_OUTPUT": str(tmp_path / "github_output.txt"),
            "ARM_LOG": str(tmp_path / "arms.txt"),
            "FAIL_ARM": fail_arm,
            "FIXTURE": str(fixture),
            "OMNI_CI_PYTHON": sys.executable,
            "PYTHONPATH": str(REPOSITORY_ROOT),
        },
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("order", "fail_arm", "started"),
    [
        ("AB", "A", ["A"]),
        ("BA", "B", ["B"]),
        ("AB", "B", ["A", "B"]),
        ("BA", "A", ["B", "A"]),
    ],
)
def test_timing_dispatch_order_keeps_the_first_failure(
    tmp_path: Path, order: str, fail_arm: str, started: list[str]
) -> None:
    """The second arm must not run after the first arm's command fails."""
    completed = run_timing_pair(tmp_path, order, fail_arm)
    assert completed.returncode == 3
    lines = (tmp_path / "arms.txt").read_text().splitlines()
    assert [line.split()[0].removeprefix("gpu-timing-") for line in lines] == started
    assert all(line.split()[1] == "max=1" for line in lines)
    summary = (tmp_path / "summary.txt").read_text()
    assert f"order={order}" in summary and "sha=abc123" in summary
    assert f"arm={fail_arm} " in summary
    assert all(f"arm={name} " not in summary for name in ({"A", "B"} - set(started)))
    for line in lines:
        if line.startswith("gpu-timing-A "):
            assert line.endswith("trace=")
        else:
            assert line.endswith(
                "trace=" + str(tmp_path / "runner" / "gpu-coverage-42-1")
            )
    if "B" in started:
        assert (
            tmp_path / "runner/gpu-coverage-42-1/sha"
        ).read_text().strip() == "abc123"
    assert not list((tmp_path / "runner/omni-ci-retry").glob("*attempt-2*"))


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_timing_dispatch_accepts_both_successful_orders(
    tmp_path: Path, order: str
) -> None:
    """A valid B trace lets verification pass for either order."""
    completed = run_timing_pair(tmp_path, order, "")
    assert completed.returncode == 0
    lines = (tmp_path / "arms.txt").read_text().splitlines()
    assert [line.split()[0].removeprefix("gpu-timing-") for line in lines] == list(
        order
    )
    summary = (tmp_path / "summary.txt").read_text()
    assert f"order={order}" in summary and "arm=A " in summary and "arm=B " in summary
    assert "GPU coverage attempt-1" in completed.stdout


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_verification_failure_does_not_hide_a_finished_pair(
    tmp_path: Path, order: str
) -> None:
    """Coverage verification runs after the wrapper and still fails the arm."""
    completed = run_timing_pair(tmp_path, order, "verify")
    assert completed.returncode != 0
    summary = (tmp_path / "summary.txt").read_text()
    assert "arm=B " in summary
    assert "FileNotFoundError" in completed.stderr or "completed" in completed.stderr
    if order == "BA":
        lines = (tmp_path / "arms.txt").read_text().splitlines()
        assert [line.split()[0].removeprefix("gpu-timing-") for line in lines] == ["B"]
        assert "arm=A " not in summary
