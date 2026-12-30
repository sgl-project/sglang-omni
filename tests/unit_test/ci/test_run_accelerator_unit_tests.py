# SPDX-License-Identifier: Apache-2.0
"""Contracts for dual-GPU CI shard splitting, isolation, and runner coupling."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.ci.utils.run_accelerator_unit_tests import (
    DEFAULT_PARTITION_MODEL_PATH,
    execute_dual_gpu_run,
    format_cpuset_integers,
    parse_cpuset_ranges,
    split_cpuset_halves,
)
from sglang_omni.utils.port_claim import CLAIM_DIR_ENV

EXPECTED_FAILURE_EXIT_CODE = 2
FULL_TEST_CPUSET = "16-31,80-95"
FIRST_HALF_CPUSET = "16-23,80-87"
SECOND_HALF_CPUSET = "24-31,88-95"


@dataclass(frozen=True, kw_only=True)
class DualGpuScenario:
    """Declarative execution contract for dual-GPU and fallback orchestrations."""

    scenario_name: str
    gpu_identifiers: tuple[str, ...]
    runner_module: str | None
    failing_partition_id: str | None
    multi_gpu_exit_code: int
    expected_exit_code: int
    expect_multi_gpu_invoked: bool
    write_junit_directory: bool


DUAL_GPU_SCENARIOS = [
    DualGpuScenario(
        scenario_name="dual_gpu_concurrent_pass",
        gpu_identifiers=("0", "1"),
        runner_module=None,
        failing_partition_id=None,
        multi_gpu_exit_code=5,
        expected_exit_code=0,
        expect_multi_gpu_invoked=True,
        write_junit_directory=False,
    ),
    DualGpuScenario(
        scenario_name="dual_gpu_shard_failure_isolates_sibling",
        gpu_identifiers=("0", "1"),
        runner_module=None,
        failing_partition_id="0",
        multi_gpu_exit_code=0,
        expected_exit_code=EXPECTED_FAILURE_EXIT_CODE,
        expect_multi_gpu_invoked=False,
        write_junit_directory=False,
    ),
    DualGpuScenario(
        scenario_name="dual_gpu_multi_gpu_tail_failure",
        gpu_identifiers=("0", "1"),
        runner_module=None,
        failing_partition_id=None,
        multi_gpu_exit_code=1,
        expected_exit_code=1,
        expect_multi_gpu_invoked=True,
        write_junit_directory=False,
    ),
    DualGpuScenario(
        scenario_name="single_gpu_sequential_fallback_pass",
        gpu_identifiers=("0",),
        runner_module=None,
        failing_partition_id=None,
        multi_gpu_exit_code=0,
        expected_exit_code=0,
        expect_multi_gpu_invoked=False,
        write_junit_directory=False,
    ),
    DualGpuScenario(
        scenario_name="single_gpu_sequential_fallback_fails_fast",
        gpu_identifiers=("0",),
        runner_module=None,
        failing_partition_id="0",
        multi_gpu_exit_code=0,
        expected_exit_code=EXPECTED_FAILURE_EXIT_CODE,
        expect_multi_gpu_invoked=False,
        write_junit_directory=False,
    ),
    DualGpuScenario(
        scenario_name="dual_gpu_runner_module_coupling",
        gpu_identifiers=("0", "1"),
        runner_module="fake_parallel_runner",
        failing_partition_id=None,
        multi_gpu_exit_code=0,
        expected_exit_code=0,
        expect_multi_gpu_invoked=True,
        write_junit_directory=True,
    ),
]


def expand_cpuset(cpuset_specification: str) -> set[int]:
    """Expand a cpulist string into its exact set of CPU indices."""
    expanded: set[int] = set()
    for cpu_range in parse_cpuset_ranges(cpuset_specification):
        expanded.update(cpu_range)
    return expanded


def write_recording_runner_modules(
    overlay_directory: Path,
    records_directory: Path,
    failing_partition_identifier: str | None,
    multi_gpu_exit_code: int,
) -> None:
    """Install recording pytest and runner_module shims in an overlay directory."""
    records_directory.mkdir(parents=True, exist_ok=True)
    shared_body = "\n".join(
        [
            "import json",
            "import os",
            "import sys",
            "import time",
            "from pathlib import Path",
            "",
            f"records_dir = Path({str(records_directory)!r})",
            f"failing_part = {failing_partition_identifier!r}",
            f"multi_gpu_code = {multi_gpu_exit_code!r}",
            "arguments = sys.argv[1:]",
            "marker_expr = ''",
            "partition_id = 'none'",
            "index = 0",
            "while index < len(arguments):",
            "    token = arguments[index]",
            "    if token in ('-m', '--marker-expression') and index + 1 < len(arguments):",
            "        marker_expr = arguments[index + 1]",
            "        index += 2",
            "    elif token in ('--auto-partition-id', '--partition-id') and index + 1 < len(arguments):",
            "        partition_id = arguments[index + 1]",
            "        index += 2",
            "    else:",
            "        index += 1",
            "is_multi_gpu = 'and multi_gpu' in marker_expr",
            "start_monotonic = time.monotonic()",
            "end_monotonic = time.monotonic()",
            "record_name = 'multi_gpu.json' if is_multi_gpu else f'shard_{partition_id}.json'",
            "payload = {",
            "    'module_name': MODULE_NAME,",
            "    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),",
            "    'omni_ci_cpuset': os.environ.get('OMNI_CI_CPUSET', ''),",
            "    'taskset_cpuset': os.environ.get('RECORDED_TASKSET_CPUSET', ''),",
            "    'tmpdir': os.environ.get('TMPDIR', ''),",
            "    'master_port': os.environ.get('MASTER_PORT', ''),",
            "    'port_claim_directory': os.environ.get('SGLANG_OMNI_PORT_CLAIM_DIR', ''),",
            "    'stage_label': os.environ.get('OMNI_CI_STAGE_LABEL', ''),",
            "    'marker_expr': marker_expr,",
            "    'partition_id': partition_id,",
            "    'argv': arguments,",
            "    'start_monotonic': start_monotonic,",
            "    'end_monotonic': end_monotonic,",
            "}",
            "(records_dir / record_name).write_text(json.dumps(payload), encoding='utf-8')",
            "if is_multi_gpu:",
            "    raise SystemExit(multi_gpu_code)",
            "elif failing_part is not None and partition_id == failing_part:",
            f"    raise SystemExit({EXPECTED_FAILURE_EXIT_CODE})",
            "else:",
            "    raise SystemExit(0)",
        ]
    )
    (overlay_directory / "pytest.py").write_text(
        f"MODULE_NAME = 'pytest'\n{shared_body}\n",
        encoding="utf-8",
    )
    (overlay_directory / "fake_parallel_runner.py").write_text(
        f"MODULE_NAME = 'fake_parallel_runner'\n{shared_body}\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("cpuset_specification", "expected_halves"),
    [
        (FULL_TEST_CPUSET, (FIRST_HALF_CPUSET, SECOND_HALF_CPUSET)),
        ("2-15,66-79", ("2-8,66-72", "9-15,73-79")),
        ("56-69,168-181", ("56-62,168-174", "63-69,175-181")),
        ("0-2", ("0,2", "1")),
        ("7", ("7", "7")),
    ],
)
def test_split_cpuset_halves_preserves_hyperthread_pairs_and_covers_all_cpus(
    cpuset_specification: str,
    expected_halves: tuple[str, str],
) -> None:
    first_half, second_half = split_cpuset_halves(cpuset_specification)

    assert (first_half, second_half) == expected_halves
    expanded_input = expand_cpuset(cpuset_specification)
    expanded_first = expand_cpuset(first_half)
    expanded_second = expand_cpuset(second_half)
    if len(expanded_input) > 1:
        assert expanded_first.isdisjoint(expanded_second)
        assert expanded_first | expanded_second == expanded_input
    else:
        assert expanded_first == expanded_input
        assert expanded_second == expanded_input
    assert format_cpuset_integers(sorted(expanded_first)) == first_half


def assert_dual_gpu_shard_isolation(
    shard_zero: dict[str, object],
    shard_one: dict[str, object],
    scenario: DualGpuScenario,
) -> None:
    """Verify dual-GPU shard isolation and coupling arguments."""
    assert shard_zero["cuda_visible_devices"] == "0"
    assert shard_one["cuda_visible_devices"] == "1"
    assert shard_zero["omni_ci_cpuset"] == FIRST_HALF_CPUSET
    assert shard_one["omni_ci_cpuset"] == SECOND_HALF_CPUSET
    assert shard_zero["taskset_cpuset"] == FIRST_HALF_CPUSET
    assert shard_one["taskset_cpuset"] == SECOND_HALF_CPUSET
    assert shard_zero["tmpdir"] != shard_one["tmpdir"]
    assert shard_zero["master_port"] == ""
    assert shard_one["master_port"] == ""
    assert shard_zero["port_claim_directory"] == shard_one["port_claim_directory"]
    assert Path(shard_zero["port_claim_directory"]).is_absolute()
    assert shard_zero["stage_label"] == "unit-test-accelerator-shard-0"
    assert shard_one["stage_label"] == "unit-test-accelerator-shard-1"
    # note (0xtoward): Dual-GPU shards are expected to execute concurrently; wall-clock overlap is not asserted here because runner scheduling jitter causes false failures.
    expected_module = scenario.runner_module if scenario.runner_module else "pytest"
    assert shard_zero["module_name"] == expected_module
    assert shard_one["module_name"] == expected_module
    if scenario.runner_module is not None:
        assert "--partition-size" in shard_zero["argv"]
        assert "--partition-model-file" in shard_zero["argv"]
        assert "--basetemp" in shard_zero["argv"]
        assert "--junit-report" in shard_zero["argv"]
        assert (
            shard_zero["marker_expr"]
            == "accelerator and not benchmark and not multi_gpu"
        )
    else:
        pass


@pytest.mark.parametrize(
    "scenario",
    DUAL_GPU_SCENARIOS,
    ids=lambda scenario: scenario.scenario_name,
)
def test_execute_dual_gpu_run_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: DualGpuScenario,
) -> None:
    overlay_directory = tmp_path / "overlay"
    overlay_directory.mkdir()
    records_directory = tmp_path / "records"
    junit_directory = tmp_path / "junit" if scenario.write_junit_directory else None
    write_recording_runner_modules(
        overlay_directory=overlay_directory,
        records_directory=records_directory,
        failing_partition_identifier=scenario.failing_partition_id,
        multi_gpu_exit_code=scenario.multi_gpu_exit_code,
    )
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    combined_pythonpath = (
        f"{overlay_directory}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(overlay_directory)
    )
    taskset_directory = tmp_path / "bin"
    taskset_directory.mkdir()
    taskset_shim = taskset_directory / "taskset"
    taskset_shim.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                'if [ "$#" -lt 3 ] || [ "$1" != "-c" ]; then',
                '    echo "unexpected taskset args: $*" >&2',
                "    exit 64",
                "fi",
                'export RECORDED_TASKSET_CPUSET="$2"',
                "shift 2",
                'exec "$@"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    taskset_shim.chmod(0o755)
    existing_path = os.environ.get("PATH", "")
    combined_path = (
        f"{taskset_directory}{os.pathsep}{existing_path}"
        if existing_path
        else str(taskset_directory)
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", combined_path)
    monkeypatch.delenv("RECORDED_TASKSET_CPUSET", raising=False)
    monkeypatch.setenv("PYTHONPATH", combined_pythonpath)
    monkeypatch.setenv("OMNI_CI_CPUSET", FULL_TEST_CPUSET)
    shared_claim_directory = tmp_path / "shared-port-claims"
    monkeypatch.setenv(CLAIM_DIR_ENV, "shared-port-claims")
    monkeypatch.setenv("MASTER_PORT", "29550")

    return_code = execute_dual_gpu_run(
        python_executable=sys.executable,
        gpu_identifiers=list(scenario.gpu_identifiers),
        partition_model_path=DEFAULT_PARTITION_MODEL_PATH,
        runner_module=scenario.runner_module,
        junit_directory=junit_directory,
        extra_pytest_arguments=[],
    )

    assert return_code == scenario.expected_exit_code
    shard_zero = json.loads((records_directory / "shard_0.json").read_text())
    if len(scenario.gpu_identifiers) >= 2:
        shard_one = json.loads((records_directory / "shard_1.json").read_text())
        assert_dual_gpu_shard_isolation(shard_zero, shard_one, scenario)
    elif scenario.failing_partition_id == "0":
        assert shard_zero["cuda_visible_devices"] == "0"
        assert shard_zero["omni_ci_cpuset"] == FULL_TEST_CPUSET
        assert shard_zero["taskset_cpuset"] == FULL_TEST_CPUSET
        assert shard_zero["master_port"] == ""
        assert shard_zero["port_claim_directory"] == str(shared_claim_directory)
        assert not (records_directory / "shard_1.json").exists()
    else:
        shard_one = json.loads((records_directory / "shard_1.json").read_text())
        assert shard_zero["cuda_visible_devices"] == "0"
        assert shard_one["cuda_visible_devices"] == "0"
        assert shard_zero["omni_ci_cpuset"] == FULL_TEST_CPUSET
        assert shard_one["omni_ci_cpuset"] == FULL_TEST_CPUSET
        assert shard_zero["taskset_cpuset"] == FULL_TEST_CPUSET
        assert shard_one["taskset_cpuset"] == FULL_TEST_CPUSET
        assert shard_zero["master_port"] == ""
        assert shard_one["master_port"] == ""
        assert shard_zero["port_claim_directory"] == str(shared_claim_directory)
        assert shard_one["port_claim_directory"] == str(shared_claim_directory)
        assert shard_one["start_monotonic"] >= shard_zero["end_monotonic"]
    if scenario.expect_multi_gpu_invoked:
        multi_gpu = json.loads((records_directory / "multi_gpu.json").read_text())
        assert multi_gpu["cuda_visible_devices"] == "0,1"
        assert multi_gpu["omni_ci_cpuset"] == FULL_TEST_CPUSET
        assert multi_gpu["taskset_cpuset"] == FULL_TEST_CPUSET
        assert multi_gpu["master_port"] == ""
        assert multi_gpu["port_claim_directory"] == str(shared_claim_directory)
        if junit_directory is not None:
            assert any(
                f"--junitxml={junit_directory / 'multi_gpu.xml'}" == arg
                for arg in multi_gpu["argv"]
            )
        else:
            pass
    else:
        assert not (records_directory / "multi_gpu.json").exists()


@pytest.mark.parametrize("gpu_identifiers", [("0",), ()])
def test_execute_dual_gpu_run_fails_closed_when_dual_gpu_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gpu_identifiers: tuple[str, ...],
) -> None:
    overlay_directory = tmp_path / "overlay"
    overlay_directory.mkdir()
    records_directory = tmp_path / "records"
    write_recording_runner_modules(
        overlay_directory=overlay_directory,
        records_directory=records_directory,
        failing_partition_identifier=None,
        multi_gpu_exit_code=0,
    )
    monkeypatch.setenv("PYTHONPATH", str(overlay_directory))
    monkeypatch.setenv(CLAIM_DIR_ENV, str(tmp_path / "claims"))

    return_code = execute_dual_gpu_run(
        python_executable=sys.executable,
        gpu_identifiers=list(gpu_identifiers),
        partition_model_path=DEFAULT_PARTITION_MODEL_PATH,
        runner_module=None,
        junit_directory=None,
        extra_pytest_arguments=[],
        require_dual_gpu=True,
    )

    captured = capsys.readouterr()
    assert return_code == 2
    assert "requires at least 2 visible GPUs" in captured.err
    assert not (records_directory / "shard_0.json").exists()
    assert not (records_directory / "multi_gpu.json").exists()


@pytest.mark.parametrize(
    ("env_overrides", "argv"),
    [
        ({"CI": "true"}, ["run_accelerator_unit_tests"]),
        ({"GITHUB_ACTIONS": "true"}, ["run_accelerator_unit_tests"]),
        ({}, ["run_accelerator_unit_tests", "--require-dual-gpu"]),
    ],
)
def test_main_fails_closed_on_single_gpu_in_ci_or_with_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env_overrides: dict[str, str],
    argv: list[str],
) -> None:
    from scripts.ci.utils.run_accelerator_unit_tests import main

    for key in ("CI", "GITHUB_ACTIONS", "OMNI_GPU_TRACE_ROOT"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env_overrides.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv(CLAIM_DIR_ENV, str(tmp_path / "claims"))
    monkeypatch.setattr(sys, "argv", argv)

    return_code = main()

    captured = capsys.readouterr()
    assert return_code == 2
    assert "requires at least 2 visible GPUs" in captured.err
