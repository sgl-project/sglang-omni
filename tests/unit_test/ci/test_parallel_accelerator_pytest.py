# SPDX-License-Identifier: Apache-2.0
"""Contracts for Torch global state guard and parallel accelerator pytest runner."""

import importlib.util
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.ci.utils import run_parallel_accelerator_pytest as parallel_runner
from sglang_omni.utils.port_claim import CLAIM_DIR_ENV

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, kw_only=True)
class TorchGuardScenario:
    """Declarative subprocess contract for pytest_torch_state_guard."""

    scenario_name: str
    files: dict[str, str]
    expected_returncode: int
    expected_text: str


@dataclass(frozen=True, kw_only=True)
class RunnerOrchestrationScenario:
    """Declarative contract for attempt-1 xdist split and attempt-2 serial fallback."""

    scenario_name: str
    omni_ci_attempt: str | None
    workers: int
    serial_returncode: int
    serial_tests: int
    parallel_returncode: int
    parallel_tests: int
    parallel_failures: int
    full_serial_returncode: int
    full_serial_tests: int
    full_serial_failures: int
    extra_pytest_arguments: tuple[str, ...]
    expected_returncode: int
    expected_lane_sequence: tuple[str, ...]
    expected_report_tests: int | None
    expected_report_failures: int | None
    expected_warning_fragment: str | None
    expect_step_summary: bool


TORCH_GUARD_SCENARIOS = [
    TorchGuardScenario(
        scenario_name="body_cudnn_leak_fails_and_restores",
        files={
            "test_body_leak.py": "\n".join(
                [
                    "import torch",
                    "",
                    "def test_leak_cudnn():",
                    "    torch.backends.cudnn.enabled = False",
                    "    torch.backends.cudnn.benchmark = True",
                    "    torch.set_default_dtype('float16')",
                    "",
                    "def test_after_leak_sees_restored_state():",
                    "    assert torch.backends.cudnn.enabled is True",
                    "    assert torch.backends.cudnn.benchmark is False",
                    "    assert torch.get_default_dtype() == 'float32'",
                    "",
                ]
            )
        },
        expected_returncode=1,
        expected_text="2 passed, 1 error",
    ),
    TorchGuardScenario(
        scenario_name="lazy_torch_import_leak_caught_and_restored",
        files={
            "test_lazy_leak.py": "\n".join(
                [
                    "def test_lazy_leak():",
                    "    import torch",
                    "    torch.backends.cudnn.enabled = False",
                    "",
                    "def test_after_lazy_leak():",
                    "    import torch",
                    "    assert torch.backends.cudnn.enabled is True",
                    "",
                ]
            )
        },
        expected_returncode=1,
        expected_text="2 passed, 1 error",
    ),
    TorchGuardScenario(
        scenario_name="function_fixture_restore_passes",
        files={
            "test_fixture_restore.py": "\n".join(
                [
                    "import pytest",
                    "import torch",
                    "",
                    "@pytest.fixture(autouse=True)",
                    "def restore_cudnn():",
                    "    previous = torch.backends.cudnn.enabled",
                    "    yield",
                    "    torch.backends.cudnn.enabled = previous",
                    "",
                    "def test_mutates_and_restores_in_teardown():",
                    "    torch.backends.cudnn.enabled = False",
                    "",
                    "def test_next_item_sees_clean_cudnn():",
                    "    assert torch.backends.cudnn.enabled is True",
                    "",
                ]
            )
        },
        expected_returncode=0,
        expected_text="2 passed",
    ),
    TorchGuardScenario(
        scenario_name="module_fixture_clean_teardown_passes",
        files={
            "test_module_fixture.py": "\n".join(
                [
                    "import pytest",
                    "import torch",
                    "",
                    "@pytest.fixture(scope='module', autouse=True)",
                    "def disable_cudnn_for_module():",
                    "    torch.backends.cudnn.enabled = False",
                    "    yield",
                    "    torch.backends.cudnn.enabled = True",
                    "",
                    "def test_first_under_module_scope():",
                    "    assert torch.backends.cudnn.enabled is False",
                    "",
                    "def test_second_under_module_scope():",
                    "    assert torch.backends.cudnn.enabled is False",
                    "",
                ]
            )
        },
        expected_returncode=0,
        expected_text="2 passed",
    ),
    TorchGuardScenario(
        scenario_name="module_fixture_leaked_teardown_caught",
        files={
            "test_alpha_leak.py": "\n".join(
                [
                    "import pytest",
                    "import torch",
                    "",
                    "@pytest.fixture(scope='module', autouse=True)",
                    "def broken_module_fixture():",
                    "    torch.backends.cudnn.enabled = False",
                    "    yield",
                    "",
                    "def test_alpha_only():",
                    "    assert torch.backends.cudnn.enabled is False",
                    "",
                ]
            ),
            "test_beta_clean.py": "\n".join(
                [
                    "import torch",
                    "",
                    "def test_beta_sees_restored():",
                    "    assert torch.backends.cudnn.enabled is True",
                    "",
                ]
            ),
        },
        expected_returncode=1,
        expected_text="2 passed, 1 error",
    ),
]


RUNNER_ORCHESTRATION_SCENARIOS = [
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_pass_serial_and_parallel",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=0,
        parallel_tests=2,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=3,
        expected_report_failures=0,
        expected_warning_fragment=None,
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_empty_serial_lane_passes",
        omni_ci_attempt=None,
        workers=4,
        serial_returncode=5,
        serial_tests=0,
        parallel_returncode=0,
        parallel_tests=2,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=2,
        expected_report_failures=0,
        expected_warning_fragment=None,
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_both_lanes_empty_preserves_exit_5",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=5,
        serial_tests=0,
        parallel_returncode=5,
        parallel_tests=0,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=5,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=None,
        expected_report_failures=None,
        expected_warning_fragment=None,
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_serial_failure_skips_parallel",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=1,
        serial_tests=1,
        parallel_returncode=0,
        parallel_tests=2,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=1,
        expected_lane_sequence=("serial",),
        expected_report_tests=1,
        expected_report_failures=1,
        expected_warning_fragment=None,
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_parallel_failure_propagates_without_in_process_retry",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=1,
        parallel_tests=2,
        parallel_failures=1,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=1,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=3,
        expected_report_failures=1,
        expected_warning_fragment="skipping in-process retry",
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_parallel_interrupt_exit_2_propagates",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=2,
        parallel_tests=1,
        parallel_failures=1,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=2,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=2,
        expected_report_failures=1,
        expected_warning_fragment="exit=2",
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_1_parallel_internal_error_exit_3_propagates",
        omni_ci_attempt="1",
        workers=4,
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=3,
        parallel_tests=1,
        parallel_failures=1,
        full_serial_returncode=0,
        full_serial_tests=0,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=3,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=2,
        expected_report_failures=1,
        expected_warning_fragment="exit=3",
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_2_runs_full_serial_fallback_and_passes",
        omni_ci_attempt="2",
        workers=4,
        serial_returncode=0,
        serial_tests=0,
        parallel_returncode=0,
        parallel_tests=0,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=3,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("full_serial",),
        expected_report_tests=3,
        expected_report_failures=0,
        expected_warning_fragment="OMNI_CI_ATTEMPT=2: running full single-process serial pytest",
        expect_step_summary=True,
    ),
    RunnerOrchestrationScenario(
        scenario_name="attempt_2_full_serial_failure_propagates",
        omni_ci_attempt="2",
        workers=4,
        serial_returncode=0,
        serial_tests=0,
        parallel_returncode=0,
        parallel_tests=0,
        parallel_failures=0,
        full_serial_returncode=1,
        full_serial_tests=3,
        full_serial_failures=1,
        extra_pytest_arguments=(),
        expected_returncode=1,
        expected_lane_sequence=("full_serial",),
        expected_report_tests=3,
        expected_report_failures=1,
        expected_warning_fragment="OMNI_CI_ATTEMPT=2: running full single-process serial pytest",
        expect_step_summary=False,
    ),
    RunnerOrchestrationScenario(
        scenario_name="workers_1_runs_full_serial_directly",
        omni_ci_attempt="1",
        workers=1,
        serial_returncode=0,
        serial_tests=0,
        parallel_returncode=0,
        parallel_tests=0,
        parallel_failures=0,
        full_serial_returncode=0,
        full_serial_tests=3,
        full_serial_failures=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("full_serial",),
        expected_report_tests=3,
        expected_report_failures=0,
        expected_warning_fragment=None,
        expect_step_summary=False,
    ),
]


def write_fake_torch_module(target_dir: Path) -> None:
    """Create a lightweight fake torch module for isolated subprocess guard tests."""
    (target_dir / "torch.py").write_text(
        "\n".join(
            [
                "class CudnnState:",
                "    enabled = True",
                "    benchmark = False",
                "    deterministic = False",
                "",
                "class CudaBackends:",
                "    sdp_enabled = True",
                "    def cudnn_sdp_enabled(self):",
                "        return self.sdp_enabled",
                "    def enable_cudnn_sdp(self, value):",
                "        self.sdp_enabled = bool(value)",
                "",
                "class Backends:",
                "    cudnn = CudnnState()",
                "    cuda = CudaBackends()",
                "",
                "backends = Backends()",
                "CURRENT_DTYPE = 'float32'",
                "",
                "def get_default_dtype():",
                "    return CURRENT_DTYPE",
                "",
                "def set_default_dtype(value):",
                "    global CURRENT_DTYPE",
                "    CURRENT_DTYPE = value",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_junit_xml(
    path: Path,
    case_specs: Sequence[tuple[str, str, str | None]],
) -> None:
    """Write a JUnit XML suite from (classname, name, failure_message) tuples."""
    suite = element_tree.Element(
        "testsuite",
        name="pytest",
        tests=str(len(case_specs)),
        failures=str(sum(1 for spec in case_specs if spec[2] is not None)),
        errors="0",
        skipped="0",
        time="0.1",
    )
    for classname, name, failure_message in case_specs:
        case = element_tree.SubElement(
            suite,
            "testcase",
            classname=classname,
            name=name,
            time="0.1",
        )
        if failure_message is not None:
            element_tree.SubElement(case, "failure", message=failure_message)
        else:
            pass
    root = element_tree.Element("testsuites", name="pytest tests")
    root.append(suite)
    path.parent.mkdir(parents=True, exist_ok=True)
    element_tree.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def extract_cli_flag_value(command: Sequence[str], prefix: str) -> Path | None:
    """Extract Path value for --flag=value arguments in a pytest command list."""
    for token in command:
        if token.startswith(prefix):
            return Path(token.split("=", maxsplit=1)[1])
        else:
            pass
    return None


@pytest.mark.parametrize(
    "scenario",
    TORCH_GUARD_SCENARIOS,
    ids=lambda scenario: scenario.scenario_name,
)
def test_torch_state_guard_contracts(
    tmp_path: Path,
    scenario: TorchGuardScenario,
) -> None:
    write_fake_torch_module(tmp_path)
    ordered_names = sorted(scenario.files.keys())
    for filename in ordered_names:
        (tmp_path / filename).write_text(scenario.files[filename], encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{REPO_ROOT}"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "scripts.ci.utils.pytest_torch_state_guard",
            "-q",
            *ordered_names,
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == scenario.expected_returncode
    assert scenario.expected_text in completed.stdout


def test_cpu_affinity_and_command_builders(tmp_path: Path) -> None:
    assert parallel_runner.resolve_ci_attempt({}) == 1
    assert parallel_runner.resolve_ci_attempt({"OMNI_CI_ATTEMPT": "2"}) == 2
    assert parallel_runner.resolve_ci_attempt({"OMNI_CI_ATTEMPT": "invalid"}) == 1
    assert (
        parallel_runner.resolve_available_cpu_count({"OMNI_CI_CPUSET": "16-23,80-87"})
        == 16
    )
    config = parallel_runner.ParallelRunnerConfiguration(
        partition_id=1,
        partition_size=2,
        partition_model_file=Path("model.json"),
        marker_expression="accelerator and not benchmark and not multi_gpu",
        workers=4,
        basetemp=tmp_path,
        junit_report=None,
        extra_pytest_arguments=("-k", "foo"),
    )
    serial_cmd = parallel_runner.build_serial_lane_command(
        config,
        tmp_path / "b-s",
        tmp_path / "s.xml",
        tmp_path / "c-s",
        tests_root=REPO_ROOT / "tests",
    )
    parallel_cmd = parallel_runner.build_parallel_lane_command(
        config,
        tmp_path / "b-p",
        tmp_path / "p.xml",
        tmp_path / "c-p",
    )
    full_serial_cmd = parallel_runner.build_full_serial_command(
        config,
        tmp_path / "b-f",
        tmp_path / "f.xml",
        tmp_path / "c-f",
    )
    assert serial_cmd is not None
    assert "tests/" not in serial_cmd
    assert any(
        token.endswith("tests/test_model/test_plain_fallback.py")
        for token in serial_cmd
    )
    assert "-x" in serial_cmd
    assert "no:xdist" in serial_cmd
    assert "-x" in parallel_cmd
    assert "--dist" in parallel_cmd
    assert "worksteal" in parallel_cmd
    assert "-x" in full_serial_cmd
    assert "no:xdist" in full_serial_cmd
    assert "accelerator and not benchmark and not multi_gpu" in full_serial_cmd

    parallel_env = parallel_runner.build_lane_environment(
        {"PATH": "/usr/bin"},
        omp_threads=4,
        compile_threads=1,
    )
    assert parallel_env["OMP_NUM_THREADS"] == "4"
    assert parallel_env["TORCHINDUCTOR_COMPILE_THREADS"] == "1"


@pytest.mark.parametrize(
    "scenario",
    RUNNER_ORCHESTRATION_SCENARIOS,
    ids=lambda scenario: scenario.scenario_name,
)
def test_runner_orchestration_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: RunnerOrchestrationScenario,
) -> None:
    recorded_lanes: list[str] = []
    recorded_envs: dict[str, dict[str, str]] = {}

    def fake_run_pytest_subprocess(
        command: Sequence[str],
        environment: dict[str, str],
    ) -> int:
        pytest_args = list(command[3:])
        marker_value = (
            pytest_args[pytest_args.index("-m") + 1] if "-m" in pytest_args else ""
        )
        if "-n" in command:
            lane = "parallel"
            returncode = scenario.parallel_returncode
            case_specs = [
                (
                    "tests.p",
                    f"test_p_{idx}",
                    "boom" if idx < scenario.parallel_failures else None,
                )
                for idx in range(scenario.parallel_tests)
            ]
        elif "and serial" in marker_value:
            lane = "serial"
            returncode = scenario.serial_returncode
            case_specs = [
                (
                    "tests.s",
                    f"test_s_{idx}",
                    "serial boom" if returncode != 0 and idx == 0 else None,
                )
                for idx in range(scenario.serial_tests)
            ]
        else:
            lane = "full_serial"
            returncode = scenario.full_serial_returncode
            case_specs = [
                (
                    "tests.f",
                    f"test_f_{idx}",
                    "full serial boom" if idx < scenario.full_serial_failures else None,
                )
                for idx in range(scenario.full_serial_tests)
            ]
        recorded_lanes.append(lane)
        recorded_envs[lane] = dict(environment)
        junit_path = extract_cli_flag_value(command, "--junitxml=")
        if junit_path is not None and (case_specs or returncode == 5):
            write_junit_xml(junit_path, case_specs)
        else:
            pass
        return returncode

    monkeypatch.setattr(
        parallel_runner,
        "run_pytest_subprocess",
        fake_run_pytest_subprocess,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMNI_CI_CPUSET", "0-7,16-23")
    monkeypatch.setenv("MASTER_PORT", "29500")
    shared_claim_directory = tmp_path / "shared-port-claims"
    monkeypatch.setenv(CLAIM_DIR_ENV, str(shared_claim_directory))
    step_summary_path = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary_path))
    if scenario.omni_ci_attempt is not None:
        monkeypatch.setenv("OMNI_CI_ATTEMPT", scenario.omni_ci_attempt)
    else:
        monkeypatch.delenv("OMNI_CI_ATTEMPT", raising=False)
    junit_report = tmp_path / "merged.xml"
    configuration = parallel_runner.ParallelRunnerConfiguration(
        partition_id=0,
        partition_size=2,
        partition_model_file=tmp_path / "durations.json",
        marker_expression="accelerator and not benchmark",
        workers=scenario.workers,
        basetemp=tmp_path / "basetemp",
        junit_report=junit_report,
        extra_pytest_arguments=scenario.extra_pytest_arguments,
    )

    returncode = parallel_runner.run_parallel_shard(configuration)
    captured = capsys.readouterr()

    assert returncode == scenario.expected_returncode
    assert tuple(recorded_lanes) == scenario.expected_lane_sequence
    assert all(
        "MASTER_PORT" not in environment for environment in recorded_envs.values()
    )
    assert all(
        environment[CLAIM_DIR_ENV] == str(shared_claim_directory)
        for environment in recorded_envs.values()
    )
    if "parallel" in recorded_envs:
        assert recorded_envs["parallel"]["OMP_NUM_THREADS"] == "4"
        assert recorded_envs["parallel"]["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    else:
        pass
    if "serial" in recorded_envs:
        assert recorded_envs["serial"]["OMP_NUM_THREADS"] == "16"
    else:
        pass
    if "full_serial" in recorded_envs:
        assert recorded_envs["full_serial"]["OMP_NUM_THREADS"] == "16"
    else:
        pass
    if scenario.expected_warning_fragment is not None:
        assert scenario.expected_warning_fragment in captured.out
    else:
        assert "OMNI_CI_ATTEMPT=" not in captured.out
        assert "skipping in-process retry" not in captured.out
    if scenario.expect_step_summary:
        assert step_summary_path.exists()
        summary_text = step_summary_path.read_text(encoding="utf-8")
        assert "passed via full serial fallback on retry attempt" in summary_text
        assert "failed on attempt 1" not in summary_text
    else:
        assert not step_summary_path.exists()
    if scenario.expected_report_tests is not None:
        suite = element_tree.parse(junit_report).getroot().find("testsuite")
        assert suite is not None
        assert int(suite.attrib["tests"]) == scenario.expected_report_tests
        assert int(suite.attrib["failures"]) == scenario.expected_report_failures
    else:
        assert not junit_report.exists()


@pytest.mark.skipif(
    importlib.util.find_spec("xdist") is None,
    reason="pytest-xdist is required for real xdist integration test",
)
@pytest.mark.parametrize(
    (
        "mode",
        "ci_attempt",
        "extra_args",
        "expected_returncodes",
        "expected_warning",
        "expected_tests",
        "expected_failures",
        "expect_step_summary",
    ),
    [
        ("pass", "1", (), (0,), None, 4, 0, False),
        (
            "parallel_only",
            "1",
            (),
            (1, 2),
            "skipping in-process retry",
            None,
            None,
            False,
        ),
        (
            "parallel_only",
            "2",
            (),
            (0,),
            "OMNI_CI_ATTEMPT=2: running full single-process serial pytest",
            4,
            0,
            True,
        ),
        (
            "skip_plus_persistent_fail",
            "1",
            (),
            (1, 2),
            "skipping in-process retry",
            None,
            None,
            False,
        ),
        (
            "skip_plus_persistent_fail",
            "2",
            (),
            (1,),
            "OMNI_CI_ATTEMPT=2: running full single-process serial pytest",
            None,
            None,
            False,
        ),
        (
            "parallel_only",
            "1",
            ("-x",),
            (1, 2),
            "skipping in-process retry",
            None,
            None,
            False,
        ),
    ],
)
def test_real_xdist_pass_fail_and_attempt_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    ci_attempt: str,
    extra_args: tuple[str, ...],
    expected_returncodes: tuple[int, ...],
    expected_warning: str | None,
    expected_tests: int | None,
    expected_failures: int | None,
    expect_step_summary: bool,
) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_serial_unit.py").write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "@pytest.mark.accelerator",
                f"@pytest.mark.{'serial'}",
                "def test_serial_only_case():",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tests_dir / "test_parallel_units.py").write_text(
        "\n".join(
            [
                "import os",
                "import pytest",
                "",
                "@pytest.mark.accelerator",
                "def test_master_port_cleared_and_claim_directory_shared():",
                "    assert 'MASTER_PORT' not in os.environ",
                f"    assert os.environ.get('{CLAIM_DIR_ENV}') == {str(tmp_path / 'shared-port-claims')!r}",
                "",
                "@pytest.mark.accelerator",
                "def test_conditional_mode():",
                "    run_mode = os.environ.get('OMNI_TEST_MODE', 'pass')",
                "    if run_mode == 'parallel_only':",
                "        assert 'PYTEST_XDIST_WORKER' not in os.environ",
                "    elif run_mode == 'skip_plus_persistent_fail':",
                "        if 'PYTEST_XDIST_WORKER' in os.environ:",
                "            raise AssertionError('failed in xdist')",
                "        pytest.skip('prerequisite unavailable in serial')",
                "    else:",
                "        assert True",
                "",
                "@pytest.mark.accelerator",
                "def test_secondary_persistent_bug():",
                "    if os.environ.get('OMNI_TEST_MODE') == 'skip_plus_persistent_fail':",
                "        raise AssertionError('persistent failure')",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    durations_file = tmp_path / "durations.json"
    durations_file.write_text("{}", encoding="utf-8")
    stub_root = tmp_path / "stubs"
    ci_dir = stub_root / "sglang" / "test" / "ci"
    ci_dir.mkdir(parents=True)
    (stub_root / "sglang" / "__init__.py").write_text("", encoding="utf-8")
    (stub_root / "sglang" / "test" / "__init__.py").write_text("", encoding="utf-8")
    (ci_dir / "__init__.py").write_text("", encoding="utf-8")
    (ci_dir / "ci_register.py").write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "from enum import Enum",
                "",
                "class HWBackend(Enum):",
                "    CPU = 'cpu'",
                "",
                "@dataclass",
                "class CIRegistry:",
                "    backend: HWBackend",
                "    filename: str",
                "    est_time: float",
                "",
                "def auto_partition(files, partition_id, partition_size):",
                "    ordered = sorted(files, key=lambda item: item.filename)",
                "    return [item for idx, item in enumerate(ordered) if idx % partition_size == partition_id]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    pythonpath_entries = [str(stub_root)]
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    else:
        pass
    pythonpath_entries.append(str(REPO_ROOT))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(pythonpath_entries))
    monkeypatch.setenv("MASTER_PORT", "29500")
    shared_claim_directory = tmp_path / "shared-port-claims"
    monkeypatch.setenv(CLAIM_DIR_ENV, str(shared_claim_directory))
    monkeypatch.setenv("OMNI_CI_CPUSET", "0-3")
    monkeypatch.setenv("OMNI_TEST_MODE", mode)
    monkeypatch.setenv("OMNI_CI_ATTEMPT", ci_attempt)
    step_summary_path = tmp_path / "e2e_step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary_path))
    monkeypatch.chdir(tmp_path)

    junit_report = tmp_path / "e2e_merged.xml"
    configuration = parallel_runner.ParallelRunnerConfiguration(
        partition_id=0,
        partition_size=1,
        partition_model_file=durations_file,
        marker_expression="accelerator and not benchmark",
        workers=2,
        basetemp=tmp_path / "e2e_work",
        junit_report=junit_report,
        extra_pytest_arguments=extra_args,
    )
    returncode = parallel_runner.run_parallel_shard(configuration)
    captured = capsys.readouterr()

    assert returncode in expected_returncodes
    if expected_warning is not None:
        assert expected_warning in captured.out
    else:
        assert "OMNI_CI_ATTEMPT=" not in captured.out
        assert "skipping in-process retry" not in captured.out
    if expect_step_summary:
        assert step_summary_path.exists()
        summary_text = step_summary_path.read_text(encoding="utf-8")
        assert "passed via full serial fallback on retry attempt" in summary_text
        assert "failed on attempt 1" not in summary_text
    else:
        assert not step_summary_path.exists()
    if expected_tests is not None:
        suite = element_tree.parse(junit_report).getroot().find("testsuite")
        assert suite is not None
        assert int(suite.attrib["tests"]) == expected_tests
        assert int(suite.attrib["failures"]) == expected_failures
    else:
        assert junit_report.exists()


def test_discover_serial_candidate_paths_handles_aliases_and_helpers(tmp_path: Path) -> None:
    tests_root = tmp_path / "tests"
    tests_root.mkdir()
    direct = tests_root / "test_direct.py"
    direct.write_text(
        "import pytest\n@pytest.mark.serial\ndef test_a(): pass\n",
        encoding="utf-8",
    )
    from_mark = tests_root / "test_from_mark.py"
    from_mark.write_text(
        "from pytest import mark\n@mark.serial\ndef test_b(): pass\n",
        encoding="utf-8",
    )
    aliased_mark = tests_root / "test_aliased_mark.py"
    aliased_mark.write_text(
        "from pytest import mark as m\npytestmark = m.serial\ndef test_c(): pass\n",
        encoding="utf-8",
    )
    aliased_pytest = tests_root / "test_aliased_pytest.py"
    aliased_pytest.write_text(
        "import pytest as pt\n@pt.mark.serial\ndef test_d(): pass\n",
        encoding="utf-8",
    )
    local_alias = tests_root / "test_local_alias.py"
    local_alias.write_text(
        "import pytest\nm = pytest.mark\n@m.serial\ndef test_e(): pass\n",
        encoding="utf-8",
    )
    unrelated = tests_root / "test_unrelated.py"
    unrelated.write_text(
        "# pytest.mark.serial in a comment\nclass Device:\n    serial = 1\n"
        "def test_f(): assert Device().serial == 1\n",
        encoding="utf-8",
    )

    discovered = parallel_runner.discover_serial_candidate_paths(tests_root)
    assert discovered == sorted(
        [
            direct.as_posix(),
            from_mark.as_posix(),
            aliased_mark.as_posix(),
            aliased_pytest.as_posix(),
            local_alias.as_posix(),
        ]
    )


def test_discover_serial_candidate_paths_falls_back_on_helper_or_conftest(
    tmp_path: Path,
) -> None:
    tests_root = tmp_path / "tests"
    tests_root.mkdir()
    (tests_root / "test_uses_helper.py").write_text(
        "from helpers import SERIAL\n@SERIAL\ndef test_x(): pass\n",
        encoding="utf-8",
    )
    (tests_root / "helpers.py").write_text(
        "from pytest import mark\nSERIAL = mark.serial\n",
        encoding="utf-8",
    )

    assert parallel_runner.discover_serial_candidate_paths(tests_root) is None
