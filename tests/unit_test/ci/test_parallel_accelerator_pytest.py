# SPDX-License-Identifier: Apache-2.0
"""Contracts for Torch global state guard and parallel accelerator pytest runner."""

import importlib.util
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.ci.utils import run_parallel_accelerator_pytest as parallel_runner

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, kw_only=True)
class TorchGuardScenario:
    """Declarative subprocess contract for pytest_torch_state_guard."""

    scenario_name: str
    files: dict[str, str]
    expected_returncode: int
    expected_text: str


@dataclass(frozen=True, kw_only=True)
class RunnerTriageScenario:
    """Declarative failure/retry triage contract for run_parallel_shard."""

    scenario_name: str
    serial_returncode: int
    serial_tests: int
    parallel_returncode: int
    parallel_tests: int
    parallel_failures: int
    parallel_output: str
    reverify_returncode: int
    extra_pytest_arguments: tuple[str, ...]
    expected_returncode: int
    expected_lane_sequence: tuple[str, ...]
    expected_report_tests: int | None
    expected_report_failures: int | None
    expect_reverify_warning: bool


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


RUNNER_TRIAGE_SCENARIOS = [
    RunnerTriageScenario(
        scenario_name="precise_pass_serial_and_parallel",
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=0,
        parallel_tests=2,
        parallel_failures=0,
        parallel_output="",
        reverify_returncode=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=3,
        expected_report_failures=0,
        expect_reverify_warning=False,
    ),
    RunnerTriageScenario(
        scenario_name="empty_serial_lane_still_passes",
        serial_returncode=5,
        serial_tests=0,
        parallel_returncode=0,
        parallel_tests=2,
        parallel_failures=0,
        parallel_output="",
        reverify_returncode=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=2,
        expected_report_failures=0,
        expect_reverify_warning=False,
    ),
    RunnerTriageScenario(
        scenario_name="both_lanes_empty_preserve_exit_5",
        serial_returncode=5,
        serial_tests=0,
        parallel_returncode=5,
        parallel_tests=0,
        parallel_failures=0,
        parallel_output="",
        reverify_returncode=0,
        extra_pytest_arguments=(),
        expected_returncode=5,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=None,
        expected_report_failures=None,
        expect_reverify_warning=False,
    ),
    RunnerTriageScenario(
        scenario_name="precise_retry_clears_parallel_only_flaky",
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=1,
        parallel_tests=2,
        parallel_failures=1,
        parallel_output="1 failed, 1 passed",
        reverify_returncode=0,
        extra_pytest_arguments=(),
        expected_returncode=0,
        expected_lane_sequence=("serial", "parallel", "reverify"),
        expected_report_tests=3,
        expected_report_failures=0,
        expect_reverify_warning=True,
    ),
    RunnerTriageScenario(
        scenario_name="precise_fail_propagates_persistent_bug",
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=1,
        parallel_tests=2,
        parallel_failures=1,
        parallel_output="1 failed, 1 passed",
        reverify_returncode=1,
        extra_pytest_arguments=(),
        expected_returncode=1,
        expected_lane_sequence=("serial", "parallel", "reverify"),
        expected_report_tests=3,
        expected_report_failures=1,
        expect_reverify_warning=False,
    ),
    RunnerTriageScenario(
        scenario_name="precise_fail_fast_on_xdist_worker_crash",
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=1,
        parallel_tests=2,
        parallel_failures=1,
        parallel_output="node down: not properly terminated",
        reverify_returncode=0,
        extra_pytest_arguments=(),
        expected_returncode=1,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=3,
        expected_report_failures=1,
        expect_reverify_warning=False,
    ),
    RunnerTriageScenario(
        scenario_name="precise_fail_fast_on_early_maxfail_abort",
        serial_returncode=0,
        serial_tests=1,
        parallel_returncode=1,
        parallel_tests=2,
        parallel_failures=1,
        parallel_output="stopping after 1 failures",
        reverify_returncode=0,
        extra_pytest_arguments=("-x",),
        expected_returncode=1,
        expected_lane_sequence=("serial", "parallel"),
        expected_report_tests=3,
        expected_report_failures=1,
        expect_reverify_warning=False,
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
    assert serial_cmd is not None
    assert "tests/" not in serial_cmd
    assert any(
        token.endswith("tests/test_model/test_plain_fallback.py")
        for token in serial_cmd
    )
    assert "-x" in serial_cmd
    assert "no:xdist" in serial_cmd
    assert "--maxfail=10" in parallel_cmd
    assert "--dist" in parallel_cmd
    assert "worksteal" in parallel_cmd

    parallel_env = parallel_runner.build_lane_environment(
        {"PATH": "/usr/bin", "MASTER_PORT": "29500"},
        omp_threads=4,
        compile_threads=1,
        clear_master_port=True,
    )
    assert parallel_env["OMP_NUM_THREADS"] == "4"
    assert parallel_env["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    assert "MASTER_PORT" not in parallel_env


@pytest.mark.parametrize(
    "scenario",
    RUNNER_TRIAGE_SCENARIOS,
    ids=lambda scenario: scenario.scenario_name,
)
def test_runner_triage_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: RunnerTriageScenario,
) -> None:
    recorded_lanes: list[str] = []
    recorded_envs: dict[str, dict[str, str]] = {}

    def fake_stream_subprocess(
        command: Sequence[str],
        environment: dict[str, str],
    ) -> parallel_runner.SubprocessRunResult:
        if "no:xdist" in command and "--auto-partition-id" in command:
            lane = "serial"
            returncode = scenario.serial_returncode
            case_specs = [
                ("tests.s", f"test_s_{idx}", None)
                for idx in range(scenario.serial_tests)
            ]
            output_text = ""
        elif "-n" in command:
            lane = "parallel"
            returncode = scenario.parallel_returncode
            case_specs = []
            for idx in range(scenario.parallel_tests):
                is_failing = idx < scenario.parallel_failures
                case_specs.append(
                    (
                        "tests.p",
                        f"test_p_{idx}",
                        "boom" if is_failing else None,
                    )
                )
            cache_dir = extract_cli_flag_value(command, "cache_dir=")
            if scenario.parallel_failures > 0 and cache_dir is not None:
                lastfailed_path = cache_dir / "v" / "cache" / "lastfailed"
                lastfailed_path.parent.mkdir(parents=True, exist_ok=True)
                failed_map = {
                    f"tests/p.py::test_p_{idx}": True
                    for idx in range(scenario.parallel_failures)
                }
                lastfailed_path.write_text(json.dumps(failed_map), encoding="utf-8")
            else:
                pass
            output_text = scenario.parallel_output
        else:
            lane = "reverify"
            returncode = scenario.reverify_returncode
            fail_msg = "still failing" if returncode != 0 else None
            case_specs = [
                ("tests.p", f"test_p_{idx}", fail_msg)
                for idx in range(scenario.parallel_failures)
            ]
            output_text = ""
        recorded_lanes.append(lane)
        recorded_envs[lane] = dict(environment)
        junit_path = extract_cli_flag_value(command, "--junitxml=")
        if junit_path is not None and (case_specs or returncode == 5):
            write_junit_xml(junit_path, case_specs)
        else:
            pass
        return parallel_runner.SubprocessRunResult(
            returncode=returncode,
            output_text=output_text,
        )

    monkeypatch.setattr(parallel_runner, "stream_subprocess", fake_stream_subprocess)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMNI_CI_CPUSET", "0-7,16-23")
    monkeypatch.setenv("MASTER_PORT", "29500")
    junit_report = tmp_path / "merged.xml"
    configuration = parallel_runner.ParallelRunnerConfiguration(
        partition_id=0,
        partition_size=2,
        partition_model_file=tmp_path / "durations.json",
        marker_expression="accelerator and not benchmark",
        workers=4,
        basetemp=tmp_path / "basetemp",
        junit_report=junit_report,
        extra_pytest_arguments=scenario.extra_pytest_arguments,
    )

    returncode = parallel_runner.run_parallel_shard(configuration)
    captured = capsys.readouterr()

    assert returncode == scenario.expected_returncode
    assert tuple(recorded_lanes) == scenario.expected_lane_sequence
    assert "MASTER_PORT" not in recorded_envs["parallel"]
    assert recorded_envs["parallel"]["OMP_NUM_THREADS"] == "4"
    assert recorded_envs["parallel"]["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
    if "serial" in recorded_envs:
        assert recorded_envs["serial"]["MASTER_PORT"] == "29500"
        assert recorded_envs["serial"]["OMP_NUM_THREADS"] == "16"
    else:
        pass
    if scenario.expect_reverify_warning:
        assert "::warning::Parallel-only pytest failure(s)" in captured.out
    else:
        assert "::warning::Parallel-only pytest failure(s)" not in captured.out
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
        "extra_args",
        "expected_returncodes",
        "expect_warning",
        "expected_tests",
        "expected_failures",
    ),
    [
        ("pass", (), (0,), False, 3, 0),
        ("parallel_only", (), (0,), True, 3, 0),
        ("persistent_fail", (), (1,), False, 3, 1),
        ("parallel_only", ("-x",), (1, 2), False, None, None),
    ],
)
def test_real_xdist_pass_fail_retry_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    extra_args: tuple[str, ...],
    expected_returncodes: tuple[int, ...],
    expect_warning: bool,
    expected_tests: int | None,
    expected_failures: int | None,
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
                "def test_parallel_clears_master_port():",
                "    assert 'MASTER_PORT' not in os.environ",
                "",
                "@pytest.mark.accelerator",
                "def test_conditional_mode():",
                "    run_mode = os.environ.get('OMNI_TEST_MODE', 'pass')",
                "    if run_mode == 'parallel_only':",
                "        assert 'PYTEST_XDIST_WORKER' not in os.environ",
                "    elif run_mode == 'persistent_fail':",
                "        raise AssertionError('persistent failure')",
                "    else:",
                "        assert True",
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
    monkeypatch.setenv("OMNI_CI_CPUSET", "0-3")
    monkeypatch.setenv("OMNI_TEST_MODE", mode)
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
    if expect_warning:
        assert "::warning::Parallel-only pytest failure(s)" in captured.out
    else:
        assert "::warning::Parallel-only pytest failure(s)" not in captured.out
    if expected_tests is not None:
        suite = element_tree.parse(junit_report).getroot().find("testsuite")
        assert suite is not None
        assert int(suite.attrib["tests"]) == expected_tests
        assert int(suite.attrib["failures"]) == expected_failures
    else:
        assert junit_report.exists()
