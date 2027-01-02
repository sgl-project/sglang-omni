# SPDX-License-Identifier: Apache-2.0
"""Run accelerator unit tests with attempt-1 xdist split and full-shard serial fallback."""

import argparse
import ast
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as element_tree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MARKER_EXPRESSION = "accelerator and not benchmark"
DEFAULT_PARTITION_MODEL = Path(".github/unit_test_accelerator_durations.json")
EXIT_NO_TESTS_COLLECTED = 5


@dataclass(frozen=True, kw_only=True)
class JUnitSummary:
    """Minimal summary parsed from a JUnit XML report."""

    total_tests: int
    failures: int
    errors: int


@dataclass(frozen=True, kw_only=True)
class ParallelRunnerConfiguration:
    """Resolved execution configuration for one accelerator test shard."""

    partition_id: int
    partition_size: int
    partition_model_file: Path
    marker_expression: str
    workers: int
    basetemp: Path | None
    junit_report: Path | None
    extra_pytest_arguments: tuple[str, ...]


def resolve_ci_attempt(environment: dict[str, str]) -> int:
    """Return the 1-based outer CI retry attempt from OMNI_CI_ATTEMPT."""
    raw_attempt = environment.get("OMNI_CI_ATTEMPT", "").strip()
    if not raw_attempt:
        return 1
    else:
        pass
    try:
        parsed_attempt = int(raw_attempt)
    except ValueError:
        return 1
    if parsed_attempt >= 1:
        return parsed_attempt
    else:
        return 1


def resolve_available_cpu_count(environment: dict[str, str]) -> int:
    """Determine CPU count scoped to OMNI_CI_CPUSET or OS affinity."""
    cpuset_spec = environment.get("OMNI_CI_CPUSET", "").strip()
    if cpuset_spec:
        total_cpus = 0
        for raw_token in cpuset_spec.split(","):
            token = raw_token.strip()
            if not token:
                continue
            else:
                pass
            if "-" in token:
                start_text, end_text = token.split("-", maxsplit=1)
                total_cpus += int(end_text) - int(start_text) + 1
            else:
                total_cpus += 1
        if total_cpus > 0:
            return total_cpus
        else:
            pass
    else:
        pass
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return len(affinity)
            else:
                pass
        except OSError:
            pass
    else:
        pass
    detected = os.cpu_count()
    if detected is not None and detected > 0:
        return detected
    else:
        return 1


VALUE_TAKING_PYTEST_OPTIONS = frozenset(
    {
        "-k",
        "-m",
        "-n",
        "-o",
        "-p",
        "-c",
        "-W",
        "--tb",
        "--rootdir",
        "--maxfail",
        "--capture",
        "--dist",
        "--basetemp",
        "--junitxml",
        "--junit-xml",
    }
)


def split_extra_pytest_arguments(
    extra_pytest_arguments: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Split trailing extra pytest arguments into positional targets and options."""
    positional_targets: list[str] = []
    option_arguments: list[str] = []
    expect_option_value = False
    for argument in extra_pytest_arguments:
        if expect_option_value:
            option_arguments.append(argument)
            expect_option_value = False
        elif argument.startswith("-"):
            option_arguments.append(argument)
            option_name = argument.split("=", maxsplit=1)[0]
            if "=" not in argument and option_name in VALUE_TAKING_PYTEST_OPTIONS:
                expect_option_value = True
            else:
                pass
        else:
            positional_targets.append(argument)
    return positional_targets, option_arguments


def _file_uses_serial_marker(content: str) -> bool:
    """Detect pytest serial marker references, including aliased imports."""
    if "serial" not in content:
        return False
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return True

    pytest_aliases: set[str] = {"pytest"}
    mark_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pytest":
                    pytest_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                if alias.name == "mark":
                    mark_aliases.add(alias.asname or alias.name)

    # Track simple local aliases such as `m = pytest.mark` or `m = pt.mark`.
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            if (
                node.value.attr == "mark"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id in pytest_aliases
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mark_aliases.add(target.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "serial":
            parent = node.value
            if isinstance(parent, ast.Name) and parent.id in mark_aliases:
                return True
            if (
                isinstance(parent, ast.Attribute)
                and parent.attr == "mark"
                and (
                    not isinstance(parent.value, ast.Name)
                    or parent.value.id in pytest_aliases
                )
            ):
                return True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_marker"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "serial"
        ):
            return True
    return False


def discover_serial_candidate_paths(tests_root: Path) -> list[str] | None:
    """Find test files referencing pytest serial markers to avoid full tree scans."""
    if not tests_root.exists():
        return None
    candidate_paths: list[str] = []
    for python_path in sorted(tests_root.rglob("*.py")):
        try:
            content = python_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not _file_uses_serial_marker(content):
            continue
        if python_path.name.startswith("test_") or python_path.name.endswith(
            "_test.py"
        ):
            candidate_paths.append(python_path.as_posix())
        else:
            # conftest.py or shared helper modules can apply or re-export the
            # serial marker to arbitrary test files; fall back to full scan.
            return None
    return candidate_paths


def extract_target_and_base_flags(
    extra_pytest_arguments: Sequence[str],
    default_targets: Sequence[str],
    default_fail_flag: str,
) -> list[str]:
    """Ensure default targets and standard verbosity/fail-bound flags are present."""
    positional_targets, option_arguments = split_extra_pytest_arguments(
        extra_pytest_arguments
    )
    has_fail_bound = False
    for argument in option_arguments:
        if (
            argument == "-x"
            or argument == "--exitfirst"
            or argument.startswith("--maxfail")
        ):
            has_fail_bound = True
        else:
            pass
    prefix_arguments: list[str] = []
    if not positional_targets:
        prefix_arguments.extend(default_targets)
    else:
        pass
    prefix_arguments.append("-v")
    if not has_fail_bound:
        prefix_arguments.append(default_fail_flag)
    else:
        pass
    return prefix_arguments


def build_common_pytest_command(
    configuration: ParallelRunnerConfiguration,
    marker_filter: str,
    default_targets: Sequence[str],
    default_fail_flag: str,
    basetemp_path: Path,
    junit_path: Path,
    cache_dir: Path,
    include_partition_plugin: bool,
) -> list[str]:
    """Build baseline pytest command flags shared across serial and parallel lanes."""
    command = [
        sys.executable,
        "-m",
        "pytest",
    ]
    command.extend(
        extract_target_and_base_flags(
            configuration.extra_pytest_arguments,
            default_targets=default_targets,
            default_fail_flag=default_fail_flag,
        )
    )
    command.extend(["-m", marker_filter])
    if include_partition_plugin:
        command.extend(
            [
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                str(configuration.partition_id),
                "--auto-partition-size",
                str(configuration.partition_size),
                "--partition-model-file",
                str(configuration.partition_model_file),
            ]
        )
    else:
        pass
    command.extend(
        [
            "-p",
            "scripts.ci.utils.pytest_torch_state_guard",
            f"--basetemp={basetemp_path}",
            f"--junitxml={junit_path}",
            "-o",
            f"cache_dir={cache_dir}",
        ]
    )
    if trace_directory := os.environ.get("OMNI_GPU_TRACE_DIR"):
        trace_path = (
            Path(trace_directory)
            / f"{configuration.partition_id}-{junit_path.stem}.json"
        )
        command.extend(
            ["-p", "scripts.ci.utils.pytest_gpu_trace", "--gpu-trace", str(trace_path)]
        )
    return command


def build_serial_lane_command(
    configuration: ParallelRunnerConfiguration,
    basetemp_path: Path,
    junit_path: Path,
    cache_dir: Path,
    tests_root: Path = Path("tests"),
) -> list[str] | None:
    """Build pytest invocation for serial-marked accelerator tests."""
    positional_targets, unused_options = split_extra_pytest_arguments(
        configuration.extra_pytest_arguments
    )
    if positional_targets:
        default_targets: Sequence[str] = ()
    else:
        discovered = discover_serial_candidate_paths(tests_root)
        if discovered is None:
            default_targets = ("tests/",)
        elif not discovered:
            return None
        else:
            default_targets = discovered
    marker_filter = f"({configuration.marker_expression}) and serial"
    command = build_common_pytest_command(
        configuration=configuration,
        marker_filter=marker_filter,
        default_targets=default_targets,
        default_fail_flag="-x",
        basetemp_path=basetemp_path,
        junit_path=junit_path,
        cache_dir=cache_dir,
        include_partition_plugin=True,
    )
    command.extend(["-p", "no:xdist"])
    command.extend(configuration.extra_pytest_arguments)
    return command


def build_parallel_lane_command(
    configuration: ParallelRunnerConfiguration,
    basetemp_path: Path,
    junit_path: Path,
    cache_dir: Path,
) -> list[str]:
    """Build pytest-xdist invocation for parallel accelerator tests."""
    marker_filter = f"({configuration.marker_expression}) and not serial"
    command = build_common_pytest_command(
        configuration=configuration,
        marker_filter=marker_filter,
        default_targets=("tests/",),
        default_fail_flag="-x",
        basetemp_path=basetemp_path,
        junit_path=junit_path,
        cache_dir=cache_dir,
        include_partition_plugin=True,
    )
    command.extend(
        [
            "-n",
            str(configuration.workers),
            "--dist",
            "worksteal",
        ]
    )
    command.extend(configuration.extra_pytest_arguments)
    return command


def build_full_serial_command(
    configuration: ParallelRunnerConfiguration,
    basetemp_path: Path,
    junit_path: Path,
    cache_dir: Path,
) -> list[str]:
    """Build single-process serial pytest invocation for an entire shard."""
    command = build_common_pytest_command(
        configuration=configuration,
        marker_filter=configuration.marker_expression,
        default_targets=("tests/",),
        default_fail_flag="-x",
        basetemp_path=basetemp_path,
        junit_path=junit_path,
        cache_dir=cache_dir,
        include_partition_plugin=True,
    )
    command.extend(["-p", "no:xdist"])
    command.extend(configuration.extra_pytest_arguments)
    return command


def build_lane_environment(
    base_environment: dict[str, str],
    omp_threads: int,
    compile_threads: int | None,
) -> dict[str, str]:
    """Build environment variables controlling intra-worker CPU thread pools."""
    lane_environment = dict(base_environment)
    lane_environment["OMP_NUM_THREADS"] = str(max(1, omp_threads))
    lane_environment["MKL_NUM_THREADS"] = str(max(1, omp_threads))
    if compile_threads is not None:
        lane_environment["TORCHINDUCTOR_COMPILE_THREADS"] = str(max(1, compile_threads))
    else:
        pass
    # Independent lanes must select rendezvous ports from their own runtime.
    lane_environment.pop("MASTER_PORT", None)
    return lane_environment


def run_pytest_subprocess(
    command: Sequence[str],
    environment: dict[str, str],
) -> int:
    """Run a pytest subprocess inheriting stdout/stderr and return its exit code."""
    completed = subprocess.run(command, env=environment, check=False)
    return completed.returncode


def append_step_summary_note(
    environment: dict[str, str],
    message: str,
) -> None:
    """Append a markdown line to GITHUB_STEP_SUMMARY when running in GitHub Actions."""
    summary_path = environment.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    else:
        pass
    try:
        with Path(summary_path).open("a", encoding="utf-8") as summary_handle:
            summary_handle.write(f"{message}\n")
    except OSError as error:
        sys.stderr.write(f"warning: failed to write GITHUB_STEP_SUMMARY: {error}\n")
        sys.stderr.flush()


def parse_junit_summary(junit_path: Path) -> JUnitSummary | None:
    """Parse testcase counts from a JUnit XML report if present and valid."""
    if not junit_path.exists():
        return None
    else:
        pass
    try:
        root = element_tree.parse(junit_path).getroot()
    except element_tree.ParseError:
        return None
    if root.tag == "testsuite":
        suites = [root]
    else:
        suites = list(root.findall("testsuite"))
    total_tests = 0
    failures = 0
    errors = 0
    for suite in suites:
        total_tests += int(suite.attrib.get("tests", "0"))
        failures += int(suite.attrib.get("failures", "0"))
        errors += int(suite.attrib.get("errors", "0"))
    return JUnitSummary(total_tests=total_tests, failures=failures, errors=errors)


def merge_junit_reports(
    report_paths: Sequence[Path],
    output_path: Path,
) -> None:
    """Combine valid JUnit XML reports into a single testsuite XML file."""
    merged_suite = element_tree.Element("testsuite", name="pytest")
    total_tests = 0
    total_failures = 0
    total_errors = 0
    total_skipped = 0
    total_time = 0.0
    for report_path in report_paths:
        if not report_path.exists():
            continue
        else:
            pass
        try:
            root = element_tree.parse(report_path).getroot()
        except element_tree.ParseError:
            continue
        if root.tag == "testsuite":
            suites = [root]
        else:
            suites = list(root.findall("testsuite"))
        for suite in suites:
            try:
                total_time += float(suite.attrib.get("time", "0"))
            except ValueError:
                pass
            for testcase in suite.findall("testcase"):
                merged_suite.append(testcase)
                total_tests += 1
                if testcase.find("failure") is not None:
                    total_failures += 1
                else:
                    pass
                if testcase.find("error") is not None:
                    total_errors += 1
                else:
                    pass
                if testcase.find("skipped") is not None:
                    total_skipped += 1
                else:
                    pass
    merged_suite.attrib["tests"] = str(total_tests)
    merged_suite.attrib["failures"] = str(total_failures)
    merged_suite.attrib["errors"] = str(total_errors)
    merged_suite.attrib["skipped"] = str(total_skipped)
    merged_suite.attrib["time"] = f"{total_time:.3f}"
    wrapper = element_tree.Element("testsuites", name="pytest tests")
    wrapper.append(merged_suite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    element_tree.ElementTree(wrapper).write(
        output_path,
        encoding="utf-8",
        xml_declaration=True,
    )


def run_parallel_shard(configuration: ParallelRunnerConfiguration) -> int:
    """Execute attempt-1 xdist split or full-shard serial fallback on retries."""
    base_environment = dict(os.environ)
    attempt = resolve_ci_attempt(base_environment)
    available_cpus = resolve_available_cpu_count(base_environment)
    serial_environment = build_lane_environment(
        base_environment=base_environment,
        omp_threads=available_cpus,
        compile_threads=None,
    )
    with tempfile.TemporaryDirectory(prefix="omni-parallel-pytest-") as managed_temp:
        if configuration.basetemp is not None:
            workspace_root = configuration.basetemp
        else:
            workspace_root = Path(managed_temp)
        workspace_root.mkdir(parents=True, exist_ok=True)
        reports_dir = workspace_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        if attempt >= 2 or configuration.workers <= 1:
            if attempt >= 2:
                sys.stdout.write(
                    f"::warning::OMNI_CI_ATTEMPT={attempt}: running full single-process "
                    f"serial pytest for partition {configuration.partition_id} "
                    f"(parallel -n {configuration.workers} only runs on attempt 1).\n"
                )
                sys.stdout.flush()
            else:
                pass
            full_serial_junit = reports_dir / "serial_full.xml"
            full_serial_command = build_full_serial_command(
                configuration=configuration,
                basetemp_path=workspace_root / "basetemp-serial-full",
                junit_path=full_serial_junit,
                cache_dir=workspace_root / "cache-serial-full",
            )
            full_serial_returncode = run_pytest_subprocess(
                full_serial_command,
                serial_environment,
            )
            if configuration.junit_report is not None:
                merge_junit_reports([full_serial_junit], configuration.junit_report)
            else:
                pass
            if attempt >= 2 and full_serial_returncode == 0:
                append_step_summary_note(
                    base_environment,
                    f"- Note: partition {configuration.partition_id} passed via full "
                    f"serial fallback on retry attempt {attempt} (attempt 1 uses "
                    f"parallel -n {configuration.workers}).",
                )
            else:
                pass
            return full_serial_returncode
        else:
            pass

        serial_junit = reports_dir / "serial.xml"
        parallel_junit = reports_dir / "parallel.xml"
        serial_cache = workspace_root / "cache-serial"
        parallel_cache = workspace_root / "cache-parallel"

        serial_command = build_serial_lane_command(
            configuration=configuration,
            basetemp_path=workspace_root / "basetemp-serial",
            junit_path=serial_junit,
            cache_dir=serial_cache,
        )
        serial_ran_tests = False
        if serial_command is not None:
            serial_returncode = run_pytest_subprocess(
                serial_command, serial_environment
            )
            serial_summary = parse_junit_summary(serial_junit)
            serial_ran_tests = True
            if serial_returncode == EXIT_NO_TESTS_COLLECTED and (
                serial_summary is None
                or (serial_summary.failures == 0 and serial_summary.errors == 0)
            ):
                serial_ran_tests = False
            elif serial_returncode != 0:
                if configuration.junit_report is not None:
                    merge_junit_reports([serial_junit], configuration.junit_report)
                else:
                    pass
                return serial_returncode
            else:
                pass
        else:
            pass

        parallel_command = build_parallel_lane_command(
            configuration=configuration,
            basetemp_path=workspace_root / "basetemp-parallel",
            junit_path=parallel_junit,
            cache_dir=parallel_cache,
        )
        parallel_environment = build_lane_environment(
            base_environment=base_environment,
            omp_threads=max(1, available_cpus // max(1, configuration.workers)),
            compile_threads=1,
        )
        parallel_returncode = run_pytest_subprocess(
            parallel_command,
            parallel_environment,
        )
        parallel_summary = parse_junit_summary(parallel_junit)

        if parallel_returncode == 0:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                )
            else:
                pass
            return 0
        elif parallel_returncode == EXIT_NO_TESTS_COLLECTED and (
            parallel_summary is None
            or (parallel_summary.failures == 0 and parallel_summary.errors == 0)
        ):
            if serial_ran_tests:
                if configuration.junit_report is not None:
                    merge_junit_reports([serial_junit], configuration.junit_report)
                else:
                    pass
                return 0
            else:
                return EXIT_NO_TESTS_COLLECTED
        else:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                )
            else:
                pass
            sys.stdout.write(
                f"::warning::Parallel -n {configuration.workers} lane failed on "
                f"partition {configuration.partition_id} (exit={parallel_returncode}); "
                f"skipping in-process retry so outer CI retry can clean GPUs and "
                f"rerun the full partition serially.\n"
            )
            sys.stdout.flush()
            return parallel_returncode


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for parallel accelerator pytest runner."""
    parser = argparse.ArgumentParser(
        description="Run accelerator pytest tests with serial and xdist lanes."
    )
    parser.add_argument(
        "--partition-id",
        type=int,
        default=0,
        help="Zero-based shard partition identifier passed to pytest_partition.",
    )
    parser.add_argument(
        "--partition-size",
        type=int,
        default=2,
        help="Total partition count passed to pytest_partition.",
    )
    parser.add_argument(
        "--partition-model-file",
        type=Path,
        default=DEFAULT_PARTITION_MODEL,
        help="Path to the CI partition duration model JSON file.",
    )
    parser.add_argument(
        "--marker-expression",
        type=str,
        default=DEFAULT_MARKER_EXPRESSION,
        help="Base pytest -m marker expression before serial/not-serial splitting.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of pytest-xdist workers for non-serial tests.",
    )
    parser.add_argument(
        "--basetemp",
        type=Path,
        default=None,
        help="Workspace directory hosting serial/parallel basetemp and intermediate XMLs.",
    )
    parser.add_argument(
        "--junit-report",
        type=Path,
        default=None,
        help="Optional output path for the merged JUnit XML report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint parsing configuration and executing the test shard."""
    parser = build_argument_parser()
    parsed, extra_pytest_arguments = parser.parse_known_args(argv)
    configuration = ParallelRunnerConfiguration(
        partition_id=parsed.partition_id,
        partition_size=parsed.partition_size,
        partition_model_file=parsed.partition_model_file,
        marker_expression=parsed.marker_expression,
        workers=parsed.workers,
        basetemp=parsed.basetemp,
        junit_report=parsed.junit_report,
        extra_pytest_arguments=tuple(extra_pytest_arguments),
    )
    return run_parallel_shard(configuration)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
