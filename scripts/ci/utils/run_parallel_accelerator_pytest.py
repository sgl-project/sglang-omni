# SPDX-License-Identifier: Apache-2.0
"""Run accelerator unit tests with serial/xdist split and targeted serial reverify."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as element_tree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MARKER_EXPRESSION = "accelerator and not benchmark"
DEFAULT_PARTITION_MODEL = Path(".github/unit_test_accelerator_durations.json")
DEFAULT_PARALLEL_MAXFAIL = 10
EARLY_ABORT_MARKER = "stopping after "
EXIT_NO_TESTS_COLLECTED = 5
EXIT_INTERNAL_ERROR = 3
CRASH_OUTPUT_MARKERS = (
    "INTERNALERROR>",
    "node down:",
    "Worker crashed",
    "Segmentation fault",
    "Fatal Python error",
    "Aborted (core dumped)",
    "pytest.UsageError",
)


@dataclass(frozen=True, kw_only=True)
class SubprocessRunResult:
    """Captured result from executing a streaming pytest subprocess."""

    returncode: int
    output_text: str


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


def discover_serial_candidate_paths(tests_root: Path) -> list[str] | None:
    """Find test files referencing pytest.mark.serial to avoid full tree scans."""
    if not tests_root.exists():
        return None
    else:
        pass
    candidate_paths: list[str] = []
    for python_path in sorted(tests_root.rglob("*.py")):
        try:
            content = python_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "mark.serial" not in content:
            continue
        else:
            pass
        if python_path.name == "conftest.py":
            return None
        elif python_path.name.startswith("test_") or python_path.name.endswith(
            "_test.py"
        ):
            if "pytest.mark.serial" in content:
                candidate_paths.append(python_path.as_posix())
            else:
                pass
        else:
            pass
    return candidate_paths


def resolve_maxfail_limit(extra_pytest_arguments: Sequence[str]) -> int | None:
    """Resolve the active maxfail threshold for the parallel pytest lane."""
    unused_targets, option_arguments = split_extra_pytest_arguments(
        extra_pytest_arguments
    )
    resolved_limit: int | None = DEFAULT_PARALLEL_MAXFAIL
    index = 0
    while index < len(option_arguments):
        argument = option_arguments[index]
        if argument == "-x" or argument == "--exitfirst":
            resolved_limit = 1
        elif argument.startswith("--maxfail="):
            raw_value = argument.split("=", maxsplit=1)[1]
            parsed_value = int(raw_value)
            resolved_limit = parsed_value if parsed_value > 0 else None
        elif argument == "--maxfail" and index + 1 < len(option_arguments):
            parsed_value = int(option_arguments[index + 1])
            resolved_limit = parsed_value if parsed_value > 0 else None
            index += 1
        else:
            pass
        index += 1
    return resolved_limit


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
        default_fail_flag=f"--maxfail={DEFAULT_PARALLEL_MAXFAIL}",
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


def build_reverify_command(
    configuration: ParallelRunnerConfiguration,
    failed_nodeids: Sequence[str],
    basetemp_path: Path,
    junit_path: Path,
    cache_dir: Path,
) -> list[str]:
    """Build targeted serial reverify command for parallel-only failures."""
    unused_targets, extra_flags = split_extra_pytest_arguments(
        configuration.extra_pytest_arguments
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        *failed_nodeids,
        "-v",
        "-x",
        "-p",
        "no:xdist",
        "-p",
        "scripts.ci.utils.pytest_torch_state_guard",
        f"--basetemp={basetemp_path}",
        f"--junitxml={junit_path}",
        "-o",
        f"cache_dir={cache_dir}",
    ]
    command.extend(extra_flags)
    return command


def build_lane_environment(
    base_environment: dict[str, str],
    omp_threads: int,
    compile_threads: int | None,
    clear_master_port: bool = False,
) -> dict[str, str]:
    """Build environment variables controlling intra-worker CPU thread pools."""
    lane_environment = dict(base_environment)
    lane_environment["OMP_NUM_THREADS"] = str(max(1, omp_threads))
    lane_environment["MKL_NUM_THREADS"] = str(max(1, omp_threads))
    if compile_threads is not None:
        lane_environment["TORCHINDUCTOR_COMPILE_THREADS"] = str(max(1, compile_threads))
    else:
        pass
    if clear_master_port:
        # note (0xtoward): Unset inherited MASTER_PORT so concurrent xdist workers claim distinct NCCL ports via resolve_nccl_port.
        lane_environment.pop("MASTER_PORT", None)
    else:
        pass
    return lane_environment


def stream_subprocess(
    command: Sequence[str],
    environment: dict[str, str],
) -> SubprocessRunResult:
    """Run a subprocess streaming combined output live and capturing lines."""
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    captured_lines: list[str] = []

    def pump_output() -> None:
        stdout_pipe = process.stdout
        if stdout_pipe is None:
            return
        else:
            pass
        for output_line in stdout_pipe:
            sys.stdout.write(output_line)
            sys.stdout.flush()
            captured_lines.append(output_line)

    reader_thread = threading.Thread(target=pump_output, daemon=True)
    reader_thread.start()
    returncode = process.wait()
    reader_thread.join(timeout=2.0)
    if reader_thread.is_alive():
        sys.stderr.write(
            "warning: subprocess stdout pump remained open after process exit\n"
        )
        sys.stderr.flush()
    else:
        pass
    return SubprocessRunResult(
        returncode=returncode,
        output_text="".join(captured_lines),
    )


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


def contains_crash_marker(output_text: str) -> bool:
    """Return whether subprocess output shows non-test crash or worker abort signatures."""
    for marker in CRASH_OUTPUT_MARKERS:
        if marker in output_text:
            return True
        else:
            pass
    return False


def read_lastfailed_nodeids(cache_dir: Path) -> list[str]:
    """Read exact failed nodeids from pytest lastfailed cache JSON."""
    lastfailed_path = cache_dir / "v" / "cache" / "lastfailed"
    if not lastfailed_path.exists():
        return []
    else:
        pass
    try:
        payload = json.loads(lastfailed_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    else:
        pass
    return [str(nodeid) for nodeid in payload.keys()]


def merge_junit_reports(
    report_paths: Sequence[Path],
    output_path: Path,
    cleared_reverify_cases: set[tuple[str, str]] | None,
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
                case_key = (
                    testcase.attrib.get("classname", ""),
                    testcase.attrib.get("name", ""),
                )
                if (
                    cleared_reverify_cases is not None
                    and case_key in cleared_reverify_cases
                    and (
                        testcase.find("failure") is not None
                        or testcase.find("error") is not None
                    )
                ):
                    continue
                else:
                    pass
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


def collect_passing_case_keys(junit_path: Path) -> set[tuple[str, str]]:
    """Collect (classname, name) pairs that passed in a reverify JUnit XML report."""
    passing_keys: set[tuple[str, str]] = set()
    if not junit_path.exists():
        return passing_keys
    else:
        pass
    try:
        root = element_tree.parse(junit_path).getroot()
    except element_tree.ParseError:
        return passing_keys
    if root.tag == "testsuite":
        suites = [root]
    else:
        suites = list(root.findall("testsuite"))
    for suite in suites:
        for testcase in suite.findall("testcase"):
            if (
                testcase.find("failure") is None
                and testcase.find("error") is None
                and testcase.find("skipped") is None
            ):
                passing_keys.add(
                    (
                        testcase.attrib.get("classname", ""),
                        testcase.attrib.get("name", ""),
                    )
                )
            else:
                pass
    return passing_keys


def run_parallel_shard(configuration: ParallelRunnerConfiguration) -> int:
    """Execute serial lane, parallel xdist lane, and targeted serial reverify."""
    base_environment = dict(os.environ)
    available_cpus = resolve_available_cpu_count(base_environment)
    with tempfile.TemporaryDirectory(prefix="omni-parallel-pytest-") as managed_temp:
        if configuration.basetemp is not None:
            workspace_root = configuration.basetemp
        else:
            workspace_root = Path(managed_temp)
        workspace_root.mkdir(parents=True, exist_ok=True)
        reports_dir = workspace_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        serial_junit = reports_dir / "serial.xml"
        parallel_junit = reports_dir / "parallel.xml"
        reverify_junit = reports_dir / "reverify.xml"
        serial_cache = workspace_root / "cache-serial"
        parallel_cache = workspace_root / "cache-parallel"
        reverify_cache = workspace_root / "cache-reverify"

        serial_command = build_serial_lane_command(
            configuration=configuration,
            basetemp_path=workspace_root / "basetemp-serial",
            junit_path=serial_junit,
            cache_dir=serial_cache,
        )
        serial_environment = build_lane_environment(
            base_environment=base_environment,
            omp_threads=available_cpus,
            compile_threads=None,
        )
        serial_ran_tests = False
        if serial_command is not None:
            serial_result = stream_subprocess(serial_command, serial_environment)
            serial_summary = parse_junit_summary(serial_junit)
            serial_ran_tests = True
            if serial_result.returncode == EXIT_NO_TESTS_COLLECTED and (
                serial_summary is None
                or (serial_summary.failures == 0 and serial_summary.errors == 0)
            ):
                serial_ran_tests = False
            elif serial_result.returncode != 0:
                if configuration.junit_report is not None:
                    merge_junit_reports(
                        [serial_junit],
                        configuration.junit_report,
                        cleared_reverify_cases=None,
                    )
                else:
                    pass
                return serial_result.returncode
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
            clear_master_port=True,
        )
        parallel_result = stream_subprocess(parallel_command, parallel_environment)
        parallel_summary = parse_junit_summary(parallel_junit)

        if parallel_result.returncode == 0:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                    cleared_reverify_cases=None,
                )
            else:
                pass
            return 0
        elif parallel_result.returncode == EXIT_NO_TESTS_COLLECTED and (
            parallel_summary is None
            or (parallel_summary.failures == 0 and parallel_summary.errors == 0)
        ):
            if serial_ran_tests:
                if configuration.junit_report is not None:
                    merge_junit_reports(
                        [serial_junit],
                        configuration.junit_report,
                        cleared_reverify_cases=None,
                    )
                else:
                    pass
                return 0
            else:
                return EXIT_NO_TESTS_COLLECTED
        else:
            pass

        maxfail_limit = resolve_maxfail_limit(configuration.extra_pytest_arguments)
        has_crash_signature = (
            parallel_result.returncode >= EXIT_INTERNAL_ERROR
            or contains_crash_marker(parallel_result.output_text)
            or parallel_summary is None
            or (parallel_summary.failures + parallel_summary.errors) == 0
        )
        aborted_early = EARLY_ABORT_MARKER in parallel_result.output_text or (
            parallel_summary is not None
            and maxfail_limit is not None
            and (parallel_summary.failures + parallel_summary.errors) >= maxfail_limit
        )
        if has_crash_signature or aborted_early:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                    cleared_reverify_cases=None,
                )
            else:
                pass
            return parallel_result.returncode
        else:
            pass

        failed_nodeids = read_lastfailed_nodeids(parallel_cache)
        if not failed_nodeids:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                    cleared_reverify_cases=None,
                )
            else:
                pass
            return parallel_result.returncode
        else:
            pass

        reverify_command = build_reverify_command(
            configuration=configuration,
            failed_nodeids=failed_nodeids,
            basetemp_path=workspace_root / "basetemp-reverify",
            junit_path=reverify_junit,
            cache_dir=reverify_cache,
        )
        reverify_result = stream_subprocess(reverify_command, serial_environment)
        if reverify_result.returncode == 0:
            joined_nodeids = ", ".join(failed_nodeids)
            sys.stdout.write(
                f"::warning::Parallel-only pytest failure(s) passed serial reverify "
                f"(candidate for @pytest.mark.serial): {joined_nodeids}\n"
            )
            sys.stdout.flush()
            if configuration.junit_report is not None:
                cleared_cases = collect_passing_case_keys(reverify_junit)
                merge_junit_reports(
                    [serial_junit, parallel_junit, reverify_junit],
                    configuration.junit_report,
                    cleared_reverify_cases=cleared_cases,
                )
            else:
                pass
            return 0
        else:
            if configuration.junit_report is not None:
                merge_junit_reports(
                    [serial_junit, parallel_junit],
                    configuration.junit_report,
                    cleared_reverify_cases=None,
                )
            else:
                pass
            return reverify_result.returncode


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
