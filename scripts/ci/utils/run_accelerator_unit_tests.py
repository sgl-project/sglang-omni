# SPDX-License-Identifier: Apache-2.0
"""Run the CI accelerator unit-test partitions across visible GPUs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sglang_omni.utils.port_claim import CLAIM_DIR_ENV, claim_directory

DEFAULT_PARTITION_MODEL_PATH = Path(".github/unit_test_accelerator_durations.json")
PYTEST_NO_TESTS_EXIT_CODE = 5
SINGLE_GPU_MARKER_EXPRESSION = "accelerator and not benchmark and not multi_gpu"
MULTI_GPU_MARKER_EXPRESSION = "accelerator and not benchmark and multi_gpu"


@dataclass(frozen=True, kw_only=True)
class ShardExecutionConfiguration:
    shard_index: int
    partition_count: int
    gpu_identifier: str
    cpuset_specification: str
    temporary_directory: Path
    port_claim_directory: Path
    junit_report_path: Path | None


def parse_cpuset_ranges(cpuset_specification: str) -> list[list[int]]:
    """Parse a Linux cpulist string into a list of inclusive integer ranges."""
    ranges: list[list[int]] = []
    for raw_part in cpuset_specification.split(","):
        cleaned_part = raw_part.strip()
        if not cleaned_part:
            continue
        else:
            pass
        if "-" in cleaned_part:
            start_text, end_text = cleaned_part.split("-", 1)
            start_cpu = int(start_text)
            end_cpu = int(end_text)
            if end_cpu < start_cpu:
                raise ValueError(
                    f"Invalid descending CPU range in cpuset: {cleaned_part}"
                )
            else:
                pass
            ranges.append(list(range(start_cpu, end_cpu + 1)))
        else:
            ranges.append([int(cleaned_part)])
    return ranges


def format_cpuset_integers(cpu_identifiers: Sequence[int]) -> str:
    """Format sorted CPU IDs into a compact Linux cpulist string."""
    unique_sorted = sorted(set(cpu_identifiers))
    if not unique_sorted:
        raise ValueError("Cannot format an empty CPU identifier list")
    else:
        pass
    segments: list[str] = []
    range_start = unique_sorted[0]
    range_end = unique_sorted[0]
    for cpu_identifier in unique_sorted[1:]:
        if cpu_identifier == range_end + 1:
            range_end = cpu_identifier
        else:
            if range_start == range_end:
                segments.append(str(range_start))
            else:
                segments.append(f"{range_start}-{range_end}")
            range_start = cpu_identifier
            range_end = cpu_identifier
    if range_start == range_end:
        segments.append(str(range_start))
    else:
        segments.append(f"{range_start}-{range_end}")
    return ",".join(segments)


def split_cpuset_halves(cpuset_specification: str) -> tuple[str, str]:
    """Split a cpuset string into two disjoint halves preserving HT siblings."""
    cleaned_spec = cpuset_specification.strip()
    if not cleaned_spec:
        return "", ""
    else:
        pass
    ranges = parse_cpuset_ranges(cleaned_spec)
    if not ranges:
        return "", ""
    else:
        pass
    first_half: list[int] = []
    second_half: list[int] = []
    next_odd_target = 0
    for cpu_range in ranges:
        midpoint = len(cpu_range) // 2
        if midpoint > 0:
            first_half.extend(cpu_range[:midpoint])
            second_half.extend(cpu_range[midpoint : 2 * midpoint])
            if len(cpu_range) % 2 == 1:
                if next_odd_target == 0:
                    first_half.append(cpu_range[-1])
                    next_odd_target = 1
                else:
                    second_half.append(cpu_range[-1])
                    next_odd_target = 0
            else:
                pass
        else:
            if next_odd_target == 0:
                first_half.append(cpu_range[0])
                next_odd_target = 1
            else:
                second_half.append(cpu_range[0])
                next_odd_target = 0
    if not second_half:
        # Preserve executability when only a single CPU was provisioned.
        second_half = list(first_half)
    else:
        pass
    return format_cpuset_integers(first_half), format_cpuset_integers(second_half)


def detect_visible_gpu_identifiers() -> list[str]:
    """Return ordered GPU identifiers visible to this job."""
    raw_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_visible_devices and raw_visible_devices.lower() != "all":
        devices = [
            token.strip() for token in raw_visible_devices.split(",") if token.strip()
        ]
        if devices:
            return devices
        else:
            pass
    else:
        pass
    if shutil.which("nvidia-smi") is None:
        return []
    else:
        pass
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return []
    else:
        pass
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def build_pytest_shard_command(
    python_executable: str,
    configuration: ShardExecutionConfiguration,
    partition_model_path: Path,
    runner_module: str | None,
    extra_pytest_arguments: Sequence[str],
) -> list[str]:
    """Build the command line for one single-GPU shard execution."""
    basetemp_path = configuration.temporary_directory / "basetemp"
    command: list[str] = []
    if configuration.cpuset_specification and shutil.which("taskset") is not None:
        command.extend(["taskset", "-c", configuration.cpuset_specification])
    else:
        pass
    if runner_module is not None:
        command.extend(
            [
                python_executable,
                "-m",
                runner_module,
                "--partition-id",
                str(configuration.shard_index),
                "--partition-size",
                str(configuration.partition_count),
                "--partition-model-file",
                str(partition_model_path),
                "--marker-expression",
                SINGLE_GPU_MARKER_EXPRESSION,
                "--basetemp",
                str(basetemp_path),
            ]
        )
        if configuration.junit_report_path is not None:
            command.extend(["--junit-report", str(configuration.junit_report_path)])
        else:
            pass
    else:
        command.extend(
            [
                python_executable,
                "-m",
                "pytest",
                "tests/",
                "-v",
                "-m",
                SINGLE_GPU_MARKER_EXPRESSION,
                "-x",
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                str(configuration.shard_index),
                "--auto-partition-size",
                str(configuration.partition_count),
                "--partition-model-file",
                str(partition_model_path),
                f"--basetemp={basetemp_path}",
            ]
        )
        if configuration.junit_report_path is not None:
            command.extend([f"--junitxml={configuration.junit_report_path}"])
        else:
            pass
    command.extend(extra_pytest_arguments)
    return command


def build_shard_environment(
    base_environment: dict[str, str],
    configuration: ShardExecutionConfiguration,
) -> dict[str, str]:
    """Construct an isolated process environment for one GPU shard."""
    shard_environment = dict(base_environment)
    shard_environment["CUDA_VISIBLE_DEVICES"] = configuration.gpu_identifier
    if configuration.cpuset_specification:
        shard_environment["OMNI_CI_CPUSET"] = configuration.cpuset_specification
    else:
        pass
    shard_environment["TMPDIR"] = str(configuration.temporary_directory)
    shard_environment["TEMP"] = str(configuration.temporary_directory)
    shard_environment["TMP"] = str(configuration.temporary_directory)
    shard_environment[CLAIM_DIR_ENV] = str(configuration.port_claim_directory)
    shard_environment["MASTER_ADDR"] = "127.0.0.1"
    shard_environment.pop("MASTER_PORT", None)
    shard_environment["OMNI_CI_STAGE_LABEL"] = (
        f"unit-test-accelerator-shard-{configuration.shard_index}"
    )
    return shard_environment


def run_multi_gpu_tests(
    python_executable: str,
    gpu_identifiers: Sequence[str],
    cpuset_specification: str,
    temporary_root: Path,
    port_claim_directory: Path,
    junit_directory: Path | None,
    extra_pytest_arguments: Sequence[str],
) -> int:
    """Execute accelerator tests marked multi_gpu with at least two GPUs visible."""
    multi_gpu_temp = temporary_root / "multi_gpu"
    multi_gpu_temp.mkdir(parents=True, exist_ok=True)
    basetemp_path = multi_gpu_temp / "basetemp"
    command: list[str] = []
    if cpuset_specification and shutil.which("taskset") is not None:
        command.extend(["taskset", "-c", cpuset_specification])
    else:
        pass
    command.extend(
        [
            python_executable,
            "-m",
            "pytest",
            "tests/",
            "-v",
            "-m",
            MULTI_GPU_MARKER_EXPRESSION,
            "-x",
            f"--basetemp={basetemp_path}",
        ]
    )
    if junit_directory is not None:
        command.append(f"--junitxml={junit_directory / 'multi_gpu.xml'}")
    else:
        pass
    if trace_directory := os.environ.get("OMNI_GPU_TRACE_DIR"):
        command.extend(
            [
                "-p",
                "scripts.ci.utils.pytest_gpu_trace",
                "--gpu-trace",
                str(Path(trace_directory) / "multi.json"),
                "--gpu-manifest",
            ]
        )
    command.extend(extra_pytest_arguments)

    multi_environment = dict(os.environ)
    multi_environment["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_identifiers[:2])
    if cpuset_specification:
        multi_environment["OMNI_CI_CPUSET"] = cpuset_specification
    else:
        pass
    multi_environment["TMPDIR"] = str(multi_gpu_temp)
    multi_environment["TEMP"] = str(multi_gpu_temp)
    multi_environment["TMP"] = str(multi_gpu_temp)
    multi_environment[CLAIM_DIR_ENV] = str(port_claim_directory)
    multi_environment["MASTER_ADDR"] = "127.0.0.1"
    multi_environment.pop("MASTER_PORT", None)
    multi_environment["OMNI_CI_STAGE_LABEL"] = "unit-test-accelerator-multi-gpu"

    print("::group::unit-test-accelerator-multi-gpu", flush=True)
    completed = subprocess.run(command, env=multi_environment, check=False)
    print("::endgroup::", flush=True)
    if completed.returncode == PYTEST_NO_TESTS_EXIT_CODE:
        return 0
    else:
        return completed.returncode


def execute_dual_gpu_run(
    python_executable: str,
    gpu_identifiers: Sequence[str],
    partition_model_path: Path,
    runner_module: str | None,
    junit_directory: Path | None,
    extra_pytest_arguments: Sequence[str],
    require_dual_gpu: bool = False,
) -> int:
    """Run two shards across visible GPUs and follow with multi_gpu tests."""
    if len(gpu_identifiers) < 2 and require_dual_gpu:
        print(
            "Error: CI accelerator run requires at least 2 visible GPUs so "
            f"multi_gpu tests are not silently skipped (visible={list(gpu_identifiers)!r}).",
            file=sys.stderr,
        )
        return 2
    shared_claim_directory = claim_directory()
    full_cpuset = os.environ.get("OMNI_CI_CPUSET", "").strip()
    if len(gpu_identifiers) >= 2:
        first_cpuset, second_cpuset = split_cpuset_halves(full_cpuset)
        cpuset_halves = (first_cpuset, second_cpuset)
        with tempfile.TemporaryDirectory(prefix="omni-dual-gpu-") as temp_root_str:
            temporary_root = Path(temp_root_str)
            configurations: list[ShardExecutionConfiguration] = []
            log_paths: list[Path] = []
            processes: list[subprocess.Popen[bytes]] = []
            for shard_index in (0, 1):
                shard_temp = temporary_root / f"shard_{shard_index}"
                shard_temp.mkdir(parents=True, exist_ok=True)
                junit_path = (
                    junit_directory / f"shard_{shard_index}.xml"
                    if junit_directory is not None
                    else None
                )
                if junit_directory is not None:
                    junit_directory.mkdir(parents=True, exist_ok=True)
                else:
                    pass
                configuration = ShardExecutionConfiguration(
                    shard_index=shard_index,
                    partition_count=2,
                    gpu_identifier=gpu_identifiers[shard_index],
                    cpuset_specification=cpuset_halves[shard_index],
                    temporary_directory=shard_temp,
                    port_claim_directory=shared_claim_directory,
                    junit_report_path=junit_path,
                )
                configurations.append(configuration)
                log_path = shard_temp / "output.log"
                log_paths.append(log_path)
                command = build_pytest_shard_command(
                    python_executable,
                    configuration,
                    partition_model_path,
                    runner_module,
                    extra_pytest_arguments,
                )
                environment = build_shard_environment(dict(os.environ), configuration)
                with log_path.open("wb") as log_handle:
                    process = subprocess.Popen(
                        command,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        env=environment,
                    )
                processes.append(process)

            # Wait for both shard subprocesses before reporting so neither GPU
            # retains an orphaned background worker on failure.
            return_codes = [process.wait() for process in processes]
            for shard_index, log_path in enumerate(log_paths):
                print(
                    f"::group::unit-test-accelerator-shard-{shard_index} "
                    f"(gpu={gpu_identifiers[shard_index]}, "
                    f"cpuset={cpuset_halves[shard_index] or 'unpinned'}, "
                    f"exit={return_codes[shard_index]})",
                    flush=True,
                )
                sys.stdout.write(log_path.read_text(encoding="utf-8", errors="replace"))
                sys.stdout.flush()
                print("::endgroup::", flush=True)

            if any(code != 0 for code in return_codes):
                return next(code for code in return_codes if code != 0)
            else:
                pass
            return run_multi_gpu_tests(
                python_executable,
                gpu_identifiers,
                full_cpuset,
                temporary_root,
                shared_claim_directory,
                junit_directory,
                extra_pytest_arguments,
            )
    else:
        single_gpu = gpu_identifiers[0] if gpu_identifiers else "0"
        with tempfile.TemporaryDirectory(prefix="omni-single-gpu-") as temp_root_str:
            temporary_root = Path(temp_root_str)
            for shard_index in (0, 1):
                shard_temp = temporary_root / f"shard_{shard_index}"
                shard_temp.mkdir(parents=True, exist_ok=True)
                junit_path = (
                    junit_directory / f"shard_{shard_index}.xml"
                    if junit_directory is not None
                    else None
                )
                if junit_directory is not None:
                    junit_directory.mkdir(parents=True, exist_ok=True)
                else:
                    pass
                configuration = ShardExecutionConfiguration(
                    shard_index=shard_index,
                    partition_count=2,
                    gpu_identifier=single_gpu,
                    cpuset_specification=full_cpuset,
                    temporary_directory=shard_temp,
                    port_claim_directory=shared_claim_directory,
                    junit_report_path=junit_path,
                )
                command = build_pytest_shard_command(
                    python_executable,
                    configuration,
                    partition_model_path,
                    runner_module,
                    extra_pytest_arguments,
                )
                environment = build_shard_environment(dict(os.environ), configuration)
                completed = subprocess.run(command, env=environment, check=False)
                if completed.returncode != 0:
                    return completed.returncode
                else:
                    pass
            return 0


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run accelerator unit tests across two visible GPUs concurrently."
    )
    parser.add_argument(
        "--partition-model-file",
        type=Path,
        default=DEFAULT_PARTITION_MODEL_PATH,
    )
    parser.add_argument(
        "--runner-module",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--junit-directory",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--require-dual-gpu",
        action="store_true",
        help="Fail closed instead of falling back to single-GPU mode when fewer than two GPUs are visible.",
    )
    return parser.parse_known_args(list(argv) if argv is not None else None)


def _is_ci_environment() -> bool:
    for variable_name in ("CI", "GITHUB_ACTIONS"):
        if os.environ.get(variable_name, "").strip().lower() in ("1", "true", "yes"):
            return True
    return False


def main() -> int:
    arguments, extra_pytest_arguments = parse_arguments()
    python_executable = os.environ.get("OMNI_CI_PYTHON", sys.executable)
    gpu_identifiers = detect_visible_gpu_identifiers()
    trace_root = os.environ.get("OMNI_GPU_TRACE_ROOT")
    if trace_root:
        if len(gpu_identifiers) < 2:
            raise RuntimeError("GPU coverage requires two visible devices.")
        attempt = os.environ.get("OMNI_CI_ATTEMPT", "1")
        directory = Path(trace_root) / f"attempt-{int(attempt)}"
        directory.mkdir(parents=True)
        os.environ["OMNI_GPU_TRACE_DIR"] = str(directory)
    require_dual_gpu = arguments.require_dual_gpu or _is_ci_environment()
    status = execute_dual_gpu_run(
        python_executable=python_executable,
        gpu_identifiers=gpu_identifiers,
        partition_model_path=arguments.partition_model_file,
        runner_module=arguments.runner_module,
        junit_directory=arguments.junit_directory,
        extra_pytest_arguments=extra_pytest_arguments,
        require_dual_gpu=require_dual_gpu,
    )
    if trace_root and status == 0:
        with (Path(trace_root) / "completed").open("x") as stream:
            stream.write(directory.name)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
