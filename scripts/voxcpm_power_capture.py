# SPDX-License-Identifier: Apache-2.0
"""Capture raw GPU telemetry around a bounded command without changing GPU settings."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

GPU_FIELDS = (
    "timestamp,uuid,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,"
    "utilization.gpu,memory.used,pstate,clocks_event_reasons.active"
)
PROCESS_FIELDS = "gpu_uuid,pid,process_name,used_memory"


def capture_samples(
    gpu_uuid: str,
    interval_seconds: float,
    output_path: Path,
    stop_event: threading.Event,
    ready_event: threading.Event,
    failures: queue.Queue[str],
    expected_power_limit_watts: float | None = None,
) -> None:
    try:
        with output_path.open("x", encoding="utf-8") as output_file:
            while not stop_event.is_set():
                started_seconds = time.monotonic()
                record: dict[str, str | int | float] = {
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "monotonic_seconds": started_seconds,
                }
                for label, fields in (
                    ("gpu", GPU_FIELDS),
                    ("compute-apps", PROCESS_FIELDS),
                ):
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            f"--id={gpu_uuid}",
                            f"--query-{label}={fields}",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    record[f"{label}_stdout"] = result.stdout
                    record[f"{label}_stderr"] = result.stderr
                    record[f"{label}_returncode"] = result.returncode
                record["query_duration_seconds"] = time.monotonic() - started_seconds
                output_file.write(json.dumps(record) + "\n")
                output_file.flush()
                if (
                    record["gpu_returncode"] != 0
                    or record["compute-apps_returncode"] != 0
                ):
                    raise RuntimeError(f"Telemetry query failed: {record}")
                else:
                    parse_power_sample(record, gpu_uuid)
                if expected_power_limit_watts is not None:
                    fields = next(
                        csv.reader(str(record["gpu_stdout"]).strip().splitlines())
                    )
                    if float(fields[3]) != expected_power_limit_watts:
                        raise RuntimeError(
                            "Observed GPU power limit changed during the experiment"
                        )
                    else:
                        pass
                else:
                    pass
                ready_event.set()
                stop_event.wait(
                    max(0, interval_seconds - (time.monotonic() - started_seconds))
                )
    except Exception as error:
        failures.put(f"{type(error).__name__}: {error}")
    finally:
        ready_event.set()


def parse_power_sample(record: dict[str, str | int | float], gpu_uuid: str) -> float:
    rows = list(csv.reader(str(record["gpu_stdout"]).strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != len(GPU_FIELDS.split(",")):
        raise ValueError("Expected exactly one complete GPU telemetry row")
    else:
        fields = [field.strip() for field in rows[0]]
    if fields[1] != gpu_uuid:
        raise ValueError(f"Unexpected telemetry GPU: {fields[1]}")
    else:
        power_watts = float(fields[2])
    if not math.isfinite(power_watts) or power_watts < 0:
        raise ValueError(f"Invalid power reading: {fields[2]}")
    else:
        return power_watts


def summarize_power(
    telemetry_path: Path,
    gpu_uuid: str,
    start_seconds: float,
    end_seconds: float,
) -> dict[str, int | float]:
    if (
        not math.isfinite(start_seconds)
        or not math.isfinite(end_seconds)
        or end_seconds <= start_seconds
    ):
        raise ValueError(
            "Power summary interval must have finite increasing boundaries"
        )
    else:
        pass
    samples: list[tuple[float, float]] = []
    query_durations_seconds: list[float] = []
    power_limits_watts: list[float] = []
    with telemetry_path.open(encoding="utf-8") as telemetry_file:
        for line in telemetry_file:
            record = json.loads(line)
            if record["gpu_returncode"] != 0 or record["compute-apps_returncode"] != 0:
                raise ValueError("Cannot summarize failed telemetry queries")
            else:
                samples.append(
                    (
                        float(record["monotonic_seconds"]),
                        parse_power_sample(record, gpu_uuid),
                    )
                )
                if start_seconds <= float(record["monotonic_seconds"]) <= end_seconds:
                    query_durations_seconds.append(
                        float(record["query_duration_seconds"])
                    )
                    fields = next(
                        csv.reader(str(record["gpu_stdout"]).strip().splitlines())
                    )
                    power_limits_watts.append(float(fields[3]))
                else:
                    pass
    if len(samples) < 2:
        raise ValueError(
            "At least two power samples are required for energy integration"
        )
    else:
        all_intervals_seconds = [
            following[0] - previous[0]
            for previous, following in zip(samples, samples[1:])
        ]
        intervals_seconds = [
            following[0] - previous[0]
            for previous, following in zip(samples, samples[1:])
            if following[0] > start_seconds and previous[0] < end_seconds
        ]
    if any(interval <= 0 for interval in all_intervals_seconds):
        raise ValueError("Power sample timestamps must strictly increase")
    else:
        energy_joules = 0.0
        covered_seconds = 0.0
    for (left_seconds, left_watts), (right_seconds, right_watts) in zip(
        samples, samples[1:]
    ):
        clipped_start_seconds = max(left_seconds, start_seconds)
        clipped_end_seconds = min(right_seconds, end_seconds)
        if clipped_end_seconds > clipped_start_seconds:
            slope = (right_watts - left_watts) / (right_seconds - left_seconds)
            start_watts = left_watts + slope * (clipped_start_seconds - left_seconds)
            end_watts = left_watts + slope * (clipped_end_seconds - left_seconds)
            duration_seconds = clipped_end_seconds - clipped_start_seconds
            energy_joules += (start_watts + end_watts) * 0.5 * duration_seconds
            covered_seconds += duration_seconds
        else:
            pass
    if covered_seconds <= 0:
        raise ValueError("Power samples do not overlap the command interval")
    else:
        sorted_watts = sorted(
            power
            for timestamp, power in samples
            if start_seconds <= timestamp <= end_seconds
        )
    if not sorted_watts:
        raise ValueError("No power sample falls inside the command interval")
    else:
        return {
            "sample_count": len(sorted_watts),
            "minimum_power_limit_watts": min(power_limits_watts),
            "maximum_power_limit_watts": max(power_limits_watts),
            "command_duration_seconds": end_seconds - start_seconds,
            "covered_duration_seconds": covered_seconds,
            "coverage_fraction": covered_seconds / (end_seconds - start_seconds),
            "energy_joules": energy_joules,
            "mean_power_watts": energy_joules / covered_seconds,
            "p95_sample_power_watts": sorted_watts[
                math.ceil(0.95 * len(sorted_watts)) - 1
            ],
            "peak_sample_power_watts": sorted_watts[-1],
            "mean_interval_seconds": sum(intervals_seconds) / len(intervals_seconds),
            "max_interval_seconds": max(intervals_seconds),
            "max_query_duration_seconds": max(query_durations_seconds),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--interval-seconds", type=float, default=0.1)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--expected-power-limit-watts", type=float)
    parser.add_argument("--minimum-coverage-fraction", type=float, default=0.95)
    parser.add_argument("--maximum-sample-gap-seconds", type=float, default=1.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command
    if command and command[0] == "--":
        command = command[1:]
    else:
        pass
    if (
        not math.isfinite(arguments.interval_seconds)
        or arguments.interval_seconds <= 0
        or not command
    ):
        parser.error("A finite positive sampling interval and a command are required")
    else:
        pass
    if not 0 < arguments.minimum_coverage_fraction <= 1:
        parser.error("Minimum coverage fraction must be in (0, 1]")
    else:
        pass
    if (
        not math.isfinite(arguments.maximum_sample_gap_seconds)
        or arguments.maximum_sample_gap_seconds <= 0
    ):
        parser.error("Maximum sample gap must be finite and positive")
    else:
        pass
    if arguments.expected_power_limit_watts is not None and (
        not math.isfinite(arguments.expected_power_limit_watts)
        or arguments.expected_power_limit_watts <= 0
    ):
        parser.error("Expected power limit must be finite and positive")
    else:
        pass
    arguments.output_directory.mkdir(parents=True, exist_ok=False)
    stop_event = threading.Event()
    ready_event = threading.Event()
    failures: queue.Queue[str] = queue.Queue()
    telemetry_path = arguments.output_directory / "telemetry.jsonl"
    sampler = threading.Thread(
        target=capture_samples,
        args=(
            arguments.gpu_uuid,
            arguments.interval_seconds,
            telemetry_path,
            stop_event,
            ready_event,
            failures,
            arguments.expected_power_limit_watts,
        ),
    )
    metadata: dict[str, str | int | float | list[str]] = {
        "gpu_uuid": arguments.gpu_uuid,
        "requested_interval_seconds": arguments.interval_seconds,
        "phase": arguments.phase,
        "command": command,
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "start_monotonic_seconds": time.monotonic(),
        "gpu_fields": GPU_FIELDS,
        "process_fields": PROCESS_FIELDS,
    }
    command_process: subprocess.Popen[bytes] | None = None
    returncode = 1
    sampler.start()
    try:
        ready_event.wait()
        if not failures.empty():
            raise RuntimeError(failures.get())
        else:
            pass
        with (
            (arguments.output_directory / "stdout.log").open("x") as stdout_file,
            (arguments.output_directory / "stderr.log").open("x") as stderr_file,
        ):
            command_start_seconds = time.monotonic()
            metadata["command_start_monotonic_seconds"] = command_start_seconds
            command_process = subprocess.Popen(
                command, stdout=stdout_file, stderr=stderr_file, start_new_session=True
            )
            while command_process.poll() is None:
                if not failures.empty():
                    raise RuntimeError(failures.get())
                else:
                    time.sleep(min(arguments.interval_seconds, 0.1))
            returncode = command_process.wait()
            metadata["command_returncode"] = returncode
            command_end_seconds = time.monotonic()
            metadata["command_end_monotonic_seconds"] = command_end_seconds
            time.sleep(arguments.interval_seconds)
        stop_event.set()
        sampler.join()
        if not failures.empty():
            raise RuntimeError(failures.get())
        else:
            summary = summarize_power(
                telemetry_path,
                arguments.gpu_uuid,
                command_start_seconds,
                command_end_seconds,
            )
        (arguments.output_directory / "power_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if summary["coverage_fraction"] < arguments.minimum_coverage_fraction:
            raise RuntimeError(
                "Power telemetry coverage is below the required fraction"
            )
        else:
            pass
        if summary["max_interval_seconds"] > arguments.maximum_sample_gap_seconds:
            raise RuntimeError(
                "Power telemetry sample gap exceeds the allowed interval"
            )
        else:
            pass
        if arguments.expected_power_limit_watts is not None and (
            summary["minimum_power_limit_watts"] != arguments.expected_power_limit_watts
            or summary["maximum_power_limit_watts"]
            != arguments.expected_power_limit_watts
        ):
            raise RuntimeError(
                "Observed GPU power limit does not match the experiment contract"
            )
        else:
            pass
        metadata["telemetry_status"] = "passed"
    except BaseException as error:
        metadata["telemetry_status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if command_process is not None and command_process.poll() is None:
            try:
                os.killpg(command_process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                command_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(command_process.pid, signal.SIGKILL)
                command_process.wait()
        else:
            pass
        stop_event.set()
        sampler.join()
        metadata["end_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["end_monotonic_seconds"] = time.monotonic()
        (arguments.output_directory / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
