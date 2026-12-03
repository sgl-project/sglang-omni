# SPDX-License-Identifier: Apache-2.0

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from scripts.voxcpm_power_capture import capture_samples, main, summarize_power


def test_power_integration_clips_to_command_interval(tmp_path: Path) -> None:
    """Energy excludes pre-command sampling and integrates variable sample spacing."""
    telemetry_path = tmp_path / "telemetry.jsonl"
    records = [
        {
            "monotonic_seconds": seconds,
            "query_duration_seconds": 0.02,
            "gpu_stdout": f"timestamp, GPU-test, {watts}, 500, 40, 1000, 1000, 50, 100, P0, 0\n",
            "gpu_returncode": 0,
            "compute-apps_returncode": 0,
        }
        for seconds, watts in [(0, 100), (1, 200), (3, 200)]
    ]
    telemetry_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = summarize_power(telemetry_path, "GPU-test", 0.5, 2)
    assert summary["energy_joules"] == pytest.approx(287.5)
    assert summary["covered_duration_seconds"] == pytest.approx(1.5)
    assert summary["coverage_fraction"] == pytest.approx(1)
    assert summary["max_interval_seconds"] == 2
    assert summary["minimum_power_limit_watts"] == 500
    assert summary["maximum_power_limit_watts"] == 500
    assert summary["sample_count"] == 1
    phase_summary = summarize_power(telemetry_path, "GPU-test", 1, 2)
    assert phase_summary["mean_interval_seconds"] == 2
    with pytest.raises(ValueError, match="finite increasing"):
        summarize_power(telemetry_path, "GPU-test", 2, 1)
    with pytest.raises(ValueError, match="Unexpected telemetry GPU"):
        summarize_power(telemetry_path, "GPU-other", 0.5, 2)


def test_sampler_rejects_power_limit_change_before_command_readiness(
    tmp_path, monkeypatch
):
    """A mismatched live power limit must stop the experiment without waiting for completion."""

    def query(command, **parameters):
        output = (
            "timestamp, GPU-test, 50, 350, 40, 1000, 1000, 0, 0, P8, 0\n"
            if "--query-gpu=" in " ".join(command)
            else ""
        )
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", query)
    failures = queue.Queue()
    ready = threading.Event()
    capture_samples(
        "GPU-test",
        0.1,
        tmp_path / "telemetry.jsonl",
        threading.Event(),
        ready,
        failures,
        300,
    )
    assert ready.is_set()
    assert "power limit changed" in failures.get_nowait()


def test_sampler_propagates_query_failure_and_preserves_raw_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed GPU query must not leave the command running with silent telemetry loss."""

    def fail_query(
        command: list[str], **kwargs: str | bool | int
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 1, stdout="", stderr="GPU unavailable"
        )

    monkeypatch.setattr(subprocess, "run", fail_query)
    failures: queue.Queue[str] = queue.Queue()
    ready_event = threading.Event()
    telemetry_path = tmp_path / "telemetry.jsonl"
    capture_samples(
        "GPU-test", 0.1, telemetry_path, threading.Event(), ready_event, failures
    )
    assert ready_event.is_set()
    assert "Telemetry query failed" in failures.get_nowait()
    record = json.loads(telemetry_path.read_text())
    assert record["gpu_returncode"] == 1
    assert record["gpu_stderr"] == "GPU unavailable"
    with pytest.raises(ValueError, match="failed telemetry"):
        summarize_power(telemetry_path, "GPU-test", 0, 1)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("minimum_power_limit_watts", 250, "power limit"),
        ("coverage_fraction", 0.5, "coverage"),
        ("max_interval_seconds", 3, "sample gap"),
    ],
)
def test_experiment_admission_rejects_invalid_power_records(
    tmp_path, monkeypatch, field, value, message
):
    """A successful command cannot make an incomparable power experiment valid."""

    def sample(
        gpu_uuid,
        interval_seconds,
        output_path,
        stop_event,
        ready_event,
        failures,
        expected_power_limit_watts=None,
    ):
        output_path.write_text("")
        ready_event.set()
        stop_event.wait()

    summary = {
        "minimum_power_limit_watts": 300,
        "maximum_power_limit_watts": 300,
        "coverage_fraction": 1.0,
        "max_interval_seconds": 0.1,
    }
    summary[field] = value
    monkeypatch.setattr("scripts.voxcpm_power_capture.capture_samples", sample)
    monkeypatch.setattr(
        "scripts.voxcpm_power_capture.summarize_power", lambda *arguments: summary
    )
    directory = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "capture",
            "--gpu-uuid",
            "GPU-test",
            "--output-directory",
            str(directory),
            "--phase",
            "test",
            "--expected-power-limit-watts",
            "300",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
    )
    with pytest.raises(RuntimeError, match=message):
        main()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["command_returncode"] == 0
    assert manifest["telemetry_status"] == "failed"


def test_command_launch_failure_stops_sampler_and_saves_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing command must preserve its error and stop the telemetry worker."""
    stopped_event = threading.Event()

    def sample_until_stopped(
        gpu_uuid: str,
        interval_seconds: float,
        output_path: Path,
        stop_event: threading.Event,
        ready_event: threading.Event,
        failures: queue.Queue[str],
        expected_power_limit_watts: float | None = None,
    ) -> None:
        output_path.write_text("")
        ready_event.set()
        stop_event.wait()
        stopped_event.set()

    monkeypatch.setattr(
        "scripts.voxcpm_power_capture.capture_samples", sample_until_stopped
    )
    output_directory = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "capture",
            "--gpu-uuid",
            "GPU-test",
            "--output-directory",
            str(output_directory),
            "--phase",
            "test",
            "--",
            str(tmp_path / "missing-executable"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        main()
    assert stopped_event.is_set()
    manifest = json.loads((output_directory / "manifest.json").read_text())
    assert manifest["telemetry_status"] == "failed"
    assert "FileNotFoundError" in manifest["error"]
