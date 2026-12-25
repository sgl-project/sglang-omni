# SPDX-License-Identifier: Apache-2.0
"""Bottleneck-profiling helpers for the ASR concurrency benchmark (issue #1324).

Small, dependency-light building blocks used by the ASR benchmarks:

- request-profile control against the serve HTTP surface
  (/start_request_profile / /stop_request_profile);
- stage/hop breakdown assembly from profiler event JSONL via
  sglang_omni.profiler.views;
- background host-CPU / GPU utilization sampling around a benchmark pass.
  Environment fingerprints live in benchmarks.benchmarker.fingerprint.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import requests

from sglang_omni.http.admin_auth import admin_auth_headers
from sglang_omni.profiler.event_recorder_types import (
    DEFAULT_EVENT_BUFFER_CAPACITY,
    DEFAULT_FINALIZATION_TIMEOUT_SECONDS,
)
from sglang_omni.profiler.views import (
    EVENT_FILENAME_RE,
    STATUS_FILENAME_RE,
    ProfilerReport,
    build_report,
)

_NO_PROXIES = {"http": None, "https": None}
_PROFILE_TIMEOUT_S = 30
# ~6 events/request on the scheduler thread; 16 gives >2.5x headroom.
EVENTS_PER_REQUEST_HEADROOM = 16
FLUSH_POLL_INTERVAL_S = 0.05


def event_buffer_capacity_for_samples(sample_count: int) -> int:
    """Size per-producer event buffers so a profiled pass retains all requests."""
    return max(
        DEFAULT_EVENT_BUFFER_CAPACITY,
        max(0, sample_count) * EVENTS_PER_REQUEST_HEADROOM,
    )


async def wait_for_profile_flush(
    event_dir: str,
    *,
    expected_stages: Sequence[str] | None = None,
    timeout_seconds: float = DEFAULT_FINALIZATION_TIMEOUT_SECONDS,
) -> bool:
    """Wait until all expected stages and discovered event files have status sidecars."""
    directory = Path(event_dir).expanduser()
    if not directory.is_dir():
        return True
    else:
        pass
    expected_counts = Counter(expected_stages or ())
    deadline = time.monotonic() + timeout_seconds
    while True:
        status_pids: set[str] = set()
        observed_stages: Counter[str] = Counter()
        for status_path in directory.glob("run_status_*.json"):
            match = STATUS_FILENAME_RE.match(status_path.name)
            if match is None:
                continue
            else:
                pass
            try:
                payload = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            else:
                pass
            if not isinstance(payload, dict):
                continue
            else:
                pass
            status_pids.add(match.group("pid"))
            if expected_counts:
                stages = payload.get("stages")
                if isinstance(stages, list):
                    for stage in {stage for stage in stages if isinstance(stage, str)}:
                        observed_stages[stage] += 1
                else:
                    pass
            else:
                pass

        event_pids: set[str] = set()
        for event_path in directory.glob("events_*.jsonl"):
            match = EVENT_FILENAME_RE.match(event_path.name)
            if match is not None:
                event_pids.add(match.group("pid"))
            else:
                pass

        events_flushed = event_pids.issubset(status_pids)
        if expected_counts:
            stages_covered = all(
                observed_stages[stage] >= count
                for stage, count in expected_counts.items()
            )
            ready = stages_covered and events_flushed
        else:
            ready = bool(event_pids) and events_flushed

        if ready:
            return True
        else:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        else:
            pass
        await asyncio.sleep(min(FLUSH_POLL_INTERVAL_S, remaining))


def start_request_profile(
    base_url: str,
    run_id: str,
    event_dir: str,
    *,
    event_buffer_capacity: int | None = None,
) -> dict:
    """Start request-level (JSONL) event profiling on one serve process."""
    payload: dict[str, str | int] = {"run_id": run_id, "event_dir": event_dir}
    if event_buffer_capacity is not None:
        payload["event_buffer_capacity"] = event_buffer_capacity
    else:
        pass
    response = requests.post(
        f"{base_url.rstrip('/')}/start_request_profile",
        json=payload,
        timeout=_PROFILE_TIMEOUT_S,
        headers=admin_auth_headers(),
        proxies=_NO_PROXIES,
    )
    response.raise_for_status()
    return response.json()


def stop_request_profile(base_url: str, run_id: str | None = None) -> dict:
    """Stop request-level event profiling (run_id=None stops whatever runs)."""
    response = requests.post(
        f"{base_url.rstrip('/')}/stop_request_profile",
        json={"run_id": run_id},
        timeout=_PROFILE_TIMEOUT_S,
        headers=admin_auth_headers(),
        proxies=_NO_PROXIES,
    )
    response.raise_for_status()
    return response.json()


def build_stage_breakdown(
    event_dir: str, *, include_timelines: bool = False
) -> ProfilerReport:
    """Summarize profiler event JSONL into stage and hop breakdowns.

    Requires the benchmark to run on the same host as the server, because
    event_dir is a server-side path. Timelines are dropped by default to
    keep result JSON small; breakdown rows carry count/total/avg/p50/p95/max.
    """
    report = build_report(event_dir)
    if not include_timelines:
        report.pop("timelines", None)
    return report


async def run_profiled_pass(
    *,
    run_id: str,
    event_dir: str,
    profile_urls: Sequence[str],
    run_pass: Callable[[], Awaitable[dict[str, Any]]],
    log_prefix: str,
    event_buffer_capacity: int | None = None,
    error_stream: TextIO | None = None,
) -> dict[str, Any] | None:
    """Run one pass inside a scoped request-profiling lifecycle."""
    started: list[tuple[str, list[str]]] = []
    try:
        for url in profile_urls:
            response = start_request_profile(
                url, run_id, event_dir, event_buffer_capacity=event_buffer_capacity
            )
            stages: list[str] = []
            if isinstance(response, dict):
                raw_stages = response.get("stages")
                if isinstance(raw_stages, list):
                    stages = [stage for stage in raw_stages if isinstance(stage, str)]
                else:
                    pass
            else:
                pass
            started.append((url, stages))
    except requests.RequestException as exc:
        for url, _ in started:
            try:
                stop_request_profile(url, run_id)
            except requests.RequestException as stop_exc:
                print(
                    f"{log_prefix} failed to stop profiling on {url}: {stop_exc}",
                    file=error_stream,
                )
        print(
            f"{log_prefix} profiling unavailable, skipping: {exc}",
            file=error_stream,
        )
        return None

    expected_stages: list[str] = []
    try:
        pass_metrics = await run_pass()
    finally:
        for url, stages in started:
            try:
                stop_request_profile(url, run_id)
            except requests.RequestException as stop_exc:
                # note (Xinyu): Preserve pass results when only profiler teardown fails.
                print(
                    f"{log_prefix} failed to stop profiling on {url}: {stop_exc}",
                    file=error_stream,
                )
            else:
                expected_stages.extend(stages)

    # note (evanderfff123-boop): /stop_request_profile returns before each process's background writer finishes flushing events_*.jsonl and run_status_<pid>.json.
    flushed = await wait_for_profile_flush(
        event_dir,
        expected_stages=expected_stages or None,
    )
    if not flushed:
        print(
            f"{log_prefix} timed out waiting for profile flush in {event_dir}",
            file=error_stream,
        )
    else:
        pass
    report = build_stage_breakdown(event_dir)
    return {
        "run_id": run_id,
        "event_dir": event_dir,
        "pass_metrics": pass_metrics,
        "request_count": report.get("request_count"),
        "stage_breakdown": report.get("stage_breakdown"),
        "hop_breakdown": report.get("hop_breakdown"),
    }


@dataclass
class UtilizationSummary:
    samples: int
    cpu_percent_mean: float | None
    cpu_percent_max: float | None
    load_avg_1m_max: float | None
    gpu: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "cpu_percent_mean": self.cpu_percent_mean,
            "cpu_percent_max": self.cpu_percent_max,
            "load_avg_1m_max": self.load_avg_1m_max,
            "gpu": self.gpu,
        }


def _read_proc_stat() -> tuple[int, int] | None:
    """Return (busy, total) jiffies from /proc/stat, or None off-Linux."""
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            first = handle.readline().split()
    except OSError:
        return None
    if not first or first[0] != "cpu":
        return None
    values = [int(v) for v in first[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    total = sum(values)
    return total - idle, total


def _query_gpu_utilization(gpu_ids: list[int]) -> dict[str, dict[str, float]]:
    try:
        raw = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    out: dict[str, dict[str, float]] = {}
    wanted = {str(i) for i in gpu_ids} if gpu_ids else None
    for line in raw.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        index, util, mem = parts[0], parts[1], parts[2]
        if wanted is not None and index not in wanted:
            continue
        try:
            out[index] = {"util_percent": float(util), "memory_mib": float(mem)}
        except ValueError:
            continue
    return out


@dataclass
class UtilizationSampler:
    """Background sampler of host CPU and selected-GPU utilization.

    CPU usage comes from /proc/stat deltas (Linux; None elsewhere) so the
    benchmark does not grow a psutil dependency. GPU stats come from a
    best-effort nvidia-smi query and are empty when unavailable.
    """

    gpu_ids: list[int] = field(default_factory=list)
    interval_s: float = 1.0
    _samples: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("UtilizationSampler already started")
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="asr-bench-util-sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> UtilizationSummary:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=max(self.interval_s * 3.0, 10.0))
            self._thread = None
        return self.summary()

    def _run(self) -> None:
        previous = _read_proc_stat()
        while not self._stop_event.wait(self.interval_s):
            sample: dict[str, Any] = {"t": time.time()}
            current = _read_proc_stat()
            if previous is not None and current is not None:
                busy = current[0] - previous[0]
                total = current[1] - previous[1]
                if total > 0:
                    sample["cpu_percent"] = 100.0 * busy / total
            previous = current
            try:
                sample["load_avg_1m"] = os.getloadavg()[0]
            except OSError:
                # note (luojiaxuan): load average is optional telemetry and
                # unavailable on some platforms (e.g. Windows); skip silently.
                pass
            gpu = _query_gpu_utilization(self.gpu_ids)
            if gpu:
                sample["gpu"] = gpu
            self._samples.append(sample)

    @property
    def samples(self) -> list[dict[str, Any]]:
        return list(self._samples)

    def summary(self) -> UtilizationSummary:
        cpu = [s["cpu_percent"] for s in self._samples if "cpu_percent" in s]
        loads = [s["load_avg_1m"] for s in self._samples if "load_avg_1m" in s]
        per_gpu: dict[str, dict[str, list[float]]] = {}
        for sample in self._samples:
            for index, stats in sample.get("gpu", {}).items():
                bucket = per_gpu.setdefault(index, {"util": [], "mem": []})
                bucket["util"].append(stats["util_percent"])
                bucket["mem"].append(stats["memory_mib"])
        gpu_summary = {
            index: {
                "util_percent_mean": sum(b["util"]) / len(b["util"]),
                "util_percent_max": max(b["util"]),
                "memory_mib_max": max(b["mem"]),
            }
            for index, b in per_gpu.items()
            if b["util"]
        }
        return UtilizationSummary(
            samples=len(self._samples),
            cpu_percent_mean=(sum(cpu) / len(cpu)) if cpu else None,
            cpu_percent_max=max(cpu) if cpu else None,
            load_avg_1m_max=max(loads) if loads else None,
            gpu=gpu_summary,
        )


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
