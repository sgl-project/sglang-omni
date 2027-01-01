# SPDX-License-Identifier: Apache-2.0
"""Capture GPU CI timings and test identities on the pytest controller."""

import json
import time
from collections.abc import Generator

import pytest


def skip_reason(report: pytest.TestReport | pytest.CollectReport) -> str:
    if hasattr(report, "wasxfail"):
        return str(report.wasxfail)
    if not report.skipped:
        return ""
    longrepr = getattr(report, "longrepr", None)
    if isinstance(longrepr, tuple) and longrepr and isinstance(longrepr[-1], str):
        return longrepr[-1]
    if (
        isinstance(longrepr, str)
        and "\n" not in longrepr
        and "Traceback" not in longrepr
    ):
        return longrepr
    return ""


class GpuTrace:
    def __init__(self, config: pytest.Config) -> None:
        self.path = config.getoption("gpu_trace")
        self.manifest = bool(config.getoption("gpu_manifest"))
        self.events = []
        self.expected = []
        self.collection_skips = []
        self.start = time.monotonic()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self.events.append(
            [
                report.nodeid,
                report.when,
                report.outcome,
                report.duration,
                getattr(report, "worker_id", "local"),
                hasattr(report, "wasxfail"),
                skip_reason(report),
            ]
        )

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if not self.manifest or not report.skipped:
            return
        self.collection_skips.append([report.nodeid, skip_reason(report)])

    @pytest.hookimpl(tryfirst=True, wrapper=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> Generator:
        if self.manifest:
            for item in items:
                markers = {marker.name for marker in item.iter_markers()}
                if "accelerator" not in markers or "benchmark" in markers:
                    continue
                if "multi_gpu" in markers:
                    lane = "multi"
                elif "serial" in markers:
                    lane = "serial"
                else:
                    lane = "parallel"
                self.expected.append([item.nodeid, lane])
        return (yield)

    def pytest_sessionfinish(self, exitstatus: int) -> None:
        payload = {
            "exit": int(exitstatus),
            "elapsed": time.monotonic() - self.start,
            "events": self.events,
            "expected": self.expected,
        }
        if self.manifest:
            import torch

            payload["devices"] = int(torch.cuda.device_count())
            payload["collection_skips"] = self.collection_skips
        with open(self.path, "x", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":")))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--gpu-trace", required=True)
    parser.addoption("--gpu-manifest", action="store_true")


def pytest_configure(config: pytest.Config) -> None:
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(GpuTrace(config), "gpu_trace_plugin")
