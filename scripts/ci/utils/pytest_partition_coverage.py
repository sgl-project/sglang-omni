# SPDX-License-Identifier: Apache-2.0
"""Record the tests one pytest run selects and their outcomes for partition_coverage."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest

if __package__:
    from scripts.ci.utils.partition_coverage import (
        MANIFEST_FORMAT_VERSION,
        CoverageManifest,
        TestOutcome,
    )
else:
    from partition_coverage import (
        MANIFEST_FORMAT_VERSION,
        CoverageManifest,
        TestOutcome,
    )


class CoverageRecorder:
    """Write the selection when the test loop starts and again with the outcomes at session end."""

    def __init__(self, manifest_path: Path, manifest: CoverageManifest) -> None:
        self.manifest_path = manifest_path
        self.manifest = manifest
        self.node_id: str | None = None
        self.expected_phase: Literal["setup", "call", "teardown"] | None = None
        self.parent_outcome: TestOutcome | None = None
        self.has_failed_subtest = False
        self.call_count = 0
        self.teardown_count = 0

    def write_manifest(self) -> None:
        temporary_path = self.manifest_path.with_suffix(".json.partial")
        temporary_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        os.replace(temporary_path, self.manifest_path)

    # note (onedaydayy): a conftest found during collection registers its collection hooks after this plugin, so the selection is read when the test loop starts, after every collection hook has run.
    @pytest.hookimpl(hookwrapper=True, trylast=True)
    def pytest_runtestloop(self, session: pytest.Session) -> Iterator[None]:
        self.manifest["selected_node_ids"] = [item.nodeid for item in session.items]
        self.write_manifest()
        yield

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> Iterator[None]:
        # note (onedaydayy): pytest.exit can interrupt setup itself before pytest logs any report.
        self.node_id = item.nodeid
        self.manifest["executions_by_node_id"].setdefault(item.nodeid, []).append(
            "incomplete"
        )
        self.expected_phase = "setup"
        self.parent_outcome = None
        self.has_failed_subtest = False
        self.call_count = 0
        self.teardown_count = 0
        yield

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Iterator[None]:
        self.call_count += 1
        if (
            item.nodeid != self.node_id
            or self.call_count != 1
            or self.expected_phase is None
            or self.teardown_count
        ):
            self.expected_phase = None
            self.manifest["executions_by_node_id"].setdefault(item.nodeid, []).append(
                "incomplete"
            )
        else:
            pass
        result = yield
        if result.excinfo and isinstance(result.excinfo[1], pytest.exit.Exception):
            self.expected_phase = None
        else:
            pass

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> Iterator[None]:
        self.teardown_count += 1
        if (
            item.nodeid != self.node_id
            or self.teardown_count != 1
            or (self.expected_phase is None and self.parent_outcome is not None)
        ):
            self.expected_phase = None
            self.manifest["executions_by_node_id"].setdefault(item.nodeid, []).append(
                "incomplete"
            )
        else:
            pass
        yield

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        executions = self.manifest["executions_by_node_id"].setdefault(
            report.nodeid, []
        )
        if report.nodeid != self.node_id:
            executions.append("incomplete")
        elif self.expected_phase is None:
            executions[-1] = "incomplete"
        # note (onedaydayy): pytest and pytest-subtests wrap child results in TestReport subclasses, even if a plugin delays their delivery until after the call hook.
        elif report.when == "call" and type(report) is not pytest.TestReport:
            self.has_failed_subtest |= report.failed
        elif report.when != self.expected_phase or report.outcome not in (
            "passed",
            "failed",
            "skipped",
        ):
            self.expected_phase = None
        elif report.when == "call" and self.call_count != 1:
            self.expected_phase = None
        elif report.when == "teardown" and self.teardown_count != 1:
            self.expected_phase = None
        elif report.when == "teardown":
            assert self.parent_outcome is not None
            if report.failed:
                outcome = "error"
            elif self.has_failed_subtest and self.parent_outcome != "error":
                outcome = "failed"
            else:
                outcome = self.parent_outcome
            executions[-1] = outcome
            self.expected_phase = None
        elif report.when == "setup" and report.passed:
            self.expected_phase = "call"
        else:
            self.expected_phase = "teardown"
            if report.failed:
                self.parent_outcome = "error" if report.when == "setup" else "failed"
            elif report.skipped:
                self.parent_outcome = (
                    "xfailed" if hasattr(report, "wasxfail") else "skipped"
                )
            else:
                self.parent_outcome = (
                    "xpassed" if hasattr(report, "wasxfail") else "passed"
                )

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        self.manifest["finished"] = True
        self.manifest["exit_status"] = int(session.exitstatus)
        self.write_manifest()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--partition-coverage-dir",
        type=Path,
        default=None,
        help="Write the selected tests and their outcomes to attempt-N.json in this directory.",
    )


def pytest_configure(config: pytest.Config) -> None:
    manifest_directory: Path | None = config.getoption("--partition-coverage-dir")
    if manifest_directory is None:
        return None
    elif "workerinput" in vars(config) or config.getoption(
        "numprocesses", default=None
    ) not in (None, 0):
        raise pytest.UsageError(
            "--partition-coverage-dir is not supported with pytest-xdist."
        )
    else:
        manifest_directory.mkdir(parents=True, exist_ok=True)
    # note (onedaydayy): run_flaky_pytest.sh numbers its attempts in OMNI_CI_ATTEMPT; the workflow records the same count, so the checker can tell when the last attempt left no report.
    retry_attempt = os.environ.get("OMNI_CI_ATTEMPT", "")
    if retry_attempt:
        pytest_attempt = int(retry_attempt)
    else:
        pytest_attempt = 1 + len(list(manifest_directory.glob("attempt-*.json")))
    partition_id: int | None = config.getoption("--auto-partition-id", default=None)
    completed_git = subprocess.run(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
        cwd=config.rootpath,
        capture_output=True,
        text=True,
        check=False,
    )
    recorder = CoverageRecorder(
        manifest_path=manifest_directory / f"attempt-{pytest_attempt}.json",
        manifest=CoverageManifest(
            format_version=MANIFEST_FORMAT_VERSION,
            role="reference" if partition_id is None else "shard",
            partition_id=partition_id,
            commit=(
                completed_git.stdout.strip() if completed_git.returncode == 0 else ""
            ),
            run_attempt=int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
            pytest_attempt=pytest_attempt,
            finished=False,
            exit_status=None,
            selected_node_ids=[],
            executions_by_node_id={},
        ),
    )
    # note (onedaydayy): an unfinished report exists from here on, so an attempt that dies before the test loop starts cannot leave an earlier attempt's report as the latest one.
    recorder.write_manifest()
    config.pluginmanager.register(recorder)
