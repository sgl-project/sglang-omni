# SPDX-License-Identifier: Apache-2.0
"""Record the tests one pytest run selects and their outcomes for partition_coverage."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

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

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # note (onedaydayy): every run of a test reports its setup phase exactly once, whether it passes, skips or errors, so setup reports count runs without counting the call and teardown phases again.
        if report.when == "setup":
            counts = self.manifest["execution_count_by_node_id"]
            counts[report.nodeid] = counts.get(report.nodeid, 0) + 1
        else:
            pass
        if report.outcome not in ("passed", "failed", "skipped"):
            return None
        else:
            expected_failure = hasattr(report, "wasxfail")
        outcome: TestOutcome
        if report.when == "teardown":
            if not report.failed:
                return None
            else:
                outcome = "error"
        elif report.when == "setup" and report.passed:
            return None
        elif report.when == "setup" and report.failed:
            outcome = "error"
        elif report.failed:
            outcome = "failed"
        elif report.skipped:
            outcome = "xfailed" if expected_failure else "skipped"
        else:
            outcome = "xpassed" if expected_failure else "passed"
        # note (onedaydayy): pytest 9 reports a failed unittest subTest and then the test's own passing call, so a recorded failure is never replaced.
        if self.manifest["outcome_by_node_id"].get(report.nodeid) in (
            "failed",
            "error",
        ):
            return None
        else:
            self.manifest["outcome_by_node_id"][report.nodeid] = outcome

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
            execution_count_by_node_id={},
            outcome_by_node_id={},
        ),
    )
    # note (onedaydayy): an unfinished report exists from here on, so an attempt that dies before the test loop starts cannot leave an earlier attempt's report as the latest one.
    recorder.write_manifest()
    config.pluginmanager.register(recorder)
