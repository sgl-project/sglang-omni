# SPDX-License-Identifier: Apache-2.0
"""Contracts for the check that the final CPU shard attempts select and run the unpartitioned collection, including test multiplicities."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from scripts.ci.utils import partition_coverage

REPO_ROOT = Path(__file__).resolve().parents[3]
CI_REGISTER_STUB = """from dataclasses import dataclass
from enum import Enum

class HWBackend(Enum):
    CPU = 'cpu'

@dataclass
class CIRegistry:
    backend: HWBackend
    filename: str
    est_time: float

def auto_partition(files, partition_id, partition_size):
    ordered = sorted(files, key=lambda item: (-item.est_time, item.filename))
    partitions = [[] for _ in range(partition_size)]
    loads = [0.0] * partition_size
    for item in ordered:
        bucket = min(range(partition_size), key=loads.__getitem__)
        partitions[bucket].append(item)
        loads[bucket] += item.est_time
    return partitions[partition_id]
"""


def run_pytest(
    workspace: Path,
    arguments: Sequence[str],
    extra_environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", *arguments, "-p", "no:cacheprovider"],
        cwd=workspace,
        env={
            **{
                key: value
                for key, value in os.environ.items()
                if key not in ("OMNI_CI_ATTEMPT", "GITHUB_RUN_ATTEMPT")
            },
            "PYTHONPATH": os.pathsep.join([str(workspace / "stubs"), str(REPO_ROOT)]),
            **(extra_environment or {}),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def write_job_record(
    shard_directory: Path,
    partition_id: int,
    pytest_attempts: int,
    exit_status: int,
    run_attempt: int = 1,
) -> None:
    """Write the record the workflow step leaves after run_flaky_pytest.sh returns."""
    shard_directory.mkdir(parents=True, exist_ok=True)
    (shard_directory / "job.attempts").write_text(
        json.dumps(
            {
                "partition_id": partition_id,
                "run_attempt": run_attempt,
                "pytest_attempts": pytest_attempts,
                "exit_status": exit_status,
            }
        ),
        encoding="utf-8",
    )


def run_shards_and_reference(
    tmp_path: Path,
    files: dict[str, str],
    durations: dict[str, float],
    partition_count: int = 2,
) -> tuple[list[int], Path]:
    """Run the unpartitioned collection and each shard as the CPU workflow does."""
    workspace = tmp_path / "workspace"
    stub_directory = workspace / "stubs" / "sglang" / "test" / "ci"
    stub_directory.mkdir(parents=True)
    (stub_directory / "ci_register.py").write_text(CI_REGISTER_STUB, encoding="utf-8")
    (workspace / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n", encoding="utf-8"
    )
    for relative_path, source in files.items():
        (workspace / relative_path).parent.mkdir(parents=True, exist_ok=True)
        (workspace / relative_path).write_text(source, encoding="utf-8")
    durations_path = workspace / "durations.json"
    durations_path.write_text(json.dumps(durations), encoding="utf-8")
    # note (onedaydayy): the checker rejects a report that names no commit, so the workspace is a repository as the CI checkout is.
    for git_arguments in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t"],
    ):
        subprocess.run(["git", *git_arguments], cwd=workspace, check=True)
    manifest_root = tmp_path / "partition-coverage"
    recorder = ["-p", "scripts.ci.utils.pytest_partition_coverage"]
    run_pytest(
        workspace,
        [
            "tests/",
            "--collect-only",
            "-q",
            *recorder,
            "--partition-coverage-dir",
            str(manifest_root / "collect"),
        ],
    )
    shard_returncodes = [
        run_pytest(
            workspace,
            [
                "tests/",
                "-x",
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                str(partition_id),
                "--auto-partition-size",
                str(partition_count),
                "--partition-model-file",
                str(durations_path),
                *recorder,
                "--partition-coverage-dir",
                str(manifest_root / f"shard-{partition_id}"),
            ],
        ).returncode
        for partition_id in range(partition_count)
    ]
    for partition_id, returncode in enumerate(shard_returncodes):
        write_job_record(
            manifest_root / f"shard-{partition_id}", partition_id, 1, returncode
        )
    return shard_returncodes, manifest_root


TRYLAST_MODIFYITEMS_HOOK = "import pytest\n@pytest.hookimpl(trylast=True)\ndef pytest_collection_modifyitems(config, items):\n    config.hook.pytest_deselected(items=items[1::2])\n    items[:] = items[::2]\n"
TRYLAST_COLLECTION_FINISH_HOOK = "import pytest\n@pytest.hookimpl(trylast=True)\ndef pytest_collection_finish(session):\n    session.items[:] = session.items[::2]\n"


@pytest.mark.parametrize(
    ("conftest_path", "conftest_source"),
    [
        ("conftest.py", TRYLAST_MODIFYITEMS_HOOK),
        (
            "conftest.py",
            "import pytest\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_collection_modifyitems(config, items):\n    yield\n    config.hook.pytest_deselected(items=items[1::2])\n    items[:] = items[::2]\n",
        ),
        (
            "conftest.py",
            "def pytest_collection_finish(session):\n    session.items[:] = session.items[::2]\n",
        ),
        ("tests/sub/conftest.py", TRYLAST_MODIFYITEMS_HOOK),
        ("tests/sub/conftest.py", TRYLAST_COLLECTION_FINISH_HOOK),
        (
            "conftest.py",
            "import pytest\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtestloop(session):\n    session.items[:] = session.items[::2]\n    yield\n",
        ),
    ],
    ids=[
        "trylast-hook",
        "hook-wrapper",
        "collection-finish",
        "trylast-hook-in-a-conftest-found-during-collection",
        "collection-finish-in-a-conftest-found-during-collection",
        "test-loop-wrapper-registered-before-the-recorder",
    ],
)
def test_partition_coverage_fails_when_a_hook_selects_after_the_partition(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    conftest_path: str,
    conftest_source: str,
) -> None:
    """main's plugin partitions before these hooks select by position, so both shards pass with test_c missing."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            conftest_path: conftest_source,
            "tests/sub/test_a.py": "def test_a():\n    pass\n",
            "tests/sub/test_b.py": "def test_b():\n    pass\ndef test_c():\n    assert False\n",
        },
        {"tests/sub/test_a.py": 1.0, "tests/sub/test_b.py": 2.0},
    )

    assert shard_returncodes == [0, 0]
    assert partition_coverage.main(["--partitions", "2", str(manifest_root)]) == 1
    output = capsys.readouterr().out
    assert "missing test(s): tests/sub/test_b.py::test_c." in output


def test_partition_coverage_accepts_exact_shards_with_every_outcome(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Parametrized cases, a module that skips itself, skip, xfail and a failing shard are each accounted for once; the failing and the empty shard are reported."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_params.py": "import pytest\n@pytest.mark.parametrize('value', [1, 2, 3])\ndef test_value(value):\n    pass\n",
            "tests/test_module_skip.py": "import pytest\npytest.skip('not here', allow_module_level=True)\n",
            "tests/test_marks.py": "import pytest\n@pytest.mark.xfail\ndef test_expected():\n    assert False\n@pytest.mark.skip\ndef test_skipped():\n    pass\ndef test_fails():\n    assert False\ndef test_after_failure():\n    pass\n",
        },
        {"tests/test_params.py": 5.0, "tests/test_marks.py": 4.0},
        partition_count=3,
    )

    assert sorted(shard_returncodes) == [0, 1, 5]
    assert partition_coverage.main(["--partitions", "3", str(manifest_root)]) == 1
    output = capsys.readouterr().out
    assert "exited 1 on its last attempt" in output
    assert "exited 5 on its last attempt" in output
    assert "missing" not in output and "duplicated" not in output
    assert "Unpartitioned collection selects 7 tests; the shards select 7." in output


def build_manifest(
    role: partition_coverage.ManifestRole,
    selected_node_ids: Sequence[str],
    partition_id: int | None = None,
    pytest_attempt: int = 1,
    finished: bool = True,
    exit_status: int = 0,
    commit: str = "abc",
    run_attempt: int = 1,
) -> partition_coverage.CoverageManifest:
    """Build a manifest whose selected tests all passed when it exited 0."""
    return partition_coverage.CoverageManifest(
        format_version=partition_coverage.MANIFEST_FORMAT_VERSION,
        role=role,
        partition_id=partition_id,
        commit=commit,
        run_attempt=run_attempt,
        pytest_attempt=pytest_attempt,
        finished=finished,
        exit_status=exit_status,
        selected_node_ids=list(selected_node_ids),
        executions_by_node_id=(
            {
                node_id: ["passed"] * count
                for node_id, count in Counter(selected_node_ids).items()
            }
            if role == "shard" and exit_status == 0
            else {}
        ),
    )


REFERENCE_MANIFEST = build_manifest("reference", ["t.py::a", "t.py::b", "u.py::c"])


@pytest.mark.parametrize(
    ("manifests", "expected_error"),
    [
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["t.py::b", "u.py::c"], 1),
            ],
            "1 duplicated test(s): t.py::b.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c", "u.py::d"], 1),
            ],
            "1 unexpected test(s): u.py::d.",
        ),
        (
            [build_manifest("shard", ["t.py::a", "t.py::b", "u.py::c"], 0)],
            "No report from shard(s) [1] of 2.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1, finished=False),
            ],
            "Shard 1 stopped before pytest finished",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                {
                    **build_manifest("shard", ["u.py::c"], 1),
                    "executions_by_node_id": {},
                },
            ],
            "Shard 1 exited 0 without running 1 selected test(s): u.py::c.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                {
                    **build_manifest("shard", ["u.py::c"], 1),
                    "executions_by_node_id": {"u.py::c": ["failed"]},
                },
            ],
            "Shard 1 exited 0 although 1 test(s) failed: u.py::c.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1, exit_status=1),
            ],
            "Shard 1 exited 1 on its last attempt, so its tests did not all run and pass.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                {
                    **build_manifest("shard", ["u.py::c"], 1),
                    "executions_by_node_id": {"u.py::c": ["error"]},
                },
            ],
            "Shard 1 exited 0 although 1 test(s) failed: u.py::c.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                {
                    **build_manifest("shard", ["u.py::c"], 1),
                    "executions_by_node_id": {
                        "u.py::c": ["passed"],
                        "t.py::a": ["passed"],
                    },
                },
            ],
            "Shard 1 ran tests more often than it selected them: 1 extra run(s): t.py::a.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1, commit="def"),
            ],
            "Reports come from different commits: ['abc', 'def'].",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1),
                build_manifest("shard", [], 2),
            ],
            "A shard report names partition 2, outside 0 to 1.",
        ),
    ],
    ids=[
        "duplicated",
        "unexpected",
        "missing-shard",
        "unfinished-shard",
        "unrun-tests",
        "failed-tests-with-exit-0",
        "last-attempt-failed",
        "error-with-exit-0",
        "ran-unselected",
        "commit-mismatch",
        "partition-out-of-range",
    ],
)
def test_partition_coverage_reports_each_way_the_shards_can_diverge(
    manifests: list[partition_coverage.CoverageManifest], expected_error: str
) -> None:
    report = partition_coverage.verify_coverage([REFERENCE_MANIFEST, *manifests], 2)

    assert any(expected_error in error for error in report.errors), report.errors


def test_partition_coverage_uses_the_final_attempt_and_requires_a_reference() -> None:
    retried_shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1, exit_status=1),
        build_manifest("shard", ["u.py::c"], 1, pytest_attempt=2),
    ]

    assert (
        partition_coverage.verify_coverage(
            [REFERENCE_MANIFEST, *retried_shards], 2
        ).errors
        == []
    )
    assert partition_coverage.verify_coverage(retried_shards, 2).errors == [
        "The unpartitioned reference collection left no report."
    ]


def test_partition_coverage_checks_the_retry_that_passed() -> None:
    """A retry that exits 0 is the attempt that counts, so tests it did not run still fail the check."""
    retried_shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1, exit_status=1),
        {
            **build_manifest("shard", ["u.py::c"], 1, pytest_attempt=2),
            "executions_by_node_id": {},
        },
    ]

    assert partition_coverage.verify_coverage(
        [REFERENCE_MANIFEST, *retried_shards], 2
    ).errors == ["Shard 1 exited 0 without running 1 selected test(s): u.py::c."]


def test_partition_coverage_prefers_a_workflow_rerun_over_earlier_pytest_retries() -> (
    None
):
    """Re-running failed jobs keeps the first run's reports, which can have more pytest attempts."""
    shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        {
            **build_manifest("shard", ["u.py::c"], 1, pytest_attempt=3),
            "executions_by_node_id": {},
        },
        build_manifest("shard", ["u.py::c"], 1, run_attempt=2),
    ]

    assert (
        partition_coverage.verify_coverage([REFERENCE_MANIFEST, *shards], 2).errors
        == []
    )


def test_partition_coverage_rejects_an_unfinished_reference() -> None:
    shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1),
    ]
    unfinished_reference = build_manifest(
        "reference", ["t.py::a", "t.py::b", "u.py::c"], finished=False
    )

    assert partition_coverage.verify_coverage(
        [unfinished_reference, *shards], 2
    ).errors == [
        "The unpartitioned reference collection did not finish, so its test list is incomplete."
    ]


def test_partition_coverage_reports_unreadable_and_unsupported_manifests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    (tmp_path / "future.json").write_text(
        json.dumps({**REFERENCE_MANIFEST, "format_version": 99}), encoding="utf-8"
    )

    assert partition_coverage.main(["--partitions", "1", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert "unreadable coverage manifest" in output
    assert "coverage manifest is not a JSON object" in output
    assert "unsupported coverage manifest format 99" in output


def test_partition_coverage_records_each_outcome_of_a_real_run(tmp_path: Path) -> None:
    """Setup and teardown errors, skips and expected failures are recorded under the test's node ID."""
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n", encoding="utf-8"
    )
    (workspace / "tests" / "test_outcomes.py").write_text(
        (
            "import pytest\n"
            "@pytest.fixture\n"
            "def broken_setup():\n    raise RuntimeError('setup')\n"
            "@pytest.fixture\n"
            "def broken_teardown():\n    yield\n    raise RuntimeError('teardown')\n"
            "def test_passes():\n    pass\n"
            "def test_fails():\n    assert False\n"
            "@pytest.mark.skip\n"
            "def test_skipped():\n    pass\n"
            "@pytest.mark.xfail\n"
            "def test_xfailed():\n    assert False\n"
            "@pytest.mark.xfail\n"
            "def test_xpassed():\n    pass\n"
            "def test_setup_error(broken_setup):\n    pass\n"
            "def test_teardown_error(broken_teardown):\n    pass\n"
        ),
        encoding="utf-8",
    )
    manifest_directory = tmp_path / "partition-coverage"
    completed = run_pytest(
        workspace,
        [
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition_coverage",
            "--partition-coverage-dir",
            str(manifest_directory),
        ],
    )
    manifest = json.loads(
        (manifest_directory / "attempt-1.json").read_text(encoding="utf-8")
    )

    assert completed.returncode == 1
    assert manifest["finished"] and manifest["exit_status"] == 1
    assert manifest["executions_by_node_id"] == {
        f"tests/test_outcomes.py::{name}": [outcome]
        for name, outcome in [
            ("test_passes", "passed"),
            ("test_fails", "failed"),
            ("test_skipped", "skipped"),
            ("test_xfailed", "xfailed"),
            ("test_xpassed", "xpassed"),
            ("test_setup_error", "error"),
            ("test_teardown_error", "error"),
        ]
    }


def test_partition_coverage_fails_a_shard_that_exits_0_before_pytest_finishes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_exit.py": "import os\ndef test_a():\n    pass\ndef test_exit():\n    os._exit(0)\n",
        },
        {"tests/test_exit.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 stopped before pytest finished, so its report is incomplete."
        in capsys.readouterr().out
    )


def test_partition_coverage_reports_identify_their_commit_partition_and_attempts(
    tmp_path: Path,
) -> None:
    """run_flaky_pytest.sh retries a shard into the same directory, so each attempt keeps its own numbered report."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {"tests/test_a.py": "def test_a():\n    pass\n"},
        {"tests/test_a.py": 1.0},
        partition_count=1,
    )
    workspace = tmp_path / "workspace"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    shard_directory = tmp_path / "workflow-rerun"
    for _ in range(2):
        run_pytest(
            workspace,
            [
                "tests/",
                "-p",
                "scripts.ci.utils.pytest_partition_coverage",
                "--partition-coverage-dir",
                str(shard_directory),
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                "0",
                "--auto-partition-size",
                "1",
                "--partition-model-file",
                str(workspace / "durations.json"),
            ],
            extra_environment={"GITHUB_RUN_ATTEMPT": "2"},
        )

    attempts = sorted(shard_directory.glob("attempt-*.json"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in attempts]
    assert shard_returncodes == [0]
    assert [path.name for path in attempts] == ["attempt-1.json", "attempt-2.json"]
    assert [
        (
            report["role"],
            report["partition_id"],
            report["commit"],
            report["run_attempt"],
            report["pytest_attempt"],
            report["finished"],
            report["exit_status"],
        )
        for report in reports
    ] == [("shard", 0, head, 2, 1, True, 0), ("shard", 0, head, 2, 2, True, 0)]
    reference = json.loads(
        (manifest_root / "collect" / "attempt-1.json").read_text(encoding="utf-8")
    )
    assert (reference["role"], reference["partition_id"]) == ("reference", None)
    retried_directory = tmp_path / "numbered-by-the-retry-script"
    run_pytest(
        workspace,
        [
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition_coverage",
            "--partition-coverage-dir",
            str(retried_directory),
        ],
        extra_environment={"OMNI_CI_ATTEMPT": "3"},
    )
    assert [path.name for path in retried_directory.glob("attempt-*.json")] == [
        "attempt-3.json"
    ]


def test_the_workflow_runs_as_many_shards_as_the_check_expects() -> None:
    """The matrix, the partition count of each shard and the checker's --partitions must agree."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "omni-ci.yaml").read_text(
            encoding="utf-8"
        )
    )
    cpu_job = workflow["jobs"]["unit-test-cpu"]
    shard_ids = [
        partition
        for partition in cpu_job["strategy"]["matrix"]["partition"]
        if partition != "collect"
    ]
    run_step = next(
        step
        for step in cpu_job["steps"]
        if step.get("name") == "Run CPU partition or unpartitioned collection"
    )
    check_scripts = "\n".join(
        step.get("run", "")
        for step in workflow["jobs"]["unit-test-cpu-coverage"]["steps"]
    )

    upload_step = next(
        step
        for step in cpu_job["steps"]
        if step.get("name") == "Upload partition coverage report"
    )
    coverage_job = workflow["jobs"]["unit-test-cpu-coverage"]
    download_step = next(
        step
        for step in coverage_job["steps"]
        if step.get("name") == "Download partition coverage reports"
    )

    assert shard_ids == list(range(len(shard_ids)))
    assert run_step["env"]["PARTITIONS"] == str(len(shard_ids))
    assert f"--partitions {len(shard_ids)} " in check_scripts
    assert run_step["run"].count('"${coverage_report[@]}"') == 2
    assert "!cancelled()" in upload_step["if"]
    assert upload_step["with"]["name"].startswith("cpu-coverage-")
    assert download_step["with"]["pattern"] == "cpu-coverage-*"
    assert "unit-test-cpu" in coverage_job["needs"]
    assert "!cancelled()" in coverage_job["if"]
    assert "job.attempts" in run_step["run"]
    assert "-name '*-attempt-*.log'" in run_step["run"]
    assert '"$PARTITION" "$GITHUB_RUN_ATTEMPT" "$attempts" "$status"' in run_step["run"]
    assert '"${coverage_report[@]}" || status=$?' in run_step["run"]
    assert 'exit "$status"' in run_step["run"]
    assert coverage_job["permissions"] == {"contents": "read"}
    assert coverage_job["steps"][0]["with"]["persist-credentials"] is False


def test_partition_coverage_counts_a_test_collected_twice_twice() -> None:
    """The reference is a multiset too: a node ID collected twice must be selected twice."""
    reference = build_manifest("reference", ["t.py::a", "t.py::a", "u.py::c"])
    shards = [
        build_manifest("shard", ["t.py::a"], 0),
        build_manifest("shard", ["u.py::c"], 1),
    ]

    assert partition_coverage.verify_coverage([reference, *shards], 2).errors == [
        "Unpartitioned pytest selects tests that no shard selected: 1 missing test(s): t.py::a."
    ]


def test_partition_coverage_does_not_fall_back_when_a_retry_dies_during_collection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A retry that exits 0 while importing a test module leaves its own unfinished report, so the failed attempt is not the latest."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {"tests/test_a.py": "def test_a():\n    assert False\n"},
        {"tests/test_a.py": 1.0},
        partition_count=1,
    )
    workspace = tmp_path / "workspace"
    (workspace / "tests" / "test_a.py").write_text(
        "import os\nos._exit(0)\n", encoding="utf-8"
    )
    retry = run_pytest(
        workspace,
        [
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "0",
            "--auto-partition-size",
            "1",
            "--partition-model-file",
            str(workspace / "durations.json"),
            "-p",
            "scripts.ci.utils.pytest_partition_coverage",
            "--partition-coverage-dir",
            str(manifest_root / "shard-0"),
        ],
    )

    write_job_record(manifest_root / "shard-0", 0, 2, retry.returncode)

    assert shard_returncodes == [1]
    assert retry.returncode == 0
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 stopped before pytest finished, so its report is incomplete."
        in capsys.readouterr().out
    )


def check_case_conservation(seed: int) -> None:
    """Split a random multiset of node IDs across random shards, then apply one random change."""
    generator = random.Random(seed)
    names = [f"t{index}.py::case" for index in range(generator.randint(1, 8))]
    collected = [generator.choice(names) for _ in range(generator.randint(1, 12))]
    partition_count = generator.randint(1, 4)
    selections: list[list[str]] = [[] for _ in range(partition_count)]
    for node_id in collected:
        selections[generator.randrange(partition_count)].append(node_id)
    change = generator.choice(["none", "move", "drop", "repeat", "invent"])
    changed = ""
    if change in ("move", "drop"):
        source = generator.choice(
            [index for index, picked in enumerate(selections) if picked]
        )
        changed = selections[source].pop()
    elif change == "repeat":
        changed = generator.choice(collected)
    elif change == "invent":
        changed = "invented.py::case"
    else:
        pass
    if change in ("move", "repeat", "invent"):
        selections[generator.randrange(partition_count)].append(changed)
    else:
        pass
    manifests = [
        build_manifest("reference", collected),
        *(
            build_manifest("shard", picked, partition_id)
            for partition_id, picked in enumerate(selections)
        ),
    ]

    errors = partition_coverage.verify_coverage(manifests, partition_count).errors

    if change in ("none", "move"):
        assert errors == [], (seed, change, errors)
    else:
        label = {"drop": "missing", "repeat": "duplicated", "invent": "unexpected"}[
            change
        ]
        assert len(errors) == 1, (seed, change, errors)
        assert f"1 {label} test(s): {changed}." in errors[0], (seed, change, errors)


def test_partition_coverage_passes_exactly_when_the_shards_conserve_every_case() -> (
    None
):
    """Any split of the collected multiset passes; dropping, repeating or inventing one case fails and names it."""
    for seed in range(500):
        check_case_conservation(seed)


def test_partition_coverage_fails_a_shard_whose_exit_status_a_hook_rewrites_to_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The shard process exits 0, but its report keeps the status pytest reached, so the unrun and failed tests are not hidden."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": "import pytest\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_sessionfinish(session):\n    yield\n    session.exitstatus = 0\n",
            "tests/test_a.py": "def test_a():\n    assert False\ndef test_b():\n    pass\n",
        },
        {"tests/test_a.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert "Shard 0 exited 1 on its last attempt" in capsys.readouterr().out


def run_shard_attempt(workspace: Path, shard_directory: Path) -> int:
    """Run one pytest attempt of shard 0 of 1 as run_flaky_pytest.sh does, into the shard's report directory."""
    return run_pytest(
        workspace,
        [
            "tests/",
            "-x",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "0",
            "--auto-partition-size",
            "1",
            "--partition-model-file",
            str(workspace / "durations.json"),
            "-p",
            "scripts.ci.utils.pytest_partition_coverage",
            "--partition-coverage-dir",
            str(shard_directory),
        ],
    ).returncode


@pytest.mark.parametrize(
    "first_attempt_import",
    ["import os\nos._exit(1)\n", "raise ConnectionError('flaky download')\n"],
    ids=["exits-during-collection", "import-error"],
)
def test_partition_coverage_accepts_a_retry_after_a_transient_collection_failure(
    tmp_path: Path, first_attempt_import: str
) -> None:
    """Only the last attempt counts, so a first attempt that failed while collecting does not fail a retry that ran everything."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_a.py": "def test_a():\n    pass\n",
            "tests/test_b.py": "def test_b():\n    pass\n",
        },
        {"tests/test_a.py": 1.0, "tests/test_b.py": 1.0},
        partition_count=1,
    )
    workspace = tmp_path / "workspace"
    shard_directory = tmp_path / "retried-shard"
    (workspace / "tests" / "test_b.py").write_text(
        first_attempt_import, encoding="utf-8"
    )
    first_returncode = run_shard_attempt(workspace, shard_directory)
    (workspace / "tests" / "test_b.py").write_text(
        "def test_b():\n    pass\n", encoding="utf-8"
    )
    retry_returncode = run_shard_attempt(workspace, shard_directory)
    reference_directory = manifest_root / "collect"

    assert shard_returncodes == [0]
    assert first_returncode != 0 and retry_returncode == 0
    loaded = [
        *partition_coverage.load_manifests(reference_directory)[0],
        *partition_coverage.load_manifests(shard_directory)[0],
    ]
    job_record = partition_coverage.JobRecord(
        partition_id=0, run_attempt=1, pytest_attempts=2, exit_status=0
    )
    assert partition_coverage.verify_coverage(loaded, 1).errors == []
    assert partition_coverage.verify_job_records(loaded, [job_record], 1) == []


def test_partition_coverage_counts_skips_and_expected_failures_on_a_passing_shard_as_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_marks.py": (
                "import pytest\n"
                "def test_passes():\n    pass\n"
                "@pytest.mark.skip\n"
                "def test_skipped():\n    pass\n"
                "@pytest.mark.xfail\n"
                "def test_xfailed():\n    assert False\n"
                "@pytest.mark.xfail\n"
                "def test_xpassed():\n    pass\n"
            ),
        },
        {"tests/test_marks.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 0
    assert re.search(
        r"\| 0 \| \d+\.1 \| 0 \| 4 \| 1 \| 0 \| 0 \| 1 \| 1 \| 1 \| 0 \| 0 \|",
        capsys.readouterr().out,
    )


def test_partition_coverage_uses_the_latest_reference() -> None:
    """A re-run collect job leaves a newer reference, and only that one counts."""
    stale_reference = build_manifest("reference", ["t.py::a", "t.py::b", "u.py::old"])
    reference = {**REFERENCE_MANIFEST, "run_attempt": 2}
    shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1),
    ]

    assert (
        partition_coverage.verify_coverage(
            [stale_reference, reference, *shards], 2
        ).errors
        == []
    )


@pytest.mark.parametrize(
    ("reference", "expected_error"),
    [
        (
            build_manifest("reference", ["t.py::a"], exit_status=2),
            "The unpartitioned reference collection exited 2, so its test list is not trusted.",
        ),
        (
            build_manifest("reference", []),
            "The unpartitioned reference collection selected no tests.",
        ),
    ],
    ids=["reference-failed", "reference-empty"],
)
def test_partition_coverage_rejects_a_reference_that_cannot_be_trusted(
    reference: partition_coverage.CoverageManifest, expected_error: str
) -> None:
    shards = [build_manifest("shard", [], 0), build_manifest("shard", [], 1)]

    assert partition_coverage.verify_coverage([reference, *shards], 2).errors == [
        expected_error
    ]


def test_partition_coverage_writes_the_job_summary_and_error_annotations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    for index, manifest in enumerate(
        [REFERENCE_MANIFEST, build_manifest("shard", ["t.py::a", "t.py::b"], 0)]
    ):
        (tmp_path / f"{index}.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert partition_coverage.main(["--partitions", "2", str(tmp_path / "")]) == 1
    summary = summary_path.read_text(encoding="utf-8")
    output = capsys.readouterr().out
    assert summary.startswith("### CPU partition coverage: FAILED")
    assert "| 0 | 1.1 | 0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |" in summary
    assert (
        "::error title=CPU partition coverage::No report from shard(s) [1] of 2."
        in output
    )


def test_partition_coverage_refuses_pytest_xdist(tmp_path: Path) -> None:
    """xdist workers would each write a report for part of a shard, so the recorder refuses to run under it."""
    pytest.importorskip("xdist")
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\n", encoding="utf-8"
    )
    (workspace / "tests" / "test_a.py").write_text(
        "def test_a():\n    pass\n", encoding="utf-8"
    )

    completed = run_pytest(
        workspace,
        [
            "tests/",
            "-p",
            "xdist",
            "-n",
            "2",
            "-p",
            "scripts.ci.utils.pytest_partition_coverage",
            "--partition-coverage-dir",
            str(tmp_path / "partition-coverage"),
        ],
    )

    assert completed.returncode == 4
    assert "--partition-coverage-dir is not supported with pytest-xdist." in (
        completed.stdout + completed.stderr
    )


RUN_EACH_TEST_TWICE_HOOK = """import pytest
from _pytest.runner import runtestprotocol


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for report in runtestprotocol(item, nextitem=None, log=False):
        if report.when in ("setup", "call") and report.failed:
            report.outcome = "rerun"
        else:
            pass
        item.ihook.pytest_runtest_logreport(report=report)
    for report in runtestprotocol(item, nextitem=nextitem, log=False):
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True
"""


@pytest.mark.parametrize(
    "flaky_test_source",
    [
        "runs = []\ndef test_flaky():\n    runs.append(1)\n    assert len(runs) > 1\n",
        "import pytest\nruns = []\n@pytest.fixture\ndef flaky_fixture():\n    runs.append(1)\n    assert len(runs) > 1\ndef test_flaky(flaky_fixture):\n    pass\n",
    ],
    ids=["call-fails-first", "setup-fails-first"],
)
def test_partition_coverage_fails_a_shard_that_runs_a_selected_test_twice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flaky_test_source: str
) -> None:
    """A plugin that reruns tests, as pytest-rerunfailures does, can turn a first failure into a pass on a shard that exits 0."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": RUN_EACH_TEST_TWICE_HOOK,
            "tests/test_flaky.py": flaky_test_source,
        },
        {"tests/test_flaky.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 ran tests more often than it selected them: 1 extra run(s): tests/test_flaky.py::test_flaky."
        in capsys.readouterr().out
    )


def test_partition_coverage_counts_a_test_selected_twice_as_two_runs() -> None:
    reference = build_manifest("reference", ["t.py::a", "t.py::a"])
    shard = {
        **build_manifest("shard", ["t.py::a", "t.py::a"], 0),
        "executions_by_node_id": {"t.py::a": ["passed"]},
    }

    assert partition_coverage.verify_coverage([reference, shard], 1).errors == [
        "Shard 0 exited 0 without running 1 selected test(s): t.py::a."
    ]


@pytest.mark.parametrize(
    ("job_records", "expected_errors"),
    [
        (
            [
                partition_coverage.JobRecord(
                    partition_id=0, run_attempt=1, pytest_attempts=1, exit_status=0
                )
            ],
            [],
        ),
        (
            [
                partition_coverage.JobRecord(
                    partition_id=0, run_attempt=1, pytest_attempts=2, exit_status=0
                )
            ],
            [
                "Shard 0 ran 2 pytest attempt(s) in workflow attempt 1, but its latest report is from attempt 1.1."
            ],
        ),
        (
            [
                partition_coverage.JobRecord(
                    partition_id=0, run_attempt=1, pytest_attempts=1, exit_status=1
                ),
                partition_coverage.JobRecord(
                    partition_id=0, run_attempt=2, pytest_attempts=1, exit_status=0
                ),
            ],
            [
                "Shard 0 ran 1 pytest attempt(s) in workflow attempt 2, but its latest report is from attempt 1.1."
            ],
        ),
        (
            [],
            ["Shard 0 left no job record, so its last pytest attempt is unknown."],
        ),
    ],
    ids=[
        "last-attempt-reported",
        "last-attempt-left-no-report",
        "re-run-left-no-report",
        "no-job-record",
    ],
)
def test_partition_coverage_requires_a_report_from_the_last_attempt_the_job_ran(
    job_records: list[partition_coverage.JobRecord], expected_errors: list[str]
) -> None:
    """The job record is written outside pytest, so an attempt that exits before the recorder starts is still counted."""
    shard = build_manifest("shard", ["t.py::a"], 0)

    assert (
        partition_coverage.verify_job_records([shard], job_records, 1)
        == expected_errors
    )


def test_partition_coverage_keeps_earlier_reports_of_jobs_a_re_run_did_not_repeat() -> (
    None
):
    """Re-running failed jobs repeats only those; the others keep their first workflow attempt's record and report."""
    shards = [
        build_manifest("shard", ["t.py::a"], 0),
        build_manifest("shard", ["t.py::b"], 1, exit_status=1),
        {**build_manifest("shard", ["t.py::b"], 1), "run_attempt": 2},
    ]
    job_records = [
        partition_coverage.JobRecord(
            partition_id=0, run_attempt=1, pytest_attempts=1, exit_status=0
        ),
        partition_coverage.JobRecord(
            partition_id=1, run_attempt=1, pytest_attempts=1, exit_status=1
        ),
        partition_coverage.JobRecord(
            partition_id=1, run_attempt=2, pytest_attempts=1, exit_status=0
        ),
    ]

    assert partition_coverage.verify_job_records(shards, job_records, 2) == []


def test_partition_coverage_reports_a_malformed_job_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "job.attempts").write_text('{"partition_id": "0"}', encoding="utf-8")

    assert partition_coverage.main(["--partitions", "1", str(tmp_path)]) == 1
    assert "job.attempts: malformed job record." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("changed_fields", "expected_error"),
    [
        (
            {"executions_by_node_id": {"u.py::c": ["unknown"]}},
            "invalid execution outcomes for 1 test(s): u.py::c.",
        ),
        (
            {"executions_by_node_id": {"u.py::c": [None]}},
            "invalid execution outcomes for 1 test(s): u.py::c.",
        ),
        ({"commit": ""}, "coverage manifest names no commit."),
        ({"commit": None}, "coverage manifest names no commit."),
        ({"executions_by_node_id": None}, "coverage manifest has no execution table."),
    ],
    ids=[
        "unknown-outcome",
        "null-outcome",
        "empty-commit",
        "null-commit",
        "no-outcome-table",
    ],
)
def test_partition_coverage_rejects_a_report_with_an_unusable_field(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed_fields: dict[str, str | dict[str, list[str | None]] | None],
    expected_error: str,
) -> None:
    """Each report is checked before it is compared, so an outcome pytest never reports or a failed git rev-parse cannot pass."""
    for name, manifest in {
        "reference": {**REFERENCE_MANIFEST, **changed_fields},
        "shard-0": build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        "shard-1": {**build_manifest("shard", ["u.py::c"], 1), **changed_fields},
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(manifest), encoding="utf-8")
    for partition_id in range(2):
        write_job_record(tmp_path / f"shard-{partition_id}", partition_id, 1, 0)

    assert partition_coverage.main(["--partitions", "2", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert f"{tmp_path / 'shard-1.json'}: {expected_error}" in output
    assert f"{tmp_path / 'reference.json'}: {expected_error}" in output


def test_partition_coverage_rejects_reports_that_all_name_no_commit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reports that all lost their commit agree with each other, so the same-commit check alone would accept them."""
    for name, manifest in {
        "reference": REFERENCE_MANIFEST,
        "shard-0": build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        "shard-1": build_manifest("shard", ["u.py::c"], 1),
    }.items():
        (tmp_path / f"{name}.json").write_text(
            json.dumps({**manifest, "commit": ""}), encoding="utf-8"
        )
        (tmp_path / f"{name}-without-commit.json").write_text(
            json.dumps(
                {key: value for key, value in manifest.items() if key != "commit"}
            ),
            encoding="utf-8",
        )
    for partition_id in range(2):
        write_job_record(tmp_path / f"shard-{partition_id}", partition_id, 1, 0)

    assert partition_coverage.main(["--partitions", "2", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert f"{tmp_path / 'shard-1.json'}: coverage manifest names no commit." in output
    assert (
        f"{tmp_path / 'shard-1-without-commit.json'}: coverage manifest has no commit."
        in output
    )
    assert "The unpartitioned reference collection left no report." in output


@pytest.mark.parametrize(
    ("copies", "expected_errors"),
    [
        (
            [build_manifest("shard", ["u.py::c"], 1, exit_status=1)],
            [
                "Shard 1 left different reports for attempt 1.1, so its latest report is ambiguous."
            ],
        ),
        (
            [build_manifest("reference", ["t.py::a", "t.py::b", "u.py::c", "u.py::d"])],
            [
                "The unpartitioned reference collection left different reports for attempt 1.1, so its latest report is ambiguous."
            ],
        ),
        (
            [
                REFERENCE_MANIFEST,
                build_manifest("shard", ["u.py::c"], 1),
                build_manifest("shard", ["u.py::c"], 1),
            ],
            [],
        ),
    ],
    ids=["conflicting-shard-reports", "conflicting-references", "identical-copies"],
)
def test_partition_coverage_rejects_different_reports_of_one_attempt(
    copies: list[partition_coverage.CoverageManifest], expected_errors: list[str]
) -> None:
    """The latest report is the one with the highest attempt, so two different reports of that attempt leave nothing to choose between."""
    manifests = [
        REFERENCE_MANIFEST,
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1),
        *copies,
    ]

    assert partition_coverage.verify_coverage(manifests, 2).errors == expected_errors


@pytest.mark.parametrize(
    ("extra_records", "expected_errors"),
    [
        (
            [
                partition_coverage.JobRecord(
                    partition_id=1, run_attempt=1, pytest_attempts=1, exit_status=1
                )
            ],
            [
                "Shard 1 left different job records for workflow attempt 1, so its last pytest attempt is ambiguous."
            ],
        ),
        (
            [
                partition_coverage.JobRecord(
                    partition_id=2, run_attempt=1, pytest_attempts=1, exit_status=0
                ),
                partition_coverage.JobRecord(
                    partition_id=-1, run_attempt=1, pytest_attempts=1, exit_status=0
                ),
            ],
            [
                "A job record names partition 2, outside 0 to 1.",
                "A job record names partition -1, outside 0 to 1.",
            ],
        ),
        (
            [
                partition_coverage.JobRecord(
                    partition_id=1, run_attempt=1, pytest_attempts=1, exit_status=0
                )
            ],
            [],
        ),
    ],
    ids=["conflicting-job-records", "partition-out-of-range", "identical-copy"],
)
def test_partition_coverage_rejects_job_records_that_name_no_single_shard_attempt(
    extra_records: list[partition_coverage.JobRecord], expected_errors: list[str]
) -> None:
    shards = [
        build_manifest("shard", ["t.py::a", "t.py::b"], 0),
        build_manifest("shard", ["u.py::c"], 1),
    ]
    job_records = [
        partition_coverage.JobRecord(
            partition_id=partition_id, run_attempt=1, pytest_attempts=1, exit_status=0
        )
        for partition_id in range(2)
    ]

    assert (
        partition_coverage.verify_job_records(shards, [*job_records, *extra_records], 2)
        == expected_errors
    )


def test_partition_coverage_fails_a_shard_whose_last_test_ends_pytest_with_exit_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The test started, so its run is counted, but it never reported an outcome."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_a.py": "import pytest\ndef test_a():\n    pass\ndef test_b():\n    pytest.exit('done', returncode=0)\n",
        },
        {"tests/test_a.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 exited 0 before 1 started test(s) reported an outcome: tests/test_a.py::test_b."
        in capsys.readouterr().out
    )


def test_partition_coverage_checks_the_job_record_from_main(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job record naming a later attempt than the latest report fails the whole check, not only verify_job_records."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {"tests/test_a.py": "def test_a():\n    pass\n"},
        {"tests/test_a.py": 1.0},
        partition_count=1,
    )
    write_job_record(manifest_root / "shard-0", 0, 2, 0)

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 ran 2 pytest attempt(s) in workflow attempt 1, but its latest report is from attempt 1.1."
        in capsys.readouterr().out
    )


def test_partition_coverage_fails_a_shard_whose_job_exited_after_a_clean_report() -> (
    None
):
    """A crash after pytest finished its session leaves a clean report, but the job record keeps the real exit status."""
    shard = build_manifest("shard", ["t.py::a"], 0)
    job_record = partition_coverage.JobRecord(
        partition_id=0, run_attempt=1, pytest_attempts=1, exit_status=1
    )

    assert partition_coverage.verify_job_records([shard], [job_record], 1) == [
        "Shard 0's last pytest attempt exited 1 after its report recorded exit status 0."
    ]


def test_partition_coverage_keeps_a_failed_subtest_when_the_test_itself_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """pytest 9 logs a failed subTest and then a passing call, so a hook that resets the exit status must not turn the run green."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": "def pytest_sessionfinish(session):\n    session.exitstatus = 0\n",
            "tests/test_sub.py": (
                "import unittest\n"
                "class TestSub(unittest.TestCase):\n"
                "    def test_cases(self):\n"
                "        for value in (1, 2):\n"
                "            with self.subTest(value=value):\n"
                "                self.assertEqual(value, 1)\n"
            ),
        },
        {"tests/test_sub.py": 1.0},
        partition_count=1,
    )

    assert shard_returncodes == [0]
    assert partition_coverage.main(["--partitions", "1", str(manifest_root)]) == 1
    assert (
        "Shard 0 exited 0 although 1 test(s) failed: tests/test_sub.py::TestSub::test_cases."
        in capsys.readouterr().out
    )


def test_partition_coverage_fails_a_shard_that_runs_a_test_of_another_shard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A hook that runs deselected tests after the selection was read makes a shard run tests it never selected."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "tests/sub/conftest.py": (
                "import pytest\n"
                "deselected = []\n"
                "def pytest_deselected(items):\n"
                "    deselected.extend(items)\n"
                "@pytest.hookimpl(tryfirst=True)\n"
                "def pytest_runtestloop(session):\n"
                "    session.items.extend(deselected)\n"
            ),
            "tests/sub/test_a.py": "def test_a():\n    pass\n",
            "tests/sub/test_b.py": "def test_b():\n    pass\n",
        },
        {"tests/sub/test_a.py": 1.0, "tests/sub/test_b.py": 2.0},
    )

    assert shard_returncodes == [0, 0]
    assert partition_coverage.main(["--partitions", "2", str(manifest_root)]) == 1
    output = capsys.readouterr().out
    assert (
        "ran tests more often than it selected them: 1 extra run(s): tests/sub/test_a.py::test_a."
        in output
    )
    assert (
        "ran tests more often than it selected them: 1 extra run(s): tests/sub/test_b.py::test_b."
        in output
    )


def check_run_accounting(seed: int) -> None:
    """Give every selected test one run and one outcome on a passing shard, then apply one random change to the runs."""
    generator = random.Random(seed)
    selected = [
        f"t{generator.randrange(3)}.py::case" for _ in range(generator.randint(1, 9))
    ]
    change = generator.choice(
        ["none", "extra", "missing", "foreign", "no-outcome", "failed"]
    )
    shard = build_manifest("shard", selected, 0)
    executions = shard["executions_by_node_id"]
    changed = generator.choice(selected)
    position = generator.randrange(len(executions[changed]))
    if change == "extra":
        executions[changed].append("passed")
    elif change == "missing":
        executions[changed].pop(position)
        if not executions[changed]:
            executions.pop(changed)
        else:
            pass
    elif change == "foreign":
        changed = "foreign.py::case"
        executions[changed] = ["passed"]
    elif change == "no-outcome":
        executions[changed][position] = "incomplete"
    elif change == "failed":
        executions[changed][position] = generator.choice(["failed", "error"])
    else:
        pass
    manifests = [build_manifest("reference", selected), shard]

    errors = partition_coverage.verify_coverage(manifests, 1).errors

    expected = {
        "none": None,
        "extra": f"1 extra run(s): {changed}.",
        "missing": f"1 selected test(s): {changed}.",
        "foreign": f"1 extra run(s): {changed}.",
        "failed": f"1 test(s) failed: {changed}.",
        "no-outcome": f"1 started test(s) reported an outcome: {changed}.",
    }[change]
    if expected is None:
        assert errors == [], (seed, change, errors)
    else:
        assert len(errors) == 1 and expected in errors[0], (seed, change, errors)


def test_partition_coverage_accounts_for_every_run_on_a_passing_shard() -> None:
    """Any extra, missing or foreign run, or a started test without an outcome, fails and is named."""
    for seed in range(500):
        check_run_accounting(seed)


def write_integrity_case(seed: int, manifest_root: Path) -> tuple[int, str | None]:
    """Write the artifacts of a random run with retries and partial re-runs, apply one random change, and return the partition count and the error the change must cause."""
    generator = random.Random(seed)
    partition_count = generator.randint(1, 4)
    collected = [f"t{index}.py::case" for index in range(generator.randint(1, 8))]
    selections: list[list[str]] = [[] for _ in range(partition_count)]
    for node_id in collected:
        selections[generator.randrange(partition_count)].append(node_id)
    reports: dict[str, partition_coverage.CoverageManifest] = {}
    job_records: dict[str, partition_coverage.JobRecord] = {}
    for run_attempt in range(1, generator.randint(1, 2) + 1):
        reports[f"cpu-coverage-collect-attempt-{run_attempt}/attempt-1.json"] = (
            build_manifest("reference", collected, run_attempt=run_attempt)
        )
    for partition_id, picked in enumerate(selections):
        run_attempts = generator.randint(1, 2)
        for run_attempt in range(1, run_attempts + 1):
            pytest_attempts = generator.randint(1, 3)
            directory = f"cpu-coverage-{partition_id}-attempt-{run_attempt}"
            for pytest_attempt in range(1, pytest_attempts + 1):
                is_final = (run_attempt, pytest_attempt) == (
                    run_attempts,
                    pytest_attempts,
                )
                reports[f"{directory}/attempt-{pytest_attempt}.json"] = build_manifest(
                    "shard",
                    picked,
                    partition_id,
                    pytest_attempt=pytest_attempt,
                    exit_status=0 if is_final else 1,
                    run_attempt=run_attempt,
                )
            job_records[f"{directory}/job.attempts"] = partition_coverage.JobRecord(
                partition_id=partition_id,
                run_attempt=run_attempt,
                pytest_attempts=pytest_attempts,
                exit_status=0 if run_attempt == run_attempts else 1,
            )
    change = generator.choice(
        [
            "none",
            "identical-report",
            "identical-job-record",
            "unsupported-outcome",
            "no-commit",
            "conflicting-report",
            "conflicting-job-record",
            "out-of-range-job-record",
        ]
    )
    report_path = generator.choice(sorted(reports))
    report = reports[report_path]
    record_path = generator.choice(sorted(job_records))
    record = job_records[record_path]
    expected_error = None
    if change == "identical-report":
        reports[f"copy/{report_path}"] = dict(report)
    elif change == "identical-job-record":
        job_records[f"copy/{record_path}"] = dict(record)
    elif change == "unsupported-outcome":
        report_path = generator.choice(
            sorted(
                path
                for path, manifest in reports.items()
                if manifest["executions_by_node_id"]
            )
        )
        node_id = generator.choice(
            sorted(reports[report_path]["executions_by_node_id"])
        )
        reports[report_path]["executions_by_node_id"][node_id][0] = generator.choice(
            ["unknown", "", "PASSED", None, 1]
        )
        expected_error = f"{manifest_root / report_path}: invalid execution outcomes for 1 test(s): {node_id}."
    elif change == "no-commit":
        report["commit"] = generator.choice(["", None])
        expected_error = (
            f"{manifest_root / report_path}: coverage manifest names no commit."
        )
    elif change == "conflicting-report":
        reports[f"copy/{report_path}"] = {
            **report,
            "exit_status": 2,
            "executions_by_node_id": {},
        }
        owner = (
            "The unpartitioned reference collection"
            if report["role"] == "reference"
            else f"Shard {report['partition_id']}"
        )
        expected_error = f"{owner} left different reports for attempt {report['run_attempt']}.{report['pytest_attempt']}, so its latest report is ambiguous."
    elif change == "conflicting-job-record":
        job_records[f"copy/{record_path}"] = {
            **record,
            "pytest_attempts": record["pytest_attempts"] + 1,
        }
        expected_error = f"Shard {record['partition_id']} left different job records for workflow attempt {record['run_attempt']}, so its last pytest attempt is ambiguous."
    elif change == "out-of-range-job-record":
        foreign_partition_id = generator.choice(
            [-1, partition_count, partition_count + 7]
        )
        job_records["foreign/job.attempts"] = {
            **record,
            "partition_id": foreign_partition_id,
        }
        expected_error = f"A job record names partition {foreign_partition_id}, outside 0 to {partition_count - 1}."
    else:
        pass
    for relative_path, content in [*reports.items(), *job_records.items()]:
        (manifest_root / relative_path).parent.mkdir(parents=True, exist_ok=True)
        (manifest_root / relative_path).write_text(
            json.dumps(content), encoding="utf-8"
        )
    return partition_count, expected_error


def test_partition_coverage_fails_exactly_the_reports_it_cannot_trust(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Retries, partial re-runs and identical copies pass; an unsupported outcome, a missing commit, two different reports or job records of one attempt, or a job record of no shard fails and is named."""
    for seed in range(300):
        partition_count, expected_error = write_integrity_case(
            seed, tmp_path / str(seed)
        )

        returncode = partition_coverage.main(
            ["--partitions", str(partition_count), str(tmp_path / str(seed))]
        )

        errors = [
            line.removeprefix("::error title=CPU partition coverage::")
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("::error ")
        ]
        if expected_error is None:
            assert (returncode, errors) == (0, []), (seed, errors)
        else:
            assert returncode == 1 and expected_error in errors, (seed, errors)


@pytest.mark.parametrize("copies", [2, 3])
def test_repeated_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], copies: int
) -> None:
    """Earlier passes hid a final execution that exited before its call report."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": f"def pytest_collection_finish(session):\n    session.items *= {copies}\n",
            "tests/test_repeat.py": (
                "import pytest\nruns = []\ndef test_repeat():\n"
                "    runs.append(1)\n"
                f"    if len(runs) == {copies}:\n"
                "        pytest.exit('early exit', returncode=0)\n"
            ),
        },
        {"tests/test_repeat.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    output = capsys.readouterr().out
    assert (
        "1 started test(s) reported an outcome: tests/test_repeat.py::test_repeat."
        in output
    )
    assert (
        f"| 0 | 1.1 | 0 | {copies} | {copies - 1} | 0 | 0 | 0 | 0 | 0 | 1 | 0 |"
        in output
    )


@pytest.mark.skipif(
    pytest.version_tuple < (9,), reason="Native pytest subtests require pytest 9"
)
@pytest.mark.parametrize(
    "child", ["assert True", "pytest.skip('skip')", "pytest.xfail('expected')"]
)
def test_parent_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], child: str
) -> None:
    """A subtest report hid an unfinished parent call."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_parent.py": (
                "import pytest\ndef test_example(subtests):\n"
                "    with subtests.test(msg='first'):\n"
                f"        {child}\n"
                "    pytest.exit('early exit', returncode=0)\n"
            )
        },
        {"tests/test_parent.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    assert (
        "1 started test(s) reported an outcome: tests/test_parent.py::test_example."
        in capsys.readouterr().out
    )


@pytest.mark.parametrize("phase", ["setup", "teardown"])
def test_fixture_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], phase: str
) -> None:
    """A passing call hid an interrupted teardown and setup could exit before any report."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "tests/test_fixture.py": (
                "import pytest\n@pytest.fixture\ndef resource():\n"
                + ("    yield\n" if phase == "teardown" else "")
                + "    pytest.exit('early exit', returncode=0)\n"
                "def test_fixture(resource): pass\n"
            )
        },
        {"tests/test_fixture.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    assert (
        "1 started test(s) reported an outcome: tests/test_fixture.py::test_fixture."
        in capsys.readouterr().out
    )


def test_finished_type(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A nonempty string such as false was accepted as a completed session."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {"tests/test_done.py": "def test_done(): pass\n"},
        {"tests/test_done.py": 1.0},
        1,
    )
    assert codes == [0]
    arguments = ["--partitions", "1", str(directory)]
    assert partition_coverage.main(arguments) == 0
    capsys.readouterr()
    for role in ("shard-0", "collect"):
        path = directory / role / "attempt-1.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for value in ("false", "true", 0, 1, None, [], {}):
            path.write_text(
                json.dumps({**original, "finished": value}), encoding="utf-8"
            )
            assert partition_coverage.main(arguments) == 1, value
            assert f"{path}: finished must be a boolean" in capsys.readouterr().out
        unfinished = {**original, "finished": False, "exit_status": None}
        path.write_text(json.dumps(unfinished), encoding="utf-8")
        assert partition_coverage.load_manifests(path.parent) == ([unfinished], [])
        assert partition_coverage.main(arguments) == 1
        assert "finish" in capsys.readouterr().out
        unfinished.pop("finished")
        path.write_text(json.dumps(unfinished), encoding="utf-8")
        assert partition_coverage.main(arguments) == 1
        assert f"{path}: coverage manifest has no finished" in capsys.readouterr().out
        path.write_text(json.dumps(original), encoding="utf-8")


@pytest.mark.parametrize(
    "field", ["run_attempt", "pytest_attempts", "partition_id", "exit_status"]
)
def test_job_integers_reject_booleans(tmp_path: Path, field: str) -> None:
    write_job_record(tmp_path, 0, 1, 0)
    path = tmp_path / "job.attempts"
    record = json.loads(path.read_text(encoding="utf-8"))
    record[field] = bool(record[field])
    path.write_text(json.dumps(record), encoding="utf-8")
    assert partition_coverage.load_job_records(tmp_path) == (
        [],
        [f"{path}: malformed job record."],
    )


@pytest.mark.parametrize(
    ("field", "encoded", "error"),
    [
        ("format_version", "1", "unsupported coverage manifest format"),
        ("format_version", "2.0", "unsupported coverage manifest format"),
        ("run_attempt", "true", "positive integers"),
        ("pytest_attempt", "true", "positive integers"),
        ("partition_id", "false", "partition_id"),
        ("role", '"other"', "role"),
        ("exit_status", "false", "exit_status"),
        ("selected_node_ids", "[[]]", "selected_node_ids"),
        ("executions_by_node_id", '{"case":[]}', "invalid execution outcomes"),
        ("executions_by_node_id", '{"case":"passed"}', "invalid execution outcomes"),
        (
            "execution_count_by_node_id",
            '{"case":1}',
            "unexpected coverage manifest fields",
        ),
    ],
)
def test_invalid_stale_artifact(
    tmp_path: Path, field: str, encoded: str, error: str
) -> None:
    """A malformed early retry must not compare equal to a valid attempt."""
    shard = build_manifest("shard", ["case"], 0)
    path = tmp_path / "early.json"
    path.write_text(json.dumps({**shard, field: json.loads(encoded)}), encoding="utf-8")
    (tmp_path / "final.json").write_text(
        json.dumps({**shard, "pytest_attempt": 2}), encoding="utf-8"
    )
    (tmp_path / "reference.json").write_text(
        json.dumps(build_manifest("reference", ["case"])), encoding="utf-8"
    )
    write_job_record(tmp_path, 0, 2, 0)
    assert partition_coverage.main(["--partitions", "1", str(tmp_path)]) == 1
    assert error in partition_coverage.load_manifests(tmp_path)[1][0]


def test_conflicting_json_fields(tmp_path: Path) -> None:
    """A second occurrence of the same key must not erase a failed execution."""
    path = tmp_path / "report.json"
    manifest = json.dumps(build_manifest("shard", ["case"], 0))
    path.write_text(
        manifest.replace(
            '"case": ["passed"]', '"case": ["failed"], "case": ["passed"]'
        ),
        encoding="utf-8",
    )
    assert (
        "duplicate JSON field 'case'"
        in partition_coverage.load_manifests(tmp_path)[1][0]
    )


@pytest.mark.skipif(
    pytest.version_tuple < (9,), reason="Native pytest subtests require pytest 9"
)
def test_delayed_subtest_without_parent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Even outside the parent hook a child cannot supply the missing parent report."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "import pytest\nfrom _pytest.runner import call_and_report\n"
                "@pytest.hookimpl(tryfirst=True)\n"
                "def pytest_runtest_protocol(item, nextitem):\n"
                "    call_and_report(item, 'setup')\n"
                "    try:\n        item.runtest()\n"
                "    finally:\n        call_and_report(item, 'teardown', nextitem=nextitem)\n"
                "    return True\n"
            ),
            "tests/test_child.py": (
                "import pytest\ndef test_child(subtests):\n"
                "    with subtests.test(): pass\n"
                "    pytest.exit('exit', returncode=0)\n"
            ),
        },
        {"tests/test_child.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    assert (
        "reported an outcome: tests/test_child.py::test_child"
        in capsys.readouterr().out
    )


@pytest.mark.skipif(
    pytest.version_tuple < (9,), reason="Native pytest subtests require pytest 9"
)
def test_subtests_across_phases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Failures in fixtures and multiple child failures survive a passing parent."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "def pytest_sessionstart(session): session.config.option.maxfail = 0\n"
                "def pytest_sessionfinish(session): session.exitstatus = 0\n"
            ),
            "tests/test_children.py": (
                "import pytest\n@pytest.fixture\ndef resource(request, subtests):\n"
                "    with subtests.test(): assert request.node.name != 'test_setup'\n"
                "    yield\n"
                "    with subtests.test(): assert request.node.name != 'test_teardown'\n"
                "def test_setup(resource): pass\n"
                "def test_teardown(resource): pass\n"
                "def test_call(subtests):\n"
                "    for value in (1, 0, 0, 1):\n"
                "        with subtests.test(value=value): assert value\n"
                "def test_pass(resource, subtests):\n"
                "    with subtests.test(): pytest.skip('skip')\n"
                "    with subtests.test(): pytest.xfail('expected')\n"
            ),
        },
        {"tests/test_children.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    output = capsys.readouterr().out
    assert "3 test(s) failed" in output
    assert "| 0 | 1.1 | 0 | 4 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |" in output


def test_repeated_executions_preserve_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A subsequent pass cannot overwrite a failure or setup error for the same ID."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "import pytest\nruns = []\n"
                "def pytest_collection_finish(session): session.items *= 3\n"
                "@pytest.hookimpl(tryfirst=True)\ndef pytest_runtest_setup(item):\n"
                "    runs.append(1)\n    assert len(runs) != 1\n"
                "def pytest_sessionstart(session): session.config.option.maxfail = 0\n"
                "def pytest_sessionfinish(session): session.exitstatus = 0\n"
            ),
            "tests/test_repeat.py": (
                "calls = []\ndef test_repeat():\n"
                "    calls.append(1)\n    assert len(calls) != 1\n"
            ),
        },
        {"tests/test_repeat.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    output = capsys.readouterr().out
    assert (
        "2 test(s) failed: tests/test_repeat.py::test_repeat, tests/test_repeat.py::test_repeat."
        in output
    )
    assert "| 0 | 1.1 | 0 | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |" in output


@pytest.mark.skipif(
    pytest.version_tuple < (9,), reason="Native pytest subtests require pytest 9"
)
def test_seeded_subtest_outcomes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each parent contributes one result regardless of the number or order of child reports."""
    generator = random.Random(5085)
    cases = [
        generator.choices(["pass", "skip", "xfail", "fail"], k=generator.randint(1, 6))
        for _ in range(32)
    ]
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "def pytest_sessionstart(session): session.config.option.maxfail = 0\n"
                "def pytest_sessionfinish(session): session.exitstatus = 0\n"
            ),
            "tests/test_mixed.py": (
                f"import pytest\n@pytest.mark.parametrize('children', {cases!r})\n"
                "def test_mixed(children, subtests):\n"
                "    for child in children:\n"
                "        with subtests.test(child=child):\n"
                "            if child == 'skip': pytest.skip('skip')\n"
                "            if child == 'xfail': pytest.xfail('expected')\n"
                "            assert child != 'fail'\n"
            ),
        },
        {"tests/test_mixed.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    output = capsys.readouterr().out
    failures = sum("fail" in children for children in cases)
    assert (
        f"| 0 | 1.1 | 0 | {len(cases)} | {len(cases) - failures} | {failures} | 0 | 0 | 0 | 0 | 0 | 0 |"
        in output
    )


@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_quiet_extra_phase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], phase: str
) -> None:
    """An extra phase can exit before it logs a report, leaving an earlier pass visible."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "import pytest\nfrom _pytest.runner import call_and_report, runtestprotocol\n"
                "runs = []\n@pytest.hookimpl(hookwrapper=True)\n"
                f"def pytest_runtest_{phase}(item):\n"
                "    runs.append(1)\n    if len(runs) == 2: pytest.exit('stop', returncode=0)\n"
                "    yield\n"
                "@pytest.hookimpl(tryfirst=True)\n"
                "def pytest_runtest_protocol(item, nextitem):\n"
                "    runtestprotocol(item, nextitem=None)\n"
                f"    call_and_report(item, '{phase}', log=False)\n"
                "    return True\n"
            ),
            "tests/test_extra.py": "def test_extra(): pass\n",
        },
        {"tests/test_extra.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    assert "1 extra run(s): tests/test_extra.py::test_extra" in capsys.readouterr().out


def test_replayed_pass_cannot_complete_interrupted_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A runner that catches pytest.exit can accidentally replay an earlier pass."""
    codes, directory = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": (
                "import pytest\nfrom _pytest.runner import call_and_report\n"
                "def pytest_collection_finish(session): session.items *= 2\n"
                "reports = []\n@pytest.hookimpl(tryfirst=True)\n"
                "def pytest_runtest_protocol(item, nextitem):\n"
                "    call_and_report(item, 'setup')\n"
                "    try:\n        reports.append(call_and_report(item, 'call'))\n"
                "    except pytest.exit.Exception:\n"
                "        item.ihook.pytest_runtest_logreport(report=reports[-1])\n"
                "    call_and_report(item, 'teardown', nextitem=nextitem)\n"
                "    return True\n"
            ),
            "tests/test_replay.py": (
                "import pytest\nruns = []\ndef test_replay():\n"
                "    runs.append(1)\n    if len(runs) == 2: pytest.exit('stop', returncode=0)\n"
            ),
        },
        {"tests/test_replay.py": 1.0},
        1,
    )
    assert codes == [0]
    assert partition_coverage.main(["--partitions", "1", str(directory)]) == 1
    assert (
        "1 started test(s) reported an outcome: tests/test_replay.py::test_replay"
        in capsys.readouterr().out
    )
