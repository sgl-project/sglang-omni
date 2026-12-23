# SPDX-License-Identifier: Apache-2.0
"""Contracts for the check that the CPU shards run every collected test exactly once."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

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
    workspace: Path, arguments: Sequence[str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", *arguments, "-p", "no:cacheprovider"],
        cwd=workspace,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(workspace / "stubs"), str(REPO_ROOT)]),
        },
        capture_output=True,
        text=True,
        check=False,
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
    return shard_returncodes, manifest_root


@pytest.mark.parametrize(
    "conftest_source",
    [
        "import pytest\n@pytest.hookimpl(trylast=True)\ndef pytest_collection_modifyitems(config, items):\n    config.hook.pytest_deselected(items=items[1::2])\n    items[:] = items[::2]\n",
        "import pytest\n@pytest.hookimpl(wrapper=True)\ndef pytest_collection_modifyitems(config, items):\n    yield\n    config.hook.pytest_deselected(items=items[1::2])\n    items[:] = items[::2]\n",
        "def pytest_collection_finish(session):\n    session.items[:] = session.items[::2]\n",
    ],
    ids=["trylast-hook", "hook-wrapper", "collection-finish"],
)
def test_partition_coverage_fails_when_a_hook_selects_after_the_partition(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], conftest_source: str
) -> None:
    """main's plugin partitions before these hooks select by position, so both shards pass with test_c missing."""
    shard_returncodes, manifest_root = run_shards_and_reference(
        tmp_path,
        {
            "conftest.py": conftest_source,
            "tests/test_a.py": "def test_a():\n    pass\n",
            "tests/test_b.py": "def test_b():\n    pass\ndef test_c():\n    assert False\n",
        },
        {"tests/test_a.py": 1.0, "tests/test_b.py": 2.0},
    )

    assert shard_returncodes == [0, 0]
    assert partition_coverage.main(["--partitions", "2", str(manifest_root)]) == 1
    output = capsys.readouterr().out
    assert "missing test(s): tests/test_b.py::test_c." in output


def test_partition_coverage_accepts_exact_shards_with_every_outcome(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Parametrized cases, a module that skips itself, skip, xfail and a failing shard are each accounted for once."""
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
    assert partition_coverage.main(["--partitions", "3", str(manifest_root)]) == 0
    assert (
        "Unpartitioned collection selects 7 tests; the shards select 7."
        in capsys.readouterr().out
    )


def build_manifest(
    role: partition_coverage.ManifestRole,
    selected_node_ids: Sequence[str],
    partition_id: int | None = None,
    pytest_attempt: int = 1,
    finished: bool = True,
    exit_status: int = 0,
    commit: str = "abc",
) -> partition_coverage.CoverageManifest:
    """Build a manifest whose selected tests all passed when it exited 0."""
    return partition_coverage.CoverageManifest(
        format_version=partition_coverage.MANIFEST_FORMAT_VERSION,
        role=role,
        partition_id=partition_id,
        commit=commit,
        run_attempt=1,
        pytest_attempt=pytest_attempt,
        finished=finished,
        exit_status=exit_status,
        selected_node_ids=list(selected_node_ids),
        outcome_by_node_id=(
            {node_id: "passed" for node_id in selected_node_ids}
            if exit_status == 0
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
                {**build_manifest("shard", ["u.py::c"], 1), "outcome_by_node_id": {}},
            ],
            "Shard 1 exited 0 without running 1 selected test(s): u.py::c.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1, exit_status=1),
                build_manifest("shard", [], 1, pytest_attempt=2),
            ],
            "Shard 1 selected different tests on different pytest attempts.",
        ),
        (
            [
                build_manifest("shard", ["t.py::a", "t.py::b"], 0),
                build_manifest("shard", ["u.py::c"], 1, commit="def"),
            ],
            "Reports come from different commits: ['abc', 'def'].",
        ),
    ],
    ids=[
        "duplicated",
        "unexpected",
        "missing-shard",
        "unfinished-shard",
        "unrun-tests",
        "attempts-disagree",
        "commit-mismatch",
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
