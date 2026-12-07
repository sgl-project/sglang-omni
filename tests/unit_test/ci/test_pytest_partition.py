# SPDX-License-Identifier: Apache-2.0
"""Contracts for pre-collection test file partitioning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PARTITION_EXIT_NO_TESTS_COLLECTED = 5
INVALID_USAGE_EXIT_CODE = 4


@dataclass(frozen=True, kw_only=True)
class SubprocessPytestResult:
    """Captured result from executing pytest in a subprocess."""

    returncode: int
    stdout: str
    stderr: str
    executed_cases: list[tuple[str, str]]


def write_ci_register_stub(stub_root: Path) -> Path:
    """Create a deterministic LPT auto_partition stub matching upstream sglang."""
    ci_directory = stub_root / "sglang" / "test" / "ci"
    ci_directory.mkdir(parents=True, exist_ok=True)
    (stub_root / "sglang" / "__init__.py").write_text("", encoding="utf-8")
    (stub_root / "sglang" / "test" / "__init__.py").write_text("", encoding="utf-8")
    (ci_directory / "__init__.py").write_text("", encoding="utf-8")
    (ci_directory / "ci_register.py").write_text(
        "\n".join(
            [
                "from dataclasses import dataclass",
                "from enum import Enum",
                "",
                "class HWBackend(Enum):",
                "    CPU = 'cpu'",
                "",
                "@dataclass",
                "class CIRegistry:",
                "    backend: HWBackend",
                "    filename: str",
                "    est_time: float",
                "",
                "def auto_partition(files, partition_id, partition_size):",
                "    if not files or partition_size <= 0:",
                "        return []",
                "    ordered = sorted(files, key=lambda item: (-item.est_time, item.filename))",
                "    partitions = [[] for _ in range(partition_size)]",
                "    loads = [0.0] * partition_size",
                "    for item in ordered:",
                "        bucket = min(range(partition_size), key=loads.__getitem__)",
                "        partitions[bucket].append(item)",
                "        loads[bucket] += item.est_time",
                "    if 0 <= partition_id < partition_size:",
                "        return partitions[partition_id]",
                "    return []",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return stub_root


def write_synthetic_pyproject(workspace: Path) -> None:
    """Create a minimal pyproject.toml so pytest resolves rootpath predictably."""
    (workspace / "pyproject.toml").write_text(
        "\n".join(
            [
                "[tool.pytest.ini_options]",
                "markers = [",
                '    "accelerator: requires accelerator hardware",',
                '    "benchmark: benchmark test",',
                "]",
                "",
            ]
        ),
        encoding="utf-8",
    )


def parse_junit_cases(junit_path: Path) -> list[tuple[str, str]]:
    """Return executed testcase (classname, name) pairs from a JUnit XML file."""
    if not junit_path.exists():
        return []
    else:
        pass
    root = element_tree.parse(junit_path).getroot()
    return [
        (case.attrib.get("classname", ""), case.attrib.get("name", ""))
        for case in root.iter("testcase")
    ]


def run_pytest_subprocess(
    workspace: Path,
    stub_root: Path,
    pytest_arguments: list[str],
    junit_path: Path,
    working_directory: Path | None = None,
) -> SubprocessPytestResult:
    """Run real pytest in a subprocess with stubbed ci_register on PYTHONPATH."""
    environment = dict(os.environ)
    pythonpath_entries = [str(stub_root), str(REPO_ROOT)]
    existing_pythonpath = environment.get("PYTHONPATH", "")
    if existing_pythonpath:
        pythonpath_entries.append(existing_pythonpath)
    else:
        pass
    environment["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    command = [
        sys.executable,
        "-m",
        "pytest",
        *pytest_arguments,
        f"--junitxml={junit_path}",
    ]
    completed = subprocess.run(
        command,
        cwd=working_directory if working_directory is not None else workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return SubprocessPytestResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        executed_cases=parse_junit_cases(junit_path),
    )


def test_pytest_partition_skips_unselected_files_and_conftests_before_import(
    tmp_path: Path,
) -> None:
    """Prove unselected sibling files and directories never import during collection."""
    selected_weight = 10.0
    unselected_weight = 5.0
    partition_size = 2
    partition_id = 0

    workspace = tmp_path / "repo"
    mixed_dir = workspace / "tests" / "mixed_dir"
    blocked_dir = workspace / "tests" / "blocked_dir"
    mixed_dir.mkdir(parents=True)
    blocked_dir.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (mixed_dir / "test_keep.py").write_text(
        "def test_selected_case() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    (mixed_dir / "test_skip.py").write_text(
        "\n".join(
            [
                'raise RuntimeError("unselected sibling test file must not import")',
                "",
                "def test_unselected_sibling() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (blocked_dir / "conftest.py").write_text(
        'raise RuntimeError("unselected directory conftest must not import")\n',
        encoding="utf-8",
    )
    (blocked_dir / "test_gamma.py").write_text(
        "def test_blocked_directory_case() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "tests/mixed_dir/test_keep.py": selected_weight,
                "tests/mixed_dir/test_skip.py": unselected_weight,
                "tests/blocked_dir/test_gamma.py": unselected_weight,
            }
        ),
        encoding="utf-8",
    )

    result = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=[
            "tests/",
            "-v",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            str(partition_id),
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "partition0.xml",
    )

    assert result.returncode == 0, f"pytest failed:\n{result.stdout}\n{result.stderr}"
    assert result.executed_cases == [
        ("tests.mixed_dir.test_keep", "test_selected_case")
    ]
    assert "must not import" not in result.stdout
    assert "must not import" not in result.stderr


def test_pytest_partition_matches_unpartitioned_baseline_across_shards(
    tmp_path: Path,
) -> None:
    """Partitioned shards run the exact CPU testcase set with zero duplicates or gaps."""
    partition_size = 4
    marker_expression = "not benchmark and not accelerator"

    workspace = tmp_path / "repo"
    alpha_dir = workspace / "tests" / "unit_test" / "alpha"
    beta_nested_dir = workspace / "tests" / "unit_test" / "beta" / "nested"
    mixed_dir = workspace / "tests" / "unit_test" / "mixed"
    model_dir = workspace / "tests" / "test_model"
    ignored_dir = workspace / "tests" / ".hidden_cache"
    build_dir = workspace / "tests" / "build"
    for directory in (
        alpha_dir,
        beta_nested_dir,
        mixed_dir,
        model_dir,
        ignored_dir,
        build_dir,
    ):
        directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (alpha_dir / "helper_module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (alpha_dir / "test_one.py").write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "@pytest.mark.parametrize('value', [1, 2])",
                "def test_alpha_one(value: int) -> None:",
                "    assert value > 0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (alpha_dir / "test_two.py").write_text(
        "\n".join(
            [
                "class TestAlphaGroup:",
                "    def test_alpha_two(self) -> None:",
                "        assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (beta_nested_dir / "test_three.py").write_text(
        "def test_nested_case() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    (mixed_dir / "test_mixed.py").write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "def test_mixed_cpu() -> None:",
                "    assert True",
                "",
                "@pytest.mark.accelerator",
                "def test_mixed_accelerator() -> None:",
                "    assert True",
                "",
                "@pytest.mark.benchmark",
                "def test_mixed_benchmark() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (model_dir / "test_gpu_only.py").write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "pytestmark = pytest.mark.accelerator",
                "",
                "def test_gpu_case() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (ignored_dir / "test_hidden.py").write_text(
        "def test_must_ignore_hidden() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    (build_dir / "test_build.py").write_text(
        "def test_must_ignore_build() -> None:\n    assert True\n",
        encoding="utf-8",
    )

    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "tests/unit_test/alpha/test_one.py": 12.0,
                "tests/unit_test/alpha/test_two.py": 9.0,
                "tests/unit_test/beta/nested/test_three.py": 8.0,
            }
        ),
        encoding="utf-8",
    )

    baseline = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=["tests/", "-m", marker_expression],
        junit_path=tmp_path / "baseline.xml",
    )
    assert baseline.returncode == 0
    shard_cases: list[tuple[str, str]] = []
    for partition_id in range(partition_size):
        shard = run_pytest_subprocess(
            workspace=workspace,
            stub_root=stub_root,
            pytest_arguments=[
                "tests/",
                "-m",
                marker_expression,
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                str(partition_id),
                "--auto-partition-size",
                str(partition_size),
                "--partition-model-file",
                str(durations_file),
            ],
            junit_path=tmp_path / f"shard_{partition_id}.xml",
        )
        assert shard.returncode in (
            0,
            PARTITION_EXIT_NO_TESTS_COLLECTED,
        ), f"shard {partition_id} failed:\n{shard.stdout}\n{shard.stderr}"
        shard_cases.extend(shard.executed_cases)

    assert len(shard_cases) == len(
        set(shard_cases)
    ), "duplicate testcase executed across partitions"
    assert set(shard_cases) == set(
        baseline.executed_cases
    ), "partitioned execution diverged from unpartitioned baseline"


def test_pytest_partition_empty_shard_exits_without_importing_files(
    tmp_path: Path,
) -> None:
    """An empty partition exits with code 5 and avoids importing unselected files."""
    partition_size = 2
    empty_partition_id = 1

    workspace = tmp_path / "repo"
    tests_dir = workspace / "tests"
    tests_dir.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    import_marker = tmp_path / "imported.txt"
    (tests_dir / "test_only.py").write_text(
        "\n".join(
            [
                "from pathlib import Path",
                f'Path({str(import_marker)!r}).write_text("imported", encoding="utf-8")',
                "",
                "def test_single() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text("{}", encoding="utf-8")

    result = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=[
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            str(empty_partition_id),
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "empty_shard.xml",
    )

    assert result.returncode == PARTITION_EXIT_NO_TESTS_COLLECTED
    assert (
        not import_marker.exists()
    ), "empty shard should skip collecting and importing files assigned elsewhere"


def test_pytest_partition_preserves_explicit_nodeid_and_subdir_targets(
    tmp_path: Path,
) -> None:
    """Explicit nodeids and subdirectory working directories resolve against rootpath."""
    partition_size = 2

    workspace = tmp_path / "repo"
    sub_dir = workspace / "tests" / "sub"
    sub_dir.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (sub_dir / "test_first.py").write_text(
        "\n".join(
            [
                "def test_keep_node() -> None:",
                "    assert True",
                "",
                "def test_unrequested_node() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (sub_dir / "test_second.py").write_text(
        "def test_second_case() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "tests/sub/test_first.py": 10.0,
                "tests/sub/test_second.py": 5.0,
            }
        ),
        encoding="utf-8",
    )

    shard_zero = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        working_directory=sub_dir,
        pytest_arguments=[
            "test_first.py::test_keep_node",
            "test_second.py",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "0",
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "explicit_shard0.xml",
    )
    shard_one = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        working_directory=sub_dir,
        pytest_arguments=[
            "test_first.py::test_keep_node",
            "test_second.py",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "1",
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "explicit_shard1.xml",
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert shard_zero.executed_cases == [("tests.sub.test_first", "test_keep_node")]
    assert shard_one.executed_cases == [("tests.sub.test_second", "test_second_case")]


@pytest.mark.parametrize(
    ("partition_id", "partition_size", "expected_message"),
    [
        (-1, 2, "--auto-partition-id must be in range"),
        (2, 2, "--auto-partition-id must be in range"),
        (0, 0, "--auto-partition-size must be positive"),
    ],
)
def test_pytest_partition_rejects_invalid_partition_bounds(
    tmp_path: Path,
    partition_id: int,
    partition_size: int,
    expected_message: str,
) -> None:
    """Out-of-range partition arguments fail immediately during configuration."""
    workspace = tmp_path / "repo"
    (workspace / "tests").mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")
    durations_file = workspace / "durations.json"
    durations_file.write_text("{}", encoding="utf-8")

    result = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=[
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            str(partition_id),
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "invalid.xml",
    )

    assert result.returncode == INVALID_USAGE_EXIT_CODE
    assert expected_message in result.stderr


def test_pytest_partition_surfaces_failure_in_assigned_shard_only(
    tmp_path: Path,
) -> None:
    """Uncached and cached failing tests fail in exactly their one owning shard."""
    partition_size = 4
    passing_exit_codes = (0, PARTITION_EXIT_NO_TESTS_COLLECTED)

    workspace = tmp_path / "repo"
    healthy_dir = workspace / "tests" / "unit_test" / "healthy"
    cached_fail_dir = workspace / "tests" / "unit_test" / "cached_fail"
    new_feature_dir = workspace / "tests" / "unit_test" / "new_feature"
    for directory in (healthy_dir, cached_fail_dir, new_feature_dir):
        directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (healthy_dir / "test_pass_one.py").write_text(
        "def test_pass_one() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    (healthy_dir / "test_pass_two.py").write_text(
        "def test_pass_two() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    (cached_fail_dir / "test_cached_regression.py").write_text(
        "\n".join(
            [
                "def test_cached_regression() -> None:",
                '    assert False, "cached regression must fail"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    (new_feature_dir / "test_uncached_regression.py").write_text(
        "\n".join(
            [
                "def test_uncached_regression() -> None:",
                '    assert False, "uncached regression must fail"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "tests/unit_test/healthy/test_pass_one.py": 12.0,
                "tests/unit_test/healthy/test_pass_two.py": 11.0,
                "tests/unit_test/cached_fail/test_cached_regression.py": 10.0,
            }
        ),
        encoding="utf-8",
    )

    cached_failure_shards: list[int] = []
    uncached_failure_shards: list[int] = []
    for partition_id in range(partition_size):
        shard = run_pytest_subprocess(
            workspace=workspace,
            stub_root=stub_root,
            pytest_arguments=[
                "tests/",
                "-p",
                "scripts.ci.utils.pytest_partition",
                "--auto-partition-id",
                str(partition_id),
                "--auto-partition-size",
                str(partition_size),
                "--partition-model-file",
                str(durations_file),
            ],
            junit_path=tmp_path / f"neg_shard_{partition_id}.xml",
        )
        if (
            "tests.unit_test.cached_fail.test_cached_regression",
            "test_cached_regression",
        ) in shard.executed_cases:
            assert shard.returncode == 1
            assert "cached regression must fail" in shard.stdout
            cached_failure_shards.append(partition_id)
        elif (
            "tests.unit_test.new_feature.test_uncached_regression",
            "test_uncached_regression",
        ) in shard.executed_cases:
            assert shard.returncode == 1
            assert "uncached regression must fail" in shard.stdout
            uncached_failure_shards.append(partition_id)
        else:
            assert shard.returncode in passing_exit_codes

    assert len(cached_failure_shards) == 1
    assert len(uncached_failure_shards) == 1


def test_pytest_partition_surfaces_import_error_in_assigned_shard(
    tmp_path: Path,
) -> None:
    """Import errors fail only the shard assigned that file while other shards pass."""
    partition_size = 2
    collection_error_exit_code = 2

    workspace = tmp_path / "repo"
    tests_dir = workspace / "tests"
    tests_dir.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (tests_dir / "test_broken_selected.py").write_text(
        "\n".join(
            [
                'raise RuntimeError("selected module import failure")',
                "",
                "def test_unreachable() -> None:",
                "    assert True",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tests_dir / "test_healthy.py").write_text(
        "def test_healthy_case() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "tests/test_broken_selected.py": 10.0,
                "tests/test_healthy.py": 5.0,
            }
        ),
        encoding="utf-8",
    )

    shard_zero = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=[
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "0",
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "import_err_shard0.xml",
    )
    shard_one = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        pytest_arguments=[
            "tests/",
            "-p",
            "scripts.ci.utils.pytest_partition",
            "--auto-partition-id",
            "1",
            "--auto-partition-size",
            str(partition_size),
            "--partition-model-file",
            str(durations_file),
        ],
        junit_path=tmp_path / "import_err_shard1.xml",
    )

    assert shard_zero.returncode == collection_error_exit_code
    assert "selected module import failure" in shard_zero.stdout
    assert shard_one.returncode == 0
    assert shard_one.executed_cases == [("tests.test_healthy", "test_healthy_case")]
