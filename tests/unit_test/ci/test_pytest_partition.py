# SPDX-License-Identifier: Apache-2.0
"""Contracts for pre-collection test file partitioning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree
from collections import Counter
from collections.abc import Mapping, Sequence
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


def write_synthetic_pyproject(
    workspace: Path, extra_markers: Sequence[str] = ()
) -> None:
    """Create a minimal pyproject.toml so pytest resolves rootpath predictably."""
    markers = [
        '    "accelerator: requires accelerator hardware",',
        '    "benchmark: benchmark test",',
        *(f'    "{marker}",' for marker in extra_markers),
    ]
    (workspace / "pyproject.toml").write_text(
        "\n".join(
            [
                "[tool.pytest.ini_options]",
                "markers = [",
                *markers,
                "]",
                "",
            ]
        ),
        encoding="utf-8",
    )


def build_partition_arguments(
    target: str,
    partition_id: int,
    partition_size: int,
    durations_file: Path,
    allow_empty_partition: bool = False,
    plugin_name: str = "scripts.ci.utils.pytest_partition",
    extra_arguments: Sequence[str] = (),
) -> list[str]:
    """Assemble CLI flags for running partitioned pytest in a subprocess."""
    arguments = [
        target,
        *extra_arguments,
        "-p",
        plugin_name,
        "--auto-partition-id",
        str(partition_id),
        "--auto-partition-size",
        str(partition_size),
        "--partition-model-file",
        str(durations_file),
    ]
    if allow_empty_partition:
        arguments.append("--allow-empty-partition")
    else:
        pass
    return arguments


def setup_workspace(
    root: Path,
    files: dict[str, str],
    durations: dict[str, float] | None = None,
    extra_markers: Sequence[str] = (),
) -> tuple[Path, Path, Path]:
    """Create a synthetic pytest workspace with stubbed ci_register and durations."""
    workspace = root / "workspace"
    (workspace / "tests").mkdir(parents=True, exist_ok=True)
    write_synthetic_pyproject(workspace, extra_markers=extra_markers)
    stub_root = write_ci_register_stub(root / "stubs")
    for relative_path, content in files.items():
        target = workspace / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    durations_file = workspace / "durations.json"
    durations_file.write_text(json.dumps(durations or {}), encoding="utf-8")
    return workspace, stub_root, durations_file


def run_partition_shards(
    workspace: Path,
    stub_root: Path,
    durations_file: Path,
    partition_size: int,
    tmp_path: Path,
    label: str,
    allow_empty_partition: bool = False,
    plugin_name: str = "scripts.ci.utils.pytest_partition",
    extra_arguments: Sequence[str] = (),
    extra_pythonpath: Sequence[Path] = (),
    include_repo_root: bool = True,
    target: str = "tests/",
) -> list[SubprocessPytestResult]:
    """Execute all partition shards in subprocesses and capture results."""
    return [
        run_pytest_subprocess(
            workspace,
            stub_root,
            build_partition_arguments(
                target,
                partition_id,
                partition_size,
                durations_file,
                allow_empty_partition,
                plugin_name,
                extra_arguments,
            ),
            tmp_path / f"{label}_shard{partition_id}.xml",
            extra_pythonpath=extra_pythonpath,
            include_repo_root=include_repo_root,
        )
        for partition_id in range(partition_size)
    ]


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
    extra_pythonpath: Sequence[Path] = (),
    include_repo_root: bool = True,
    extra_environment: Mapping[str, str] | None = None,
) -> SubprocessPytestResult:
    """Run real pytest in a subprocess with stubbed ci_register on PYTHONPATH."""
    environment = dict(os.environ)
    if extra_environment is not None:
        environment.update(extra_environment)
    else:
        pass
    pythonpath_entries = [str(stub_root), *(str(path) for path in extra_pythonpath)]
    if include_repo_root:
        pythonpath_entries.append(str(REPO_ROOT))
    else:
        pass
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


def assert_shard_parity(
    shards: Sequence[SubprocessPytestResult], baseline: SubprocessPytestResult
) -> None:
    """Verify all shards exit zero and partition the baseline cases exactly."""
    assert baseline.returncode == 0
    assert all(shard.returncode == 0 for shard in shards)
    assert Counter(
        case for shard in shards for case in shard.executed_cases
    ) == Counter(baseline.executed_cases)


def test_pytest_partition_skips_unselected_files_but_loads_every_conftest(
    tmp_path: Path,
) -> None:
    """Unselected test files never import, while conftests beside them still load."""
    selected_weight = 10.0
    unselected_weight = 5.0
    partition_size = 2
    partition_id = 0

    workspace = tmp_path / "repo"
    mixed_directory = workspace / "tests" / "mixed_dir"
    blocked_directory = workspace / "tests" / "blocked_dir"
    mixed_directory.mkdir(parents=True)
    blocked_directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    model_conftest = workspace / "tests" / "test_model" / "conftest.py"
    model_conftest.parent.mkdir()
    model_conftest.write_text(
        "PYTEST_PARTITION_ITEM_LOCAL = True\n"
        "def pytest_collection_modifyitems(items):\n"
        "    items[:] = [item for item in items if item.name != 'test_filtered']\n",
        encoding="utf-8",
    )
    (mixed_directory / "test_keep.py").write_text(
        "def test_selected_case() -> None: assert True\n"
        "def test_filtered() -> None: assert False\n",
        encoding="utf-8",
    )
    (mixed_directory / "test_skip.py").write_text(
        'raise RuntimeError("unselected sibling test file must not import")\n'
        "def test_unselected_sibling() -> None: assert True\n",
        encoding="utf-8",
    )
    conftest_marker = tmp_path / "conftest_loaded.txt"
    (blocked_directory / "conftest.py").write_text(
        f"from pathlib import Path\nPath({str(conftest_marker)!r}).write_text('loaded')\n",
        encoding="utf-8",
    )
    (blocked_directory / "test_gamma.py").write_text(
        'raise RuntimeError("unselected directory test file must not import")\n'
        "def test_blocked_directory_case() -> None: assert True\n",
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
        pytest_arguments=build_partition_arguments(
            "tests/",
            partition_id,
            partition_size,
            durations_file,
            extra_arguments=["-v"],
        ),
        junit_path=tmp_path / "partition0.xml",
    )

    assert result.returncode == 0, f"pytest failed:\n{result.stdout}\n{result.stderr}"
    assert result.executed_cases == [
        ("tests.mixed_dir.test_keep", "test_selected_case")
    ]
    assert "must not import" not in result.stdout
    assert "must not import" not in result.stderr
    assert conftest_marker.exists()


def test_pytest_partition_matches_unpartitioned_baseline_across_shards(
    tmp_path: Path,
) -> None:
    """Partitioned shards run the exact CPU testcase set with zero duplicates or gaps."""
    partition_size = 4
    marker_expression = "not benchmark and not accelerator"

    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/unit_test/alpha/helper_module.py": "VALUE = 1\n",
            "tests/unit_test/alpha/test_one.py": (
                "import pytest\n\n@pytest.mark.parametrize('value', [1, 2])\n"
                "def test_alpha_one(value: int) -> None:\n    assert value > 0\n"
            ),
            "tests/unit_test/alpha/test_two.py": (
                "class TestAlphaGroup:\n    def test_alpha_two(self) -> None:\n        assert True\n"
            ),
            "tests/unit_test/beta/nested/test_three.py": "def test_nested_case() -> None:\n    assert True\n",
            "tests/unit_test/mixed/test_mixed.py": (
                "import pytest\n\ndef test_mixed_cpu() -> None:\n    assert True\n\n"
                "@pytest.mark.accelerator\ndef test_mixed_accelerator() -> None:\n    assert True\n\n"
                "@pytest.mark.benchmark\ndef test_mixed_benchmark() -> None:\n    assert True\n"
            ),
            "tests/test_model/test_gpu_only.py": (
                "import pytest\n\npytestmark = pytest.mark.accelerator\n\n"
                "def test_gpu_case() -> None:\n    assert True\n"
            ),
            "tests/.hidden_cache/test_hidden.py": "def test_must_ignore_hidden() -> None:\n    assert True\n",
            "tests/build/test_build.py": "def test_must_ignore_build() -> None:\n    assert True\n",
        },
        {
            "tests/unit_test/alpha/test_one.py": 12.0,
            "tests/unit_test/alpha/test_two.py": 9.0,
            "tests/unit_test/beta/nested/test_three.py": 8.0,
        },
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
            pytest_arguments=build_partition_arguments(
                "tests/",
                partition_id,
                partition_size,
                durations_file,
                extra_arguments=["-m", marker_expression],
            ),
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
    tests_directory = workspace / "tests"
    tests_directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    import_marker = tmp_path / "imported.txt"
    (tests_directory / "test_only.py").write_text(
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
        pytest_arguments=build_partition_arguments(
            "tests/", empty_partition_id, partition_size, durations_file
        ),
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
    sub_directory = workspace / "tests" / "sub"
    sub_directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (sub_directory / "test_first.py").write_text(
        "def test_keep_node() -> None: assert True\n"
        "def test_unrequested_node() -> None: assert True\n",
        encoding="utf-8",
    )
    (sub_directory / "test_second.py").write_text(
        "def test_second_case() -> None: assert True\n", encoding="utf-8"
    )
    durations_file = workspace / "durations.json"
    durations_file.write_text(
        json.dumps({"tests/sub/test_first.py": 10.0, "tests/sub/test_second.py": 5.0}),
        encoding="utf-8",
    )

    shard_zero = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        working_directory=sub_directory,
        pytest_arguments=build_partition_arguments(
            "test_first.py::test_keep_node",
            0,
            partition_size,
            durations_file,
            extra_arguments=["test_second.py"],
        ),
        junit_path=tmp_path / "explicit_shard0.xml",
    )
    shard_one = run_pytest_subprocess(
        workspace=workspace,
        stub_root=stub_root,
        working_directory=sub_directory,
        pytest_arguments=build_partition_arguments(
            "test_first.py::test_keep_node",
            1,
            partition_size,
            durations_file,
            extra_arguments=["test_second.py"],
        ),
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
        pytest_arguments=build_partition_arguments(
            "tests/", partition_id, partition_size, durations_file
        ),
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
    healthy_directory = workspace / "tests" / "unit_test" / "healthy"
    cached_fail_directory = workspace / "tests" / "unit_test" / "cached_fail"
    new_feature_directory = workspace / "tests" / "unit_test" / "new_feature"
    for directory in (healthy_directory, cached_fail_directory, new_feature_directory):
        directory.mkdir(parents=True)
    write_synthetic_pyproject(workspace)
    stub_root = write_ci_register_stub(tmp_path / "stubs")

    (healthy_directory / "test_pass_one.py").write_text(
        "def test_pass_one() -> None: assert True\n", encoding="utf-8"
    )
    (healthy_directory / "test_pass_two.py").write_text(
        "def test_pass_two() -> None: assert True\n", encoding="utf-8"
    )
    (cached_fail_directory / "test_cached_regression.py").write_text(
        'def test_cached_regression() -> None:\n    assert False, "cached regression must fail"\n',
        encoding="utf-8",
    )
    (new_feature_directory / "test_uncached_regression.py").write_text(
        'def test_uncached_regression() -> None:\n    assert False, "uncached regression must fail"\n',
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
            pytest_arguments=build_partition_arguments(
                "tests/", partition_id, partition_size, durations_file
            ),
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


@pytest.mark.parametrize(
    ("layout", "target"),
    [
        ("symlinked_directory", "tests/"),
        ("symlinked_file", "tests/"),
        ("symlinked_file", "tests/test_external.py"),
        ("nested_conftest_hook", "tests/"),
    ],
)
def test_pytest_partition_reports_hard_to_discover_failure_exactly_once(
    tmp_path: Path, layout: str, target: str
) -> None:
    """A failure behind a symlink or a nested conftest hook once passed on every shard."""
    failing_source = "def test_hidden_failure() -> None: assert False\n"
    external_directory = tmp_path / "external"
    external_directory.mkdir()
    (external_directory / "test_fail.py").write_text(failing_source, encoding="utf-8")
    passing_source = (
        "import pytest\n@pytest.mark.accelerator\ndef test_ok() -> None: assert True\n"
    )
    files = {"tests/sub/test_a.py": passing_source, "tests/test_b.py": passing_source}
    extra_arguments: list[str] = []
    if layout == "nested_conftest_hook":
        files["tests/test_b.py"] = failing_source
        files["tests/sub/conftest.py"] = (
            "import pytest\n"
            "def pytest_collection_modifyitems(items) -> None:\n"
            "    for item in items:\n"
            "        if item.name == 'test_hidden_failure':\n"
            "            item.add_marker(pytest.mark.accelerator)\n"
        )
        extra_arguments = ["-m", "accelerator and not benchmark"]
    else:
        pass
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path, files, {"tests/sub/test_a.py": 5.0, "tests/test_b.py": 3.0}
    )
    if layout == "symlinked_directory":
        (workspace / "tests" / "sub" / "linked").symlink_to(
            external_directory, target_is_directory=True
        )
    elif layout == "symlinked_file":
        (workspace / "tests" / "test_external.py").symlink_to(
            external_directory / "test_fail.py"
        )
    else:
        pass

    baseline = run_pytest_subprocess(
        workspace, stub_root, [target, *extra_arguments], tmp_path / "baseline.xml"
    )
    shards = run_partition_shards(
        workspace,
        stub_root,
        durations_file,
        2,
        tmp_path,
        "hidden_failure",
        allow_empty_partition=True,
        extra_arguments=extra_arguments,
        target=target,
    )

    assert baseline.returncode == 1
    assert Counter(
        case for shard in shards for case in shard.executed_cases
    ) == Counter(baseline.executed_cases)
    for shard in shards:
        ran_failure = any(
            name == "test_hidden_failure" for _, name in shard.executed_cases
        )
        assert shard.returncode == int(ran_failure), f"{shard.stdout}\n{shard.stderr}"


@pytest.mark.parametrize(
    "hook_path", ["tests/conftest.py", "tests/sub/conftest.py", "selection_plugin.py"]
)
def test_pytest_partition_preserves_full_collection_selection(
    tmp_path: Path, hook_path: str
) -> None:
    """Selecting alternate items per shard silently replaced a failing test with a pass."""
    is_wrapper = hook_path == "selection_plugin.py"
    extra_arguments = ["-p", "selection_plugin"] if is_wrapper else []
    decorator = (
        "import pytest\n@pytest.hookimpl(hookwrapper=True)\n" if is_wrapper else ""
    )
    before_selection = "    yield\n" if is_wrapper else ""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            hook_path: (
                f"{decorator}def pytest_collection_modifyitems(config, items):\n"
                f"{before_selection}"
                "    config.hook.pytest_deselected(items=items[1::2])\n"
                "    items[:] = items[::2]\n"
            ),
            "tests/test_a.py": "def test_a(): pass\n",
            "tests/test_b.py": "def test_b(): pass\ndef test_c(): assert False\n",
        },
    )
    baseline = run_pytest_subprocess(
        workspace, stub_root, ["tests/", *extra_arguments], tmp_path / "baseline.xml"
    )
    shards = run_partition_shards(
        workspace,
        stub_root,
        durations_file,
        2,
        tmp_path,
        "selection",
        allow_empty_partition=is_wrapper,
        extra_arguments=extra_arguments,
    )

    assert baseline.returncode == pytest.ExitCode.TESTS_FAILED
    assert Counter(
        case for shard in shards for case in shard.executed_cases
    ) == Counter(baseline.executed_cases)
    assert sorted(shard.returncode for shard in shards) == [0, 1]


POSITIONAL_SELECTION_CONFTEST = (
    "PYTEST_PARTITION_ITEM_LOCAL = True\n"
    "def pytest_collection_modifyitems(config, items):\n"
    "    config.hook.pytest_deselected(items=items[1::2])\n"
    "    items[:] = items[::2]\n"
)


@pytest.mark.parametrize(
    "withdrawal",
    [
        "PYTEST_PARTITION_ITEM_LOCAL = False\n",
        "if True:\n    PYTEST_PARTITION_ITEM_LOCAL = False\n",
        "del PYTEST_PARTITION_ITEM_LOCAL\n",
    ],
    ids=["reassigned", "conditional", "deleted"],
)
def test_pytest_partition_ignores_withdrawn_item_local_declaration(
    tmp_path: Path, withdrawal: str
) -> None:
    """A declaration the conftest later withdrew still skipped files before import and hid a failure."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/sub/conftest.py": POSITIONAL_SELECTION_CONFTEST + withdrawal,
            "tests/sub/test_a.py": "def test_a(): pass\n",
            "tests/sub/test_b.py": "def test_b(): pass\ndef test_c(): assert False\n",
        },
    )
    baseline = run_pytest_subprocess(
        workspace, stub_root, ["tests/"], tmp_path / "baseline.xml"
    )
    shards = run_partition_shards(
        workspace, stub_root, durations_file, 2, tmp_path, "withdrawn"
    )

    assert baseline.returncode == pytest.ExitCode.TESTS_FAILED
    assert Counter(
        case for shard in shards for case in shard.executed_cases
    ) == Counter(baseline.executed_cases)
    assert sorted(shard.returncode for shard in shards) == [0, 1]


def test_pytest_partition_stops_when_a_late_hook_needs_full_collection(
    tmp_path: Path,
) -> None:
    """A helper cleared the declaration unseen by the static scan and both shards passed without the failing test."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/sub/conftest.py": "import late_values\n"
            + POSITIONAL_SELECTION_CONFTEST
            + "late_values.withdraw(__name__)\n",
            "tests/sub/late_values.py": (
                "import sys\ndef withdraw(name):\n"
                "    sys.modules[name].PYTEST_PARTITION_ITEM_LOCAL = False\n"
            ),
            "tests/sub/test_a.py": "def test_a(): pass\n",
            "tests/sub/test_b.py": "def test_b(): pass\ndef test_c(): assert False\n",
        },
    )
    baseline = run_pytest_subprocess(
        workspace, stub_root, ["tests/"], tmp_path / "baseline.xml"
    )
    shards = run_partition_shards(
        workspace, stub_root, durations_file, 2, tmp_path, "late"
    )

    assert baseline.returncode == pytest.ExitCode.TESTS_FAILED
    for shard in shards:
        assert shard.returncode == INVALID_USAGE_EXIT_CODE, shard.stdout
        assert "PYTEST_PARTITION_ITEM_LOCAL" in shard.stderr
        assert shard.executed_cases == []


def test_pytest_partition_surfaces_import_error_in_assigned_shard(
    tmp_path: Path,
) -> None:
    """Import errors fail only the shard assigned that file while other shards pass."""
    partition_size = 2
    collection_error_exit_code = 2
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/test_broken_selected.py": 'raise RuntimeError("selected module import failure")\ndef test_unreachable() -> None: assert True\n',
            "tests/test_healthy.py": "def test_healthy_case() -> None: assert True\n",
        },
        {"tests/test_broken_selected.py": 10.0, "tests/test_healthy.py": 5.0},
    )

    shard_zero, shard_one = run_partition_shards(
        workspace, stub_root, durations_file, partition_size, tmp_path, "import_err"
    )

    assert shard_zero.returncode == collection_error_exit_code
    assert "selected module import failure" in shard_zero.stdout
    assert shard_one.returncode == 0
    assert shard_one.executed_cases == [("tests.test_healthy", "test_healthy_case")]


def test_pytest_partition_allow_empty_partition_exits_zero_only_when_baseline_is_non_empty(
    tmp_path: Path,
) -> None:
    """Empty shards exit 0 with --allow-empty-partition only when baseline has matching tests."""
    mixed_files = {
        "tests/conftest.py": (
            "import logging\n"
            "def pytest_sessionstart(session) -> None:\n"
            "    if not session.config.option.collectonly:\n"
            "        logging.getLogger('partition.probe').warning('PARENT_LOG_LINE')\n"
        ),
        "tests/test_cpu_mixed.py": "import pytest\ndef test_cpu_case() -> None: assert True\n@pytest.mark.accelerator\ndef test_gpu_case() -> None: assert True\n",
        "tests/test_gpu_only.py": "import pytest\npytestmark = pytest.mark.accelerator\ndef test_only_gpu() -> None: assert True\n",
    }
    mixed_durations = {"tests/test_cpu_mixed.py": 10.0, "tests/test_gpu_only.py": 5.0}
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path, mixed_files, mixed_durations
    )

    def mixed_arguments(
        allow_empty: bool, extra_arguments: Sequence[str] = ()
    ) -> list[str]:
        return build_partition_arguments(
            "tests/", 1, 2, durations_file, allow_empty, extra_arguments=extra_arguments
        )

    allowed_arguments = mixed_arguments(True, ["-m", "not accelerator"])
    environment_arguments = [
        argument
        for argument in allowed_arguments
        if argument not in {"-p", "scripts.ci.utils.pytest_partition"}
    ]

    def run_mixed(
        pytest_arguments: list[str],
        name: str,
        extra_environment: Mapping[str, str] | None = None,
    ) -> SubprocessPytestResult:
        return run_pytest_subprocess(
            workspace,
            stub_root,
            pytest_arguments,
            tmp_path / f"{name}.xml",
            extra_environment=extra_environment,
        )

    strict_empty = run_mixed(
        mixed_arguments(False, ["-m", "not accelerator"]), "strict_empty"
    )
    allowed_empty = run_mixed(
        [*allowed_arguments, "--log-file=cli.log", "--log-file-level=WARNING"],
        "allowed_empty",
    )
    truly_empty = run_mixed(mixed_arguments(True, ["-m", "nonexistent"]), "truly_empty")
    environment_plugin_empty = run_mixed(
        environment_arguments,
        "env_plugin_empty",
        extra_environment={"PYTEST_PLUGINS": "scripts.ci.utils.pytest_partition"},
    )
    ini_workspace, ini_stubs, ini_durations = setup_workspace(
        tmp_path / "ini_override", mixed_files, mixed_durations
    )
    (ini_workspace / "pyproject.toml").write_text(
        (ini_workspace / "pyproject.toml").read_text(encoding="utf-8")
        + 'addopts = "--junitxml=ini_default.xml -m \'not accelerator\'"\nlog_file = "ini.log"\nlog_file_level = "WARNING"\n',
        encoding="utf-8",
    )
    ini_allowed_empty = run_pytest_subprocess(
        ini_workspace,
        ini_stubs,
        build_partition_arguments("tests/", 1, 2, ini_durations, True),
        tmp_path / "ini_allowed_empty.xml",
    )
    no_terminal_empty = run_mixed(
        [*allowed_arguments, "-p", "no:terminal"], "no_terminal_empty"
    )

    assert strict_empty.returncode == PARTITION_EXIT_NO_TESTS_COLLECTED
    assert truly_empty.returncode == PARTITION_EXIT_NO_TESTS_COLLECTED
    for empty_run in (
        allowed_empty,
        environment_plugin_empty,
        ini_allowed_empty,
        no_terminal_empty,
    ):
        assert (empty_run.returncode, empty_run.executed_cases) == (0, [])
    assert not (ini_workspace / "ini_default.xml").exists()
    assert "PARENT_LOG_LINE" in (workspace / "cli.log").read_text(encoding="utf-8")
    assert "PARENT_LOG_LINE" in (ini_workspace / "ini.log").read_text(encoding="utf-8")
    if int(pytest.__version__.split(".", 1)[0]) >= 9:
        (workspace / "partition_args.txt").write_text(
            f"--auto-partition-id=1\n--auto-partition-size=2\n--partition-model-file={durations_file}\n--allow-empty-partition\n--junitxml=argfile_out.xml\n-m\nnot accelerator\n",
            encoding="utf-8",
        )
        argfile_empty = run_mixed(
            [
                "-p",
                "scripts.ci.utils.pytest_partition",
                "@partition_args.txt",
                "tests/",
            ],
            "argfile_empty",
        )
        assert (argfile_empty.returncode, argfile_empty.executed_cases) == (0, [])
        assert not (workspace / "argfile_out.xml").exists()
    else:
        pass


@pytest.mark.parametrize(
    "xdist_arguments",
    [["-n", "2"], ["--dist=load", "--tx=popen", "--max-worker-restart=0"]],
)
def test_pytest_partition_allow_empty_partition_rejects_xdist(
    tmp_path: Path, xdist_arguments: list[str]
) -> None:
    """Combining --allow-empty-partition with xdist fails cleanly during configuration."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path, {"tests/test_sample.py": "def test_ok() -> None: assert True\n"}
    )

    result = run_pytest_subprocess(
        workspace,
        stub_root,
        build_partition_arguments(
            "tests/", 0, 2, durations_file, True, extra_arguments=xdist_arguments
        ),
        tmp_path / "xdist.xml",
    )

    assert result.returncode == INVALID_USAGE_EXIT_CODE
    assert "pytest-xdist" in result.stderr


def test_pytest_partition_preserves_non_test_directories_and_doctests(
    tmp_path: Path,
) -> None:
    """Directories containing non-test doctests or --doctest-modules targets are never dropped."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/test_a.py": "def test_alpha() -> None: assert True\n",
            "tests/test_b.py": "def test_beta() -> None: assert True\n",
            "tests/examples/example.py": "def add(left: int, right: int) -> int:\n    '''\n    >>> add(1, 2)\n    3\n    '''\n    return left + right\n",
            "tests/examples/test_guide.txt": ">>> 2 + 2\n4\n",
            "tests/examples/test_sibling.py": "def test_sibling_case() -> None: assert True\n",
        },
        {
            "tests/test_a.py": 10.0,
            "tests/test_b.py": 10.0,
            "tests/examples/test_sibling.py": 5.0,
        },
    )

    for label, extra_arguments in [
        ("doctest_modules", ["--doctest-modules"]),
        ("doctest_glob", []),
    ]:
        baseline = run_pytest_subprocess(
            workspace,
            stub_root,
            ["tests/", *extra_arguments],
            tmp_path / f"{label}_base.xml",
        )
        shards = run_partition_shards(
            workspace,
            stub_root,
            durations_file,
            3,
            tmp_path,
            label,
            allow_empty_partition=True,
            extra_arguments=extra_arguments,
        )

        assert_shard_parity(shards, baseline)


@pytest.mark.parametrize(
    "collector_mode",
    [
        "direct_import",
        "literal_specname",
        "constant_specname",
        "aliased_kwargs_hookimpl",
        "prebound_decorator",
        "configure_register",
        "configure_helper_register",
    ],
)
def test_pytest_partition_falls_back_for_custom_collector_hooks(
    tmp_path: Path, collector_mode: str
) -> None:
    """Direct, specname, and configure-time collector plugins disable pre-import skip."""
    if collector_mode in {"configure_register", "configure_helper_register"}:
        imported_symbol = "pytest_custom"
        decorator_line = "@pytest.hookimpl(specname='pytest_itemcollected')\n"
        call = (
            "config.pluginmanager.register(shared_collectors.DirectCollectorPlugin())"
            if collector_mode == "configure_register"
            else "shared_collectors.register_plugin(config)"
        )
        conftest_body = f"import shared_collectors\ndef pytest_configure(config) -> None:\n    {call}\n"
    else:
        imported_symbol = (
            "pytest_collect_file"
            if collector_mode == "direct_import"
            else "pytest_custom"
        )
        decorator_line = {
            "direct_import": "",
            "literal_specname": "@pytest.hookimpl(specname='pytest_collect_file')\n",
            "constant_specname": "@pytest.hookimpl(specname=COLLECT_HOOK)\n",
            "aliased_kwargs_hookimpl": "@implement(**HOOK_OPTIONS)\n",
            "prebound_decorator": "@collect_file_hook\n",
        }[collector_mode]
        conftest_body = f"from shared_collectors import {imported_symbol}\n"
    collector_workspace, collector_stubs, collector_durations = setup_workspace(
        tmp_path / collector_mode,
        {
            "shared_collectors.py": (
                "from pathlib import Path\nimport pytest\nfrom pytest import hookimpl as implement\n"
                "COLLECT_HOOK = 'pytest_collect_file'\nHOOK_OPTIONS = {'specname': 'pytest_collect_file'}\n"
                "collect_file_hook = implement(specname=COLLECT_HOOK)\n"
                "class CustomItem(pytest.Item):\n    def runtest(self) -> None: pass\n"
                "class CustomFile(pytest.File):\n"
                "    def collect(self): yield CustomItem.from_parent(self, name=f'custom_{self.path.parent.name}')\n"
                "class DirectCollectorPlugin:\n"
                "    def pytest_collect_file(self, file_path: Path, parent: pytest.Collector):\n"
                "        return CustomFile.from_parent(parent, path=file_path) if file_path.name == '__init__.py' else None\n"
                "def register_plugin(config: pytest.Config) -> None:\n"
                "    config.pluginmanager.register(DirectCollectorPlugin())\n"
                f"{decorator_line}"
                f"def {imported_symbol}(file_path: Path, parent: pytest.Collector):\n"
                "    return CustomFile.from_parent(parent, path=file_path) if file_path.name == '__init__.py' else None\n"
            ),
            "tests/dir_a/conftest.py": conftest_body,
            "tests/dir_a/__init__.py": "",
            "tests/dir_a/test_dir_a.py": "def test_dir_a_case() -> None: assert True\n",
            "tests/test_a.py": "def test_regular() -> None: assert True\n",
        },
        {"tests/test_a.py": 10.0, "tests/dir_a/test_dir_a.py": 2.0},
    )

    baseline = run_pytest_subprocess(
        collector_workspace,
        collector_stubs,
        ["tests/"],
        tmp_path / "collector_base.xml",
        extra_pythonpath=[collector_workspace],
    )
    shards = run_partition_shards(
        collector_workspace,
        collector_stubs,
        collector_durations,
        3,
        tmp_path,
        "collector",
        allow_empty_partition=True,
        extra_pythonpath=[collector_workspace],
    )

    assert any(name == "custom_dir_a" for _, name in baseline.executed_cases)
    assert_shard_parity(shards, baseline)


def test_pytest_partition_keeps_skip_for_pytest_collectstart(tmp_path: Path) -> None:
    """Non-collector hooks like pytest_collectstart keep pre-import file skipping active."""
    skipped_marker = tmp_path / "collectstart_skipped.txt"
    workspace, stubs, durations = setup_workspace(
        tmp_path / "collectstart",
        {
            "collectstart_plugin.py": "def pytest_collectstart(collector) -> None: return None\n",
            "tests/test_selected.py": "def test_ok() -> None: assert True\n",
            "tests/test_skipped.py": f"from pathlib import Path\nPath({str(skipped_marker)!r}).write_text('imported')\ndef test_s() -> None: assert True\n",
        },
        {"tests/test_selected.py": 10.0, "tests/test_skipped.py": 5.0},
    )
    shard = run_pytest_subprocess(
        workspace,
        stubs,
        build_partition_arguments(
            "tests/", 0, 2, durations, extra_arguments=["-p", "collectstart_plugin"]
        ),
        tmp_path / "collectstart_shard0.xml",
        extra_pythonpath=[workspace],
    )
    assert shard.returncode == 0
    assert not skipped_marker.exists()


@pytest.mark.parametrize(
    ("mode", "expect_sibling_skipped"),
    [
        ("fixture_only", True),
        ("plain_dict", True),
        ("hook_static", False),
        ("dynamic_locals", False),
        ("reexport_hook", False),
        ("reexport_specname_hook", False),
        ("match_reexport_hook", False),
    ],
)
def test_pytest_partition_handles_fixture_only_and_hook_pytest_plugins(
    tmp_path: Path, mode: str, expect_sibling_skipped: bool
) -> None:
    """Fixture-only pytest_plugins and plain dict keys keep pre-import skip; hook plugins fall back."""
    sibling_marker = tmp_path / f"sibling_{mode}.txt"
    declaration_body = {
        "fixture_only": "pytest_plugins = ['fixture_mod']\ndef test_decl(sample_value: str) -> None: assert sample_value == 'ok'\n",
        "plain_dict": "metadata = {}\nmetadata['pytest_plugins'] = ['hook_mod']\ndef test_decl() -> None: assert True\n",
        "hook_static": "pytest_plugins = ['hook_mod']\ndef test_decl() -> None: assert True\n",
        "dynamic_locals": "locals()['pytest_plugins'] = ['hook_mod']\ndef test_decl() -> None: assert True\n",
        "reexport_hook": "pytest_plugins = ['reexport_hook_mod']\ndef test_decl() -> None: assert True\n",
        "reexport_specname_hook": "pytest_plugins = ['reexport_specname_mod']\ndef test_decl() -> None: assert True\n",
        "match_reexport_hook": "pytest_plugins = ['match_reexport_mod']\ndef test_decl() -> None: assert True\n",
    }[mode]
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path / mode,
        {
            "fixture_mod.py": "import pytest\n@pytest.fixture\ndef sample_value() -> str: return 'ok'\n",
            "hook_mod.py": "import pytest\ndef pytest_itemcollected(item: pytest.Item) -> None: item.add_marker(pytest.mark.selected)\n",
            "reexport_hook_mod.py": "from hook_mod import pytest_itemcollected\n",
            "match_reexport_mod.py": "match 'active':\n    case 'active':\n        from hook_mod import pytest_itemcollected\n",
            "specname_helper.py": "import pytest\n@pytest.hookimpl(specname='pytest_itemcollected')\ndef mark_all(item: pytest.Item) -> None: item.add_marker(pytest.mark.selected)\n",
            "reexport_specname_mod.py": "from specname_helper import mark_all as pytest_mark_all\n",
            "tests/test_00_decl.py": declaration_body,
            "tests/test_01_sibling.py": f"from pathlib import Path\nPath({str(sibling_marker)!r}).write_text('imported')\ndef test_sib() -> None: assert True\n",
        },
        {"tests/test_00_decl.py": 10.0, "tests/test_01_sibling.py": 5.0},
        extra_markers=["selected: hook-added marker"],
    )
    filter_arguments = ["-m", "selected"] if not expect_sibling_skipped else []

    def run_plugin(pytest_arguments: list[str], name: str) -> SubprocessPytestResult:
        return run_pytest_subprocess(
            workspace,
            stub_root,
            pytest_arguments,
            tmp_path / f"plug_{name}_{mode}.xml",
            extra_pythonpath=[workspace],
        )

    def plugin_shard(shard_id: int) -> SubprocessPytestResult:
        return run_plugin(
            build_partition_arguments(
                "tests/",
                shard_id,
                2,
                durations_file,
                True,
                extra_arguments=filter_arguments,
            ),
            f"s{shard_id}",
        )

    shard_zero = plugin_shard(0)
    sibling_imported_on_shard_zero = sibling_marker.exists()
    shard_one = plugin_shard(1)
    baseline = run_plugin(["tests/", *filter_arguments], "base")

    assert_shard_parity([shard_zero, shard_one], baseline)
    assert sibling_imported_on_shard_zero is (not expect_sibling_skipped)


def test_pytest_partition_falls_back_for_last_failed_cache(tmp_path: Path) -> None:
    """Active --lf lastfailed cache disables pre-import skip so non-failing shards stay empty."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/test_pass.py": "def test_ok() -> None: assert True\n",
            "tests/test_flaky.py": "def test_target() -> None: assert False\n",
        },
        {"tests/test_pass.py": 10.0, "tests/test_flaky.py": 5.0},
    )

    initial_run = run_pytest_subprocess(
        workspace, stub_root, ["tests/"], tmp_path / "lf_init.xml"
    )
    assert initial_run.returncode == 1
    (workspace / "tests" / "test_flaky.py").write_text(
        "def test_target() -> None: assert True\n", encoding="utf-8"
    )
    shards = run_partition_shards(
        workspace,
        stub_root,
        durations_file,
        2,
        tmp_path,
        "lf",
        allow_empty_partition=True,
        extra_arguments=["--lf"],
    )

    assert all(shard.returncode == 0 for shard in shards)
    assert [case for shard in shards for case in shard.executed_cases] == [
        ("tests.test_flaky", "test_target")
    ]


def test_pytest_partition_supports_short_plugin_name_and_new_unmodeled_files(
    tmp_path: Path,
) -> None:
    """Short -p pytest_partition import works and new unmodeled files partition cleanly."""
    workspace, stub_root, durations_file = setup_workspace(
        tmp_path,
        {
            "tests/test_modeled.py": "def test_m() -> None: assert True\n",
            "tests/test_brand_new.py": "def test_n() -> None: assert True\n",
        },
        {"tests/test_modeled.py": 10.0},
    )

    baseline = run_pytest_subprocess(
        workspace, stub_root, ["tests/"], tmp_path / "short_base.xml"
    )
    shards = run_partition_shards(
        workspace,
        stub_root,
        durations_file,
        2,
        tmp_path,
        "short",
        plugin_name="pytest_partition",
        extra_pythonpath=[REPO_ROOT / "scripts" / "ci" / "utils"],
        include_repo_root=False,
    )

    assert_shard_parity(shards, baseline)


def test_pytest_partition_keeps_pre_import_skip_enabled_on_repository_test_tree(
    tmp_path: Path,
) -> None:
    """Repository tests/ tree keeps pre-import skipping enabled with only minimax fixture plugins exempt."""
    stub_root = write_ci_register_stub(tmp_path / "repo_plan_stubs")
    durations_file = REPO_ROOT / ".github" / "unit_test_durations.json"
    script = (
        "import json, pytest\nfrom scripts.ci.utils import pytest_partition\n"
        f"config = pytest.Config.fromdictargs({{}}, ['--noconftest', {str(REPO_ROOT / 'tests')!r}, '-p', 'scripts.ci.utils.pytest_partition', '--auto-partition-id=0', '--auto-partition-size=8', '--partition-model-file', {str(durations_file)!r}])\n"
        "config.option.noconftest = False\nplan = pytest_partition.build_partition_plan(config, 0, 8)\nassert plan is not None\n"
        "print(json.dumps({'disable': plan.disable_ignore_collect, 'fixtures': sorted(plan.fixture_plugin_relative_paths), 'unselected': len(plan.unselected_relative_paths)}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(stub_root), str(REPO_ROOT)]),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    payload: object = json.loads(completed.stdout)

    assert isinstance(payload, dict) and payload["disable"] is False
    assert payload["fixtures"] == [
        "tests/unit_test/minimax_music3/test_cfg_pair_queue.py",
        "tests/unit_test/minimax_music3/test_scheduler.py",
    ]
    assert isinstance(payload["unselected"], int) and payload["unselected"] > 0
