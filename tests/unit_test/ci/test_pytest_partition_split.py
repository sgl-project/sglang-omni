# SPDX-License-Identifier: Apache-2.0
"""Contracts for oversized test-file splitting inside pytest partitioning."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, kw_only=True)
class SplitSubprocessResult:
    """Captured pytest execution output and executed testcase pairs."""

    returncode: int
    stdout: str
    stderr: str
    executed_cases: list[tuple[str, str]]


def write_stub_ci_register(stub_root: Path) -> Path:
    """Write a deterministic LPT auto_partition stub matching sglang."""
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


def setup_split_workspace(
    root: Path,
    files: dict[str, str],
    durations: dict[str, float],
    extra_markers: Sequence[str] = (),
) -> tuple[Path, Path, Path]:
    """Create a synthetic repository workspace with stubbed ci_register and durations."""
    workspace = root / "workspace"
    (workspace / "tests").mkdir(parents=True, exist_ok=True)
    markers = [
        '    "accelerator: requires accelerator hardware",',
        '    "benchmark: benchmark test",',
        '    "no_partition_split: keep file atomic during partitioning",',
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
    stub_root = write_stub_ci_register(root / "stubs")
    for relative_path, content in files.items():
        target = workspace / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    durations_file = workspace / "durations.json"
    durations_file.write_text(json.dumps(durations), encoding="utf-8")
    return workspace, stub_root, durations_file


def run_split_shard(
    workspace: Path,
    stub_root: Path,
    durations_file: Path,
    partition_id: int,
    partition_size: int,
    junit_path: Path,
    target: str = "tests/",
    allow_empty_partition: bool = False,
    plugin_name: str = "scripts.ci.utils.pytest_partition",
    extra_arguments: Sequence[str] = (),
    extra_pythonpath: Sequence[Path] = (),
    include_repo_root: bool = True,
) -> SplitSubprocessResult:
    """Run one partitioned pytest subprocess and parse its executed JUnit cases."""
    pythonpath_entries = [str(stub_root)]
    if include_repo_root:
        pythonpath_entries.append(str(REPO_ROOT))
    pythonpath_entries.extend(str(path) for path in extra_pythonpath)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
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
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *arguments,
            f"--junitxml={junit_path}",
            "-p",
            "no:cacheprovider",
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    executed_cases: list[tuple[str, str]] = []
    if junit_path.is_file():
        root = element_tree.fromstring(junit_path.read_text(encoding="utf-8"))
        for testcase in root.iter("testcase"):
            executed_cases.append(
                (testcase.attrib["classname"], testcase.attrib["name"])
            )
    return SplitSubprocessResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        executed_cases=executed_cases,
    )


def run_two_shards(
    workspace: Path,
    stub_root: Path,
    durations_file: Path,
    tmp_path: Path,
    label: str,
    allow_empty_partition: bool = False,
    plugin_name: str = "scripts.ci.utils.pytest_partition",
    extra_arguments: Sequence[str] = (),
    extra_pythonpath: Sequence[Path] = (),
    include_repo_root: bool = True,
) -> tuple[SplitSubprocessResult, SplitSubprocessResult]:
    """Execute shards 0 and 1 of a 2-shard partition and return both results."""
    shard_zero = run_split_shard(
        workspace,
        stub_root,
        durations_file,
        0,
        2,
        tmp_path / f"{label}_0.xml",
        allow_empty_partition=allow_empty_partition,
        plugin_name=plugin_name,
        extra_arguments=extra_arguments,
        extra_pythonpath=extra_pythonpath,
        include_repo_root=include_repo_root,
    )
    shard_one = run_split_shard(
        workspace,
        stub_root,
        durations_file,
        1,
        2,
        tmp_path / f"{label}_1.xml",
        allow_empty_partition=allow_empty_partition,
        plugin_name=plugin_name,
        extra_arguments=extra_arguments,
        extra_pythonpath=extra_pythonpath,
        include_repo_root=include_repo_root,
    )
    return shard_zero, shard_one


def test_oversized_stateless_file_splits_with_item_weights(tmp_path: Path) -> None:
    """Oversized stateless files split across shards while skipping unselected peers before import."""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/unit_test/giant/test_giant.py": "\n".join(
                [
                    "def test_heavy_one(tmp_path) -> None:",
                    "    assert tmp_path.exists()",
                    "",
                    "def test_heavy_two(tmp_path) -> None:",
                    "    assert tmp_path.exists()",
                    "",
                    "def test_uncached_added_case() -> None:",
                    "    assert True",
                    "",
                ]
            ),
            "tests/unit_test/peer/test_peer.py": (
                "def test_peer_case() -> None:\n    assert True\n"
            ),
            "tests/unit_test/peer/test_unselected_heavy.py": (
                'raise RuntimeError("normal peer file in other shard must not import")\n'
            ),
        },
        {
            "tests/unit_test/giant/test_giant.py": 200.0,
            "tests/unit_test/giant/test_giant.py::test_heavy_one": 100.0,
            "tests/unit_test/giant/test_giant.py::test_heavy_two": 100.0,
            "tests/unit_test/peer/test_peer.py": 40.0,
            "tests/unit_test/peer/test_unselected_heavy.py": 20.0,
        },
    )

    shard_zero = run_split_shard(
        workspace,
        stub_root,
        durations_file,
        0,
        2,
        tmp_path / "stateless_0.xml",
        target="tests/unit_test/giant",
        extra_arguments=["tests/unit_test/peer/test_peer.py"],
    )
    shard_one = run_split_shard(
        workspace,
        stub_root,
        durations_file,
        1,
        2,
        tmp_path / "stateless_1.xml",
        target="tests/unit_test/giant",
        extra_arguments=["tests/unit_test/peer/test_peer.py"],
    )

    assert shard_zero.returncode == 0, shard_zero.stdout + shard_zero.stderr
    assert shard_one.returncode == 0, shard_one.stdout + shard_one.stderr
    combined = shard_zero.executed_cases + shard_one.executed_cases
    assert len(combined) == len(set(combined))
    assert set(combined) == {
        ("tests.unit_test.giant.test_giant", "test_heavy_one"),
        ("tests.unit_test.giant.test_giant", "test_heavy_two"),
        ("tests.unit_test.giant.test_giant", "test_uncached_added_case"),
        ("tests.unit_test.peer.test_peer", "test_peer_case"),
    }
    shard_zero_names = {name for _, name in shard_zero.executed_cases}
    shard_one_names = {name for _, name in shard_one.executed_cases}
    assert "test_heavy_one" in shard_zero_names or "test_heavy_two" in shard_zero_names
    assert "test_heavy_one" in shard_one_names or "test_heavy_two" in shard_one_names


def test_oversized_file_with_transitive_session_fixture_stays_atomic(
    tmp_path: Path,
) -> None:
    """Oversized files using transitive repo session fixtures run together on one shard."""
    init_log = tmp_path / "session_fixture_inits.txt"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/unit_test/shared/conftest.py": "\n".join(
                [
                    "from pathlib import Path",
                    "import pytest",
                    "",
                    "@pytest.fixture(scope='session')",
                    "def shared_resource() -> int:",
                    f'    with Path({str(init_log)!r}).open("a", encoding="utf-8") as fh:',
                    '        fh.write("init\\n")',
                    "    return 42",
                    "",
                    "@pytest.fixture",
                    "def wrapped_resource(shared_resource: int) -> int:",
                    "    return shared_resource",
                    "",
                ]
            ),
            "tests/unit_test/shared/test_shared_oversized.py": "\n".join(
                [
                    "def test_first(wrapped_resource: int) -> None:",
                    "    assert wrapped_resource == 42",
                    "",
                    "def test_second(wrapped_resource: int) -> None:",
                    "    assert wrapped_resource == 42",
                    "",
                ]
            ),
            "tests/unit_test/shared/test_small.py": (
                "def test_small_case() -> None:\n    assert True\n"
            ),
        },
        {
            "tests/unit_test/shared/test_shared_oversized.py": 200.0,
            "tests/unit_test/shared/test_shared_oversized.py::test_first": 100.0,
            "tests/unit_test/shared/test_shared_oversized.py::test_second": 100.0,
            "tests/unit_test/shared/test_small.py": 10.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "session_atomic"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert len(init_log.read_text(encoding="utf-8").splitlines()) == 1
    assert {
        frozenset(shard_zero.executed_cases),
        frozenset(shard_one.executed_cases),
    } == {
        frozenset(
            {
                ("tests.unit_test.shared.test_shared_oversized", "test_first"),
                ("tests.unit_test.shared.test_shared_oversized", "test_second"),
            }
        ),
        frozenset({("tests.unit_test.shared.test_small", "test_small_case")}),
    }


@pytest.mark.parametrize(
    "outer_fixtures",
    [
        "def cache(): return []\n",
        "def base(): return []\n@pytest.fixture\ndef cache(base): return base\n",
    ],
    ids=["same_name_parent", "parent_depends_on_module_fixture"],
)
def test_same_name_fixture_override_preserves_shared_state(
    tmp_path: Path, outer_fixtures: str
) -> None:
    """Splitting a module behind a same-name fixture override hid the second test's failure."""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/conftest.py": (
                "import pytest\n@pytest.fixture(scope='module')\n" + outer_fixtures
            ),
            "tests/test_large.py": (
                "import pytest\n@pytest.fixture\n"
                "def cache(cache): return cache\n"
                "def test_a(cache):\n    assert not cache\n    cache.append(1)\n"
                "def test_b(cache):\n    assert not cache\n"
            ),
        },
        {"tests/test_large.py": 120.0},
    )

    shards = run_two_shards(
        workspace,
        stub_root,
        durations_file,
        tmp_path,
        "override",
        allow_empty_partition=True,
    )

    assert sorted(shard.returncode for shard in shards) == [0, 1]
    failing = next(shard for shard in shards if shard.returncode == 1)
    assert failing.executed_cases == [
        ("tests.test_large", "test_a"),
        ("tests.test_large", "test_b"),
    ]
    assert "assert not [1]" in failing.stdout


def test_oversized_file_with_class_scoped_fixture_splits_at_class_granularity(
    tmp_path: Path,
) -> None:
    """Oversized files using class-scoped fixtures keep methods of each class together."""
    class_log = tmp_path / "class_inits.txt"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_class_scoped.py": "\n".join(
                [
                    "from pathlib import Path",
                    "import pytest",
                    "",
                    "@pytest.fixture(scope='class')",
                    "def per_class_state() -> int:",
                    f'    with Path({str(class_log)!r}).open("a", encoding="utf-8") as fh:',
                    '        fh.write("cls\\n")',
                    "    return 7",
                    "",
                    "class TestAlphaGroup:",
                    "    def test_a_one(self, per_class_state: int) -> None:",
                    "        assert per_class_state == 7",
                    "",
                    "    def test_a_two(self, per_class_state: int) -> None:",
                    "        assert per_class_state == 7",
                    "",
                    "class TestBetaGroup:",
                    "    def test_b_one(self, per_class_state: int) -> None:",
                    "        assert per_class_state == 7",
                    "",
                    "    def test_b_two(self, per_class_state: int) -> None:",
                    "        assert per_class_state == 7",
                    "",
                ]
            ),
        },
        {
            "tests/test_class_scoped.py": 200.0,
            "tests/test_class_scoped.py::TestAlphaGroup::test_a_one": 50.0,
            "tests/test_class_scoped.py::TestAlphaGroup::test_a_two": 50.0,
            "tests/test_class_scoped.py::TestBetaGroup::test_b_one": 50.0,
            "tests/test_class_scoped.py::TestBetaGroup::test_b_two": 50.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "class_fixture"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert len(class_log.read_text(encoding="utf-8").splitlines()) == 2
    assert {name for _, name in shard_zero.executed_cases} in (
        {"test_a_one", "test_a_two"},
        {"test_b_one", "test_b_two"},
    )
    assert set(shard_zero.executed_cases).isdisjoint(set(shard_one.executed_cases))


def test_oversized_split_file_surfaces_failure_in_new_uncached_case(
    tmp_path: Path,
) -> None:
    """A failing uncached case inside an oversized split file fails on one shard."""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_oversized_with_regression.py": "\n".join(
                [
                    "def test_ok_cached() -> None:",
                    "    assert True",
                    "",
                    "def test_new_failing_case() -> None:",
                    '    assert False, "new case failure in oversized file"',
                    "",
                ]
            ),
        },
        {
            "tests/test_oversized_with_regression.py": 200.0,
            "tests/test_oversized_with_regression.py::test_ok_cached": 190.0,
        },
    )

    shards = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "uncached_fail"
    )
    failing = [shard for shard in shards if shard.returncode == 1]

    assert len(failing) == 1
    assert "new case failure in oversized file" in failing[0].stdout


def test_parametrized_failure_survives_parameter_order_that_differs_between_shards(
    tmp_path: Path,
) -> None:
    """Splitting cases of one function once dropped values when shards ordered them differently."""
    order_marker = tmp_path / "reversed_order"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_oversized_parameters.py": (
                "from pathlib import Path\nimport pytest\n"
                f"marker = Path({str(order_marker)!r})\n"
                "values = [[0], [1], [2], [3]]\n"
                "if marker.exists():\n    values.reverse()\nelse:\n    marker.touch()\n"
                "@pytest.mark.parametrize('value', values)\n"
                "def test_value(value) -> None:\n    assert value != [3]\n"
                "def test_other() -> None:\n    assert True\n"
            ),
        },
        {"tests/test_oversized_parameters.py": 200.0},
    )

    shards = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "parameters"
    )

    assert sorted(shard.returncode for shard in shards) == [0, 1]
    assert all(shard.executed_cases for shard in shards)


@pytest.mark.parametrize("group_by_class", [False, True])
def test_item_weights_ignore_worker_parameter_order(
    tmp_path: Path, group_by_class: bool
) -> None:
    """Worker-specific parameter IDs once made both shards skip a failing tuple."""
    test_file = "tests/test_large.py"
    prefix = f"{test_file}::TestValues"
    setup = "    def setup_class(cls): pass\n" if group_by_class else ""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            test_file: (
                "from pathlib import Path\nimport pytest\n"
                "marker = Path('reverse')\n"
                "values = [('b',), 'a'] if marker.exists() else ['a', ('b',)]\n"
                "marker.touch()\n"
                "class TestValues:\n"
                f"{setup}"
                "    @pytest.mark.parametrize('value', values)\n"
                "    def test_value(self, value): assert value != ('b',)\n"
                "def test_other(): pass\n"
            ),
        },
        {
            test_file: 120.0,
            f"{prefix}::test_value[a]": 40.0,
            f"{prefix}::test_value[value1]": 10.0,
            f"{test_file}::test_other": 70.0,
        },
    )

    first, second = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "item_weights"
    )

    assert first.returncode == 0
    assert first.executed_cases == [("tests.test_large", "test_other")]
    assert second.returncode == 1
    assert second.executed_cases == [
        ("tests.test_large.TestValues", "test_value[value0]"),
        ("tests.test_large.TestValues", "test_value[a]"),
    ]


def test_normal_files_avoid_the_shard_that_gets_a_long_parametrized_function(
    tmp_path: Path,
) -> None:
    """Planning by parameter case once gave the shard with the whole function extra files."""
    normal_files = {
        f"tests/test_normal_{i}.py": f"def test_normal_{i}() -> None: assert True\n"
        for i in range(4)
    }
    giant_path = "tests/test_giant.py"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            giant_path: (
                "import pytest\n@pytest.mark.parametrize('value', ['a', 'b'])\n"
                "def test_giant(value) -> None:\n    assert value\n"
            ),
            **normal_files,
        },
        {
            giant_path: 120.0,
            f"{giant_path}::test_giant[a]": 60.0,
            f"{giant_path}::test_giant[b]": 60.0,
            **dict.fromkeys(normal_files, 30.0),
        },
    )

    shards = run_two_shards(workspace, stub_root, durations_file, tmp_path, "balance")

    assert sorted(
        sorted(name for _, name in shard.executed_cases) for shard in shards
    ) == [
        ["test_giant[a]", "test_giant[b]"],
        [f"test_normal_{i}" for i in range(4)],
    ]


def test_oversized_file_using_venv_plugin_session_fixture_still_splits(
    tmp_path: Path,
) -> None:
    """Session fixtures originating under in-repo .venv site-packages still allow splits."""
    venv_site_dir = (
        tmp_path / "workspace" / ".venv" / "lib" / "python3.12" / "site-packages"
    )
    venv_site_dir.mkdir(parents=True)
    (venv_site_dir / "fake_plugin_fixtures.py").write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "@pytest.fixture(scope='session')",
                "def venv_session_state() -> str:",
                "    return 'plugin'",
                "",
            ]
        ),
        encoding="utf-8",
    )
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/conftest.py": "\n".join(
                [
                    "import sys",
                    "",
                    f"sys.path.insert(0, {str(venv_site_dir)!r})",
                    "from fake_plugin_fixtures import venv_session_state  # noqa: E402, F401",
                    "",
                ]
            ),
            "tests/test_venv_oversized.py": "\n".join(
                [
                    "def test_part_one(venv_session_state: str) -> None:",
                    "    assert venv_session_state == 'plugin'",
                    "",
                    "def test_part_two(venv_session_state: str) -> None:",
                    "    assert venv_session_state == 'plugin'",
                    "",
                ]
            ),
        },
        {
            "tests/test_venv_oversized.py": 200.0,
            "tests/test_venv_oversized.py::test_part_one": 100.0,
            "tests/test_venv_oversized.py::test_part_two": 100.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "venv_split"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert len(shard_zero.executed_cases) == 1
    assert len(shard_one.executed_cases) == 1
    assert set(shard_zero.executed_cases) | set(shard_one.executed_cases) == {
        ("tests.test_venv_oversized", "test_part_one"),
        ("tests.test_venv_oversized", "test_part_two"),
    }


@pytest.mark.parametrize(
    ("hook_definition", "tag"),
    [
        ("def setup_module(module):\n    log_call()\n", "xunit_setup_module"),
        ("def setUpModule():\n    log_call()\n", "unittest_setup_module"),
    ],
)
def test_oversized_file_with_module_setup_hook_stays_atomic(
    tmp_path: Path, hook_definition: str, tag: str
) -> None:
    """Regression: xunit setup_module and unittest setUpModule stay file-atomic."""
    hook_log = tmp_path / f"{tag}.txt"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_mod_hook.py": "\n".join(
                [
                    "from pathlib import Path",
                    "",
                    "def log_call() -> None:",
                    f'    with Path({str(hook_log)!r}).open("a", encoding="utf-8") as fh:',
                    '        fh.write("mod\\n")',
                    "",
                    hook_definition,
                    "def test_alpha() -> None:",
                    "    assert True",
                    "",
                    "def test_beta() -> None:",
                    "    assert True",
                    "",
                ]
            ),
            "tests/test_peer.py": "def test_peer_ok() -> None:\n    assert True\n",
        },
        {
            "tests/test_mod_hook.py": 200.0,
            "tests/test_mod_hook.py::test_alpha": 100.0,
            "tests/test_mod_hook.py::test_beta": 100.0,
            "tests/test_peer.py": 10.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, tag
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert len(hook_log.read_text(encoding="utf-8").splitlines()) == 1
    assert {
        frozenset(shard_zero.executed_cases),
        frozenset(shard_one.executed_cases),
    } == {
        frozenset(
            {
                ("tests.test_mod_hook", "test_alpha"),
                ("tests.test_mod_hook", "test_beta"),
            }
        ),
        frozenset({("tests.test_peer", "test_peer_ok")}),
    }


def test_oversized_file_with_xunit_setup_class_splits_by_class(
    tmp_path: Path,
) -> None:
    """Regression: xunit setup_class stays class-atomic across shards."""
    hook_log = tmp_path / "xunit_setup_class.txt"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_xunit_cls.py": "\n".join(
                [
                    "from pathlib import Path",
                    "",
                    "class TestGroupOne:",
                    "    @classmethod",
                    "    def setup_class(cls) -> None:",
                    f'        with Path({str(hook_log)!r}).open("a", encoding="utf-8") as fh:',
                    '            fh.write("g1\\n")',
                    "        cls.value = 11",
                    "",
                    "    def test_one_a(self) -> None:",
                    "        assert self.value == 11",
                    "",
                    "    def test_one_b(self) -> None:",
                    "        assert self.value == 11",
                    "",
                    "class TestGroupTwo:",
                    "    @classmethod",
                    "    def setup_class(cls) -> None:",
                    f'        with Path({str(hook_log)!r}).open("a", encoding="utf-8") as fh:',
                    '            fh.write("g2\\n")',
                    "        cls.value = 22",
                    "",
                    "    def test_two_a(self) -> None:",
                    "        assert self.value == 22",
                    "",
                    "    def test_two_b(self) -> None:",
                    "        assert self.value == 22",
                    "",
                ]
            ),
        },
        {
            "tests/test_xunit_cls.py": 200.0,
            "tests/test_xunit_cls.py::TestGroupOne::test_one_a": 50.0,
            "tests/test_xunit_cls.py::TestGroupOne::test_one_b": 50.0,
            "tests/test_xunit_cls.py::TestGroupTwo::test_two_a": 50.0,
            "tests/test_xunit_cls.py::TestGroupTwo::test_two_b": 50.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "xunit_cls"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert sorted(hook_log.read_text(encoding="utf-8").splitlines()) == ["g1", "g2"]
    assert {name for _, name in shard_zero.executed_cases} in (
        {"test_one_a", "test_one_b"},
        {"test_two_a", "test_two_b"},
    )
    assert set(shard_zero.executed_cases).isdisjoint(set(shard_one.executed_cases))


def test_oversized_unittest_classes_respect_setup_class_and_split_plain_subclasses(
    tmp_path: Path,
) -> None:
    """unittest.TestCase keeps setUpClass subclasses atomic while plain subclasses split."""
    setup_log = tmp_path / "ut_setup_class.txt"
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_ut_setup_class.py": "\n".join(
                [
                    "import unittest",
                    "from pathlib import Path",
                    "",
                    "class BaseShared(unittest.TestCase):",
                    "    @classmethod",
                    "    def setUpClass(cls) -> None:",
                    "        super().setUpClass()",
                    f'        with Path({str(setup_log)!r}).open("a", encoding="utf-8") as fh:',
                    '            fh.write(f"{cls.__name__}\\n")',
                    "        cls.shared = 99",
                    "",
                    "class InheritedCase(BaseShared):",
                    "    def test_inh_one(self) -> None:",
                    "        self.assertEqual(self.shared, 99)",
                    "",
                    "    def test_inh_two(self) -> None:",
                    "        self.assertEqual(self.shared, 99)",
                    "",
                    "class OtherSetupCase(unittest.TestCase):",
                    "    @classmethod",
                    "    def setUpClass(cls) -> None:",
                    "        super().setUpClass()",
                    f'        with Path({str(setup_log)!r}).open("a", encoding="utf-8") as fh:',
                    '            fh.write(f"{cls.__name__}\\n")',
                    "        cls.shared = 77",
                    "",
                    "    def test_other_one(self) -> None:",
                    "        self.assertEqual(self.shared, 77)",
                    "",
                    "    def test_other_two(self) -> None:",
                    "        self.assertEqual(self.shared, 77)",
                    "",
                ]
            ),
            "tests/test_ut_plain.py": "\n".join(
                [
                    "import unittest",
                    "",
                    "class PlainCase(unittest.TestCase):",
                    "    def test_plain_one(self) -> None:",
                    "        self.assertTrue(True)",
                    "",
                    "    def test_plain_two(self) -> None:",
                    "        self.assertTrue(True)",
                    "",
                ]
            ),
        },
        {
            "tests/test_ut_setup_class.py": 200.0,
            "tests/test_ut_setup_class.py::InheritedCase::test_inh_one": 50.0,
            "tests/test_ut_setup_class.py::InheritedCase::test_inh_two": 50.0,
            "tests/test_ut_setup_class.py::OtherSetupCase::test_other_one": 50.0,
            "tests/test_ut_setup_class.py::OtherSetupCase::test_other_two": 50.0,
            "tests/test_ut_plain.py": 180.0,
            "tests/test_ut_plain.py::PlainCase::test_plain_one": 90.0,
            "tests/test_ut_plain.py::PlainCase::test_plain_two": 90.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "unittest_cls"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert sorted(setup_log.read_text(encoding="utf-8").splitlines()) == [
        "InheritedCase",
        "OtherSetupCase",
    ]
    shard_zero_names = {name for _, name in shard_zero.executed_cases}
    shard_one_names = {name for _, name in shard_one.executed_cases}
    assert {"test_inh_one", "test_inh_two"} <= shard_zero_names or {
        "test_inh_one",
        "test_inh_two",
    } <= shard_one_names
    assert {"test_other_one", "test_other_two"} <= shard_zero_names or {
        "test_other_one",
        "test_other_two",
    } <= shard_one_names
    assert (
        "test_plain_one" in shard_zero_names and "test_plain_two" in shard_one_names
    ) or ("test_plain_two" in shard_zero_names and "test_plain_one" in shard_one_names)


def test_no_partition_split_and_asyncio_module_markers_keep_file_atomic(
    tmp_path: Path,
) -> None:
    """no_partition_split and module-scoped asyncio markers disable file splitting."""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_marked.py": "\n".join(
                [
                    "import pytest",
                    "",
                    "pytestmark = pytest.mark.no_partition_split",
                    "",
                    "def test_m_one() -> None:",
                    "    assert True",
                    "",
                    "def test_m_two() -> None:",
                    "    assert True",
                    "",
                ]
            ),
            "tests/test_async_mod.py": "\n".join(
                [
                    "import pytest",
                    "",
                    'pytestmark = pytest.mark.asyncio(loop_scope="module")',
                    "",
                    "def test_a_one() -> None:",
                    "    assert True",
                    "",
                    "def test_a_two() -> None:",
                    "    assert True",
                    "",
                ]
            ),
        },
        {
            "tests/test_marked.py": 200.0,
            "tests/test_marked.py::test_m_one": 100.0,
            "tests/test_marked.py::test_m_two": 100.0,
            "tests/test_async_mod.py": 180.0,
            "tests/test_async_mod.py::test_a_one": 90.0,
            "tests/test_async_mod.py::test_a_two": 90.0,
        },
        extra_markers=["asyncio(loop_scope=None): async marker stub"],
    )

    shard_zero, shard_one = run_two_shards(
        workspace, stub_root, durations_file, tmp_path, "markers"
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert {
        frozenset(shard_zero.executed_cases),
        frozenset(shard_one.executed_cases),
    } == {
        frozenset(
            {
                ("tests.test_marked", "test_m_one"),
                ("tests.test_marked", "test_m_two"),
            }
        ),
        frozenset(
            {
                ("tests.test_async_mod", "test_a_one"),
                ("tests.test_async_mod", "test_a_two"),
            }
        ),
    }


def test_oversized_split_works_with_allow_empty_partition_and_short_plugin_name(
    tmp_path: Path,
) -> None:
    """allow-empty-partition and short -p pytest_partition both work when splitting files."""
    workspace, stub_root, durations_file = setup_split_workspace(
        tmp_path,
        {
            "tests/test_single_heavy.py": "\n".join(
                [
                    "import pytest",
                    "",
                    "def test_cpu_heavy() -> None:",
                    "    assert True",
                    "",
                    "@pytest.mark.accelerator",
                    "def test_gpu_ignored() -> None:",
                    "    assert True",
                    "",
                ]
            ),
        },
        {
            "tests/test_single_heavy.py": 200.0,
            "tests/test_single_heavy.py::test_cpu_heavy": 120.0,
            "tests/test_single_heavy.py::test_gpu_ignored": 80.0,
        },
    )

    shard_zero, shard_one = run_two_shards(
        workspace,
        stub_root,
        durations_file,
        tmp_path,
        "allow_empty_short",
        allow_empty_partition=True,
        plugin_name="pytest_partition",
        extra_arguments=["-m", "not accelerator"],
        extra_pythonpath=[REPO_ROOT / "scripts" / "ci" / "utils"],
        include_repo_root=False,
    )

    assert shard_zero.returncode == 0
    assert shard_one.returncode == 0
    assert shard_zero.executed_cases + shard_one.executed_cases == [
        ("tests.test_single_heavy", "test_cpu_heavy")
    ]
