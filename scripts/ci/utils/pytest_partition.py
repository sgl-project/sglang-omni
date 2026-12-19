# SPDX-License-Identifier: Apache-2.0
"""Partition selected pytest files by estimated execution time."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from sglang.test.ci.ci_register import CIRegistry, HWBackend, auto_partition

if __package__:
    from scripts.ci.utils import pytest_partition_discovery as discovery
    from scripts.ci.utils import pytest_partition_inspection as inspection
    from scripts.ci.utils import pytest_partition_plugins as plugins
else:
    import pytest_partition_discovery as discovery
    import pytest_partition_inspection as inspection
    import pytest_partition_plugins as plugins

PROBE_ENVIRONMENT_VARIABLE = "SGLANG_PYTEST_PARTITION_PROBE"


def is_probe_mode() -> bool:
    return os.environ.get(PROBE_ENVIRONMENT_VARIABLE) == "1"


@dataclass(frozen=True, kw_only=True)
class PartitionPlan:
    selected_relative_paths: frozenset[str]
    unselected_relative_paths: frozenset[str]
    fixture_plugin_relative_paths: frozenset[str]
    skippable_directories: frozenset[Path]
    disable_ignore_collect: bool
    allow_directory_skip: bool


@dataclass(kw_only=True)
class PartitionState:
    plan: PartitionPlan | None
    skipped_any: bool = False
    disable_ignore_collect: bool = False


PARTITION_STATE_KEY = pytest.StashKey[PartitionState]()


def pytest_addoption(parser: pytest.Parser) -> None:
    required = not is_probe_mode()
    parser.addoption("--auto-partition-id", type=int, required=required, default=None)
    parser.addoption("--auto-partition-size", type=int, required=required, default=None)
    parser.addoption(
        "--partition-model-file", type=Path, required=required, default=None
    )
    parser.addoption("--allow-empty-partition", action="store_true", default=False)


def load_duration_model(duration_path: Path) -> dict[str, float]:
    raw_model: object = json.loads(duration_path.read_text(encoding="utf-8"))
    if not isinstance(raw_model, dict):
        raise pytest.UsageError(
            f"Partition model {duration_path} must be a JSON object."
        )
    else:
        durations: dict[str, float] = {}
        for file_path, seconds in raw_model.items():
            if (
                isinstance(file_path, str)
                and isinstance(seconds, (int, float))
                and not isinstance(seconds, bool)
            ):
                durations[file_path] = float(seconds)
            else:
                raise pytest.UsageError(
                    f"Invalid partition model entry in {duration_path}: {file_path!r}."
                )
        return durations


def partition_relative_paths(
    relative_paths: set[str],
    duration_seconds_by_file: dict[str, float],
    partition_id: int,
    partition_size: int,
) -> set[str]:
    test_files = [
        CIRegistry(
            backend=HWBackend.CPU,
            filename=file_path,
            est_time=duration_seconds_by_file.get(file_path, 1.0),
        )
        for file_path in sorted(relative_paths)
    ]
    return {
        test_file.filename
        for test_file in auto_partition(test_files, partition_id, partition_size)
    }


def build_partition_plan(
    config: pytest.Config, partition_id: int, partition_size: int
) -> PartitionPlan | None:
    durations = load_duration_model(config.getoption("--partition-model-file"))
    discovered = discovery.discover_partition_inputs(config)
    if discovered is None:
        return None
    else:
        files, scanned_roots, conftests, non_skippable_directories, invocation = (
            discovered
        )
    rootpath = discovery.normalized_path(config.rootpath)
    search_roots = discovery.build_module_search_roots(rootpath, invocation)
    has_active_lastfailed = (
        bool(config.getoption("lf", default=False))
        and config.cache is not None
        and bool(config.cache.get("cache/lastfailed", {}))
    )
    disable_skip = (
        has_active_lastfailed
        or inspection.has_custom_collector_hooks(config, conftests, search_roots)
        or any(
            plugins.classify_pytest_plugins_declaration(conftest_path, search_roots)
            == "hook_or_unknown"
            for conftest_path in conftests
        )
    )
    fixture_paths: set[str] = set()
    for relative_path, candidate_path in files.items():
        status = plugins.classify_pytest_plugins_declaration(
            candidate_path, search_roots
        )
        if status == "hook_or_unknown":
            disable_skip = True
        elif status == "fixture_only":
            fixture_paths.add(relative_path)
        else:
            pass
    selected = frozenset(
        partition_relative_paths(set(files), durations, partition_id, partition_size)
    )
    unselected = frozenset(set(files) - selected)
    kept_directories = set(non_skippable_directories)
    for relative_path in selected | fixture_paths:
        kept_directories.update(
            discovery.ancestor_directories(files[relative_path], rootpath)
        )
    unselected_directories = {
        directory
        for relative_path in unselected - fixture_paths
        for directory in discovery.ancestor_directories(files[relative_path], rootpath)
    }
    skippable_directories = frozenset(
        directory
        for directory in unselected_directories - kept_directories
        if any(
            directory == root or directory.is_relative_to(root)
            for root in scanned_roots
        )
    )
    return PartitionPlan(
        selected_relative_paths=selected,
        unselected_relative_paths=unselected,
        fixture_plugin_relative_paths=frozenset(fixture_paths),
        skippable_directories=skippable_directories,
        disable_ignore_collect=disable_skip,
        allow_directory_skip=not bool(
            config.getoption("doctestmodules", default=False)
        ),
    )


def probe_unpartitioned_collection_has_tests(config: pytest.Config) -> bool:
    """Confirm whether unpartitioned collection selects at least one test."""
    probe_environment = dict(os.environ)
    probe_environment[PROBE_ENVIRONMENT_VARIABLE] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            *config.invocation_params.args,
        ],
        cwd=config.invocation_params.dir,
        env=probe_environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode == int(pytest.ExitCode.OK)


def pytest_configure(config: pytest.Config) -> None:
    if is_probe_mode():
        if "xmlpath" in vars(config.option):
            config.option.xmlpath = None
        else:
            pass
        if "log_file" in vars(config.option):
            config.option.log_file = ""
        else:
            pass
        return None
    else:
        pass
    partition_id = config.getoption("--auto-partition-id")
    partition_size = config.getoption("--auto-partition-size")
    if partition_size <= 0:
        raise pytest.UsageError("--auto-partition-size must be positive.")
    elif not 0 <= partition_id < partition_size:
        raise pytest.UsageError(
            f"--auto-partition-id must be in range [0, {partition_size})."
        )
    else:
        pass
    if config.getoption("--allow-empty-partition") and (
        "workerinput" in vars(config)
        or config.getoption("numprocesses", default=None) not in (None, 0)
        or config.getoption("dist", default=None) not in (None, "no")
        or bool(config.getoption("tx", default=None))
    ):
        raise pytest.UsageError(
            "--allow-empty-partition is not supported with pytest-xdist."
        )
    else:
        pass
    config.stash[PARTITION_STATE_KEY] = PartitionState(
        plan=build_partition_plan(config, partition_id, partition_size)
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session: pytest.Session) -> None:
    if is_probe_mode():
        return None
    else:
        state = session.config.stash.get(PARTITION_STATE_KEY, None)
    if state is not None and inspection.has_active_custom_collector_hooks(
        session.config
    ):
        state.disable_ignore_collect = True
    else:
        pass


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if is_probe_mode():
        return None
    else:
        pass
    state = config.stash.get(PARTITION_STATE_KEY, None)
    if (
        state is None
        or state.plan is None
        or state.disable_ignore_collect
        or state.plan.disable_ignore_collect
    ):
        return None
    else:
        plan = state.plan
    normalized = discovery.normalized_path(collection_path)
    if normalized.is_dir():
        if plan.allow_directory_skip and normalized in plan.skippable_directories:
            state.skipped_any = True
            return True
        else:
            return None
    else:
        relative_path = (
            discovery.in_tree_relative_path(normalized, config.rootpath)
            or normalized.resolve().as_posix()
        )
        if (
            relative_path in plan.unselected_relative_paths
            and relative_path not in plan.fixture_plugin_relative_paths
        ):
            state.skipped_any = True
            return True
        else:
            return None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if is_probe_mode():
        return None
    else:
        pass
    partition_id = config.getoption("--auto-partition-id")
    partition_size = config.getoption("--auto-partition-size")
    state = config.stash.get(PARTITION_STATE_KEY, None)
    plan = None if state is None else state.plan
    item_paths = [
        discovery.in_tree_relative_path(item.path, config.rootpath)
        or discovery.normalized_path(item.path.resolve()).as_posix()
        for item in items
    ]
    if plan is None:
        selected = partition_relative_paths(
            set(item_paths),
            load_duration_model(config.getoption("--partition-model-file")),
            partition_id,
            partition_size,
        )
        keep_mask = [relative_path in selected for relative_path in item_paths]
    else:
        known = plan.selected_relative_paths | plan.unselected_relative_paths
        keep_mask = [
            (
                relative_path in plan.selected_relative_paths
                if relative_path in known
                else int.from_bytes(
                    hashlib.sha256(os.fsencode(relative_path)).digest()[:8], "big"
                )
                % partition_size
                == partition_id
            )
            for relative_path in item_paths
        ]
    selected_items: list[pytest.Item] = []
    deselected_items: list[pytest.Item] = []
    for item, keep in zip(items, keep_mask):
        if keep:
            selected_items.append(item)
        else:
            deselected_items.append(item)
    if deselected_items:
        config.hook.pytest_deselected(items=deselected_items)
        items[:] = selected_items
        if state is not None:
            state.skipped_any = True
        else:
            pass
    else:
        pass


def pytest_sessionfinish(
    session: pytest.Session, exitstatus: int | pytest.ExitCode
) -> None:
    if is_probe_mode():
        return None
    else:
        pass
    state = session.config.stash.get(PARTITION_STATE_KEY, None)
    if (
        exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
        and session.config.getoption("--allow-empty-partition")
        and state is not None
        and state.skipped_any
        and not session.testsfailed
        and not session.shouldfail
        and not session.shouldstop
    ):
        if probe_unpartitioned_collection_has_tests(session.config):
            session.exitstatus = pytest.ExitCode.OK
        else:
            pass
    else:
        pass
