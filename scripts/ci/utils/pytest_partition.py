# SPDX-License-Identifier: Apache-2.0
"""Partition selected pytest files by estimated execution time."""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from sglang.test.ci.ci_register import CIRegistry, HWBackend, auto_partition


@dataclass(frozen=True)
class PartitionPlan:
    selected_files: frozenset[Path]
    unselected_files: frozenset[Path]
    selected_ancestor_dirs: frozenset[Path]
    scanned_roots: frozenset[Path]
    duration_seconds_by_file: dict[str, float]


PARTITION_PLAN_KEY = pytest.StashKey[PartitionPlan]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--auto-partition-id", type=int, required=True)
    parser.addoption("--auto-partition-size", type=int, required=True)
    parser.addoption("--partition-model-file", type=Path, required=True)


def load_duration_model(duration_path: Path) -> dict[str, float]:
    with duration_path.open(encoding="utf-8") as duration_file:
        return json.load(duration_file)


def matches_any_pattern(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def discover_candidate_files(
    config: pytest.Config,
) -> tuple[set[Path], set[Path]] | None:
    rootpath = config.rootpath.resolve()
    invocation_dir = config.invocation_params.dir.resolve()
    raw_targets = list(config.args)
    if not raw_targets:
        testpaths = list(config.getini("testpaths"))
        raw_targets = testpaths if testpaths else [str(invocation_dir)]
    else:
        pass
    python_files = tuple(config.getini("python_files"))
    norecursedirs = tuple(config.getini("norecursedirs"))
    discovered_files: set[Path] = set()
    scanned_roots: set[Path] = set()
    for raw_arg in raw_targets:
        path_text = raw_arg.split("::", 1)[0]
        candidate = Path(path_text)
        if not candidate.is_absolute():
            candidate = invocation_dir / candidate
        else:
            pass
        candidate = candidate.resolve()
        if candidate.is_file():
            if not candidate.is_relative_to(rootpath):
                return None
            else:
                pass
            discovered_files.add(candidate)
        elif candidate.is_dir():
            if not candidate.is_relative_to(rootpath):
                return None
            else:
                pass
            scanned_roots.add(candidate)
            for dirpath, dirnames, filenames in os.walk(candidate, followlinks=False):
                dirnames[:] = sorted(
                    dirname
                    for dirname in dirnames
                    if not matches_any_pattern(dirname, norecursedirs)
                )
                for filename in sorted(filenames):
                    if matches_any_pattern(filename, python_files):
                        discovered_files.add((Path(dirpath) / filename).resolve())
                    else:
                        pass
        else:
            continue
    return discovered_files, scanned_roots


def build_partition_plan(
    config: pytest.Config, partition_id: int, partition_size: int
) -> PartitionPlan | None:
    duration_path: Path = config.getoption("--partition-model-file")
    duration_seconds_by_file = load_duration_model(duration_path)
    discovered = discover_candidate_files(config)
    if discovered is None:
        return None
    else:
        pass
    discovered_files, scanned_roots = discovered
    rootpath = config.rootpath.resolve()
    path_by_rel = {
        file_path.relative_to(rootpath).as_posix(): file_path
        for file_path in discovered_files
    }
    selected_rel_paths = partition_rel_paths(
        set(path_by_rel), duration_seconds_by_file, partition_id, partition_size
    )
    selected_files = frozenset(path_by_rel[rel] for rel in selected_rel_paths)
    unselected_files = frozenset(discovered_files - selected_files)
    selected_ancestor_dirs: set[Path] = set()
    for file_path in selected_files:
        current = file_path.parent
        while True:
            selected_ancestor_dirs.add(current)
            if current == rootpath or current.parent == current:
                break
            else:
                current = current.parent
    return PartitionPlan(
        selected_files=selected_files,
        unselected_files=unselected_files,
        selected_ancestor_dirs=frozenset(selected_ancestor_dirs),
        scanned_roots=frozenset(scanned_roots),
        duration_seconds_by_file=duration_seconds_by_file,
    )


def pytest_configure(config: pytest.Config) -> None:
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
    plan = build_partition_plan(config, partition_id, partition_size)
    if plan is not None:
        config.stash[PARTITION_PLAN_KEY] = plan
    else:
        pass


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    plan = config.stash.get(PARTITION_PLAN_KEY, None)
    if plan is None:
        return None
    else:
        pass
    resolved = collection_path.resolve()
    if resolved in plan.unselected_files:
        return True
    else:
        pass
    if resolved.is_dir() and any(
        resolved == root or resolved.is_relative_to(root) for root in plan.scanned_roots
    ):
        if resolved not in plan.selected_ancestor_dirs:
            return True
        else:
            pass
    else:
        pass
    return None


def partition_rel_paths(
    rel_paths: set[str],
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
        for file_path in sorted(rel_paths)
    ]
    return {
        test_file.filename
        for test_file in auto_partition(test_files, partition_id, partition_size)
    }


def apply_item_selection(
    config: pytest.Config, items: list[pytest.Item], keep_mask: list[bool]
) -> None:
    selected_items: list[pytest.Item] = []
    deselected_items: list[pytest.Item] = []
    for item, keep in zip(items, keep_mask):
        if keep:
            selected_items.append(item)
        else:
            deselected_items.append(item)
    if deselected_items:
        config.hook.pytest_deselected(items=deselected_items)
    else:
        pass
    items[:] = selected_items


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    partition_id = config.getoption("--auto-partition-id")
    partition_size = config.getoption("--auto-partition-size")
    rootpath = config.rootpath.resolve()
    plan = config.stash.get(PARTITION_PLAN_KEY, None)
    if plan is None:
        duration_path: Path = config.getoption("--partition-model-file")
        duration_seconds_by_file = load_duration_model(duration_path)
        file_paths = {
            item.path.resolve().relative_to(rootpath).as_posix() for item in items
        }
        selected_paths = partition_rel_paths(
            file_paths, duration_seconds_by_file, partition_id, partition_size
        )
        apply_item_selection(
            config,
            items,
            [
                item.path.resolve().relative_to(rootpath).as_posix() in selected_paths
                for item in items
            ],
        )
        return
    else:
        pass

    unexpected_rel_paths: set[str] = set()
    for item in items:
        resolved = item.path.resolve()
        if (
            resolved not in plan.selected_files
            and resolved not in plan.unselected_files
        ):
            unexpected_rel_paths.add(resolved.relative_to(rootpath).as_posix())
        else:
            pass
    selected_unexpected_rel_paths = (
        partition_rel_paths(
            unexpected_rel_paths,
            plan.duration_seconds_by_file,
            partition_id,
            partition_size,
        )
        if unexpected_rel_paths
        else set()
    )
    keep_mask: list[bool] = []
    for item in items:
        resolved = item.path.resolve()
        if resolved in plan.selected_files:
            keep_mask.append(True)
        elif resolved in plan.unselected_files:
            keep_mask.append(False)
        else:
            keep_mask.append(
                resolved.relative_to(rootpath).as_posix()
                in selected_unexpected_rel_paths
            )
    apply_item_selection(config, items, keep_mask)
