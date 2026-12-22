# SPDX-License-Identifier: Apache-2.0
"""Oversized test-file planning and fixture-scope classification for CI partitioning."""

from __future__ import annotations

import hashlib
import inspect
import os
import unittest
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from sglang.test.ci.ci_register import CIRegistry, HWBackend, auto_partition

SPLIT_TARGET_RATIO = 0.45
MIN_OVERSIZED_FILE_SECONDS = 30.0
SHARED_FIXTURE_SCOPES = frozenset({"session", "package", "module"})
NON_SPLIT_MARKER_NAME = "no_partition_split"
NON_REPO_PATH_PARTS = frozenset({".venv", "venv", "site-packages", "dist-packages"})
MODULE_SETUP_TEARDOWN_NAMES = frozenset(
    {"setup_module", "teardown_module", "setUpModule", "tearDownModule"}
)
CLASS_SETUP_TEARDOWN_NAMES = frozenset(
    {"setup_class", "teardown_class", "setUpClass", "tearDownClass"}
)
UNITTEST_BASE_CLASSES: tuple[type, ...] = (
    object,
    unittest.TestCase,
    unittest.IsolatedAsyncioTestCase,
)


@dataclass(frozen=True, kw_only=True)
class PartitionPlan:
    selected_relative_paths: frozenset[str]
    unselected_relative_paths: frozenset[str]
    oversized_relative_paths: frozenset[str]
    fixture_plugin_relative_paths: frozenset[str]
    normal_loads: tuple[float, ...]
    file_durations: dict[str, float]
    item_durations: dict[str, float]
    disable_ignore_collect: bool


def partition_whole_files(
    relative_paths: set[str],
    file_durations: dict[str, float],
    partition_id: int,
    partition_size: int,
) -> set[str]:
    """Partition file paths whole using sglang auto_partition."""
    test_files = [
        CIRegistry(
            backend=HWBackend.CPU,
            filename=file_path,
            est_time=file_durations.get(file_path, 1.0),
        )
        for file_path in sorted(relative_paths)
    ]
    return {
        test_file.filename
        for test_file in auto_partition(test_files, partition_id, partition_size)
    }


def group_duration_estimates(
    relative_path: str,
    item_durations: dict[str, float],
    class_keys: set[str] | None = None,
) -> dict[str, float]:
    """Sum pinned timings by function or class independently of worker parameter IDs."""
    prefix = f"{relative_path}::"
    group_durations: dict[str, float] = defaultdict(float)
    for nodeid, duration in item_durations.items():
        if nodeid.startswith(prefix):
            function_key = nodeid.partition("[")[0]
            parent_key = function_key.rpartition("::")[0]
            group_key = (
                parent_key if class_keys and parent_key in class_keys else function_key
            )
            group_durations[group_key] += duration
        else:
            pass
    return group_durations


def plan_normal_and_oversized_files(
    all_relative_paths: set[str],
    file_durations: dict[str, float],
    item_durations: dict[str, float],
    partition_id: int,
    partition_size: int,
) -> tuple[set[str], set[str], set[str], tuple[float, ...]]:
    """Separate oversized files from normal files and assign normal files by LPT."""
    total_estimated = sum(file_durations.get(path, 1.0) for path in all_relative_paths)
    split_threshold = max(
        MIN_OVERSIZED_FILE_SECONDS,
        SPLIT_TARGET_RATIO * (total_estimated / partition_size),
    )
    oversized_relative_paths = {
        path
        for path in all_relative_paths
        if partition_size > 1 and file_durations.get(path, 1.0) > split_threshold
    }
    if not oversized_relative_paths:
        selected_paths = partition_whole_files(
            all_relative_paths, file_durations, partition_id, partition_size
        )
        unselected_paths = all_relative_paths - selected_paths
        return selected_paths, unselected_paths, set(), (0.0,) * partition_size
    else:
        pass

    normal_relative_paths = all_relative_paths - oversized_relative_paths
    provisional_oversized_units: list[tuple[str, float]] = []
    for path in sorted(oversized_relative_paths):
        function_durations = group_duration_estimates(path, item_durations)
        if function_durations:
            provisional_oversized_units.extend(sorted(function_durations.items()))
        else:
            provisional_oversized_units.append((path, file_durations.get(path, 1.0)))

    loads = [0.0] * partition_size
    for _unused, weight in sorted(
        provisional_oversized_units, key=lambda unit: (-unit[1], unit[0])
    ):
        bucket = min(range(partition_size), key=loads.__getitem__)
        loads[bucket] += weight

    normal_assignments: list[set[str]] = [set() for _ in range(partition_size)]
    normal_loads = [0.0] * partition_size
    for path in sorted(
        normal_relative_paths,
        key=lambda candidate: (-file_durations.get(candidate, 1.0), candidate),
    ):
        estimated = file_durations.get(path, 1.0)
        bucket = min(range(partition_size), key=loads.__getitem__)
        normal_assignments[bucket].add(path)
        loads[bucket] += estimated
        normal_loads[bucket] += estimated

    selected_normal = normal_assignments[partition_id]
    return (
        selected_normal,
        normal_relative_paths - selected_normal,
        oversized_relative_paths,
        tuple(normal_loads),
    )


def is_repo_fixture(
    fixture_definition: pytest.FixtureDef[object], rootpath: Path
) -> bool:
    """Return True if fixture_definition originates inside rootpath outside venvs."""
    resolved_root = rootpath.resolve()
    target = inspect.unwrap(fixture_definition.func)
    raw_path = inspect.getsourcefile(target)
    if raw_path is None and inspect.isfunction(target):
        raw_path = target.__code__.co_filename
    else:
        pass
    if raw_path is None:
        return False
    else:
        pass
    resolved = Path(raw_path).resolve()
    if not resolved.is_relative_to(resolved_root):
        return False
    else:
        relative_parts = resolved.relative_to(resolved_root).parts
        return not any(part in NON_REPO_PATH_PARTS for part in relative_parts)


def has_module_setup_teardown(item: pytest.Function) -> bool:
    """Return True if the item's module defines xunit or unittest module fixtures."""
    module_namespace = vars(item.module)
    if any(
        callable(module_namespace.get(name)) for name in MODULE_SETUP_TEARDOWN_NAMES
    ):
        return True
    else:
        return any(
            name.startswith(
                ("_xunit_setup_module_fixture_", "_unittest_setUpModule_fixture_")
            )
            for name in item.fixturenames
        )


def has_class_setup_teardown(item: pytest.Function) -> bool:
    """Return True if the item's class defines xunit or unittest class fixtures."""
    if any(
        fixture_name.startswith("_xunit_setup_class_fixture_")
        for fixture_name in item.fixturenames
    ):
        return True
    elif item.cls is None:
        return False
    else:
        for base in item.cls.__mro__:
            if base in UNITTEST_BASE_CLASSES:
                continue
            else:
                pass
            base_namespace = vars(base)
            if any(
                name in base_namespace and base_namespace[name] is not None
                for name in CLASS_SETUP_TEARDOWN_NAMES
            ):
                return True
            else:
                pass
        return False


def classify_file_split_mode(file_items: Sequence[pytest.Item], rootpath: Path) -> str:
    """Choose the finest safe splitting granularity ('file', 'class', or 'function')."""
    if not file_items:
        return "file"
    else:
        pass
    has_class_scope = False
    for item in file_items:
        if item.get_closest_marker(NON_SPLIT_MARKER_NAME) is not None:
            return "file"
        else:
            pass
        for marker in item.iter_markers(name="asyncio"):
            loop_scope = marker.kwargs.get("loop_scope")
            if loop_scope in SHARED_FIXTURE_SCOPES:
                return "file"
            elif loop_scope == "class":
                has_class_scope = True
            else:
                pass
        if not isinstance(item, pytest.Function):
            return "file"
        elif has_module_setup_teardown(item):
            return "file"
        else:
            pass
        if has_class_setup_teardown(item):
            has_class_scope = True
        else:
            pass
        # note (0xtoward): read pre-resolved name2fixturedefs because FixtureManager.getfixturedefs changed its second parameter from nodeid in pytest 7.4 to Node in pytest 9.
        fixture_definitions_by_name = (
            item._fixtureinfo.name2fixturedefs
        )  # noqa: leading-underscore
        seen_fixtures: set[str] = set()
        pending = list(item.fixturenames)
        while pending:
            fixture_name = pending.pop()
            if fixture_name in seen_fixtures:
                continue
            else:
                seen_fixtures.add(fixture_name)
            # note (onedaydayy): a fixture requesting its own name delegates to the next outer definition.
            definitions = fixture_definitions_by_name.get(fixture_name) or ()
            if not definitions and fixture_name != "request":
                # note (onedaydayy): pytest 8 leaves what an overridden outer definition requests out of this mapping, so a name without definitions can stand for a shared fixture.
                return "file"
            else:
                pass
            for definition in reversed(definitions):
                if definition.scope != "function" and is_repo_fixture(
                    definition, rootpath
                ):
                    if definition.scope in SHARED_FIXTURE_SCOPES:
                        return "file"
                    elif definition.scope == "class":
                        has_class_scope = True
                    else:
                        pass
                else:
                    pass
                pending.extend(definition.argnames)
                if fixture_name not in definition.argnames:
                    break
                else:
                    pass
    if has_class_scope:
        return "class"
    else:
        return "function"


def build_oversized_units(
    oversized_items_by_file: dict[str, list[pytest.Item]],
    rootpath: Path,
    file_durations: dict[str, float],
    item_durations: dict[str, float],
) -> list[tuple[str, float, list[pytest.Item]]]:
    """Decompose oversized files into safe LPT scheduling units."""
    units: list[tuple[str, float, list[pytest.Item]]] = []
    for relative_path in sorted(oversized_items_by_file):
        file_items = oversized_items_by_file[relative_path]
        file_estimated = file_durations.get(relative_path, 1.0)
        split_mode = classify_file_split_mode(file_items, rootpath)
        if split_mode == "file":
            units.append((relative_path, file_estimated, file_items))
        else:
            grouped: dict[str, list[pytest.Item]] = defaultdict(list)
            for item in file_items:
                class_collector = (
                    item.getparent(pytest.Class) if split_mode == "class" else None
                )
                # note (onedaydayy): shards can order parameters differently, so one index-based ID can name different values and splitting a function can drop a case.
                group_key = (
                    class_collector.nodeid
                    if class_collector is not None
                    else f"{item.parent.nodeid}::{item.originalname}"
                )
                grouped[group_key].append(item)
            group_durations = group_duration_estimates(
                relative_path,
                item_durations,
                set(grouped) if split_mode == "class" else None,
            )
            fallback_seconds = max(1.0, file_estimated / len(grouped))
            for group_key in sorted(grouped):
                group_items = grouped[group_key]
                group_weight = group_durations.get(group_key, fallback_seconds)
                units.append((group_key, group_weight, group_items))
    return units


def select_oversized_item_ids(
    oversized_items_by_file: dict[str, list[pytest.Item]],
    rootpath: Path,
    plan: PartitionPlan,
    partition_id: int,
    partition_size: int,
) -> set[int]:
    """Select object IDs of oversized-file items assigned to partition_id."""
    units = build_oversized_units(
        oversized_items_by_file, rootpath, plan.file_durations, plan.item_durations
    )
    loads = list(plan.normal_loads)
    selected_ids: set[int] = set()
    for _, unit_weight, unit_items in sorted(
        units, key=lambda unit: (-unit[1], unit[0])
    ):
        bucket = min(range(partition_size), key=loads.__getitem__)
        loads[bucket] += unit_weight
        if bucket == partition_id:
            selected_ids.update(id(unit_item) for unit_item in unit_items)
        else:
            pass
    return selected_ids


def compute_planned_keep_mask(
    items: list[pytest.Item],
    item_paths: list[str],
    plan: PartitionPlan,
    rootpath: Path,
    partition_id: int,
    partition_size: int,
) -> list[bool]:
    """Compute item keep mask covering normal, oversized, and fallback items."""
    oversized_items_by_file: dict[str, list[pytest.Item]] = defaultdict(list)
    for item, relative_path in zip(items, item_paths):
        if relative_path in plan.oversized_relative_paths:
            oversized_items_by_file[relative_path].append(item)
        else:
            pass
    selected_oversized_ids = (
        select_oversized_item_ids(
            oversized_items_by_file, rootpath, plan, partition_id, partition_size
        )
        if oversized_items_by_file
        else set()
    )
    keep_mask: list[bool] = []
    for item, relative_path in zip(items, item_paths):
        if relative_path in plan.selected_relative_paths:
            keep_mask.append(True)
        elif relative_path in plan.unselected_relative_paths:
            keep_mask.append(False)
        elif relative_path in plan.oversized_relative_paths:
            keep_mask.append(id(item) in selected_oversized_ids)
        else:
            digest = hashlib.sha256(os.fsencode(relative_path)).digest()[:8]
            keep_mask.append(
                int.from_bytes(digest, "big") % partition_size == partition_id
            )
    return keep_mask
