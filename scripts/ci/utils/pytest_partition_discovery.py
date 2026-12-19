# SPDX-License-Identifier: Apache-2.0
"""Filesystem discovery and path resolution for pre-collection partitioning."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from _pytest.pathlib import fnmatch_ex


def normalized_path(path: Path) -> Path:
    return Path(os.path.normpath(os.fspath(path)))


def in_tree_relative_path(candidate_path: Path, rootpath: Path) -> str | None:
    candidate = normalized_path(candidate_path)
    root = normalized_path(rootpath)
    resolved_root = rootpath.resolve()
    if candidate.is_relative_to(root):
        return candidate.relative_to(root).as_posix()
    elif candidate.is_relative_to(resolved_root):
        return candidate.relative_to(resolved_root).as_posix()
    else:
        return None


def ancestor_directories(file_path: Path, stop_directory: Path) -> set[Path]:
    ancestors: set[Path] = set()
    current, stop = file_path.parent, normalized_path(stop_directory)
    while True:
        ancestors.add(current)
        if current == stop or current.parent == current:
            return ancestors
        else:
            current = current.parent


def build_module_search_roots(rootpath: Path, invocation_directory: Path) -> list[Path]:
    """Build ordered, deduplicated module search roots."""
    raw_roots = [
        rootpath,
        invocation_directory,
        *(Path(entry) if entry else invocation_directory for entry in sys.path),
    ]
    return list(dict.fromkeys(normalized_path(root) for root in raw_roots))


def resolve_module_path(
    module_name: str,
    search_roots: Sequence[Path],
    base_file: Path | None = None,
    level: int = 0,
) -> Path | None:
    parts = [part for part in module_name.split(".") if part]
    if level == 0 and parts and parts[0] in sys.stdlib_module_names:
        return None
    elif level > 0 and (base_file is None or level - 1 >= len(base_file.parents)):
        return None
    else:
        roots = [base_file.parents[level - 1]] if level > 0 else search_roots
    candidates = (
        [roots[0] / "__init__.py"]
        if level > 0 and not parts
        else (
            (
                candidate_path
                for root_directory in roots
                for candidate_path in (
                    root_directory.joinpath(*parts[:-1], f"{parts[-1]}.py"),
                    root_directory.joinpath(*parts, "__init__.py"),
                )
            )
            if parts
            else ()
        )
    )
    matched = next((path for path in candidates if path.is_file()), None)
    return None if matched is None else normalized_path(matched)


def discover_partition_inputs(
    config: pytest.Config,
) -> tuple[dict[str, Path], set[Path], set[Path], set[Path], Path] | None:
    """Discover candidate test files, conftests, and non-skippable directories."""
    rootpath = normalized_path(config.rootpath)
    raw_invocation = normalized_path(config.invocation_params.dir)
    if not raw_invocation.is_relative_to(
        rootpath
    ) and raw_invocation.resolve().is_relative_to(rootpath.resolve()):
        invocation = rootpath / raw_invocation.resolve().relative_to(rootpath.resolve())
    else:
        invocation = raw_invocation
    targets = (
        list(config.args) or list(config.getini("testpaths")) or [os.fspath(invocation)]
    )
    python_files = tuple(config.getini("python_files"))
    norecursedirs = tuple(config.getini("norecursedirs"))
    use_conftest = not bool(config.getoption("noconftest", default=False))
    files: dict[str, Path] = {}
    scanned_roots: set[Path] = set()
    conftests: set[Path] = set()
    non_skippable_directories: set[Path] = set()
    for raw_target in targets:
        raw_path = Path(raw_target.split("::", 1)[0])
        combined = normalized_path(
            raw_path if raw_path.is_absolute() else invocation / raw_path
        )
        relative_target = in_tree_relative_path(combined, rootpath)
        if relative_target is None:
            return None
        else:
            candidate = rootpath / relative_target
        if use_conftest:
            conftests.update(
                conftest
                for directory in [candidate, *ancestor_directories(candidate, rootpath)]
                if (conftest := directory / "conftest.py").is_file()
            )
        else:
            pass
        if candidate.is_file():
            files[relative_target] = candidate
        elif candidate.is_dir():
            scanned_roots.add(candidate)
            for directory_path, directory_names, filenames in os.walk(
                candidate, followlinks=False
            ):
                current_directory = Path(directory_path)
                directory_names[:] = [
                    name
                    for name in sorted(directory_names)
                    if not any(
                        fnmatch_ex(pattern, current_directory / name)
                        for pattern in norecursedirs
                    )
                ]
                if use_conftest and "conftest.py" in filenames:
                    conftests.add(current_directory / "conftest.py")
                else:
                    pass
                for filename in sorted(filenames):
                    file_path = current_directory / filename
                    if any(fnmatch_ex(pattern, file_path) for pattern in python_files):
                        files[
                            in_tree_relative_path(file_path, rootpath)
                            or file_path.as_posix()
                        ] = file_path
                    elif filename not in {
                        "conftest.py",
                        "__init__.py",
                    } and not filename.endswith(".pyc"):
                        non_skippable_directories.add(current_directory)
                        non_skippable_directories.update(
                            ancestor_directories(current_directory, rootpath)
                        )
                    else:
                        pass
        else:
            continue
    return files, scanned_roots, conftests, non_skippable_directories, invocation
