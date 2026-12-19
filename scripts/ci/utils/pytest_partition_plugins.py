# SPDX-License-Identifier: Apache-2.0
"""Static pytest_plugins declaration classification for pre-collection partitioning."""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

if __package__:
    from scripts.ci.utils.pytest_partition_discovery import resolve_module_path
    from scripts.ci.utils.pytest_partition_inspection import (
        DYNAMIC_BIND_CALLS,
        MODULE_PLUGIN_NAMES,
        dotted_expression_name,
        is_false_guard,
        module_exposes_hook,
    )
else:
    from pytest_partition_discovery import resolve_module_path
    from pytest_partition_inspection import (
        DYNAMIC_BIND_CALLS,
        MODULE_PLUGIN_NAMES,
        dotted_expression_name,
        is_false_guard,
        module_exposes_hook,
    )

PluginDeclarationKind = Literal["none", "fixture_only", "hook_or_unknown"]

PLUGIN_PREFILTER = re.compile(
    rb"pytest_plugins|import(?:[ \t]|\\\r?\n)*\*|\b(?:globals|locals|vars|exec|eval|setattr)\s*\(|\b__getattr__\b|\b__dict__\b"
)


def is_pure_fixture_module(module_name: str, search_roots: Sequence[Path]) -> bool:
    """Resolve a dotted module and verify it defines no hooks or re-exports."""
    module_path = resolve_module_path(module_name, search_roots)
    return module_path is not None and not module_exposes_hook(
        module_path, None, None, search_roots, set()
    )


def classify_pytest_plugins_declaration(
    candidate_path: Path, search_roots: Sequence[Path]
) -> PluginDeclarationKind:
    """Classify a file's module-scope pytest_plugins usage without importing it."""
    try:
        source = candidate_path.read_bytes()
        if PLUGIN_PREFILTER.search(source) is None:
            return "none"
        else:
            tree = ast.parse(source, filename=os.fspath(candidate_path))
    except (OSError, SyntaxError):
        return "none"
    pending: list[tuple[ast.AST, bool]] = [(statement, True) for statement in tree.body]
    static_plugin_names: list[str] = []
    while pending:
        node, is_top_level = pending.pop()
        if isinstance(node, ast.If) and is_false_guard(node.test):
            pending.extend((statement, False) for statement in node.orelse)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in MODULE_PLUGIN_NAMES:
                return "hook_or_unknown"
            else:
                node_children = (
                    node.bases
                    if isinstance(node, ast.ClassDef)
                    else [*node.args.defaults, *node.args.kw_defaults]
                )
                pending.extend(
                    (child, False)
                    for child in (*node_children, *node.decorator_list)
                    if child is not None
                )
        elif isinstance(node, ast.Lambda):
            pending.extend(
                (child, False)
                for child in (*node.args.defaults, *node.args.kw_defaults)
                if child is not None
            )
        elif (
            (
                isinstance(node, (ast.Import, ast.ImportFrom))
                and any(
                    (isinstance(node, ast.ImportFrom) and alias.name == "*")
                    or (alias.asname or alias.name) in MODULE_PLUGIN_NAMES
                    for alias in node.names
                )
            )
            or (
                isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
                and node.name in MODULE_PLUGIN_NAMES
            )
            or (isinstance(node, ast.Name) and node.id in MODULE_PLUGIN_NAMES)
            or (
                isinstance(node, ast.Attribute)
                and node.attr in {"__dict__", *MODULE_PLUGIN_NAMES}
            )
            or (
                isinstance(node, ast.Call)
                and dotted_expression_name(node.func) in DYNAMIC_BIND_CALLS
            )
        ):
            return "hook_or_unknown"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                is_top_level
                and node.value is not None
                and len(targets) == 1
                and isinstance(targets[0], ast.Name)
                and targets[0].id == "pytest_plugins"
            ):
                values = (
                    node.value.elts
                    if isinstance(node.value, (ast.List, ast.Tuple))
                    else [node.value]
                )
                for element in values:
                    if isinstance(element, ast.Constant) and isinstance(
                        element.value, str
                    ):
                        static_plugin_names.append(element.value)
                    else:
                        return "hook_or_unknown"
            else:
                for child in (
                    *targets,
                    *([node.value] if node.value is not None else []),
                ):
                    pending.append((child, False))
        else:
            pending.extend((child, False) for child in ast.iter_child_nodes(node))
    roots = [*search_roots, candidate_path.parent]
    if not static_plugin_names:
        return "none"
    elif all(is_pure_fixture_module(name, roots) for name in static_plugin_names):
        return "fixture_only"
    else:
        return "hook_or_unknown"
