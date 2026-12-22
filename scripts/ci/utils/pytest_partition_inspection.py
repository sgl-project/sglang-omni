# SPDX-License-Identifier: Apache-2.0
"""Static hook and plugin AST inspection for pre-collection partitioning."""

from __future__ import annotations

import ast
import os
from collections.abc import Collection, Sequence
from pathlib import Path
from types import ModuleType

import pluggy
import pytest

if __package__:
    from scripts.ci.utils.pytest_partition_discovery import resolve_module_path
else:
    from pytest_partition_discovery import resolve_module_path

OWN_PLUGIN_MODULES = frozenset(
    {"pytest_partition", "scripts.ci.utils.pytest_partition"}
)
CUSTOM_COLLECTOR_HOOK_NAMES = frozenset(
    {
        "pytest_collect_file",
        "pytest_collect_directory",
        "pytest_collection_modifyitems",
        "pytest_pycollect_makemodule",
    }
)
ITEM_LOCAL_DECLARATION = "PYTEST_PARTITION_ITEM_LOCAL"
MODULE_PLUGIN_NAMES = frozenset({"pytest_plugins", "__getattr__"})
DYNAMIC_BIND_CALLS = frozenset(
    {
        name
        for base in ("globals", "locals", "vars", "exec", "eval", "setattr")
        for name in (base, f"builtins.{base}")
    }
)
WATCHED_HOOK_PARAMETERS = frozenset(
    {
        "config",
        "early_config",
        "session",
        "collector",
        "parent",
        "node",
        "item",
        "pluginmanager",
    }
)
SAFE_CONFIG_ATTRIBUTES = frozenset({"getoption", "getini", "stash", "option"})


def matches_hook_name(name: str, hooks: frozenset[str] | None) -> bool:
    return name in hooks if hooks is not None else name.startswith("pytest_")


def dotted_expression_name(expression: ast.expr) -> str | None:
    parts: list[str] = []
    current = expression
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    else:
        return None


def is_false_guard(test: ast.expr) -> bool:
    return (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
        or (isinstance(test, ast.Constant) and test.value is False)
    )


def module_scope_statements(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    statements: list[ast.stmt] = []
    stack: list[ast.stmt] = list(reversed(body))
    while stack:
        statement = stack.pop()
        if isinstance(statement, ast.If):
            branches = (
                statement.orelse
                if is_false_guard(statement.test)
                else [*statement.body, *statement.orelse]
            )
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            branches = [
                *statement.body,
                *(s for handler in statement.handlers for s in handler.body),
                *statement.orelse,
                *statement.finalbody,
            ]
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            branches = list(statement.body)
        elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            branches = [*statement.body, *statement.orelse]
        elif isinstance(statement, ast.Match):
            branches = [s for case in statement.cases for s in case.body]
        else:
            statements.append(statement)
            continue
        stack.extend(reversed(branches))
    return statements


def hook_may_register_plugins(
    statement: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    if statement.args.vararg is not None or statement.args.kwarg is not None:
        return True
    else:
        watched = {
            arg.arg
            for arg in (
                *statement.args.posonlyargs,
                *statement.args.args,
                *statement.args.kwonlyargs,
            )
            if arg.arg in WATCHED_HOOK_PARAMETERS
        }
    if "pluginmanager" in watched:
        return True
    elif not watched:
        return False
    else:
        safe_attributes = (
            SAFE_CONFIG_ATTRIBUTES | {"hook"}
            if statement.name == "pytest_collection_modifyitems"
            else SAFE_CONFIG_ATTRIBUTES
        )
        parents: dict[ast.AST, ast.AST] = {
            child: parent
            for root in statement.body
            for parent in ast.walk(root)
            for child in ast.iter_child_nodes(parent)
        }
        for root in statement.body:
            for node in ast.walk(root):
                if (
                    isinstance(node, ast.Call)
                    and dotted_expression_name(node.func) in DYNAMIC_BIND_CALLS
                ):
                    return True
                elif isinstance(node, ast.Name) and node.id in watched:
                    parent = parents.get(node)
                    if (
                        node.id in {"config", "early_config"}
                        and isinstance(parent, ast.Attribute)
                        and parent.value is node
                        and isinstance(parent.ctx, ast.Load)
                        and parent.attr in safe_attributes
                    ):
                        continue
                    elif (
                        node.id not in {"config", "early_config"}
                        and isinstance(parent, ast.Attribute)
                        and parent.value is node
                        and parent.attr == "config"
                    ):
                        grandparent = parents.get(parent)
                        if (
                            isinstance(grandparent, ast.Attribute)
                            and grandparent.value is parent
                            and isinstance(grandparent.ctx, ast.Load)
                            and grandparent.attr in safe_attributes
                        ):
                            continue
                        else:
                            return True
                    else:
                        return True
                else:
                    pass
        return False


def declares_item_local_selection(tree: ast.Module) -> bool:
    """Accept one module-level PYTEST_PARTITION_ITEM_LOCAL = True that nothing else rebinds."""
    # note (onedaydayy): the registered hook is judged by the module's final value, so a declaration that is reassigned, deleted or set conditionally must not count here either.
    declarations = 0
    for statement in tree.body:
        match statement:
            case ast.Assign(
                targets=[ast.Name(id=name)], value=ast.Constant(value=True)
            ) | ast.AnnAssign(
                target=ast.Name(id=name), value=ast.Constant(value=True)
            ) if name == ITEM_LOCAL_DECLARATION:
                declarations += 1
            case _:
                pass
    bindings = sum(
        (
            isinstance(node, ast.Name)
            and node.id == ITEM_LOCAL_DECLARATION
            and not isinstance(node.ctx, ast.Load)
        )
        or (
            isinstance(node, ast.alias)
            and (node.asname or node.name) == ITEM_LOCAL_DECLARATION
        )
        for node in ast.walk(tree)
    )
    return declarations == 1 and bindings == 1


def module_exposes_hook(
    module_path: Path,
    symbol_name: str | None,
    target_hooks: frozenset[str] | None,
    search_roots: Sequence[Path],
    visited: set[tuple[Path, str | None]],
) -> bool:
    if (module_path, symbol_name) in visited:
        return False
    else:
        visited.add((module_path, symbol_name))
    try:
        tree = ast.parse(module_path.read_bytes(), filename=os.fspath(module_path))
    except (OSError, SyntaxError):
        return True
    guarded_names = MODULE_PLUGIN_NAMES if target_hooks is None else {"__getattr__"}
    if symbol_name is None and any(
        (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "__getattr__"
        )
        or (isinstance(node, ast.Name) and node.id in guarded_names)
        for node in ast.walk(tree)
    ):
        return True
    else:
        local_roots = [*search_roots, module_path.parent]
        imported_modules: dict[str, Path] = {}
        found_symbol = False

    def is_tracked(name: str) -> bool:
        return (
            name == symbol_name
            if symbol_name is not None
            else name.startswith("pytest_") and name != "pytest_plugins"
        )

    def check(path: Path, name: str | None) -> bool:
        return module_exposes_hook(path, name, target_hooks, search_roots, visited)

    def resolve_local(module_name: str, level: int = 0) -> Path | None:
        return resolve_module_path(module_name, local_roots, module_path, level)

    if target_hooks is not None and declares_item_local_selection(tree):
        function_hooks = target_hooks - {"pytest_collection_modifyitems"}
    else:
        function_hooks = target_hooks

    for statement in module_scope_statements(tree.body):
        if isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and is_tracked(statement.name):
            found_symbol = True
            if matches_hook_name(statement.name, function_hooks) or (
                target_hooks is not None
                and (
                    bool(statement.decorator_list)
                    or hook_may_register_plugins(statement)
                )
            ):
                return True
            else:
                pass
        elif isinstance(statement, ast.ClassDef) and is_tracked(statement.name):
            return True
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                found_symbol = found_symbol or symbol_name == bound
                resolved = resolve_local(alias.name if alias.asname else bound)
                if resolved is not None:
                    imported_modules[bound] = resolved
                else:
                    pass
        elif isinstance(statement, ast.ImportFrom):
            if (
                target_hooks is None
                and symbol_name is None
                and statement.module == "pytest"
                and any(alias.name != "fixture" for alias in statement.names)
            ):
                return True
            else:
                imported_path = resolve_local(statement.module or "", statement.level)
                is_init = imported_path is None or imported_path.name == "__init__.py"
            for alias in statement.names:
                bound = alias.asname or alias.name
                if alias.name == "*":
                    if (
                        target_hooks is None
                        or symbol_name is not None
                        or imported_path is None
                        or check(imported_path, None)
                    ):
                        return True
                    else:
                        continue
                elif is_tracked(bound):
                    found_symbol = True
                    if (
                        matches_hook_name(bound, target_hooks)
                        or imported_path is None
                        or check(imported_path, alias.name)
                    ):
                        return True
                    else:
                        pass
                elif is_init:
                    prefix = f"{statement.module}." if statement.module else ""
                    submodule = resolve_local(f"{prefix}{alias.name}", statement.level)
                    if submodule is not None:
                        imported_modules[bound] = submodule
                    else:
                        pass
                else:
                    pass
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            tracked = [
                node.id
                for target in (
                    [statement.target]
                    if isinstance(statement, ast.AnnAssign)
                    else statement.targets
                )
                for node in ast.walk(target)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and is_tracked(node.id)
            ]
            if not tracked:
                continue
            else:
                found_symbol = True
                value = statement.value
            if any(matches_hook_name(name, target_hooks) for name in tracked) or (
                isinstance(value, ast.Name) and check(module_path, value.id)
            ):
                return True
            elif isinstance(value, (ast.Constant, ast.Name)) or value is None:
                continue
            elif (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id in imported_modules
            ):
                if check(imported_modules[value.value.id], value.attr):
                    return True
                else:
                    pass
            else:
                return True
        else:
            pass
    return symbol_name is not None and not found_symbol


def has_active_custom_collector_hooks(config: pytest.Config) -> bool:
    """Detect registered hooks that can change collection or selection."""
    return any(
        isinstance(
            caller := vars(config.pluginmanager.hook).get(hook_name),
            pluggy.HookCaller,
        )
        and any(
            not hook_implementation.function.__module__.startswith("_pytest.")
            and hook_implementation.function.__module__ not in OWN_PLUGIN_MODULES
            and not (
                hook_name == "pytest_collection_modifyitems"
                and isinstance(hook_implementation.plugin, ModuleType)
                and vars(hook_implementation.plugin).get(ITEM_LOCAL_DECLARATION) is True
                and vars(hook_implementation.plugin).get(hook_name)
                is hook_implementation.function
            )
            for hook_implementation in caller.get_hookimpls()
        )
        for hook_name in CUSTOM_COLLECTOR_HOOK_NAMES
    )


def has_custom_collector_hooks(
    config: pytest.Config,
    conftest_paths: Collection[Path],
    search_roots: Sequence[Path],
) -> bool:
    """Detect active or conftest-defined hooks that can change collection or selection."""
    visited: set[tuple[Path, str | None]] = set()
    return has_active_custom_collector_hooks(config) or any(
        module_exposes_hook(
            path, None, CUSTOM_COLLECTOR_HOOK_NAMES, search_roots, visited
        )
        for path in conftest_paths
    )
