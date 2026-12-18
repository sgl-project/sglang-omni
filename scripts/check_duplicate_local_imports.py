#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lint function-local imports that duplicate an unconditional module-scope import.

Every Python file under sglang_omni/ is in scope, including files added later.
Vendor copies under sglang_omni/vendor/ are ignored. There is no noqa
exemption.

Checking does not rewrite files. Read AGENTS.md for repository coding style
guidelines.
"""

from __future__ import annotations

import argparse
import ast
import sys
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "sglang_omni"
VENDOR_ROOT = SOURCE_ROOT / "vendor"
AGENTS_DOC = "AGENTS.md"


@dataclass(frozen=True, kw_only=True)
class ImportBinding:
    kind: str
    level: int
    module: str
    imported_name: str
    bound_name: str
    line_number: int

    def target_key(self) -> tuple[str, int, str, str]:
        return (self.kind, self.level, self.module, self.imported_name)


@dataclass(frozen=True, kw_only=True)
class Violation:
    path: Path
    line_number: int
    column: int
    import_statement: str
    module_line_number: int


def repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()
    else:
        pass


def is_in_scope(path: Path) -> bool:
    resolved = path.resolve()
    if not resolved.is_relative_to(SOURCE_ROOT):
        return False
    elif resolved.is_relative_to(VENDOR_ROOT):
        return False
    else:
        return resolved.suffix == ".py"


def iter_default_files() -> list[Path]:
    return sorted(path for path in SOURCE_ROOT.rglob("*.py") if is_in_scope(path))


def resolve_targets(raw_paths: list[str]) -> list[Path]:
    if not raw_paths:
        return iter_default_files()
    else:
        return [Path(raw_path) for raw_path in raw_paths if is_in_scope(Path(raw_path))]


def extract_import_bindings(
    node: ast.Import | ast.ImportFrom,
) -> tuple[list[ImportBinding], set[str]]:
    """Extract exact bindings plus any root names from dotted or star imports."""
    bindings: list[ImportBinding] = []
    opaque_names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname is not None:
                bindings.append(
                    ImportBinding(
                        kind="import",
                        level=0,
                        module=alias.name,
                        imported_name="",
                        bound_name=alias.asname,
                        line_number=node.lineno,
                    )
                )
            elif "." not in alias.name:
                bindings.append(
                    ImportBinding(
                        kind="import",
                        level=0,
                        module=alias.name,
                        imported_name="",
                        bound_name=alias.name,
                        line_number=node.lineno,
                    )
                )
            else:
                opaque_names.add(alias.name.split(".", 1)[0])
    else:
        module_name = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                continue
            else:
                pass
            bound_name = alias.asname if alias.asname is not None else alias.name
            bindings.append(
                ImportBinding(
                    kind="from",
                    level=node.level,
                    module=module_name,
                    imported_name=alias.name,
                    bound_name=bound_name,
                    line_number=node.lineno,
                )
            )
    return bindings, opaque_names


def bound_names_from_import(node: ast.Import | ast.ImportFrom) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname is not None:
                names.add(alias.asname)
            else:
                names.add(alias.name.split(".", 1)[0])
    else:
        for alias in node.names:
            if alias.name == "*":
                continue
            else:
                pass
            names.add(alias.asname if alias.asname is not None else alias.name)
    return names


def collect_pattern_bindings(node: ast.AST, names: set[str]) -> None:
    if isinstance(node, ast.MatchAs) and node.name is not None:
        names.add(node.name)
    elif isinstance(node, ast.MatchStar) and node.name is not None:
        names.add(node.name)
    elif isinstance(node, ast.MatchMapping) and node.rest is not None:
        names.add(node.rest)
    else:
        pass


def collect_module_unstable_names(
    statements: list[ast.stmt],
) -> tuple[set[str], bool]:
    """Find names bound conditionally, deleted, caught, or reassigned at module scope."""
    unstable: set[str] = set()
    has_star_import = False
    top_level_imports = {
        id(stmt)
        for stmt in statements
        if isinstance(stmt, (ast.Import, ast.ImportFrom))
    }
    stack: list[ast.AST] = list(statements)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            unstable.add(current.name)
            for decorator in current.decorator_list:
                stack.append(decorator)
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in current.args.defaults + current.args.kw_defaults:
                    if default is not None:
                        stack.append(default)
                    else:
                        pass
            else:
                for base in current.bases:
                    stack.append(base)
                for keyword in current.keywords:
                    stack.append(keyword.value)
            continue
        elif isinstance(current, (ast.Import, ast.ImportFrom)):
            if isinstance(current, ast.ImportFrom) and any(
                alias.name == "*" for alias in current.names
            ):
                has_star_import = True
            else:
                pass
            if id(current) not in top_level_imports:
                unstable.update(bound_names_from_import(current))
            else:
                pass
            continue
        elif isinstance(current, ast.ExceptHandler):
            if current.name is not None:
                unstable.add(current.name)
            else:
                pass
        elif isinstance(current, ast.Name) and isinstance(
            current.ctx, (ast.Store, ast.Del)
        ):
            unstable.add(current.id)
        else:
            collect_pattern_bindings(current, unstable)
        for child in ast.iter_child_nodes(current):
            stack.append(child)
    return unstable, has_star_import


def collect_global_names(tree: ast.Module) -> set[str]:
    """Collect module-level names declared global in any nested scope."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
        else:
            pass
    return names


def collect_module_imports(tree: ast.Module) -> dict[str, ImportBinding]:
    """Collect unconditional module-top-level imports that stay stable."""
    unstable, has_star_import = collect_module_unstable_names(tree.body)
    if has_star_import:
        return {}
    else:
        pass
    bindings: dict[str, ImportBinding] = {}
    ambiguous: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            extracted, opaque = extract_import_bindings(stmt)
            ambiguous.update(opaque)
            for binding in extracted:
                existing = bindings.get(binding.bound_name)
                if existing is None:
                    bindings[binding.bound_name] = binding
                elif existing.target_key() == binding.target_key():
                    pass
                else:
                    ambiguous.add(binding.bound_name)
        else:
            pass
    unstable.update(collect_global_names(tree))
    for name in ambiguous | unstable:
        bindings.pop(name, None)
    return bindings


def node_mutates_import_system(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    ):
        return True
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "reload":
            return True
        elif isinstance(node.func, ast.Name) and node.func.id == "reload":
            return True
        else:
            return False
    else:
        return False


def parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
        names.add(arg.arg)
    if node.args.vararg is not None:
        names.add(node.args.vararg.arg)
    else:
        pass
    if node.args.kwarg is not None:
        names.add(node.args.kwarg.arg)
    else:
        pass
    return names


def format_binding_statement(binding: ImportBinding) -> str:
    if binding.kind == "import":
        if binding.bound_name != binding.module:
            return f"import {binding.module} as {binding.bound_name}"
        else:
            return f"import {binding.module}"
    else:
        prefix = "." * binding.level + binding.module
        if binding.bound_name != binding.imported_name:
            return (
                f"from {prefix} import {binding.imported_name} "
                f"as {binding.bound_name}"
            )
        else:
            return f"from {prefix} import {binding.imported_name}"


def is_name_mangled(name: str) -> bool:
    return name.startswith("__") and not name.endswith("__")


def collect_nested_nonlocals(
    nested_defs: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef],
) -> set[str]:
    names: set[str] = set()
    for nested in nested_defs:
        for node in ast.walk(nested):
            if isinstance(node, ast.Nonlocal):
                names.update(node.names)
            else:
                pass
    return names


def scan_function(
    path: Path,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_imports: dict[str, ImportBinding],
    enclosing_bound: frozenset[str],
    violations: list[Violation],
    enclosing_top_lineno: int,
    in_class: bool,
) -> None:
    non_import_bindings: set[str] = parameter_names(fn_node)
    local_imports: dict[
        str, list[tuple[ast.Import | ast.ImportFrom, ImportBinding]]
    ] = defaultdict(list)
    nested_defs: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
    mutates_imports = False

    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            non_import_bindings.add(current.name)
            nested_defs.append(current)
            for decorator in current.decorator_list:
                stack.append(decorator)
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in current.args.defaults + current.args.kw_defaults:
                    if default is not None:
                        stack.append(default)
                    else:
                        pass
            else:
                for base in current.bases:
                    stack.append(base)
                for keyword in current.keywords:
                    stack.append(keyword.value)
            continue
        elif isinstance(current, (ast.Import, ast.ImportFrom)):
            extracted, opaque = extract_import_bindings(current)
            non_import_bindings.update(opaque)
            for binding in extracted:
                local_imports[binding.bound_name].append((current, binding))
            continue
        elif isinstance(current, ast.ExceptHandler):
            if current.name is not None:
                non_import_bindings.add(current.name)
            else:
                pass
        elif isinstance(current, (ast.Global, ast.Nonlocal)):
            non_import_bindings.update(current.names)
        elif isinstance(current, ast.Name) and isinstance(
            current.ctx, (ast.Store, ast.Del)
        ):
            non_import_bindings.add(current.id)
        else:
            collect_pattern_bindings(current, non_import_bindings)
            if node_mutates_import_system(current):
                mutates_imports = True
            else:
                pass
        for child in ast.iter_child_nodes(current):
            stack.append(child)

    nested_nonlocals = collect_nested_nonlocals(nested_defs)

    if not mutates_imports:
        for bound_name, entries in local_imports.items():
            if (
                bound_name in non_import_bindings
                or bound_name in enclosing_bound
                or bound_name in nested_nonlocals
                or (in_class and is_name_mangled(bound_name))
            ):
                continue
            else:
                pass
            targets = {binding.target_key() for _, binding in entries}
            if len(targets) != 1:
                continue
            else:
                pass
            module_binding = module_imports.get(bound_name)
            if module_binding is None:
                continue
            else:
                pass
            if module_binding.line_number >= enclosing_top_lineno:
                continue
            else:
                pass
            for import_node, binding in entries:
                if (
                    module_binding.target_key() == binding.target_key()
                    and module_binding.line_number < import_node.lineno
                ):
                    violations.append(
                        Violation(
                            path=path,
                            line_number=import_node.lineno,
                            column=import_node.col_offset + 1,
                            import_statement=format_binding_statement(binding),
                            module_line_number=module_binding.line_number,
                        )
                    )
                else:
                    pass
    else:
        pass

    next_enclosing = enclosing_bound | non_import_bindings | frozenset(local_imports)
    for nested in nested_defs:
        if isinstance(nested, ast.ClassDef):
            scan_class(
                path,
                nested,
                module_imports,
                next_enclosing,
                violations,
                enclosing_top_lineno=enclosing_top_lineno,
            )
        else:
            scan_function(
                path,
                nested,
                module_imports,
                next_enclosing,
                violations,
                enclosing_top_lineno=enclosing_top_lineno,
                in_class=in_class,
            )


def scan_class(
    path: Path,
    class_node: ast.ClassDef,
    module_imports: dict[str, ImportBinding],
    enclosing_bound: frozenset[str],
    violations: list[Violation],
    enclosing_top_lineno: int,
) -> None:
    """Descend into methods and nested classes without flagging class attributes."""
    stack: list[ast.AST] = list(class_node.body)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_function(
                path,
                current,
                module_imports,
                enclosing_bound,
                violations,
                enclosing_top_lineno=enclosing_top_lineno,
                in_class=True,
            )
        elif isinstance(current, ast.ClassDef):
            scan_class(
                path,
                current,
                module_imports,
                enclosing_bound,
                violations,
                enclosing_top_lineno=enclosing_top_lineno,
            )
        elif isinstance(current, (ast.Import, ast.ImportFrom)):
            continue
        else:
            for child in ast.iter_child_nodes(current):
                stack.append(child)


def scan_module_body(
    path: Path,
    statements: list[ast.stmt],
    module_imports: dict[str, ImportBinding],
    violations: list[Violation],
) -> None:
    """Find every function and class at module scope, including inside branches."""
    stack: list[ast.AST] = list(statements)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_function(
                path,
                current,
                module_imports,
                frozenset(),
                violations,
                enclosing_top_lineno=current.lineno,
                in_class=False,
            )
        elif isinstance(current, ast.ClassDef):
            scan_class(
                path,
                current,
                module_imports,
                frozenset(),
                violations,
                enclosing_top_lineno=current.lineno,
            )
        else:
            for child in ast.iter_child_nodes(current):
                stack.append(child)


def check_source(path: Path, source: str) -> list[Violation]:
    tree = ast.parse(source, filename=str(path))
    module_imports = collect_module_imports(tree)
    if not module_imports:
        return []
    else:
        pass
    violations: list[Violation] = []
    scan_module_body(path, tree.body, module_imports, violations)
    return sorted(
        violations,
        key=lambda violation: (
            violation.line_number,
            violation.column,
            violation.import_statement,
        ),
    )


def check_file(path: Path) -> list[Violation]:
    with tokenize.open(path) as source_file:
        source = source_file.read()
    return check_source(path, source)


def format_violation(violation: Violation) -> str:
    rel = repo_relative(violation.path)
    return (
        f"{rel}:{violation.line_number}:{violation.column}: "
        f"duplicate local import '{violation.import_statement}' shadows "
        f"module-scope import on line {violation.module_line_number}. "
        f"Reuse the module-scope import if safe. Read {AGENTS_DOC} before fixing."
    )


def report_violations(violations: list[Violation]) -> int:
    if not violations:
        return 0
    else:
        pass
    for violation in violations:
        print(format_violation(violation), file=sys.stderr)
    print(
        f"{len(violations)} duplicate local import(s) found. "
        f"Read {AGENTS_DOC} before fixing.",
        file=sys.stderr,
    )
    return 1


def run_check(paths: list[Path]) -> int:
    violations: list[Violation] = []
    for path in paths:
        try:
            violations.extend(check_file(path))
        except (OSError, UnicodeError) as exc:
            print(f"{path}: failed to read: {exc}", file=sys.stderr)
            return 2
        except SyntaxError as exc:
            print(f"{path}: failed to parse: {exc}", file=sys.stderr)
            return 2
        else:
            pass
    return report_violations(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Python files (defaults to sglang_omni/)",
    )
    args = parser.parse_args(argv)
    targets = resolve_targets(args.paths)
    return run_check(targets)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
