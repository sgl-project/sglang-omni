# SPDX-License-Identifier: Apache-2.0
"""AST rule detecting if TYPE_CHECKING blocks in sglang_omni.

Used by scripts/check_coding_style.py. Read AGENTS.md before fixing violations.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace

TYPING_MODULES = frozenset({"typing", "typing_extensions"})


@dataclass(frozen=True, kw_only=True)
class TypingScope:
    typing_modules: frozenset[str] = frozenset()
    guard_names: frozenset[str] = frozenset()

    def without_names(self, shadowed_names: set[str]) -> TypingScope:
        if not shadowed_names:
            return self
        else:
            return replace(
                self,
                typing_modules=self.typing_modules - shadowed_names,
                guard_names=self.guard_names - shadowed_names,
            )


def target_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    elif isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(target_names(element) for element in target.elts))
    elif isinstance(target, ast.Starred):
        return target_names(target.value)
    else:
        return set()


def parameter_names(arguments: ast.arguments) -> set[str]:
    all_params = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
    names = {parameter.arg for parameter in all_params}
    for extra in (arguments.vararg, arguments.kwarg):
        if extra is not None:
            names.add(extra.arg)
        else:
            pass
    return names


def is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def is_type_checking_reference(node: ast.AST, scope: TypingScope) -> bool:
    if isinstance(node, ast.Name):
        return node.id in scope.guard_names
    elif (
        isinstance(node, ast.Attribute)
        and node.attr == "TYPE_CHECKING"
        and isinstance(node.value, ast.Name)
        and node.value.id in scope.typing_modules
    ):
        return True
    else:
        return False


def is_positive_type_checking_guard(node: ast.AST, scope: TypingScope) -> bool:
    if is_type_checking_reference(node, scope):
        return True
    elif (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and len(node.comparators) == 1
        and isinstance(node.ops[0], (ast.Is, ast.Eq))
    ):
        comparator = node.comparators[0]
        return (
            is_type_checking_reference(node.left, scope)
            and is_true_constant(comparator)
        ) or (
            is_true_constant(node.left)
            and is_type_checking_reference(comparator, scope)
        )
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(
            is_positive_type_checking_guard(value, scope) for value in node.values
        )
    else:
        return False


def apply_import_to_scope(
    statement: ast.Import | ast.ImportFrom, scope: TypingScope
) -> TypingScope:
    typing_modules = set(scope.typing_modules)
    guard_names = set(scope.guard_names)
    for alias in statement.names:
        if alias.name == "*":
            continue
        else:
            pass
        bound_name = (
            alias.asname if alias.asname is not None else alias.name.split(".")[0]
        )
        typing_modules.discard(bound_name)
        guard_names.discard(bound_name)
        if isinstance(statement, ast.Import) and alias.name in TYPING_MODULES:
            typing_modules.add(bound_name)
        elif (
            isinstance(statement, ast.ImportFrom)
            and statement.level == 0
            and statement.module in TYPING_MODULES
            and alias.name == "TYPE_CHECKING"
        ):
            guard_names.add(bound_name)
        else:
            pass
    return TypingScope(
        typing_modules=frozenset(typing_modules),
        guard_names=frozenset(guard_names),
    )


def scan_statements(
    statements: list[ast.stmt],
    scope: TypingScope,
    findings: list[tuple[int, int, str]],
) -> TypingScope:
    current_scope = scope
    for statement in statements:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            current_scope = apply_import_to_scope(statement, current_scope)
        elif isinstance(statement, ast.Assign):
            assigned_names = set().union(
                *(target_names(target) for target in statement.targets)
            )
            current_scope = current_scope.without_names(assigned_names)
        elif isinstance(statement, ast.AnnAssign):
            current_scope = current_scope.without_names(target_names(statement.target))
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner_scope = current_scope.without_names(parameter_names(statement.args))
            scan_statements(statement.body, inner_scope, findings)
            current_scope = current_scope.without_names({statement.name})
        elif isinstance(statement, ast.ClassDef):
            scan_statements(statement.body, current_scope, findings)
            current_scope = current_scope.without_names({statement.name})
        elif isinstance(statement, ast.If):
            if is_positive_type_checking_guard(statement.test, current_scope):
                findings.append(
                    (statement.lineno, statement.col_offset + 1, "TYPE_CHECKING")
                )
            else:
                pass
            body_scope = scan_statements(statement.body, current_scope, findings)
            else_scope = scan_statements(statement.orelse, current_scope, findings)
            current_scope = (
                body_scope
                if not statement.orelse
                else TypingScope(
                    typing_modules=body_scope.typing_modules
                    | else_scope.typing_modules,
                    guard_names=body_scope.guard_names | else_scope.guard_names,
                )
            )
        elif isinstance(statement, (ast.For, ast.AsyncFor)):
            loop_scope = current_scope.without_names(target_names(statement.target))
            scan_statements(statement.body, loop_scope, findings)
            scan_statements(statement.orelse, loop_scope, findings)
            current_scope = loop_scope
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            with_scope = current_scope
            for item in statement.items:
                if item.optional_vars is not None:
                    with_scope = with_scope.without_names(
                        target_names(item.optional_vars)
                    )
                else:
                    pass
            scan_statements(statement.body, with_scope, findings)
            current_scope = with_scope
        elif isinstance(statement, ast.While):
            scan_statements(statement.body, current_scope, findings)
            scan_statements(statement.orelse, current_scope, findings)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            body_scope = scan_statements(statement.body, current_scope, findings)
            for handler in statement.handlers:
                handler_scope = (
                    current_scope.without_names({handler.name})
                    if handler.name is not None
                    else current_scope
                )
                scan_statements(handler.body, handler_scope, findings)
            scan_statements(statement.orelse, body_scope, findings)
            scan_statements(statement.finalbody, current_scope, findings)
            current_scope = body_scope
        else:
            pass
    return current_scope


def check_no_type_checking_tree(tree: ast.Module) -> list[tuple[int, int, str]]:
    findings: list[tuple[int, int, str]] = []
    scan_statements(tree.body, TypingScope(), findings)
    return sorted(findings)


def check_no_type_checking_source(source: str) -> list[tuple[int, int, str]]:
    return check_no_type_checking_tree(ast.parse(source))
