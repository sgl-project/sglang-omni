# SPDX-License-Identifier: Apache-2.0
"""AST rule detecting lazy percent-style formatting in stdlib logger calls.

Used by scripts/check_coding_style.py. Read AGENTS.md before fixing violations.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace

LOGGER_METHODS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "critical",
        "fatal",
        "exception",
        "log",
    }
)
PERCENT_PLACEHOLDER_PATTERN = re.compile(
    r"(?<!%)(?:%%)*%(?:\([^)]+\))?[#0\- +]*(?:\*|\d+)?(?:\.(?:\*|\d*))?[hlL]?[diouxXeEfFgGcrsa]"
)


@dataclass(frozen=True, kw_only=True)
class LoggingScope:
    logging_modules: frozenset[str] = frozenset()
    get_logger_names: frozenset[str] = frozenset()
    logger_type_names: frozenset[str] = frozenset()
    direct_log_functions: tuple[tuple[str, str], ...] = ()
    logger_names: frozenset[str] = frozenset()
    logger_attributes: frozenset[str] = frozenset()

    def without_names(self, shadowed_names: set[str]) -> LoggingScope:
        if not shadowed_names:
            return self
        else:
            direct = tuple(
                item
                for item in self.direct_log_functions
                if item[0] not in shadowed_names
            )
            return replace(
                self,
                logging_modules=self.logging_modules - shadowed_names,
                get_logger_names=self.get_logger_names - shadowed_names,
                logger_type_names=self.logger_type_names - shadowed_names,
                direct_log_functions=direct,
                logger_names=self.logger_names - shadowed_names,
            )

    def merged_with(self, other: LoggingScope) -> LoggingScope:
        merged_direct = dict(self.direct_log_functions)
        merged_direct.update(other.direct_log_functions)
        return replace(
            self,
            logging_modules=self.logging_modules | other.logging_modules,
            get_logger_names=self.get_logger_names | other.get_logger_names,
            logger_type_names=self.logger_type_names | other.logger_type_names,
            direct_log_functions=tuple(sorted(merged_direct.items())),
            logger_names=self.logger_names | other.logger_names,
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
    extras = [item for item in (arguments.vararg, arguments.kwarg) if item is not None]
    all_params = arguments.posonlyargs + arguments.args + arguments.kwonlyargs + extras
    return {parameter.arg for parameter in all_params}


def is_get_logger_call(node: ast.AST, scope: LoggingScope) -> bool:
    if not isinstance(node, ast.Call):
        return False
    elif isinstance(node.func, ast.Name):
        return node.func.id in scope.get_logger_names
    elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return node.func.value.id in scope.logging_modules and node.func.attr in (
            "getLogger",
            "LoggerAdapter",
        )
    else:
        return False


def annotation_mentions_logger(node: ast.AST | None, scope: LoggingScope) -> bool:
    if node is None:
        return False
    elif isinstance(node, ast.Name):
        return node.id in scope.logger_type_names
    elif (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in scope.logging_modules
        and node.attr in ("Logger", "LoggerAdapter")
    ):
        return True
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            parsed = ast.parse(node.value, mode="eval")
        except SyntaxError:
            return False
        else:
            return annotation_mentions_logger(parsed.body, scope)
    else:
        return any(
            annotation_mentions_logger(child, scope)
            for child in ast.iter_child_nodes(node)
        )


def is_logger_receiver(receiver: ast.AST, scope: LoggingScope) -> bool:
    if isinstance(receiver, ast.Name):
        return receiver.id in scope.logging_modules or receiver.id in scope.logger_names
    elif is_get_logger_call(receiver, scope):
        return True
    elif (
        isinstance(receiver, ast.Attribute)
        and isinstance(receiver.value, ast.Name)
        and receiver.value.id in ("self", "cls")
        and receiver.attr in scope.logger_attributes
    ):
        return True
    else:
        return False


def match_lazy_percent_call(call: ast.Call, scope: LoggingScope) -> str | None:
    if isinstance(call.func, ast.Attribute):
        method_name = (
            call.func.attr
            if call.func.attr in LOGGER_METHODS
            and is_logger_receiver(call.func.value, scope)
            else None
        )
    elif isinstance(call.func, ast.Name):
        method_name = dict(scope.direct_log_functions).get(call.func.id)
    else:
        method_name = None

    message_index = 1 if method_name == "log" else 0
    if method_name is None or len(call.args) <= message_index + 1:
        return None
    else:
        message_node = call.args[message_index]
        positional_arguments = call.args[message_index + 1 :]
        if not (
            isinstance(message_node, ast.Constant)
            and isinstance(message_node.value, str)
        ):
            return None
        elif any(
            isinstance(argument, ast.Starred) for argument in positional_arguments
        ):
            return None
        elif PERCENT_PLACEHOLDER_PATTERN.search(message_node.value) is None:
            return None
        else:
            return method_name


def apply_import_to_scope(
    statement: ast.Import | ast.ImportFrom, scope: LoggingScope
) -> LoggingScope:
    logging_modules = set(scope.logging_modules)
    get_logger_names = set(scope.get_logger_names)
    logger_type_names = set(scope.logger_type_names)
    direct_log_functions = dict(scope.direct_log_functions)
    logger_names = set(scope.logger_names)

    for alias in [item for item in statement.names if item.name != "*"]:
        bound_name = (
            alias.asname if alias.asname is not None else alias.name.split(".")[0]
        )
        logging_modules.discard(bound_name)
        get_logger_names.discard(bound_name)
        logger_type_names.discard(bound_name)
        direct_log_functions.pop(bound_name, None)
        logger_names.discard(bound_name)

        if isinstance(statement, ast.Import) and alias.name == "logging":
            logging_modules.add(bound_name)
        elif (
            isinstance(statement, ast.ImportFrom)
            and statement.level == 0
            and statement.module == "logging"
        ):
            if alias.name == "getLogger":
                get_logger_names.add(bound_name)
            elif alias.name in ("Logger", "LoggerAdapter"):
                logger_type_names.add(bound_name)
            elif alias.name in LOGGER_METHODS:
                direct_log_functions[bound_name] = alias.name
            else:
                pass
        else:
            pass

    return replace(
        scope,
        logging_modules=frozenset(logging_modules),
        get_logger_names=frozenset(get_logger_names),
        logger_type_names=frozenset(logger_type_names),
        direct_log_functions=tuple(sorted(direct_log_functions.items())),
        logger_names=frozenset(logger_names),
    )


def assignment_is_logger(
    statement: ast.Assign | ast.AnnAssign, scope: LoggingScope
) -> tuple[list[ast.expr], bool]:
    if isinstance(statement, ast.Assign):
        return statement.targets, is_get_logger_call(statement.value, scope)
    else:
        is_logger = annotation_mentions_logger(statement.annotation, scope) or (
            statement.value is not None and is_get_logger_call(statement.value, scope)
        )
        return [statement.target], is_logger


def apply_assignment_to_scope(
    statement: ast.Assign | ast.AnnAssign, scope: LoggingScope
) -> LoggingScope:
    targets, is_logger = assignment_is_logger(statement, scope)
    assigned_names = set().union(*(target_names(target) for target in targets))
    updated = scope.without_names(assigned_names)
    if is_logger:
        direct_names = {target.id for target in targets if isinstance(target, ast.Name)}
        return replace(updated, logger_names=updated.logger_names | direct_names)
    else:
        return updated


def collect_class_logger_attributes(
    class_node: ast.ClassDef, scope: LoggingScope
) -> frozenset[str]:
    attributes: set[str] = set()
    body_statements = set(class_node.body)
    for node in ast.walk(class_node):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets, is_logger = assignment_is_logger(node, scope)
            if is_logger:
                for target in targets:
                    if node in body_statements and isinstance(target, ast.Name):
                        attributes.add(target.id)
                    elif (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id in ("self", "cls")
                    ):
                        attributes.add(target.attr)
                    else:
                        pass
            else:
                pass
        else:
            pass
    return frozenset(attributes)


def scan_expression(
    node: ast.AST | None,
    scope: LoggingScope,
    findings: list[tuple[int, int, str]],
) -> None:
    if node is None:
        return
    elif isinstance(node, ast.Lambda):
        scan_expression(
            node.body, scope.without_names(parameter_names(node.args)), findings
        )
        return
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        comprehension_scope = scope
        for generator in node.generators:
            scan_expression(generator.iter, comprehension_scope, findings)
            comprehension_scope = comprehension_scope.without_names(
                target_names(generator.target)
            )
            for condition in generator.ifs:
                scan_expression(condition, comprehension_scope, findings)
        elements = (
            [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        )
        for element in elements:
            scan_expression(element, comprehension_scope, findings)
        return
    elif isinstance(node, ast.Call):
        matched_method = match_lazy_percent_call(node, scope)
        if matched_method is not None:
            findings.append((node.lineno, node.col_offset + 1, matched_method))
        else:
            pass
    else:
        pass
    for child in ast.iter_child_nodes(node):
        scan_expression(child, scope, findings)


def function_entry_scope(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_scope: LoggingScope,
) -> LoggingScope:
    cleaned = enclosing_scope.without_names(parameter_names(function_node.args))
    parameters = (
        function_node.args.posonlyargs
        + function_node.args.args
        + function_node.args.kwonlyargs
    )
    annotated = {
        parameter.arg
        for parameter in parameters
        if annotation_mentions_logger(parameter.annotation, enclosing_scope)
    }
    if not annotated:
        return cleaned
    else:
        return replace(cleaned, logger_names=cleaned.logger_names | annotated)


def scan_statements(
    statements: list[ast.stmt],
    scope: LoggingScope,
    findings: list[tuple[int, int, str]],
) -> LoggingScope:
    current_scope = scope
    for statement in statements:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            current_scope = apply_import_to_scope(statement, current_scope)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            scan_expression(statement.value, current_scope, findings)
            current_scope = apply_assignment_to_scope(statement, current_scope)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            expressions = (
                statement.decorator_list
                + statement.args.defaults
                + statement.args.kw_defaults
            )
            for expression in expressions:
                scan_expression(expression, current_scope, findings)
            scan_statements(
                statement.body, function_entry_scope(statement, current_scope), findings
            )
            current_scope = current_scope.without_names({statement.name})
        elif isinstance(statement, ast.ClassDef):
            expressions = (
                statement.decorator_list
                + statement.bases
                + [keyword.value for keyword in statement.keywords]
            )
            for expression in expressions:
                scan_expression(expression, current_scope, findings)
            class_attributes = (
                current_scope.logger_attributes
                | collect_class_logger_attributes(statement, current_scope)
            )
            scan_statements(
                statement.body,
                replace(current_scope, logger_attributes=class_attributes),
                findings,
            )
            current_scope = current_scope.without_names({statement.name})
        elif isinstance(statement, ast.If):
            scan_expression(statement.test, current_scope, findings)
            body_scope = scan_statements(statement.body, current_scope, findings)
            else_scope = scan_statements(statement.orelse, current_scope, findings)
            current_scope = (
                body_scope
                if not statement.orelse
                else body_scope.merged_with(else_scope)
            )
        elif isinstance(statement, (ast.For, ast.AsyncFor)):
            scan_expression(statement.iter, current_scope, findings)
            loop_scope = current_scope.without_names(target_names(statement.target))
            scan_statements(statement.body + statement.orelse, loop_scope, findings)
            current_scope = loop_scope
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            with_scope = current_scope
            for item in statement.items:
                scan_expression(item.context_expr, with_scope, findings)
                if item.optional_vars is not None:
                    with_scope = with_scope.without_names(
                        target_names(item.optional_vars)
                    )
                else:
                    pass
            scan_statements(statement.body, with_scope, findings)
            current_scope = with_scope
        elif isinstance(statement, ast.While):
            scan_expression(statement.test, current_scope, findings)
            scan_statements(statement.body + statement.orelse, current_scope, findings)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            body_scope = scan_statements(statement.body, current_scope, findings)
            for handler in statement.handlers:
                shadowed = {handler.name} if handler.name is not None else set()
                scan_statements(
                    handler.body, current_scope.without_names(shadowed), findings
                )
            scan_statements(statement.orelse, body_scope, findings)
            scan_statements(statement.finalbody, current_scope, findings)
            current_scope = body_scope
        else:
            scan_expression(statement, current_scope, findings)
    return current_scope


def check_lazy_percent_logging_tree(tree: ast.Module) -> list[tuple[int, int, str]]:
    findings: list[tuple[int, int, str]] = []
    scan_statements(tree.body, LoggingScope(), findings)
    return sorted(findings)


def check_lazy_percent_logging_source(source: str) -> list[tuple[int, int, str]]:
    return check_lazy_percent_logging_tree(ast.parse(source))
