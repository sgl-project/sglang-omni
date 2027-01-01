# SPDX-License-Identifier: Apache-2.0
"""Stateless AST coding-style rules and scope helpers for diff-scoped linting."""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

STYLE_POINTER = "See .claude/skills/code-review/coding-style.md and AGENTS.md."
MODELS_PREFIX = ("sglang_omni", "models")
VENDOR_SEGMENT = "vendor"

LOG_METHODS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception"}
)
PERCENT_SPECIFIER_RE = re.compile(
    r"(?<!%)%(?:\([^)]+\))?[#0\- +]?(?:\*|\d+)?(?:\.(?:\*|\d+))?[hlL]?[diouxXeEfFgGcrsa]"
)
BARE_CONTAINERS = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "Mapping",
        "Sequence",
        "Iterable",
        "Iterator",
        "Collection",
    }
)
BANNED_TYPING_NAMES = frozenset(
    {
        "Any",
        "AnyStr",
        "Callable",
        "Concatenate",
        "Generic",
        "ParamSpec",
        "TypeVar",
        "TypeVarTuple",
    }
)
BANNED_TYPING_CALLS = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple"})
TEST_SUITE_PACKAGES = frozenset({"tests.test_model", "tests.test_ci"})
SHARED_MODEL_INFRA_PACKAGES = frozenset(
    {"common", "streaming_cascade", "tools", "turn_detection", "vad"}
)
NOQA_RE = re.compile(r"#\s*noqa:\s*([A-Za-z0-9_,\s-]+)")


@dataclass(frozen=True)
class StyleViolation:
    path: str
    start_line: int
    end_line: int
    column: int
    code: str
    message: str
    fingerprint: str = ""


def normalize_snippet(lines: Sequence[str], start_line: int, end_line: int) -> str:
    if start_line < 1 or end_line > len(lines) or start_line > end_line:
        return ""
    else:
        return re.sub(r"[\s,]+", "", "".join(lines[start_line - 1 : end_line]))


def make_violation(
    path: str,
    node: ast.AST,
    code: str,
    message: str,
    *,
    single_line: bool = False,
) -> StyleViolation:
    start = int(getattr(node, "lineno", 1))
    end = start if single_line else int(getattr(node, "end_lineno", start) or start)
    column = int(getattr(node, "col_offset", 0)) + 1
    return StyleViolation(path, start, end, column, code, f"{message} {STYLE_POINTER}")


def has_noqa_code(
    lines: Sequence[str],
    start_line: int,
    code: str,
    end_line: int | None = None,
) -> bool:
    candidate_lines = [start_line]
    if end_line is not None and end_line != start_line:
        candidate_lines.append(end_line)
    else:
        pass
    target_code = code.upper()
    for line_number in candidate_lines:
        if line_number < 1 or line_number > len(lines):
            continue
        else:
            pass
        match = NOQA_RE.search(lines[line_number - 1])
        if match is None:
            continue
        else:
            tokens = {
                token.strip().upper()
                for token in re.split(r"[,\s]+", match.group(1))
                if token.strip()
            }
            if target_code in tokens:
                return True
            else:
                pass
    return False


def is_in_production_scope(relative_path: Path) -> bool:
    parts = relative_path.parts
    return bool(parts) and parts[0] == "sglang_omni" and VENDOR_SEGMENT not in parts


def is_in_test_scope(relative_path: Path) -> bool:
    parts = relative_path.parts
    return bool(parts) and parts[0] == "tests"


def discover_model_packages(repo_root: Path) -> frozenset[str]:
    models_root = repo_root / "sglang_omni" / "models"
    if not models_root.is_dir():
        return frozenset()
    else:
        return frozenset(
            entry.name
            for entry in models_root.iterdir()
            if entry.is_dir()
            and not entry.name.startswith("_")
            and not entry.name.endswith("_common")
            and entry.name not in SHARED_MODEL_INFRA_PACKAGES
        )


def owning_model_package(
    relative_path: Path, model_packages: frozenset[str]
) -> str | None:
    parts = relative_path.parts
    if (
        is_in_production_scope(relative_path)
        and len(parts) >= 4
        and parts[:2] == MODELS_PREFIX
        and parts[2] in model_packages
    ):
        return parts[2]
    else:
        return None


def file_scope_bucket(
    relative_path: Path, model_packages: frozenset[str]
) -> tuple[str, str, bool, bool]:
    parts = relative_path.parts
    if not parts or relative_path.suffix != ".py":
        return ("other", "", False, False)
    elif parts[0] == "tests":
        return ("tests", "", False, False)
    elif parts[0] != "sglang_omni":
        return ("other", "", False, False)
    elif VENDOR_SEGMENT in parts:
        return ("vendor", "", False, False)
    else:
        return (
            "prod",
            owning_model_package(relative_path, model_packages) or "",
            "cli" in parts or relative_path.name == "__main__.py",
            relative_path.name == "__init__.py",
        )


def is_logger_receiver(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return (
            node.id in {"logger", "log", "logging"}
            or node.id.endswith("_logger")
            or node.id.endswith("_log")
        )
    elif isinstance(node, ast.Attribute):
        return node.attr in {"logger", "log", "_logger", "_log"} or node.attr.endswith(
            "_logger"
        )
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            return node.func.attr == "getLogger"
        elif isinstance(node.func, ast.Name):
            return node.func.id == "getLogger"
        else:
            return False
    else:
        return False


def is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    elif isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    else:
        return False


def symbol_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        return node.attr
    else:
        return None


def collect_annotation_violations(
    annotation: ast.AST | None,
    path: str,
    violations: list[StyleViolation],
) -> None:
    if annotation is None:
        return
    else:
        pass
    if isinstance(annotation, ast.Subscript):
        base_name = symbol_name(annotation.value)
        if base_name == "Annotated":
            if isinstance(annotation.slice, ast.Tuple) and annotation.slice.elts:
                collect_annotation_violations(
                    annotation.slice.elts[0], path, violations
                )
            else:
                collect_annotation_violations(annotation.slice, path, violations)
            return
        elif base_name == "Literal":
            return
        elif base_name in BANNED_TYPING_NAMES:
            violations.append(
                make_violation(
                    path,
                    annotation.value,
                    "OMNI003",
                    f"Avoid banned typing construct {base_name}; use concrete types or a Protocol.",
                )
            )
        else:
            pass
        collect_annotation_violations(annotation.slice, path, violations)
        return
    else:
        pass
    leaf = symbol_name(annotation)
    if leaf in BARE_CONTAINERS:
        violations.append(
            make_violation(
                path,
                annotation,
                "OMNI003",
                f"Parameterize bare container annotation {leaf}.",
            )
        )
    elif leaf in BANNED_TYPING_NAMES:
        violations.append(
            make_violation(
                path,
                annotation,
                "OMNI003",
                f"Avoid banned typing construct {leaf}; use concrete types or a Protocol.",
            )
        )
    else:
        for child in ast.iter_child_nodes(annotation):
            collect_annotation_violations(child, path, violations)


def resolve_import_from_targets(node: ast.ImportFrom, relative_path: Path) -> list[str]:
    if node.level > 0:
        package_parts = relative_path.parent.parts
        up = node.level - 1
        if up >= len(package_parts):
            return []
        else:
            base_parts = package_parts[: len(package_parts) - up]
        if node.module is not None:
            resolved_module = ".".join((*base_parts, node.module))
        else:
            resolved_module = ".".join(base_parts)
    elif node.module is not None:
        resolved_module = node.module
    else:
        return []

    if resolved_module == "sglang_omni.models":
        return [
            f"sglang_omni.models.{alias.name}"
            for alias in node.names
            if alias.name != "*"
        ]
    else:
        return [resolved_module]


def check_production_node(
    node: ast.AST,
    path: str,
    relative_path: Path,
    current_model: str | None,
    model_packages: frozenset[str],
    violations: list[StyleViolation],
) -> None:
    # OMNI001: lazy %-style logging; OMNI003: banned TypeVar/ParamSpec/TypeVarTuple calls.
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in LOG_METHODS
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and is_logger_receiver(node.func.value)
            and PERCENT_SPECIFIER_RE.search(node.args[0].value.replace("%%", ""))
        ):
            violations.append(
                make_violation(
                    path,
                    node,
                    "OMNI001",
                    "Use an f-string instead of %-style logging arguments.",
                )
            )
        else:
            pass
        called = symbol_name(node.func)
        if called in BANNED_TYPING_CALLS:
            violations.append(
                make_violation(
                    path,
                    node,
                    "OMNI003",
                    f"Avoid banned typing construct {called}; use concrete types or a Protocol.",
                )
            )
        else:
            pass
        return
    else:
        pass

    # OMNI002: sibling model package imports.
    if current_model is not None and isinstance(node, (ast.Import, ast.ImportFrom)):
        if isinstance(node, ast.ImportFrom):
            modules = resolve_import_from_targets(node, relative_path)
        else:
            modules = [alias.name for alias in node.names]
        for module_name in modules:
            if module_name.startswith("sglang_omni.models."):
                parts = module_name.split(".")
                if (
                    len(parts) >= 3
                    and parts[2] in model_packages
                    and parts[2] != current_model
                ):
                    violations.append(
                        make_violation(
                            path,
                            node,
                            "OMNI002",
                            f"Model package {current_model} must not import sibling "
                            f"model package {parts[2]} ({module_name}); move shared "
                            "runtime into sglang_omni/scheduling or another non-model module.",
                        )
                    )
                else:
                    pass
            else:
                pass
        return
    else:
        pass

    # OMNI003 + OMNI004: function annotations and leading del <param>.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        all_args = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ]
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        else:
            pass
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)
        else:
            pass
        for arg in all_args:
            collect_annotation_violations(arg.annotation, path, violations)
        collect_annotation_violations(node.returns, path, violations)

        param_names = {arg.arg for arg in all_args}
        first_is_doc = (
            bool(node.body)
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        )
        for stmt in node.body[1 if first_is_doc else 0 :]:
            if not isinstance(stmt, ast.Delete):
                break
            else:
                pass
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id in param_names:
                    violations.append(
                        make_violation(
                            path,
                            stmt,
                            "OMNI004",
                            f"Do not accept parameter {target.id} only to delete it at "
                            "function start; remove unused parameters or document the contract.",
                        )
                    )
                else:
                    pass
    elif isinstance(node, ast.AnnAssign):
        collect_annotation_violations(node.annotation, path, violations)
    elif isinstance(node, ast.ClassDef):
        for base in node.bases:
            if isinstance(base, ast.Subscript) or symbol_name(base) == "Generic":
                collect_annotation_violations(base, path, violations)
            else:
                pass
    elif isinstance(node, ast.If) and is_type_checking_guard(node.test):
        violations.append(
            make_violation(
                path,
                node,
                "OMNI006",
                "Do not use if TYPE_CHECKING:; import at module level and break cycles cleanly.",
                single_line=True,
            )
        )
        for stmt in node.body:
            for inner in ast.walk(stmt):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    violations.append(
                        make_violation(
                            path,
                            inner,
                            "OMNI006",
                            "Do not add imports inside if TYPE_CHECKING:; import at module level.",
                        )
                    )
                else:
                    pass
    else:
        pass


def resolve_test_import_module_path(
    node: ast.ImportFrom, relative_path: Path
) -> Path | None:
    if node.level > 0:
        package_parts = relative_path.parent.parts
        up = node.level - 1
        if up >= len(package_parts):
            return None
        else:
            base_parts = package_parts[: len(package_parts) - up]
        if node.module is not None:
            resolved_parts = (*base_parts, *node.module.split("."))
        else:
            resolved_parts = base_parts
    elif node.module is not None:
        resolved_parts = tuple(node.module.split("."))
    else:
        return None
    if not resolved_parts:
        return None
    else:
        return Path(*resolved_parts)


def is_non_test_helper_module(
    node: ast.ImportFrom, relative_path: Path, repo_root: Path | None
) -> bool:
    module_relative = resolve_test_import_module_path(node, relative_path)
    if module_relative is None:
        return False
    else:
        pass
    if repo_root is not None:
        return (repo_root / module_relative).with_suffix(".py").is_file()
    else:
        return "fixtures" in module_relative.parts[:-1]


def check_test_node(
    node: ast.AST,
    path: str,
    relative_path: Path,
    repo_root: Path | None,
    violations: list[StyleViolation],
) -> None:
    targets: list[str] = []
    if isinstance(node, ast.ImportFrom):
        if node.module is not None:
            parts = node.module.split(".")
            if parts[0] == "tests" or node.level > 0:
                module_path = resolve_test_import_module_path(node, relative_path)
                resolved_module = (
                    ".".join(module_path.parts)
                    if module_path is not None
                    else node.module
                )
                if (
                    parts[-1].startswith("test_")
                    and resolved_module not in TEST_SUITE_PACKAGES
                ):
                    targets.append(node.module)
                elif not is_non_test_helper_module(node, relative_path, repo_root):
                    targets.extend(
                        f"{node.module}.{alias.name}"
                        for alias in node.names
                        if alias.name.startswith("test_")
                        and f"{resolved_module}.{alias.name}" not in TEST_SUITE_PACKAGES
                    )
                else:
                    pass
            else:
                pass
        elif node.level > 0:
            module_path = resolve_test_import_module_path(node, relative_path)
            resolved_prefix = (
                ".".join(module_path.parts) if module_path is not None else ""
            )
            targets.extend(
                alias.name
                for alias in node.names
                if alias.name.startswith("test_")
                and (
                    f"{resolved_prefix}.{alias.name}" if resolved_prefix else alias.name
                )
                not in TEST_SUITE_PACKAGES
            )
        else:
            pass
    elif isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if (
                parts[0] == "tests"
                and parts[-1].startswith("test_")
                and alias.name not in TEST_SUITE_PACKAGES
            ):
                targets.append(alias.name)
            else:
                pass
    else:
        pass

    for target in targets:
        violations.append(
            make_violation(
                path,
                node,
                "OMNI005",
                f"Test file must not import test module {target}; move shared fakes or "
                "fixtures into tests/unit_test/fixtures/.",
            )
        )


def check_ast_rules(
    relative_path: Path,
    source: str,
    model_packages: frozenset[str],
    *,
    repo_root: Path | None = None,
) -> list[StyleViolation]:
    """Run supplemental stateless AST rules that Ruff does not natively provide."""
    tree = ast.parse(source, filename=relative_path.as_posix())
    lines = source.splitlines()
    path_str = relative_path.as_posix()
    in_prod = is_in_production_scope(relative_path)
    in_tests = is_in_test_scope(relative_path)

    current_model = owning_model_package(relative_path, model_packages)

    raw_violations: list[StyleViolation] = []
    for node in ast.walk(tree):
        if in_prod:
            check_production_node(
                node,
                path_str,
                relative_path,
                current_model,
                model_packages,
                raw_violations,
            )
        else:
            pass
        if in_tests:
            check_test_node(node, path_str, relative_path, repo_root, raw_violations)
        else:
            pass

    return [
        StyleViolation(
            v.path,
            v.start_line,
            v.end_line,
            v.column,
            v.code,
            v.message,
            normalize_snippet(lines, v.start_line, v.end_line),
        )
        for v in raw_violations
        if not has_noqa_code(lines, v.start_line, v.code, v.end_line)
    ]
