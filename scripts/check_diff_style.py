# SPDX-License-Identifier: Apache-2.0
"""Enforce strict coding-style rules on net-new added lines in a git diff."""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

STYLE_POINTER = "See .claude/skills/code-review/coding-style.md and AGENTS.md."
STRICT_RUFF_CONFIG = ".ruff-diff-strict.toml"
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
TEST_SUITE_PACKAGES = frozenset({"test_model", "test_ci"})
DIFF_OLD_FILE_RE = re.compile(r"^--- a/(.+)$")
DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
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


@dataclass(frozen=True)
class FileDiffChange:
    path: str
    old_path: str | None
    added_lines: frozenset[int]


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


def parse_diff_changes(diff_text: str) -> dict[str, FileDiffChange]:
    """Extract added lines and old paths per repository-relative path."""
    added_by_file: dict[str, set[int]] = {}
    old_path_by_file: dict[str, str | None] = {}
    pending_old: str | None = None
    current_path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            pending_old = None
            current_path = None
        elif line.startswith("rename from "):
            pending_old = line[len("rename from ") :]
        elif line.startswith("rename to "):
            current_path = line[len("rename to ") :]
            added_by_file.setdefault(current_path, set())
            old_path_by_file[current_path] = pending_old
        elif line.startswith("--- "):
            old_match = DIFF_OLD_FILE_RE.match(line)
            pending_old = (
                old_match.group(1).rstrip("\t") if old_match is not None else None
            )
        elif line.startswith("+++ "):
            match = DIFF_FILE_RE.match(line)
            if match is not None:
                current_path = match.group(1).rstrip("\t")
                added_by_file.setdefault(current_path, set())
                old_path_by_file[current_path] = pending_old
            else:
                current_path = None
        elif line.startswith("@@ ") and current_path is not None:
            hunk = DIFF_HUNK_RE.match(line)
            if hunk is not None:
                start = int(hunk.group(1))
                count = int(hunk.group(2)) if hunk.group(2) is not None else 1
                if count > 0:
                    added_by_file[current_path].update(range(start, start + count))
                else:
                    pass
            else:
                pass
        else:
            pass
    return {
        path: FileDiffChange(path, old_path_by_file.get(path), frozenset(lines))
        for path, lines in added_by_file.items()
        if lines
        or (
            old_path_by_file.get(path) is not None
            and old_path_by_file.get(path) != path
        )
    }


def parse_added_lines(diff_text: str) -> dict[str, set[int]]:
    return {
        p: set(c.added_lines)
        for p, c in parse_diff_changes(diff_text).items()
        if c.added_lines
    }


def has_noqa_code(lines: Sequence[str], line_number: int, code: str) -> bool:
    if line_number < 1 or line_number > len(lines):
        return False
    else:
        pass
    match = NOQA_RE.search(lines[line_number - 1])
    if match is None:
        return False
    else:
        return code.upper() in {
            token.strip().upper()
            for token in match.group(1).split(",")
            if token.strip()
        }


def is_in_production_scope(relative_path: Path) -> bool:
    parts = relative_path.parts
    return bool(parts) and parts[0] == "sglang_omni" and VENDOR_SEGMENT not in parts


def is_in_test_scope(relative_path: Path) -> bool:
    parts = relative_path.parts
    return bool(parts) and parts[0] == "tests"


def file_scope_bucket(
    relative_path: Path, model_packages: frozenset[str]
) -> tuple[str, str]:
    parts = relative_path.parts
    if not parts or relative_path.suffix != ".py":
        return ("other", "")
    elif parts[0] == "tests":
        return ("tests", "")
    elif parts[0] != "sglang_omni":
        return ("other", "")
    elif VENDOR_SEGMENT in parts:
        return ("vendor", "")
    elif "cli" in parts or relative_path.name == "__main__.py":
        return ("cli", "")
    elif relative_path.name == "__init__.py":
        return ("init", "")
    elif len(parts) >= 3 and parts[:2] == MODELS_PREFIX and parts[2] in model_packages:
        return ("model", parts[2])
    else:
        return ("prod", "")


def is_cross_scope_rename(
    change: FileDiffChange, model_packages: frozenset[str]
) -> bool:
    if change.old_path is None or change.old_path == change.path:
        return False
    else:
        return file_scope_bucket(
            Path(change.old_path), model_packages
        ) != file_scope_bucket(Path(change.path), model_packages)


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
            and entry.name != "common"
        )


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


def check_production_node(
    node: ast.AST,
    path: str,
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
        modules: list[str] = []
        if isinstance(node, ast.ImportFrom):
            if node.module == "sglang_omni.models":
                modules.extend(
                    f"sglang_omni.models.{alias.name}" for alias in node.names
                )
            elif node.module is not None:
                modules.append(node.module)
            else:
                pass
        else:
            modules.extend(alias.name for alias in node.names)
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
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                violations.append(
                    make_violation(
                        path,
                        stmt,
                        "OMNI006",
                        "Do not add imports inside if TYPE_CHECKING:; import at module level.",
                    )
                )
            else:
                pass
    else:
        pass


def check_test_node(node: ast.AST, path: str, violations: list[StyleViolation]) -> None:
    targets: list[str] = []
    if isinstance(node, ast.ImportFrom):
        if node.module is not None:
            parts = node.module.split(".")
            if parts[0] == "tests" or node.level > 0:
                if (
                    parts[-1].startswith("test_")
                    and parts[-1] not in TEST_SUITE_PACKAGES
                ):
                    targets.append(node.module)
                else:
                    targets.extend(
                        f"{node.module}.{alias.name}"
                        for alias in node.names
                        if alias.name.startswith("test_")
                        and alias.name not in TEST_SUITE_PACKAGES
                    )
            else:
                pass
        elif node.level > 0:
            targets.extend(
                alias.name
                for alias in node.names
                if alias.name.startswith("test_")
                and alias.name not in TEST_SUITE_PACKAGES
            )
        else:
            pass
    elif isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if (
                parts[0] == "tests"
                and parts[-1].startswith("test_")
                and parts[-1] not in TEST_SUITE_PACKAGES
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
) -> list[StyleViolation]:
    """Run supplemental stateless AST rules that Ruff does not natively provide."""
    tree = ast.parse(source, filename=relative_path.as_posix())
    lines = source.splitlines()
    path_str = relative_path.as_posix()
    in_prod = is_in_production_scope(relative_path)
    in_tests = is_in_test_scope(relative_path)

    current_model: str | None = None
    if (
        in_prod
        and len(relative_path.parts) >= 4
        and relative_path.parts[:2] == MODELS_PREFIX
        and relative_path.parts[2] in model_packages
    ):
        current_model = relative_path.parts[2]
    else:
        pass

    raw_violations: list[StyleViolation] = []
    for node in ast.walk(tree):
        if in_prod:
            check_production_node(
                node, path_str, current_model, model_packages, raw_violations
            )
        else:
            pass
        if in_tests:
            check_test_node(node, path_str, raw_violations)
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
        if not has_noqa_code(lines, v.start_line, v.code)
    ]


def run_ruff_strict(
    repo_root: Path,
    ruff_bin: str,
    config_path: Path,
    target_paths: Sequence[Path],
) -> list[StyleViolation]:
    """Run native Ruff with .ruff-diff-strict.toml and parse JSON diagnostics."""
    if not target_paths:
        return []
    else:
        pass
    completed = subprocess.run(
        [
            ruff_bin,
            "check",
            "--no-fix",
            "--config",
            str(config_path),
            "--output-format=json",
            *(str(repo_root / path) for path in target_paths),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode not in (0, 1):
        raise RuntimeError(
            f"ruff failed ({completed.returncode}): {completed.stderr.strip()}"
        )
    else:
        pass
    if not completed.stdout.strip():
        return []
    else:
        pass

    resolved_root = repo_root.resolve()
    lines_cache: dict[str, list[str]] = {}
    violations: list[StyleViolation] = []
    for item in json.loads(completed.stdout):
        file_path = Path(str(item["filename"])).resolve()
        try:
            relative = file_path.relative_to(resolved_root).as_posix()
        except ValueError:
            relative = str(item["filename"])
        if relative not in lines_cache and file_path.is_file():
            lines_cache[relative] = file_path.read_text(encoding="utf-8").splitlines()
        else:
            pass
        location = item["location"]
        end_location = item.get("end_location") or location
        start_row, end_row = int(location["row"]), int(end_location["row"])
        violations.append(
            StyleViolation(
                relative,
                start_row,
                end_row,
                int(location["column"]),
                str(item["code"]),
                str(item["message"]),
                normalize_snippet(lines_cache.get(relative, []), start_row, end_row),
            )
        )
    return violations


def filter_violations_by_added_lines(
    violations: Sequence[StyleViolation],
    added_by_file: Mapping[str, set[int]] | None,
    base_counts_by_file: Mapping[str, Counter[tuple[str, str]]] | None = None,
    base_fps_by_file: Mapping[str, Counter[tuple[str, str, str]]] | None = None,
) -> list[StyleViolation]:
    """Keep net-new violations overlapping added lines, or all when unfiltered."""
    sort_key = lambda item: (item.path, item.start_line, item.column, item.code)
    if added_by_file is None:
        return sorted(violations, key=sort_key)
    else:
        pass

    by_file: dict[str, list[StyleViolation]] = {}
    for violation in violations:
        by_file.setdefault(violation.path, []).append(violation)

    kept: list[StyleViolation] = []
    for path, file_violations in by_file.items():
        added_lines = added_by_file.get(path)
        if not added_lines:
            continue
        else:
            pass
        base_counts = (
            base_counts_by_file.get(path, Counter())
            if base_counts_by_file is not None
            else None
        )
        base_fps = (
            Counter(base_fps_by_file.get(path, Counter()))
            if base_fps_by_file is not None
            else Counter()
        )
        remaining_excess: Counter[tuple[str, str]] | None = None
        if base_counts is not None:
            head_counts = Counter((v.code, v.message) for v in file_violations)
            remaining_excess = Counter(
                {
                    key: count - base_counts.get(key, 0)
                    for key, count in head_counts.items()
                    if count > base_counts.get(key, 0)
                }
            )
        else:
            pass

        unmatched_by_fp: list[StyleViolation] = []
        matched_by_fp: list[StyleViolation] = []
        for violation in sorted(file_violations, key=sort_key):
            if not any(
                line in added_lines
                for line in range(violation.start_line, violation.end_line + 1)
            ):
                continue
            else:
                pass
            fp_key = (violation.code, violation.message, violation.fingerprint)
            if violation.fingerprint and base_fps[fp_key] > 0:
                base_fps[fp_key] -= 1
                matched_by_fp.append(violation)
            else:
                unmatched_by_fp.append(violation)

        for violation in unmatched_by_fp + matched_by_fp:
            if remaining_excess is not None:
                key = (violation.code, violation.message)
                if remaining_excess[key] <= 0:
                    continue
                else:
                    remaining_excess[key] -= 1
            else:
                pass
            kept.append(violation)
    return sorted(kept, key=sort_key)


def resolve_base_ref(repo_root: Path, base_ref: str | None, staged: bool) -> str:
    if staged:
        return "HEAD"
    elif base_ref is not None:
        merge_base = subprocess.run(
            ["git", "merge-base", base_ref, "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return (
            merge_base.stdout.strip()
            if merge_base.returncode == 0 and merge_base.stdout.strip()
            else base_ref
        )
    else:
        raise ValueError("Specify --base, --staged, or --all")


def collect_diff_text(repo_root: Path, base_ref: str | None, staged: bool) -> str:
    if staged:
        args = [
            "git",
            "-c",
            "core.quotePath=false",
            "diff",
            "--cached",
            "--unified=0",
            "--no-color",
            "--find-renames",
            "--diff-filter=AMCR",
            "--",
            "*.py",
        ]
    elif base_ref is not None:
        effective = resolve_base_ref(repo_root, base_ref, staged=False)
        args = [
            "git",
            "-c",
            "core.quotePath=false",
            "diff",
            "--unified=0",
            "--no-color",
            "--find-renames",
            "--diff-filter=AMCR",
            effective,
            "HEAD",
            "--",
            "*.py",
        ]
    else:
        raise ValueError("Specify --base, --staged, or --all")
    return subprocess.run(
        args, cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout


def compute_base_violation_counts(
    repo_root: Path,
    ruff_bin: str,
    config_path: Path,
    base_ref: str,
    changes: Mapping[str, FileDiffChange],
    model_packages: frozenset[str],
) -> tuple[
    dict[str, Counter[tuple[str, str]]],
    dict[str, Counter[tuple[str, str, str]]],
]:
    """Compute base-ref violation counts and normalized fingerprints."""
    base_sources: dict[str, tuple[str, str]] = {}
    old_to_new: dict[str, list[str]] = {}
    for path_str, change in changes.items():
        if change.old_path is None or is_cross_scope_rename(change, model_packages):
            continue
        else:
            pass
        shown = subprocess.run(
            ["git", "show", f"{base_ref}:{change.old_path}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if shown.returncode == 0:
            base_sources[path_str] = (change.old_path, shown.stdout)
            old_to_new.setdefault(change.old_path, []).append(path_str)
        else:
            pass
    if not base_sources:
        return {}, {}
    else:
        pass

    counts_by_file: dict[str, Counter[tuple[str, str]]] = {}
    fps_by_file: dict[str, Counter[tuple[str, str, str]]] = {}
    with TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        prod_paths: list[Path] = []
        seen_old_prod: set[str] = set()
        for path_str, (old_path_str, source) in base_sources.items():
            old_relative = Path(old_path_str)
            target = temp_root / old_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
            if (
                is_in_production_scope(old_relative)
                and old_path_str not in seen_old_prod
            ):
                seen_old_prod.add(old_path_str)
                prod_paths.append(old_relative)
            else:
                pass
            if is_in_production_scope(old_relative) or is_in_test_scope(old_relative):
                try:
                    ast_hits = check_ast_rules(old_relative, source, model_packages)
                except SyntaxError:
                    ast_hits = []
                for hit in ast_hits:
                    counts_by_file.setdefault(path_str, Counter())[
                        (hit.code, hit.message)
                    ] += 1
                    fps_by_file.setdefault(path_str, Counter())[
                        (hit.code, hit.message, hit.fingerprint)
                    ] += 1
            else:
                pass
        for violation in run_ruff_strict(temp_root, ruff_bin, config_path, prod_paths):
            for mapped_path in old_to_new.get(violation.path, [violation.path]):
                counts_by_file.setdefault(mapped_path, Counter())[
                    (violation.code, violation.message)
                ] += 1
                fps_by_file.setdefault(mapped_path, Counter())[
                    (violation.code, violation.message, violation.fingerprint)
                ] += 1
    return counts_by_file, fps_by_file


def check_repository(
    repo_root: Path,
    ruff_bin: str,
    config_path: Path,
    added_by_file: Mapping[str, set[int]] | None,
    *,
    base_ref: str | None = None,
    changes: Mapping[str, FileDiffChange] | None = None,
) -> list[StyleViolation]:
    model_packages = discover_model_packages(repo_root)
    effective_added: dict[str, set[int]] | None
    if added_by_file is None:
        effective_added = None
        candidate_paths = [
            path.relative_to(repo_root)
            for directory in ("sglang_omni", "tests")
            if (repo_root / directory).is_dir()
            for path in sorted((repo_root / directory).rglob("*.py"))
            if not (
                directory == "sglang_omni"
                and VENDOR_SEGMENT in path.relative_to(repo_root).parts
            )
        ]
    else:
        effective_added = {path: set(lines) for path, lines in added_by_file.items()}
        if changes is not None:
            for path_str, change in changes.items():
                if is_cross_scope_rename(change, model_packages):
                    file_path = repo_root / path_str
                    if file_path.is_file():
                        line_count = len(
                            file_path.read_text(encoding="utf-8").splitlines()
                        )
                        effective_added[path_str] = set(range(1, line_count + 1))
                    else:
                        pass
                else:
                    pass
        else:
            pass
        candidate_paths = [
            Path(path_str)
            for path_str in sorted(effective_added)
            if path_str.endswith(".py")
            and effective_added[path_str]
            and (repo_root / path_str).is_file()
        ]

    prod_paths = [path for path in candidate_paths if is_in_production_scope(path)]
    ast_paths = [
        path
        for path in candidate_paths
        if is_in_production_scope(path) or is_in_test_scope(path)
    ]
    violations = run_ruff_strict(repo_root, ruff_bin, config_path, prod_paths)
    for relative_path in ast_paths:
        source = (repo_root / relative_path).read_text(encoding="utf-8")
        violations.extend(check_ast_rules(relative_path, source, model_packages))

    base_counts: dict[str, Counter[tuple[str, str]]] | None = None
    base_fps: dict[str, Counter[tuple[str, str, str]]] | None = None
    if base_ref is not None and changes is not None:
        base_counts, base_fps = compute_base_violation_counts(
            repo_root, ruff_bin, config_path, base_ref, changes, model_packages
        )
    else:
        pass
    return filter_violations_by_added_lines(
        violations, effective_added, base_counts, base_fps
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce strict coding-style rules on net-new Python diff lines."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--base", help="Base git ref or SHA to diff against HEAD.")
    mode_group.add_argument("--staged", action="store_true", help="Check staged diff.")
    mode_group.add_argument("--all", action="store_true", help="Scan all Python files.")
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--ruff-bin", default="ruff")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()
    config_path = (
        args.config.resolve()
        if args.config is not None
        else repo_root / STRICT_RUFF_CONFIG
    )
    resolved_ruff = shutil.which(args.ruff_bin)
    if resolved_ruff is None:
        print(f"ruff executable not found: {args.ruff_bin}", file=sys.stderr)
        return 2
    else:
        pass

    if args.all:
        added_by_file: Mapping[str, set[int]] | None = None
        effective_base: str | None = None
        changes: Mapping[str, FileDiffChange] | None = None
    else:
        effective_base = resolve_base_ref(repo_root, args.base, args.staged)
        changes = parse_diff_changes(
            collect_diff_text(repo_root, args.base, args.staged)
        )
        added_by_file = {p: set(c.added_lines) for p, c in changes.items()}
        if not changes:
            return 0
        else:
            pass

    violations = check_repository(
        repo_root,
        resolved_ruff,
        config_path,
        added_by_file,
        base_ref=effective_base,
        changes=changes,
    )
    for violation in violations:
        print(
            f"{violation.path}:{violation.start_line}:{violation.column}: "
            f"{violation.code} {violation.message}"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
