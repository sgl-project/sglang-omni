#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lint backticks in Python comments and docstrings.

Backticks are Markdown or reST syntax and are not allowed in Python comments
or docstrings. Every Python file under sglang_omni/, tests/, benchmarks/,
examples/, scripts/, and playground/ is in scope, including files added later.
Vendor copies under sglang_omni/vendor/ are ignored. There is no noqa
exemption.

Checking does not rewrite files. Read AGENTS.md for repository coding style
guidelines.
"""

from __future__ import annotations

import argparse
import ast
import io
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = REPO_ROOT / "sglang_omni" / "vendor"
LINTED_ROOTS = (
    REPO_ROOT / "sglang_omni",
    REPO_ROOT / "tests",
    REPO_ROOT / "benchmarks",
    REPO_ROOT / "examples",
    REPO_ROOT / "scripts",
    REPO_ROOT / "playground",
)
AGENTS_DOC = "AGENTS.md"


@dataclass(frozen=True, kw_only=True)
class Violation:
    path: Path
    line_number: int
    column: int
    kind: Literal["comment", "docstring"]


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
    if not any(resolved.is_relative_to(root) for root in LINTED_ROOTS):
        return False
    elif resolved.is_relative_to(VENDOR_ROOT):
        return False
    else:
        return resolved.suffix == ".py"


def iter_default_files() -> list[Path]:
    return sorted(
        path
        for root in LINTED_ROOTS
        if root.exists()
        for path in root.rglob("*.py")
        if is_in_scope(path)
    )


def resolve_targets(raw_paths: list[str]) -> list[Path]:
    if not raw_paths:
        return iter_default_files()
    else:
        return [Path(raw_path) for raw_path in raw_paths if is_in_scope(Path(raw_path))]


def byte_offset_to_char_offset(
    source_lines: list[str], line_number: int, byte_offset: int
) -> int:
    if line_number < 1 or line_number > len(source_lines):
        return byte_offset
    else:
        raw_bytes = source_lines[line_number - 1].encode("utf-8")
        return len(raw_bytes[:byte_offset].decode("utf-8", errors="replace"))


def collect_docstring_spans(
    tree: ast.AST, source_lines: list[str]
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            value_node = node.value
            end_line = value_node.end_lineno or value_node.lineno
            end_byte_column = value_node.end_col_offset or value_node.col_offset
            start_position = (
                value_node.lineno,
                byte_offset_to_char_offset(
                    source_lines, value_node.lineno, value_node.col_offset
                ),
            )
            end_position = (
                end_line,
                byte_offset_to_char_offset(source_lines, end_line, end_byte_column),
            )
            spans.append((start_position, end_position))
        else:
            pass
    return spans


def is_within_spans(
    start: tuple[int, int],
    end: tuple[int, int],
    spans: list[tuple[tuple[int, int], tuple[int, int]]],
) -> bool:
    for span_start, span_end in spans:
        if span_start <= start and end <= span_end:
            return True
        else:
            pass
    return False


def check_source(path: Path, source: str) -> list[Violation]:
    if "`" not in source:
        return []
    else:
        pass
    tree = ast.parse(source, filename=str(path))
    source_lines = io.StringIO(source, newline="").readlines()
    docstring_spans = collect_docstring_spans(tree, source_lines)
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))

    violations: list[Violation] = []
    seen_line_kinds: set[tuple[int, Literal["comment", "docstring"]]] = set()
    for token in tokens:
        if token.type == tokenize.COMMENT:
            backtick_index = token.string.find("`")
            if backtick_index >= 0:
                line_number = token.start[0]
                if (line_number, "comment") not in seen_line_kinds:
                    seen_line_kinds.add((line_number, "comment"))
                    violations.append(
                        Violation(
                            path=path,
                            line_number=line_number,
                            column=token.start[1] + backtick_index + 1,
                            kind="comment",
                        )
                    )
                else:
                    pass
            else:
                pass
        elif token.type == tokenize.STRING and is_within_spans(
            token.start, token.end, docstring_spans
        ):
            if "`" not in token.string:
                continue
            else:
                pass
            token_lines = io.StringIO(token.string, newline="").readlines()
            for line_offset, token_line in enumerate(token_lines):
                backtick_index = token_line.find("`")
                if backtick_index < 0:
                    continue
                else:
                    pass
                line_number = token.start[0] + line_offset
                if (line_number, "docstring") in seen_line_kinds:
                    continue
                else:
                    pass
                seen_line_kinds.add((line_number, "docstring"))
                if line_offset == 0:
                    column = token.start[1] + backtick_index + 1
                else:
                    column = backtick_index + 1
                violations.append(
                    Violation(
                        path=path,
                        line_number=line_number,
                        column=column,
                        kind="docstring",
                    )
                )
        else:
            pass
    return violations


def check_file(path: Path) -> list[Violation]:
    with tokenize.open(path) as source_file:
        source = source_file.read()
    return check_source(path, source)


def format_violation(violation: Violation) -> str:
    relative_path = repo_relative(violation.path)
    return (
        f"{relative_path}:{violation.line_number}:{violation.column}: "
        f"backticks are not allowed in Python {violation.kind}s; "
        f"write identifiers in plain text. "
        f"Read {AGENTS_DOC} before fixing this lint error."
    )


def report_violations(violations: list[Violation]) -> int:
    if not violations:
        return 0
    else:
        pass
    for violation in violations:
        print(format_violation(violation), file=sys.stderr)
    print(
        f"{len(violations)} backtick violation(s) in Python comments or docstrings. "
        "Backticks are Markdown/reST syntax and are not allowed in Python comments "
        f"or docstrings. Read {AGENTS_DOC} (and the coding style guide it links) "
        "before fixing.",
        file=sys.stderr,
    )
    return 1


def run_check(paths: list[Path]) -> int:
    violations: list[Violation] = []
    for path in paths:
        try:
            violations.extend(check_file(path))
        except (OSError, UnicodeError) as error:
            print(f"{path}: failed to read: {error}", file=sys.stderr)
            return 2
        except (SyntaxError, ValueError, tokenize.TokenError) as error:
            print(f"{path}: failed to parse: {error}", file=sys.stderr)
            return 2
        else:
            pass
    return report_violations(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help=(
            "Python files (defaults to sglang_omni/, tests/, benchmarks/, "
            "examples/, scripts/, and playground/)"
        ),
    )
    parsed_arguments = parser.parse_args(argv)
    targets = resolve_targets(parsed_arguments.paths)
    return run_check(targets)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
