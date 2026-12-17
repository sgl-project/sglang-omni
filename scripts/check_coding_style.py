#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run baseline-tracked AST coding-style checks on sglang_omni.

Parses each Python file under sglang_omni/ (excluding sglang_omni/vendor/)
once and evaluates:
- lazy percent-style stdlib logger calls
- if TYPE_CHECKING blocks

Legacy counts are tracked in per-rule JSON baselines. The checker rejects new
violations, stale inflated baseline counts on checked files, and deleted
baseline entries so legacy baselines tighten monotonically. Read AGENTS.md
before fixing violations.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import tokenize
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from scripts.check_lazy_percent_logging import check_lazy_percent_logging_tree
    from scripts.check_no_type_checking import check_no_type_checking_tree
else:
    from check_lazy_percent_logging import check_lazy_percent_logging_tree
    from check_no_type_checking import check_no_type_checking_tree

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "sglang_omni"
VENDOR_ROOT = SOURCE_ROOT / "vendor"
AGENTS_DOC = "AGENTS.md"
LAZY_LOGGING_BASELINE = REPO_ROOT / "scripts" / "lazy_percent_logging_baseline.json"
TYPE_CHECKING_BASELINE = REPO_ROOT / "scripts" / "type_checking_baseline.json"
FULL_SCAN_TRIGGERS = frozenset(
    {
        "scripts/check_coding_style.py",
        "scripts/check_lazy_percent_logging.py",
        "scripts/check_no_type_checking.py",
        "scripts/lazy_percent_logging_baseline.json",
        "scripts/type_checking_baseline.json",
    }
)


@dataclass(frozen=True, kw_only=True)
class StyleRule:
    name: str
    label: str
    guidance: str
    required_token: str
    baseline_path: Path
    check_tree: Callable[[ast.Module], list[tuple[int, int, str]]]


def default_rules(
    lazy_logging_baseline: Path = LAZY_LOGGING_BASELINE,
    type_checking_baseline: Path = TYPE_CHECKING_BASELINE,
) -> list[StyleRule]:
    return [
        StyleRule(
            name="lazy-percent-logging",
            label="lazy percent-style log call(s)",
            guidance="Use f-strings in log calls.",
            required_token="logging",
            baseline_path=lazy_logging_baseline,
            check_tree=check_lazy_percent_logging_tree,
        ),
        StyleRule(
            name="no-type-checking",
            label="TYPE_CHECKING block(s)",
            guidance="Import types at module scope instead of guarding with TYPE_CHECKING.",
            required_token="TYPE_CHECKING",
            baseline_path=type_checking_baseline,
            check_tree=check_no_type_checking_tree,
        ),
    ]


def repo_relative(path: Path, root_dir: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    root_resolved = root_dir.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return resolved.as_posix()
    else:
        pass


def is_in_scope(
    path: Path,
    source_root: Path = SOURCE_ROOT,
    vendor_root: Path = VENDOR_ROOT,
) -> bool:
    resolved = path.resolve()
    if not resolved.is_relative_to(source_root.resolve()):
        return False
    elif resolved.is_relative_to(vendor_root.resolve()):
        return False
    else:
        return resolved.suffix == ".py"


def iter_default_files(
    source_root: Path = SOURCE_ROOT,
    vendor_root: Path = VENDOR_ROOT,
) -> list[Path]:
    return sorted(
        path
        for path in source_root.rglob("*.py")
        if is_in_scope(path, source_root, vendor_root)
    )


def resolve_targets(
    raw_paths: list[str],
    root_dir: Path = REPO_ROOT,
    source_root: Path = SOURCE_ROOT,
    vendor_root: Path = VENDOR_ROOT,
) -> list[Path]:
    if not raw_paths:
        return iter_default_files(source_root, vendor_root)
    else:
        pass
    for raw_path in raw_paths:
        if repo_relative(Path(raw_path), root_dir) in FULL_SCAN_TRIGGERS:
            return iter_default_files(source_root, vendor_root)
        else:
            pass
    return [
        Path(raw_path)
        for raw_path in raw_paths
        if is_in_scope(Path(raw_path), source_root, vendor_root)
    ]


def load_baseline(baseline_path: Path) -> dict[str, int]:
    if not baseline_path.exists():
        return {}
    else:
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        return {str(key): int(value) for key, value in raw.items()}


def write_baseline(baseline_path: Path, counts: dict[str, int]) -> None:
    ordered = {key: counts[key] for key in sorted(counts) if counts[key] > 0}
    baseline_path.write_text(
        json.dumps(ordered, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_file(path: Path) -> tuple[str, ast.Module]:
    with tokenize.open(path) as source_file:
        source = source_file.read()
    return source, ast.parse(source, filename=str(path))


def format_exceeded_violation(
    rule: StyleRule,
    relative_path: str,
    findings: list[tuple[int, int, str]],
    allowed_count: int,
) -> str:
    line_numbers = ", ".join(str(line_number) for line_number, _, _ in findings)
    first_line, first_column, _ = findings[0]
    return (
        f"{relative_path}:{first_line}:{first_column}: [{rule.name}] "
        f"found {len(findings)} {rule.label} (baseline allows {allowed_count}; "
        f"lines: {line_numbers}). {rule.guidance} Read {AGENTS_DOC} before fixing."
    )


def format_stale_baseline(
    rule: StyleRule,
    relative_path: str,
    actual_count: int,
    allowed_count: int,
    root_dir: Path = REPO_ROOT,
) -> str:
    baseline_label = repo_relative(rule.baseline_path, root_dir)
    return (
        f"{relative_path}: [{rule.name}] found {actual_count} {rule.label}, "
        f"below baseline {allowed_count}. Lower this entry in {baseline_label} "
        f"(or run python3 scripts/check_coding_style.py --update-baseline)."
    )


def format_missing_baseline_file(
    rule: StyleRule,
    relative_path: str,
    root_dir: Path = REPO_ROOT,
) -> str:
    baseline_label = repo_relative(rule.baseline_path, root_dir)
    return (
        f"{relative_path}: [{rule.name}] file no longer exists on disk. "
        f"Remove this entry from {baseline_label} "
        f"(or run python3 scripts/check_coding_style.py --update-baseline)."
    )


def run_checks(
    paths: list[Path],
    rules: list[StyleRule],
    *,
    update_baseline: bool = False,
    root_dir: Path = REPO_ROOT,
) -> int:
    findings_by_rule: dict[str, dict[str, list[tuple[int, int, str]]]] = {
        rule.name: {} for rule in rules
    }
    checked_relative_paths: set[str] = set()

    for path in paths:
        try:
            source, tree = parse_file(path)
        except (OSError, UnicodeError) as exc:
            print(f"{path}: failed to read: {exc}", file=sys.stderr)
            return 2
        except SyntaxError as exc:
            print(f"{path}: failed to parse: {exc}", file=sys.stderr)
            return 2
        else:
            relative_path = repo_relative(path, root_dir)
            checked_relative_paths.add(relative_path)
            for rule in rules:
                if rule.required_token not in source:
                    continue
                else:
                    pass
                rule_findings = rule.check_tree(tree)
                if rule_findings:
                    findings_by_rule[rule.name][relative_path] = rule_findings
                else:
                    pass

    if update_baseline:
        pending_writes: list[tuple[StyleRule, dict[str, int]]] = []
        growth_errors: list[str] = []
        for rule in rules:
            counts = {
                relative_path: len(items)
                for relative_path, items in findings_by_rule[rule.name].items()
            }
            if rule.baseline_path.exists():
                existing_baseline = load_baseline(rule.baseline_path)
                for relative_path, count in sorted(counts.items()):
                    allowed_count = existing_baseline.get(relative_path, 0)
                    if count > allowed_count:
                        growth_errors.append(
                            format_exceeded_violation(
                                rule,
                                relative_path,
                                findings_by_rule[rule.name][relative_path],
                                allowed_count,
                            )
                        )
                    else:
                        pass
            else:
                pass
            pending_writes.append((rule, counts))

        if growth_errors:
            for message in growth_errors:
                print(message, file=sys.stderr)
            print(
                f"Refusing to update baseline: {len(growth_errors)} file(s) "
                f"exceed the existing baseline. Fix new violations first.",
                file=sys.stderr,
            )
            return 1
        else:
            for rule, counts in pending_writes:
                write_baseline(rule.baseline_path, counts)
            return 0
    else:
        pass

    error_messages: list[str] = []
    for rule in rules:
        baseline = load_baseline(rule.baseline_path)
        rule_findings_by_path = findings_by_rule[rule.name]

        for relative_path in sorted(checked_relative_paths):
            findings = rule_findings_by_path.get(relative_path, [])
            allowed_count = baseline.get(relative_path, 0)
            if len(findings) > allowed_count:
                error_messages.append(
                    format_exceeded_violation(
                        rule, relative_path, findings, allowed_count
                    )
                )
            elif len(findings) < allowed_count:
                error_messages.append(
                    format_stale_baseline(
                        rule, relative_path, len(findings), allowed_count, root_dir
                    )
                )
            else:
                pass

        for relative_path in sorted(baseline):
            if not (root_dir / relative_path).exists():
                error_messages.append(
                    format_missing_baseline_file(rule, relative_path, root_dir)
                )
            else:
                pass

    if not error_messages:
        return 0
    else:
        for message in error_messages:
            print(message, file=sys.stderr)
        print(
            f"{len(error_messages)} coding-style check issue(s) found. "
            f"Read {AGENTS_DOC} before fixing.",
            file=sys.stderr,
        )
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Python files (defaults to sglang_omni/)",
    )
    parser.add_argument(
        "--lazy-logging-baseline",
        type=Path,
        default=LAZY_LOGGING_BASELINE,
        help="Path to the lazy percent-style logging baseline JSON",
    )
    parser.add_argument(
        "--type-checking-baseline",
        type=Path,
        default=TYPE_CHECKING_BASELINE,
        help="Path to the TYPE_CHECKING baseline JSON",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help=(
            "Tighten existing baseline JSON files from current violations "
            "across sglang_omni/ (refuses to increase any file count)"
        ),
    )
    args = parser.parse_args(argv)
    rules = default_rules(
        lazy_logging_baseline=args.lazy_logging_baseline,
        type_checking_baseline=args.type_checking_baseline,
    )
    if args.update_baseline:
        targets = iter_default_files()
    else:
        targets = resolve_targets(args.paths)
    return run_checks(targets, rules, update_baseline=args.update_baseline)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
