# SPDX-License-Identifier: Apache-2.0
"""Enforce strict coding-style rules on net-new added lines in a git diff.

Run from the repository root:

    python -m scripts.check_diff_style --base "$BASE_SHA"
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.diff_style_rules import (
    VENDOR_SEGMENT,
    StyleViolation,
    check_ast_rules,
    discover_model_packages,
    file_scope_bucket,
    is_in_production_scope,
    is_in_test_scope,
    normalize_snippet,
)

STRICT_RUFF_CONFIG = ".ruff-diff-strict.toml"
DIFF_OLD_FILE_RE = re.compile(r"^--- a/(.+)$")
DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileDiffChange:
    path: str
    old_path: str | None
    added_lines: frozenset[int]


def parse_diff_changes(diff_text: str) -> dict[str, FileDiffChange]:
    """Extract added lines and old paths per repository-relative path."""
    added_by_file: dict[str, set[int]] = {}
    old_path_by_file: dict[str, str | None] = {}
    pending_old: str | None = None
    current_path: str | None = None
    in_hunk = False
    for raw_line in diff_text.split("\n"):
        line = raw_line.rstrip("\r")
        if line.startswith("diff --git "):
            pending_old = None
            current_path = None
            in_hunk = False
        elif not in_hunk and line.startswith("rename from "):
            pending_old = line[len("rename from ") :]
        elif not in_hunk and line.startswith("rename to "):
            current_path = line[len("rename to ") :]
            added_by_file.setdefault(current_path, set())
            old_path_by_file[current_path] = pending_old
        elif not in_hunk and line.startswith("--- "):
            old_match = DIFF_OLD_FILE_RE.match(line)
            pending_old = (
                old_match.group(1).rstrip("\t") if old_match is not None else None
            )
        elif not in_hunk and line.startswith("+++ "):
            match = DIFF_FILE_RE.match(line)
            if match is not None:
                current_path = match.group(1).rstrip("\t")
                added_by_file.setdefault(current_path, set())
                old_path_by_file[current_path] = pending_old
            else:
                current_path = None
        elif line.startswith("@@ "):
            in_hunk = True
            if current_path is not None:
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


def is_cross_scope_rename(
    change: FileDiffChange, model_packages: frozenset[str]
) -> bool:
    if change.old_path is None or change.old_path == change.path:
        return False
    else:
        old_area, old_model, old_cli, old_init = file_scope_bucket(
            Path(change.old_path), model_packages
        )
        new_area, new_model, new_cli, new_init = file_scope_bucket(
            Path(change.path), model_packages
        )
        return (
            new_area != old_area
            or (bool(new_model) and new_model != old_model)
            or (old_cli and not new_cli)
            or (old_init and not new_init)
        )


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
    resolved_root = repo_root.resolve()
    resolved_config = config_path.resolve()
    completed = subprocess.run(
        [
            ruff_bin,
            "check",
            "--no-fix",
            "--config",
            str(resolved_config),
            "--output-format=json",
            *(str(resolved_root / path) for path in target_paths),
        ],
        cwd=resolved_root,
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


def scan_files(
    root: Path,
    ruff_bin: str,
    config_path: Path,
    target_paths: Sequence[Path],
    model_packages: frozenset[str],
    *,
    ignore_syntax_errors: bool = False,
    lookup_root: Path | None = None,
) -> list[StyleViolation]:
    """Run Ruff strict rules and supplemental AST checks over target files."""
    prod_paths = [path for path in target_paths if is_in_production_scope(path)]
    ast_paths = [
        path
        for path in target_paths
        if is_in_production_scope(path) or is_in_test_scope(path)
    ]
    violations = run_ruff_strict(root, ruff_bin, config_path, prod_paths)
    effective_repo_root = lookup_root if lookup_root is not None else root
    for relative_path in ast_paths:
        source = (root / relative_path).read_text(encoding="utf-8")
        if ignore_syntax_errors:
            try:
                ast_hits = check_ast_rules(
                    relative_path,
                    source,
                    model_packages,
                    repo_root=effective_repo_root,
                )
            except SyntaxError:
                ast_hits = []
        else:
            ast_hits = check_ast_rules(
                relative_path,
                source,
                model_packages,
                repo_root=effective_repo_root,
            )
        violations.extend(ast_hits)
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
    base_args = [
        "git",
        "-c",
        "core.quotePath=false",
        "diff",
        "--unified=0",
        "--no-color",
        "--find-renames",
        "--diff-filter=AMCR",
        "--src-prefix=a/",
        "--dst-prefix=b/",
    ]
    if staged:
        args = [*base_args, "--cached", "--", "*.py"]
    elif base_ref is not None:
        effective = resolve_base_ref(repo_root, base_ref, staged=False)
        args = [*base_args, effective, "HEAD", "--", "*.py"]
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
    """Compute base-ref violation counts and normalized fingerprints at old_path."""
    old_sources: dict[str, str] = {}
    old_to_new: dict[str, list[str]] = {}
    for path_str, change in changes.items():
        if change.old_path is None or is_cross_scope_rename(change, model_packages):
            continue
        else:
            pass
        if change.old_path not in old_sources:
            shown = subprocess.run(
                ["git", "show", f"{base_ref}:{change.old_path}"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if shown.returncode != 0:
                continue
            else:
                old_sources[change.old_path] = shown.stdout
        else:
            pass
        old_to_new.setdefault(change.old_path, []).append(path_str)
    if not old_sources:
        return {}, {}
    else:
        pass

    counts_by_file: dict[str, Counter[tuple[str, str]]] = {}
    fps_by_file: dict[str, Counter[tuple[str, str, str]]] = {}
    resolved_repo = repo_root.resolve()
    with TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir).resolve()
        old_paths: list[Path] = []
        for old_path_str, source in old_sources.items():
            old_relative = Path(old_path_str)
            target = temp_root / old_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
            old_paths.append(old_relative)
        base_hits = scan_files(
            temp_root,
            ruff_bin,
            config_path,
            old_paths,
            model_packages,
            ignore_syntax_errors=True,
            lookup_root=resolved_repo,
        )
        for violation in base_hits:
            for mapped_path in old_to_new.get(violation.path, [violation.path]):
                counts_by_file.setdefault(mapped_path, Counter())[
                    (violation.code, violation.message)
                ] += 1
                fps_by_file.setdefault(mapped_path, Counter())[
                    (violation.code, violation.message, violation.fingerprint)
                ] += 1
    return counts_by_file, fps_by_file


def materialize_staged_files(
    repo_root: Path, staged_root: Path, paths: Sequence[str]
) -> None:
    """Export staged git index blobs into a temporary root for scanning."""
    for path_str in paths:
        if not path_str.endswith(".py"):
            continue
        else:
            pass
        shown = subprocess.run(
            ["git", "show", f":{path_str}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if shown.returncode != 0:
            continue
        else:
            pass
        target = staged_root / path_str
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(shown.stdout, encoding="utf-8")


def check_repository(
    repo_root: Path,
    ruff_bin: str,
    config_path: Path,
    added_by_file: Mapping[str, set[int]] | None,
    *,
    base_ref: str | None = None,
    changes: Mapping[str, FileDiffChange] | None = None,
    staged: bool = False,
) -> list[StyleViolation]:
    resolved_repo = repo_root.resolve()
    resolved_config = config_path.resolve()
    with ExitStack() as exit_stack:
        if staged and added_by_file is not None:
            scan_root = Path(exit_stack.enter_context(TemporaryDirectory())).resolve()
            paths_to_materialize = set(added_by_file)
            if changes is not None:
                paths_to_materialize.update(changes)
            else:
                pass
            materialize_staged_files(
                resolved_repo, scan_root, sorted(paths_to_materialize)
            )
            model_packages = discover_model_packages(
                resolved_repo
            ) | discover_model_packages(scan_root)
        else:
            scan_root = resolved_repo
            model_packages = discover_model_packages(resolved_repo)

        effective_added: dict[str, set[int]] | None
        if added_by_file is None:
            effective_added = None
            candidate_paths = [
                path.relative_to(scan_root)
                for directory in ("sglang_omni", "tests")
                if (scan_root / directory).is_dir()
                for path in sorted((scan_root / directory).rglob("*.py"))
                if not (
                    directory == "sglang_omni"
                    and VENDOR_SEGMENT in path.relative_to(scan_root).parts
                )
            ]
        else:
            effective_added = {
                path: set(lines) for path, lines in added_by_file.items()
            }
            if changes is not None:
                for path_str, change in changes.items():
                    if is_cross_scope_rename(change, model_packages):
                        file_path = scan_root / path_str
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
                and (scan_root / path_str).is_file()
            ]

        violations = scan_files(
            scan_root,
            ruff_bin,
            resolved_config,
            candidate_paths,
            model_packages,
            lookup_root=resolved_repo,
        )
    base_counts: dict[str, Counter[tuple[str, str]]] | None = None
    base_fps: dict[str, Counter[tuple[str, str, str]]] | None = None
    if base_ref is not None and changes is not None:
        base_counts, base_fps = compute_base_violation_counts(
            resolved_repo,
            ruff_bin,
            resolved_config,
            base_ref,
            changes,
            model_packages,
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
        staged=args.staged,
    )
    for violation in violations:
        print(
            f"{violation.path}:{violation.start_line}:{violation.column}: "
            f"{violation.code} {violation.message}"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
