#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check that Developer Reference pages belong to the four existing H2 sections."""

from __future__ import annotations

import argparse
import fnmatch
import posixpath
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = REPO_ROOT / "docs"
INDEX_RST_NAME = "index.rst"
DEVELOPER_REFERENCE_DIR = "developer_reference"
SECTIONS_DIR = "developer_reference/sections"
DEVELOPER_REFERENCE_CAPTION = "Developer Reference"
DOCUMENT_SUFFIXES = (".md", ".rst")
APPLEDOUBLE_MAGIC = bytes.fromhex("0005160700020000")

CANONICAL_SECTIONS: tuple[tuple[str, str], ...] = (
    (
        "developer_reference/sections/architecture_and_runtime.md",
        "Architecture & Runtime",
    ),
    (
        "developer_reference/sections/model_and_feature_guides.md",
        "Model & Feature Guides",
    ),
    (
        "developer_reference/sections/benchmarks_and_profiling.md",
        "Benchmarks & Profiling",
    ),
    ("developer_reference/sections/contributing_and_ci.md", "Contributing & CI"),
)
CANONICAL_SECTION_TITLES = dict(CANONICAL_SECTIONS)
CANONICAL_SECTIONS_SUMMARY = ", ".join(
    f"{title} (docs/{relative_path})" for relative_path, title in CANONICAL_SECTIONS
)
EXEMPT_DEVELOPER_REFERENCE_DOCS = {
    "developer_reference/mlx.md": (
        "Excluded redirect; the published page is developer_reference/mlx/index.md."
    ),
}

FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,}|:{3,})(.*)$")
EXTERNAL_TARGET_PATTERN = re.compile(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//|www\.)")
RST_DIRECTIVE_PATTERN = re.compile(r"\.\.\s+([\w-]+)::(?:\s+(.*))?$")
RST_OPTION_PATTERN = re.compile(r":([\w-]+):(?:\s*(.*))?")
TITLED_TARGET_PATTERN = re.compile(r".+?\s*<([^<>]+)>")
GLOB_TOKEN_PATTERN = re.compile(r"\[[!]?\]?[^]]*\]|\*\*|\*|\?|.")
YAML_GLOB_PATTERN = re.compile(r"glob:\s*(?:true|yes|on)?", re.IGNORECASE)
LITERAL_DIRECTIVE_NAMES = {"code", "code-block", "sourcecode", "parsed-literal", "raw"}


@dataclass(frozen=True, kw_only=True)
class Violation:
    path: Path
    line_number: int
    rule: str
    detail: str


@dataclass(frozen=True, kw_only=True)
class ToctreeEntry:
    line_number: int
    raw_entry: str


@dataclass(frozen=True, kw_only=True)
class ToctreeBlock:
    source_path: Path
    line_number: int
    caption: str
    has_glob: bool
    glob_line_number: int | None
    entries: tuple[ToctreeEntry, ...]


def iter_doc_files(directory: Path) -> list[Path]:
    """Enumerate .md and .rst files under directory, skipping macOS AppleDouble files."""
    if not directory.exists():
        return []
    else:
        pass
    doc_paths: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in DOCUMENT_SUFFIXES:
            continue
        elif path.name.startswith("._"):
            with path.open("rb") as source_file:
                if source_file.read(len(APPLEDOUBLE_MAGIC)) == APPLEDOUBLE_MAGIC:
                    continue
                else:
                    pass
        else:
            pass
        doc_paths.append(path)
    return doc_paths


def toctree_glob_pattern(target: str) -> re.Pattern[str]:
    """Match Sphinx document names with single wildcards confined to one directory."""
    pattern_parts: list[str] = []
    for pattern_token in GLOB_TOKEN_PATTERN.findall(target):
        if pattern_token == "**":
            pattern_parts.append(".*")
        elif pattern_token == "*":
            pattern_parts.append("[^/]*")
        elif pattern_token == "?":
            pattern_parts.append("[^/]")
        elif pattern_token.startswith("[") and len(pattern_token) > 1:
            character_pattern = fnmatch.translate(pattern_token)
            pattern_parts.append(
                ("(?!/)" if pattern_token.startswith("[!") else "")
                + character_pattern.removesuffix(r"\Z").removesuffix(r"\z")
            )
        else:
            pattern_parts.append(re.escape(pattern_token))
    return re.compile("".join(pattern_parts))


def extract_markdown_toctree_lines(source: str) -> list[tuple[int, str]]:
    """Project closed MyST toctree blocks into numbered RST lines."""
    numbered_lines: list[tuple[int, str]] = []
    pending_lines: list[tuple[int, str]] = []
    fence_marker = ""
    is_toctree = False
    is_comment = False
    yaml_state: Literal["before", "inside", "after"] = "before"
    for line_number, line in enumerate(source.splitlines(), start=1):
        fence_match = FENCE_PATTERN.match(line)
        stripped = line.strip()
        if fence_marker:
            if (
                fence_match
                and fence_match.group(1)[0] == fence_marker[0]
                and len(fence_match.group(1)) >= len(fence_marker)
                and not fence_match.group(2).strip()
            ):
                if is_toctree:
                    numbered_lines.extend(pending_lines)
                else:
                    pass
                fence_marker, is_toctree, pending_lines = "", False, []
            elif not is_toctree:
                pass
            elif yaml_state == "before" and stripped == "---":
                yaml_state = "inside"
            elif yaml_state == "inside":
                if stripped == "---":
                    yaml_state = "after"
                    pending_lines.append((line_number, ""))
                elif YAML_GLOB_PATTERN.fullmatch(stripped):
                    pending_lines.append((line_number, "   :glob:"))
                elif stripped.lower().startswith("caption:"):
                    caption_value = stripped.split(":", 1)[1].strip()
                    pending_lines.append((line_number, f"   :caption: {caption_value}"))
                else:
                    pass
            elif stripped:
                yaml_state = "after"
                pending_lines.append((line_number, f"   {line}"))
            else:
                pending_lines.append((line_number, ""))
        elif is_comment:
            is_comment = "-->" not in line
        elif stripped.startswith("<!--"):
            is_comment = "-->" not in line
        elif fence_match:
            fence_marker = fence_match.group(1)
            is_toctree = fence_match.group(2).strip() == "{toctree}"
            yaml_state = "before"
            pending_lines = [(line_number, ".. toctree::")] if is_toctree else []
        else:
            pass
    return numbered_lines


def parse_document_toctrees(source_path: Path) -> list[ToctreeBlock]:
    """Parse active RST or MyST toctree blocks with captions, options, and line numbers."""
    source = source_path.read_text(encoding="utf-8")
    numbered_lines = (
        extract_markdown_toctree_lines(source)
        if source_path.suffix == ".md"
        else list(enumerate(source.splitlines(), start=1))
    )
    blocks: list[ToctreeBlock] = []
    directive_indentation: int | None = None
    option_indentation: int | None = None
    inactive_indentation: int | None = None
    active_option_name = ""
    block_line_number = 0
    has_glob = False
    glob_line_number: int | None = None
    caption_parts: list[str] = []
    entries: list[ToctreeEntry] = []

    for line_number, line in [*numbered_lines, (0, ".. end-sentinel")]:
        expanded_line = line.expandtabs()
        stripped = expanded_line.strip()
        indentation = len(expanded_line) - len(expanded_line.lstrip())
        if not stripped:
            if directive_indentation is not None:
                option_indentation, active_option_name = None, ""
            else:
                pass
            continue
        else:
            pass
        if (
            line_number != 0
            and inactive_indentation is not None
            and indentation > inactive_indentation
        ):
            continue
        else:
            inactive_indentation = None
        if (
            line_number == 0
            or directive_indentation is None
            or indentation <= directive_indentation
        ):
            if directive_indentation is not None:
                blocks.append(
                    ToctreeBlock(
                        source_path=source_path,
                        line_number=block_line_number,
                        caption=" ".join(caption_parts).strip(),
                        has_glob=has_glob,
                        glob_line_number=glob_line_number,
                        entries=tuple(entries),
                    )
                )
            else:
                pass
            directive_indentation = option_indentation = glob_line_number = None
            active_option_name, has_glob, caption_parts, entries = "", False, [], []
            if line_number == 0:
                break
            else:
                pass
            rst_directive = RST_DIRECTIVE_PATTERN.fullmatch(stripped)
            directive_name = rst_directive.group(1).lower() if rst_directive else ""
            if (
                rst_directive
                and directive_name == "toctree"
                and not rst_directive.group(2)
            ):
                directive_indentation, block_line_number = indentation, line_number
            elif directive_name in LITERAL_DIRECTIVE_NAMES or (
                not rst_directive
                and (
                    stripped == ".."
                    or stripped.startswith(".. ")
                    or stripped.endswith("::")
                )
            ):
                inactive_indentation = indentation
            else:
                pass
        elif option_indentation is not None and indentation > option_indentation:
            if active_option_name == "caption":
                caption_parts.append(stripped)
            else:
                pass
        elif stripped.startswith(":"):
            option_match = RST_OPTION_PATTERN.fullmatch(stripped)
            if option_match:
                option_indentation = indentation
                active_option_name = option_match.group(1).lower()
                option_value = (option_match.group(2) or "").strip()
                if active_option_name == "glob":
                    has_glob, glob_line_number = True, line_number
                elif active_option_name == "caption" and option_value:
                    caption_parts.append(option_value)
                else:
                    pass
            else:
                option_indentation, active_option_name = None, ""
                entries.append(
                    ToctreeEntry(line_number=line_number, raw_entry=stripped)
                )
        else:
            option_indentation, active_option_name = None, ""
            entries.append(ToctreeEntry(line_number=line_number, raw_entry=stripped))
    return blocks


def resolve_toctree_entry(
    source_path: Path,
    raw_entry: str,
    has_glob: bool,
    docs_root: Path,
    documents_by_stem: dict[str, Path],
) -> tuple[Literal["special", "resolved", "invalid"], list[Path]]:
    """Resolve an explicit or glob toctree entry to concrete paths under docs_root."""
    titled_match = TITLED_TARGET_PATTERN.fullmatch(raw_entry)
    target = (titled_match.group(1) if titled_match else raw_entry).strip()
    if not target or target == "self" or EXTERNAL_TARGET_PATTERN.match(target):
        return "special", []
    else:
        pass
    docs_root_resolved = docs_root.resolve()
    if target.startswith("/"):
        raw_relative = target.lstrip("/")
    else:
        source_dir = (
            source_path.resolve().relative_to(docs_root_resolved).parent.as_posix()
        )
        raw_relative = (
            target if source_dir == "." else posixpath.join(source_dir, target)
        )
    normalized_relative = posixpath.normpath(raw_relative)
    if normalized_relative in {".", ".."} or normalized_relative.startswith("../"):
        return "invalid", []
    elif has_glob and not titled_match and re.search(r"[*?\[]", target):
        glob_pattern = toctree_glob_pattern(normalized_relative)
        source_resolved = source_path.resolve()
        matched_paths = sorted(
            path
            for document_stem, path in documents_by_stem.items()
            if glob_pattern.fullmatch(document_stem) and path != source_resolved
        )
        return "resolved", matched_paths
    else:
        if normalized_relative.endswith(DOCUMENT_SUFFIXES):
            candidate_path = (docs_root_resolved / normalized_relative).resolve()
        else:
            markdown_path = (docs_root_resolved / f"{normalized_relative}.md").resolve()
            rst_path = (docs_root_resolved / f"{normalized_relative}.rst").resolve()
            candidate_path = (
                rst_path
                if not markdown_path.is_file() and rst_path.is_file()
                else markdown_path
            )
        if not candidate_path.is_relative_to(docs_root_resolved):
            return "invalid", []
        else:
            return "resolved", [candidate_path]


def check_index_toctree(
    docs_root: Path, canonical_paths: dict[Path, str]
) -> list[Violation]:
    """Validate that docs/index.rst lists only the four canonical H2 sections."""
    index_path = (docs_root / INDEX_RST_NAME).resolve()
    if not index_path.is_file():
        return [
            Violation(
                path=index_path,
                line_number=1,
                rule="missing-index-rst",
                detail="docs/index.rst is required to define the Developer Reference toctree",
            )
        ]
    else:
        pass
    dev_ref_blocks = [
        block
        for block in parse_document_toctrees(index_path)
        if block.caption == DEVELOPER_REFERENCE_CAPTION
    ]
    if not dev_ref_blocks:
        return [
            Violation(
                path=index_path,
                line_number=1,
                rule="missing-developer-reference-toctree",
                detail="docs/index.rst must include a ':caption: Developer Reference' toctree",
            )
        ]
    else:
        pass
    violations = [
        Violation(
            path=index_path,
            line_number=extra_block.line_number,
            rule="duplicate-developer-reference-toctree",
            detail="docs/index.rst must have only one ':caption: Developer Reference' toctree",
        )
        for extra_block in dev_ref_blocks[1:]
    ]
    seen_sections: set[Path] = set()
    for block in dev_ref_blocks:
        if block.has_glob:
            violations.append(
                Violation(
                    path=index_path,
                    line_number=block.glob_line_number or block.line_number,
                    rule="forbidden-glob",
                    detail="list the 4 Developer Reference H2 sections explicitly without :glob:",
                )
            )
        else:
            pass
        for entry in block.entries:
            status, target_paths = resolve_toctree_entry(
                index_path, entry.raw_entry, False, docs_root, {}
            )
            target_path = target_paths[0] if len(target_paths) == 1 else None
            if status != "resolved" or target_path not in canonical_paths:
                violations.append(
                    Violation(
                        path=index_path,
                        line_number=entry.line_number,
                        rule="unexpected-index-entry",
                        detail=(
                            f"do not add {entry.raw_entry!r} directly under Developer Reference "
                            f"in docs/index.rst; categorize it under one of the 4 H2 sections: "
                            f"{CANONICAL_SECTIONS_SUMMARY}"
                        ),
                    )
                )
            elif target_path in seen_sections:
                violations.append(
                    Violation(
                        path=index_path,
                        line_number=entry.line_number,
                        rule="duplicate-index-entry",
                        detail=f"duplicate Developer Reference H2 section entry {entry.raw_entry!r}",
                    )
                )
            else:
                seen_sections.add(target_path)
    primary_line = dev_ref_blocks[0].line_number
    for canonical_path, relative_path in canonical_paths.items():
        if canonical_path not in seen_sections:
            section_title = CANONICAL_SECTION_TITLES[relative_path]
            violations.append(
                Violation(
                    path=index_path,
                    line_number=primary_line,
                    rule="missing-section-entry",
                    detail=(
                        f"missing canonical Developer Reference H2 section "
                        f"{section_title!r} ({relative_path}) in docs/index.rst"
                    ),
                )
            )
        else:
            pass
    return violations


def collect_section_assignments(
    docs_root: Path, canonical_paths: dict[Path, str]
) -> tuple[dict[Path, list[str]], list[Violation]]:
    """Walk toctrees from the four canonical sections and record page ownership."""
    violations: list[Violation] = []
    documents_by_stem = {
        path.resolve().relative_to(docs_root).with_suffix("").as_posix(): path.resolve()
        for path in iter_doc_files(docs_root)
    }
    owner_sections_by_doc: dict[Path, list[str]] = {}
    for canonical_path, section_relative_path in canonical_paths.items():
        if not canonical_path.is_file():
            continue
        else:
            pass
        section_title = CANONICAL_SECTION_TITLES[section_relative_path]
        visited_in_section: set[Path] = {canonical_path}
        pending_pages: deque[Path] = deque([canonical_path])
        while pending_pages:
            current_page = pending_pages.popleft()
            seen_direct_targets: set[Path] = set()
            for block in parse_document_toctrees(current_page):
                for entry in block.entries:
                    status, target_paths = resolve_toctree_entry(
                        current_page,
                        entry.raw_entry,
                        block.has_glob,
                        docs_root,
                        documents_by_stem,
                    )
                    if status == "special":
                        continue
                    elif status == "invalid" or not target_paths:
                        violations.append(
                            Violation(
                                path=current_page,
                                line_number=entry.line_number,
                                rule="broken-toctree-target",
                                detail=f"toctree entry {entry.raw_entry!r} does not match a doc under docs/",
                            )
                        )
                        continue
                    else:
                        pass
                    for target_path in target_paths:
                        if not target_path.is_file():
                            violations.append(
                                Violation(
                                    path=current_page,
                                    line_number=entry.line_number,
                                    rule="broken-toctree-target",
                                    detail=f"toctree entry {entry.raw_entry!r} does not exist on disk",
                                )
                            )
                        elif target_path in canonical_paths:
                            violations.append(
                                Violation(
                                    path=current_page,
                                    line_number=entry.line_number,
                                    rule="nested-section-entry",
                                    detail=f"do not nest H2 section {entry.raw_entry!r} inside a toctree",
                                )
                            )
                        elif target_path in seen_direct_targets:
                            violations.append(
                                Violation(
                                    path=current_page,
                                    line_number=entry.line_number,
                                    rule="duplicate-section-entry",
                                    detail=f"duplicate toctree entry {entry.raw_entry!r} in {section_title!r}",
                                )
                            )
                        else:
                            seen_direct_targets.add(target_path)
                            if target_path not in visited_in_section:
                                visited_in_section.add(target_path)
                                owner_sections_by_doc.setdefault(
                                    target_path, []
                                ).append(section_title)
                                pending_pages.append(target_path)
                            else:
                                pass
    return owner_sections_by_doc, violations


def check_developer_reference(docs_root: Path = DOCS_ROOT) -> list[Violation]:
    """Validate Developer Reference H2 sections and article categorization."""
    docs_root_resolved = docs_root.resolve()
    canonical_paths = {
        (docs_root_resolved / relative_path).resolve(): relative_path
        for relative_path, _ in CANONICAL_SECTIONS
    }
    violations = check_index_toctree(docs_root_resolved, canonical_paths)
    for canonical_path, relative_path in canonical_paths.items():
        if not canonical_path.is_file():
            section_title = CANONICAL_SECTION_TITLES[relative_path]
            violations.append(
                Violation(
                    path=canonical_path,
                    line_number=1,
                    rule="missing-section-file",
                    detail=f"missing canonical Developer Reference H2 section file for {section_title!r}",
                )
            )
        else:
            pass
    sections_dir = (docs_root_resolved / SECTIONS_DIR).resolve()
    for section_doc in iter_doc_files(sections_dir):
        if section_doc.resolve() not in canonical_paths:
            violations.append(
                Violation(
                    path=section_doc,
                    line_number=1,
                    rule="unexpected-section-file",
                    detail=(
                        "do not add a new Developer Reference H2 section; categorize articles "
                        f"under one of the 4 existing H2 sections: {CANONICAL_SECTIONS_SUMMARY}"
                    ),
                )
            )
        else:
            pass
    owner_sections_by_doc, traversal_violations = collect_section_assignments(
        docs_root_resolved, canonical_paths
    )
    violations.extend(traversal_violations)
    for doc_path in iter_doc_files(docs_root_resolved / DEVELOPER_REFERENCE_DIR):
        doc_resolved = doc_path.resolve()
        if doc_resolved.is_relative_to(sections_dir):
            continue
        elif (
            doc_resolved.relative_to(docs_root_resolved).as_posix()
            in EXEMPT_DEVELOPER_REFERENCE_DOCS
        ):
            continue
        elif not owner_sections_by_doc.get(doc_resolved):
            violations.append(
                Violation(
                    path=doc_resolved,
                    line_number=1,
                    rule="uncategorized-developer-reference-doc",
                    detail=(
                        "categorize this page under one of the 4 Developer Reference "
                        f"H2 sections: {CANONICAL_SECTIONS_SUMMARY}"
                    ),
                )
            )
        else:
            pass
    for doc_resolved, assigned_sections in sorted(owner_sections_by_doc.items()):
        if len(assigned_sections) > 1:
            joined_sections = ", ".join(assigned_sections)
            violations.append(
                Violation(
                    path=doc_resolved,
                    line_number=1,
                    rule="duplicate-section-assignment",
                    detail=(
                        "assign this Developer Reference page to only one H2 section "
                        f"(currently listed under: {joined_sections})"
                    ),
                )
            )
        else:
            pass
    return violations


def format_path(path: Path, docs_root: Path) -> str:
    """Format violation path relative to repository root when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(docs_root.resolve().parent).as_posix()
    except ValueError:
        return resolved.as_posix()
    else:
        pass


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    violations = check_developer_reference(DOCS_ROOT)
    if not violations:
        return 0
    else:
        pass
    for violation in violations:
        relative_path = format_path(violation.path, DOCS_ROOT)
        print(
            f"{relative_path}:{violation.line_number}: {violation.rule}: {violation.detail}",
            file=sys.stderr,
        )
    print(
        f"{len(violations)} Developer Reference section violation(s). "
        "Every article under docs/developer_reference/ must belong to one of the "
        "4 existing H2 sections in docs/developer_reference/sections/.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
