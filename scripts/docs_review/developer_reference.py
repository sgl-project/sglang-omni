# SPDX-License-Identifier: Apache-2.0
"""Detect structural additions under Developer Reference H2 sections, pages, and H2 headings."""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from scripts.docs_review.models import (
    DeveloperReferenceChanges,
    DeveloperReferenceDocument,
    DeveloperReferenceHeading,
    DeveloperReferenceToctreeEntry,
)

INDEX_RST_PATH = "docs/index.rst"
DEVELOPER_REFERENCE_PREFIX = "docs/developer_reference/"
DEVELOPER_REFERENCE_SECTIONS_PREFIX = "docs/developer_reference/sections/"
DEVELOPER_REFERENCE_CAPTION = "Developer Reference"
MARKDOWN_SUFFIXES = {".md", ".mdx"}
DOCUMENTATION_SUFFIXES = {".md", ".rst", ".mdx"}

FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
ATX_HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*#*[ \t]*$")
RST_DIRECTIVE_PATTERN = re.compile(r"\.\.\s+([\w-]+)::(?:\s+(.*))?$")
TITLED_TARGET_PATTERN = re.compile(r".+?\s*<([^<>]+)>")
EXTERNAL_TARGET_PATTERN = re.compile(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//|www\.)")
LITERAL_DIRECTIVE_NAMES = {"code", "code-block", "sourcecode", "parsed-literal", "raw"}

ReadFileAtCommit = Callable[[str, str], str | None]
ListSectionFilesAtCommit = Callable[[str], list[str]]


def normalize_toctree_target(source_path: str, raw_entry: str) -> str | None:
    """Resolve a toctree entry to a normalized repo-relative path without doc suffix."""
    titled = TITLED_TARGET_PATTERN.fullmatch(raw_entry)
    target = (titled.group(1) if titled else raw_entry).strip()
    if not target or target == "self" or EXTERNAL_TARGET_PATTERN.match(target):
        return None
    else:
        pass
    if target.startswith("/"):
        joined = posixpath.join("docs", target.lstrip("/"))
    else:
        source_dir = posixpath.dirname(source_path)
        joined = posixpath.join(source_dir, target) if source_dir else target
    normalized = posixpath.normpath(joined)
    return strip_doc_suffix(normalized)


def strip_doc_suffix(path: str) -> str:
    for suffix in (".md", ".rst", ".mdx"):
        if path.endswith(suffix):
            return path[: -len(suffix)]
        else:
            pass
    return path


def parse_rst_toctree_entries(
    source: str,
    caption: str = DEVELOPER_REFERENCE_CAPTION,
    source_path: str = INDEX_RST_PATH,
) -> list[DeveloperReferenceToctreeEntry]:
    """Extract toctree entries from RST toctree blocks matching the given caption."""
    entries: list[DeveloperReferenceToctreeEntry] = []
    directive_indentation: int | None = None
    option_indentation: int | None = None
    inactive_indentation: int | None = None
    current_caption = ""
    for line_number, line in enumerate(source.splitlines(), start=1):
        expanded = line.expandtabs()
        stripped = expanded.strip()
        indentation = len(expanded) - len(expanded.lstrip())
        if not stripped:
            continue
        else:
            pass
        if inactive_indentation is not None and indentation > inactive_indentation:
            continue
        else:
            inactive_indentation = None
        if directive_indentation is None or indentation <= directive_indentation:
            directive_indentation = None
            option_indentation = None
            current_caption = ""
            directive = RST_DIRECTIVE_PATTERN.fullmatch(stripped)
            directive_name = directive.group(1).lower() if directive else ""
            if directive and directive_name == "toctree" and not directive.group(2):
                directive_indentation = indentation
            elif directive_name in LITERAL_DIRECTIVE_NAMES or (
                not directive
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
            pass
        elif stripped.startswith(":"):
            option_indentation = indentation
            if stripped.lower().startswith(":caption:"):
                current_caption = stripped[len(":caption:") :].strip()
            else:
                pass
        elif current_caption == caption:
            option_indentation = None
            target_path = normalize_toctree_target(source_path, stripped)
            if target_path is not None:
                entries.append(
                    DeveloperReferenceToctreeEntry(
                        file_path=source_path,
                        line_number=line_number,
                        raw_entry=stripped,
                        target_path=target_path,
                        section_title=caption,
                    )
                )
            else:
                pass
        else:
            option_indentation = None
    return entries


def extract_first_h1(source: str, fallback: str = "") -> str:
    """Return the first ATX level-1 heading outside fenced code blocks."""
    fence_marker = ""
    first_non_empty = ""
    for line in source.splitlines():
        stripped = line.strip()
        if stripped and not first_non_empty:
            first_non_empty = stripped
        else:
            pass
        fence = FENCE_PATTERN.match(line)
        if fence_marker:
            if is_closing_fence(fence, fence_marker):
                fence_marker = ""
            else:
                pass
            continue
        elif fence:
            fence_marker = fence.group(1)
            continue
        else:
            pass
        heading = ATX_HEADING_PATTERN.match(line)
        if heading and len(heading.group(1)) == 1:
            return (heading.group(2) or "").strip() or fallback
        else:
            pass
    return first_non_empty or fallback


def parse_myst_toctree_entries(
    source: str, source_path: str
) -> list[DeveloperReferenceToctreeEntry]:
    """Extract entries from MyST fenced {toctree} blocks in a Markdown section page."""
    entries: list[DeveloperReferenceToctreeEntry] = []
    section_title = extract_first_h1(source, fallback=Path(source_path).stem)
    fence_marker = ""
    is_toctree = False
    is_yaml_options = False
    is_comment = False
    for line_number, line in enumerate(source.splitlines(), start=1):
        fence = FENCE_PATTERN.match(line)
        stripped = line.strip()
        if fence_marker:
            if is_closing_fence(fence, fence_marker):
                fence_marker = ""
                is_toctree = False
                is_yaml_options = False
            elif not is_toctree:
                pass
            elif stripped == "---":
                is_yaml_options = not is_yaml_options
            elif is_yaml_options or not stripped or stripped.startswith(":"):
                pass
            else:
                target_path = normalize_toctree_target(source_path, stripped)
                if target_path is not None:
                    entries.append(
                        DeveloperReferenceToctreeEntry(
                            file_path=source_path,
                            line_number=line_number,
                            raw_entry=stripped,
                            target_path=target_path,
                            section_title=section_title,
                        )
                    )
                else:
                    pass
        elif is_comment:
            is_comment = "-->" not in line
        elif stripped.startswith("<!--"):
            is_comment = "-->" not in line
        elif fence:
            fence_marker = fence.group(1)
            is_toctree = fence.group(2).strip() == "{toctree}"
            is_yaml_options = False
        else:
            pass
    return entries


def parse_markdown_h2_headings(
    source: str, file_path: str
) -> list[DeveloperReferenceHeading]:
    """Return all ATX H2 (##) headings outside fenced code blocks with section line spans."""
    lines = source.splitlines()
    fence_marker = ""
    markers: list[tuple[int, int, str]] = []
    for line_number, line in enumerate(lines, start=1):
        fence = FENCE_PATTERN.match(line)
        if fence_marker:
            if is_closing_fence(fence, fence_marker):
                fence_marker = ""
            else:
                pass
            continue
        elif fence:
            fence_marker = fence.group(1)
            continue
        else:
            pass
        heading = ATX_HEADING_PATTERN.match(line)
        if heading:
            level = len(heading.group(1))
            if level in (1, 2):
                markers.append((line_number, level, (heading.group(2) or "").strip()))
            else:
                pass
        else:
            pass
    headings: list[DeveloperReferenceHeading] = []
    for index, (line_number, level, title) in enumerate(markers):
        if level != 2:
            continue
        else:
            pass
        if index + 1 < len(markers):
            end_line = markers[index + 1][0] - 1
        else:
            end_line = len(lines)
        while end_line > line_number and not lines[end_line - 1].strip():
            end_line -= 1
        headings.append(
            DeveloperReferenceHeading(
                file_path=file_path,
                line_number=line_number,
                heading=title,
                section_line_count=max(1, end_line - line_number + 1),
            )
        )
    return headings


def is_closing_fence(fence: re.Match[str] | None, opening_marker: str) -> bool:
    return bool(
        fence
        and fence.group(1)[0] == opening_marker[0]
        and len(fence.group(1)) >= len(opening_marker)
        and not fence.group(2).strip()
    )


def diff_added_h2_headings(
    base_source: str, head_source: str, file_path: str
) -> list[DeveloperReferenceHeading]:
    """Return H2 headings present in head_source beyond those already in base_source."""
    base_counts = Counter(
        heading.heading.strip().lower()
        for heading in parse_markdown_h2_headings(base_source, file_path)
    )
    added: list[DeveloperReferenceHeading] = []
    for heading in parse_markdown_h2_headings(head_source, file_path):
        key = heading.heading.strip().lower()
        if base_counts[key] > 0:
            base_counts[key] -= 1
        else:
            added.append(heading)
    return added


def is_developer_reference_doc(file_path: str) -> bool:
    return (
        file_path.startswith(DEVELOPER_REFERENCE_PREFIX)
        and Path(file_path).suffix in DOCUMENTATION_SUFFIXES
    )


def build_developer_reference_changes(
    base_commit_sha: str,
    head_commit_sha: str,
    read_file: ReadFileAtCommit,
    list_section_files: ListSectionFilesAtCommit,
    changed_dev_ref_entries: list[tuple[str, str, str]],
) -> DeveloperReferenceChanges:
    """Analyze Developer Reference sidebar H2 entries, new docs, and new H2 headings."""
    base_index_entries = parse_rst_toctree_entries(
        read_file(base_commit_sha, INDEX_RST_PATH) or ""
    )
    head_index_entries = parse_rst_toctree_entries(
        read_file(head_commit_sha, INDEX_RST_PATH) or ""
    )
    base_index_targets = {entry.target_path for entry in base_index_entries}
    added_index_entries = tuple(
        entry
        for entry in head_index_entries
        if entry.target_path not in base_index_targets
    )
    base_uses_sections = any(
        entry.target_path.startswith(DEVELOPER_REFERENCE_SECTIONS_PREFIX)
        for entry in base_index_entries
    )
    head_uses_sections = any(
        entry.target_path.startswith(DEVELOPER_REFERENCE_SECTIONS_PREFIX)
        for entry in head_index_entries
    )

    base_all_targets = set(base_index_targets)
    for section_path in list_section_files(base_commit_sha):
        for entry in parse_myst_toctree_entries(
            read_file(base_commit_sha, section_path) or "", section_path
        ):
            base_all_targets.add(entry.target_path)

    added_section_entries_list: list[DeveloperReferenceToctreeEntry] = []
    for section_path in list_section_files(head_commit_sha):
        for entry in parse_myst_toctree_entries(
            read_file(head_commit_sha, section_path) or "", section_path
        ):
            if entry.target_path not in base_all_targets:
                added_section_entries_list.append(entry)
            else:
                pass
    added_section_entries = tuple(added_section_entries_list)

    added_documents_list: list[DeveloperReferenceDocument] = []
    added_h2_headings_list: list[DeveloperReferenceHeading] = []
    for status, base_path, head_path in changed_dev_ref_entries:
        if not is_developer_reference_doc(head_path):
            continue
        else:
            pass
        is_section_index = head_path.startswith(DEVELOPER_REFERENCE_SECTIONS_PREFIX)
        head_source = read_file(head_commit_sha, head_path) or ""
        if status.startswith(("A", "C")):
            h2_headings = (
                tuple(parse_markdown_h2_headings(head_source, head_path))
                if Path(head_path).suffix in MARKDOWN_SUFFIXES
                else ()
            )
            added_documents_list.append(
                DeveloperReferenceDocument(
                    file_path=head_path,
                    title=extract_first_h1(head_source, fallback=head_path),
                    line_count=len(head_source.splitlines()),
                    is_section_index=is_section_index,
                    h2_headings=h2_headings,
                )
            )
        elif status.startswith(("M", "R")) and not is_section_index:
            if Path(head_path).suffix in MARKDOWN_SUFFIXES:
                base_source = read_file(base_commit_sha, base_path) or ""
                added_h2_headings_list.extend(
                    diff_added_h2_headings(base_source, head_source, head_path)
                )
            else:
                pass
        else:
            pass

    added_documents = tuple(added_documents_list)
    added_h2_headings = tuple(added_h2_headings_list)
    is_sidebar_consolidation = bool(
        added_index_entries
        and not base_uses_sections
        and len(head_index_entries) < len(base_index_entries)
        and all(
            entry.target_path.startswith(DEVELOPER_REFERENCE_SECTIONS_PREFIX)
            for entry in added_index_entries
        )
    )
    return DeveloperReferenceChanges(
        base_index_entry_count=len(base_index_entries),
        head_index_entry_count=len(head_index_entries),
        base_uses_sections=base_uses_sections,
        head_uses_sections=head_uses_sections,
        added_index_entries=added_index_entries,
        added_section_entries=added_section_entries,
        added_documents=added_documents,
        added_h2_headings=added_h2_headings,
        is_sidebar_consolidation=is_sidebar_consolidation,
    )


def render_developer_reference_summary(changes: DeveloperReferenceChanges) -> str:
    """Render a compact summary for the review agent when Developer Reference additions exist."""
    if not changes.has_additions():
        return ""
    else:
        pass
    lines = ["## Developer Reference additions detected"]
    expanding = changes.expanding_index_entries()
    if expanding:
        grouping_note = (
            " (grouped H2 sections active)"
            if changes.head_uses_sections
            else " (flat toctree)"
        )
        lines.append(
            f"- Sidebar H2 entries in `{INDEX_RST_PATH}` under `:caption: Developer Reference`: "
            f"{changes.base_index_entry_count} -> {changes.head_index_entry_count}{grouping_note}"
        )
        for entry in expanding:
            lines.append(
                f"  - `{entry.file_path}`:{entry.line_number}: `{entry.raw_entry}`"
            )
    else:
        pass
    if changes.added_section_entries:
        lines.append("- New pages added under Developer Reference H2 section toctrees:")
        for entry in changes.added_section_entries:
            lines.append(
                f"  - `{entry.file_path}`:{entry.line_number} ({entry.section_title}): `{entry.raw_entry}`"
            )
    else:
        pass
    reviewable_docs = changes.reviewable_added_documents()
    if reviewable_docs:
        lines.append("- New Developer Reference documents:")
        for document in reviewable_docs:
            lines.append(
                f"  - `{document.file_path}` ({document.line_count} lines, "
                f"{len(document.h2_headings)} H2 heading(s); title: {document.title})"
            )
            for heading in document.h2_headings:
                lines.append(
                    f"    - line {heading.line_number}: `## {heading.heading}` ({heading.section_line_count} lines)"
                )
    else:
        pass
    if changes.added_h2_headings:
        lines.append(
            "- New H2 (`##`) headings added to existing Developer Reference documents:"
        )
        for heading in changes.added_h2_headings:
            lines.append(
                f"  - `{heading.file_path}`:{heading.line_number}: `## {heading.heading}` ({heading.section_line_count} lines)"
            )
    else:
        pass
    lines.append(
        "Apply the Developer Reference H2 review rules (`DEVELOPER_REFERENCE_H2_SCOPE` and "
        "`DEVELOPER_REFERENCE_CONCISENESS`) to these additions."
    )
    return "\n".join(lines)
