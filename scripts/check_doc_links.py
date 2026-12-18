#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Report relative links in docs/ Markdown whose target file does not exist.

Checks inline links, images and reference definitions outside fenced code and inline code. A target starting with a slash resolves from docs/, any other target from the linking page. External URLs and anchor-only links are skipped, and anchors are not verified. Checking does not rewrite files.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = REPO_ROOT / "docs"
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
INLINE_CODE_PATTERN = re.compile(r"(`+).*?\1")
INLINE_LINK_PATTERN = re.compile(
    r"!?\[[^\]]*\]\(\s*(?:<([^>]*)>|([^)\s]+))(?:\s+[\"'(][^)]*)?\)"
)
REFERENCE_DEFINITION_PATTERN = re.compile(
    r"^ {0,3}\[(?!\^)[^\]]+\]:\s*(?:<([^>]*)>|(\S+))"
)
EXTERNAL_TARGET_PATTERN = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//)")
FIX_HINT = (
    "Point the link at the file's current path (pages move, e.g. platform "
    "installation guides now live in docs/other_platforms/). See the "
    "Documentation checks section of docs/README.md."
)


@dataclass(frozen=True, kw_only=True)
class Violation:
    path: Path
    lineno: int
    col: int
    target: str
    detail: str


def iter_link_targets(source: str) -> Iterator[tuple[int, int, str]]:
    """Yield (line number, column, raw target) for each link outside code."""
    fence_marker = ""
    for lineno, line in enumerate(source.splitlines(), start=1):
        fence = FENCE_PATTERN.match(line)
        if fence_marker:
            if fence and fence.group(1)[0] == fence_marker[0]:
                fence_marker = ""
            else:
                pass
            continue
        elif fence:
            fence_marker = fence.group(1)
            continue
        else:
            pass
        # note (estella): blank out inline code so columns still match the source line.
        visible = INLINE_CODE_PATTERN.sub(lambda match: " " * len(match.group(0)), line)
        definition = REFERENCE_DEFINITION_PATTERN.match(visible)
        if definition:
            yield lineno, definition.start() + 1, definition.group(
                1
            ) or definition.group(2)
        else:
            for match in INLINE_LINK_PATTERN.finditer(visible):
                yield lineno, match.start() + 1, match.group(1) or match.group(2)


def resolve_target(page: Path, target: str, docs_root: Path) -> Path | None:
    """Return the local file a target points at, or None when it is not local."""
    if not target or target.startswith("#") or EXTERNAL_TARGET_PATTERN.match(target):
        return None
    else:
        pass
    path_part = unquote(re.split(r"[?#]", target, maxsplit=1)[0])
    if not path_part:
        return None
    elif path_part.startswith("/"):
        return docs_root / path_part.lstrip("/")
    else:
        return page.parent / path_part


def check_source(page: Path, source: str, *, docs_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for lineno, col, target in iter_link_targets(source):
        resolved = resolve_target(page, target, docs_root)
        if resolved is None or resolved.exists():
            continue
        else:
            violations.append(
                Violation(
                    path=page,
                    lineno=lineno,
                    col=col,
                    target=target,
                    detail=f"link target {target!r} does not exist",
                )
            )
    return violations


def display_path(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    else:
        return resolved.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", help="Markdown files (defaults to all of docs/)"
    )
    parser.add_argument(
        "--docs-root", type=Path, default=DOCS_ROOT, help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    docs_root = args.docs_root.resolve()
    if args.paths:
        pages = [Path(item).resolve() for item in args.paths if item.endswith(".md")]
    else:
        pages = sorted(docs_root.rglob("*.md"))
    violations: list[Violation] = []
    for page in pages:
        violations.extend(
            check_source(page, page.read_text(encoding="utf-8"), docs_root=docs_root)
        )
    for violation in violations:
        print(
            f"{display_path(violation.path)}:{violation.lineno}:{violation.col}: {violation.detail}",
            file=sys.stderr,
        )
    if violations:
        print(f"{len(violations)} broken link(s) in docs/. {FIX_HINT}", file=sys.stderr)
        return 1
    else:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
