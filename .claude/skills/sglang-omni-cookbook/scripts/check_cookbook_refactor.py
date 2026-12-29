# SPDX-License-Identifier: Apache-2.0
"""Check that a Cookbook refactor kept its commands, tables and anchors.

Run from the repository root with the merge base and the head of the change:

    base=$(git merge-base origin/main HEAD)
    python .claude/skills/sglang-omni-cookbook/scripts/check_cookbook_refactor.py \
        "$base" HEAD docs/cookbook/nemotron3_5_asr.md

HEAD may be any revision, or WORKTREE to read the uncommitted files.
When a refactor moves material into subpages, name them after the page so that
blocks and rows found there count as kept rather than removed:

    base=$(git merge-base origin/main HEAD)
    python .claude/skills/sglang-omni-cookbook/scripts/check_cookbook_refactor.py \
        "$base" WORKTREE docs/cookbook/fishaudio_drama3.md \
        docs/cookbook/fishaudio_drama3/tuning.md docs/cookbook/fishaudio_drama3/reference.md

The script compares the base and head versions of every named page and reports:

* fenced code blocks that changed (fail), were removed (warn) or were added
  (info). A block split into several blocks, or several blocks merged into one,
  is a warning only when the new blocks hold every line of the old ones exactly
  once and in the same order on each page; a block that gained, lost or
  reordered a line is a changed block. Each page is aligned with its head
  version before the checker looks for moves. A missing copy with a different
  block of the same language in its place between kept blocks fails. If the
  original appears elsewhere, a replacement can look like a move plus an
  addition. A new block there that is as similar to the original as a changed
  block is an edited copy and fails; any other is a non-blocking warning that
  includes a diff for human review. Inspect both locations even when the
  checker exits 0. A block rewritten past that similarity while the sections
  around it were reordered lands between other kept blocks, so it is only a
  removed block and an added one. Where blocks are
  paired by language, the language is compared without case, a code-block or
  code-tab directive counts as its argument, and bash, sh, shell, zsh,
  console and shell-session count as one language, as do py, python and
  python3, and yml and yaml;
  messages keep the tag as written. When the moved
  blocks were merged into one elsewhere, or the new block is in another
  language, the new block is only a note. When a copy left its place and no new
  block took it, the copy is removed (warn), since a move and a replacement
  cannot be told apart there. A block that changed only in blank lines is a
  note, except that a blank line directly after a line ending in a backslash
  ends the command, so adding or removing one is a change. A fence indented
  inside a list item is compared without that indentation. A directive whose
  body is Markdown, such as note, tip or tabs, holds prose and is not a block:
  its body is read like a page, so the code blocks, tables, links and labels
  in it are compared, with the same limits as on the page, but its headings
  are not anchors. As in CommonMark, a line that opens with three backticks
  and has another backtick after them starts a code span, not a fence;
* table rows whose name matches but whose value cells changed (fail), rows
  whose description changed (warn) or changed only in spacing, markup or a
  trailing full stop (info), rows that disappeared (warn) and rows that
  appeared (info). Rows are split into cells as the renderer splits them: a
  pipe after a backslash, also inside a code span, stays in its cell and
  compares as a plain pipe, outer pipes are optional, and a table needs a
  delimiter row as wide as its header. A cell past the header is compared by
  its position. A row is named by its first Parameter, Option, Flag, Argument,
  Name, Setting, Field, Environment variable or Factory arg column wherever
  that column sits, and otherwise by its first cell; a row whose name cell is
  empty belongs to the row above it. Names and value cells are compared without
  code spans, emphasis or links. Cells are compared by column title, so a
  reordered column still matches and swapped column titles above the same cells
  are a change. Columns titled Description, Usage, Notes or similar hold
  descriptions; every other column holds values, such as the name, type or
  default;
* table columns that a matched row lost (warn, once per table, with the values
  that column held) or gained (info). A value column whose title changed in the
  same position is renamed (warn, once per table), and its cells are compared
  under the new title;
* heading slugs, (label)= targets and explicit id anchors that a named page no
  longer defines as an anchor (warn), and among those the ones another document
  or the page itself still links to (fail). A label directly above a heading
  with the same slug is one anchor, and links may also use the docutils section
  id Sphinx gives each heading, such as pip-uv for "pip / uv". Links are inline
  links, with or without a title or angle brackets, reference definitions, HTML
  href attributes and links inside directives whose body is Markdown, such as
  note or tip; links in code fences do not count. Links are resolved from the
  document that holds them, with ./, ../, a leading / for the docs root,
  percent escapes and x.html for x.md, and are matched by the full target path,
  never by file name. A label is global, so a label a named page lost fails
  only when no head document defines it and a {ref} role still uses it;
* blocks and rows of every named page that existed at the base are compared
  together, whichever page is new, so moves between named pages are
  allowed. Each new page gets a note;
* on every named page, new or not, anchors defined twice and relative links
  whose file or fragment does not resolve (fail). Each of these messages names
  the page.

Removed blocks and rows are warnings because a D8 refactor may delete a copy
that a shared guide already owns. Confirm each one in the PR description.
The exit status is 1 when any check fails and 0 otherwise. It is 2, with
nothing compared and an ERROR line, when a revision is not a commit in the
repository (for example a merge base that a shallow clone does not contain),
when git cannot be run or cannot read a file that the revision lists (as in a
partial clone without lazy fetching), when the docs root is not a directory at
the head, when a named path is a directory, or when a working tree file cannot
be read. A page that a valid base does not list is checked as a new page.
The results do not depend on the order the pages are named in, and a UTF-8
byte order mark is ignored.

Not checked: prose; a parameter renamed in its name cell, which shows as a
removed row next to an added one; values swapped between two tables whose
rows share names and columns, since rows are paired by name and columns and
not by the table they sit in; a block whose language changed and nothing
else; fences indented four or more spaces and tables or fences inside block
quotes; table body lines without a pipe, which the renderer still treats as
rows; label uses other than {ref} roles on one line, such as {numref}, {any} or
a link to #label; reference definitions inside list items, with a title split
over two lines, or directly after a paragraph line; setext headings, emphasis
or entities in heading titles, a -1 suffix that collides with another heading,
and letters docutils transliterates in section ids; links written inside inline
code, which count as links; and pages not named on the command line. Compare
these in the rendered diff. Only the standard library and git are used.
"""

from __future__ import annotations

import argparse
import difflib
import os
import posixpath
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from urllib.parse import unquote

WORKTREE = "WORKTREE"
# As in CommonMark, a backtick fence has no backtick in its info string, so
# a line that opens with a code span of three backticks is not a fence.
FENCE_RE = re.compile(r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)$")
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$")
# Lines that end a table body, as markdown-it ends one: a block quote, list
# item or heading. A fence ends it too and is handled before tables.
TABLE_END_RE = re.compile(r"^ {0,3}(>|[-+*]\s|\d{1,9}[.)]\s|#{1,6}(\s|$))")
CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")
ID_RE = re.compile(r"""<[a-zA-Z][^>]*\sid=["']([^"']+)["']""")
MYST_TARGET_RE = re.compile(r"^\(([^)\s]+)\)=\s*$")
# An inline link destination, bare or in angle brackets, with an optional title.
LINK_RE = re.compile(
    r"""\]\(\s*(?:<([^<>\n]*)>|([^)\s]+))(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)"""
)
# A link reference definition; [^note]: starts a footnote instead.
REFERENCE_RE = re.compile(
    r"^ {0,3}\[(?!\^)[^\]]+\]:\s*(?:<([^<>\n]*)>|(\S+))"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*$"
)
HREF_RE = re.compile(r"""<[a-zA-Z][^>]*\shref=["']([^"']+)["']""")
REF_ROLE_RE = re.compile(r"\{(?:std:)?ref\}`([^`]+)`")
# Directives whose body MyST parses as Markdown, so links in them are links.
MARKDOWN_DIRECTIVES = {
    "admonition",
    "attention",
    "caution",
    "container",
    "danger",
    "deprecated",
    "error",
    "group-tab",
    "hint",
    "important",
    "note",
    "only",
    "seealso",
    "sidebar",
    "tab",
    "tabs",
    "tip",
    "topic",
    "versionadded",
    "versionchanged",
    "warning",
}
CHANGED_RATIO = 0.6
# Directives whose content is one code block and whose argument is its language.
CODE_DIRECTIVES = {"code", "code-block", "code-cell", "code-tab", "sourcecode"}
# Language tags that name the same kind of block. The docs tag runnable
# commands console as well as bash, without prompts or output.
LANGUAGE_ALIASES = {
    "bash": "shell",
    "console": "shell",
    "sh": "shell",
    "shell-session": "shell",
    "zsh": "shell",
    "py": "python",
    "python3": "python",
    "yml": "yaml",
}
# Header titles of columns that explain a row rather than state a value. A
# change in one of them is a wording change for a reviewer to confirm; a change
# in any other column, such as the name, type or default, changes behavior.
PROSE_COLUMNS = {
    "behavior",
    "behaviour",
    "comment",
    "comments",
    "description",
    "details",
    "effect",
    "explanation",
    "meaning",
    "notes",
    "purpose",
    "remarks",
    "usage",
}
COLUMN_ALIASES = {"default value": "default", "parameter name": "parameter"}
# Header titles of a column that names the row. When a table has one, rows are
# matched by its cell wherever the column sits; otherwise by the first cell.
KEY_COLUMNS = {
    "argument",
    "environment variable",
    "factory arg",
    "field",
    "flag",
    "name",
    "option",
    "parameter",
    "setting",
}


def title_name(title: str) -> str:
    """Normalize a header title: no markup or trailing colon, lower case, aliases resolved."""
    name = " ".join(re.sub(r"[`*]", "", title).lower().split()).rstrip(":").rstrip()
    return COLUMN_ALIASES.get(name, name)


def plain(text: str) -> str:
    """Drop markup that renders the same value: links, emphasis, code spans and spacing."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text.strip())
    while wrapped := re.fullmatch(r"(\*\*|__|\*|_)(.+)\1", text):
        text = wrapped.group(2)
    return " ".join(text.replace("`", "").split())


def key_index(header: tuple[str, ...]) -> int:
    return next(
        (i for i, title in enumerate(header) if title_name(title) in KEY_COLUMNS), 0
    )


def heading_text(title: str) -> str:
    """Return a heading title without code span marks, link targets or HTML tags."""
    text = re.sub(r"`([^`]*)`", r"\1", title)
    # Link text may hold bracketed words, such as [Feat][TTS] in a PR title.
    text = re.sub(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"<[^>]+>", "", text).strip()


def slugify(title: str) -> str:
    """Reproduce the myst-parser heading anchor for one heading title."""
    return re.sub(r"[^\w一-鿿\- ]", "", heading_text(title).lower().replace(" ", "-"))


def section_id(title: str) -> str:
    """Reproduce the docutils section id of a heading, as docutils make_id forms it.

    Sphinx gives each section this id beside the myst anchor, so links may use either.
    """
    text = unicodedata.normalize("NFKD", heading_text(title).lower())
    text = re.sub(
        r"[^a-z0-9]+", "-", " ".join(text.encode("ascii", "ignore").decode().split())
    )
    return re.sub(r"^[-0-9]+|-+$", "", text)


def table_cells(line: str) -> list[str]:
    """Split a table row as markdown-it does: a pipe after a backslash stays in its cell.

    The backslash is dropped, so a cell holds the pipe the rendered table shows.
    """
    cells = CELL_SPLIT_RE.split(line.strip())
    if cells[0] == "":
        del cells[0]
    if cells and cells[-1] == "":
        cells.pop()
    return [cell.replace("\\|", "|").strip() for cell in cells]


def delimiter_width(line: str) -> int:
    """Return the column count of a table delimiter row such as |---|:-:|, else 0."""
    text = line.strip()
    if len(text) < 2 or not TABLE_SEPARATOR_RE.match(text) or re.match(r"-\s", text):
        return 0
    return sum(1 for part in text.split("|") if part.strip())


def cell_text(cells: tuple[str, ...] | list[str]) -> str:
    """Join cells into a Markdown row, escaping the pipes inside them."""
    return " | ".join(cell.replace("|", "\\|") for cell in cells)


@dataclass(frozen=True)
class Row:
    """One table body row and the header of the table it belongs to."""

    header: tuple[str, ...]
    cells: tuple[str, ...]

    @property
    def text(self) -> str:
        return cell_text(self.cells)


@dataclass
class Page:
    """What one document holds outside code fences.

    Anchors are the myst heading anchors, labels and explicit ids, each of
    which must be unique; aliases are docutils section ids that links also reach.
    """

    path: str
    fences: list[tuple[str, str]] = field(default_factory=list)
    rows: dict[str, list[Row]] = field(default_factory=dict)
    anchors: list[str] = field(default_factory=list)
    links: list[tuple[int, str]] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    refs: list[tuple[int, str]] = field(default_factory=list)

    @property
    def targets(self) -> set[str]:
        return {*self.anchors, *self.aliases}


def parse_page(path: str, source: str, *, directive_line: int | None = None) -> Page:
    """Collect fenced blocks, table rows, anchors, links and {ref} roles outside code fences.

    The body of a directive that MyST reads as Markdown is parsed like a page
    whose lines start after directive_line, except that its headings are not anchors.
    """
    page = Page(path)
    seen: dict[str, int] = {}
    fence: str | None = None
    info = ""
    indent = 0
    opened = 0
    body: list[str] = []
    first = directive_line or 0
    # Labels above this line with only blank lines or other labels between.
    pending: list[str] = []
    # The header of the table whose body the next line may continue.
    header: tuple[str, ...] | None = None
    delimiter = False
    last_key = ""

    def add_row(cells: list[str], row_header: tuple[str, ...]) -> None:
        nonlocal last_key
        index = key_index(row_header)
        # A row with an empty key cell continues the group of the row above it.
        key = (cells[index] if index < len(cells) else "") or last_key
        key = key or cell_text([cell for cell in cells if cell])
        if key:
            page.rows.setdefault(key, []).append(Row(row_header, tuple(cells)))
            last_key = key

    def add_markup(line: str, number: int) -> None:
        """Record the explicit ids, links and {ref} roles of a Markdown line."""
        page.anchors.extend(ID_RE.findall(line))
        found = [a or b for a, b in LINK_RE.findall(line)]
        if reference := REFERENCE_RE.match(line):
            found.append(reference.group(1) or reference.group(2))
        for link in [*found, *HREF_RE.findall(line)]:
            page.links.append((number, link))
        for role in REF_ROLE_RE.findall(line):
            label = re.fullmatch(r"(?s).*<([^<>]+)>\s*", role)
            page.refs.append((number, (label.group(1) if label else role).strip()))

    def close_fence() -> None:
        directive = re.match(r"\{([\w:-]+)\}", info)
        if directive and directive.group(1) in MARKDOWN_DIRECTIVES:
            inner = parse_page(path, "\n".join(body), directive_line=opened)
            page.fences.extend(inner.fences)
            for key, rows in inner.rows.items():
                page.rows.setdefault(key, []).extend(rows)
            page.anchors.extend(inner.anchors)
            page.labels.extend(inner.labels)
            page.links.extend(inner.links)
            page.refs.extend(inner.refs)
        else:
            page.fences.append((info, "\n".join(body).rstrip("\n")))

    # Sphinx reads a UTF-8 file without its byte order mark.
    lines = source.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    for number, line in enumerate(lines, start=1):
        match = FENCE_RE.match(line)
        if fence is None:
            if match:
                fence, info, body = match.group(1), match.group(2).strip(), []
                indent, opened = match.start(1), first + number
                header, last_key, pending = None, "", []
                continue
            target = MYST_TARGET_RE.match(line)
            # A heading inside a directive is a rubric, not a section.
            heading = HEADING_RE.match(line) if directive_line is None else None
            if heading:
                slug = slugify(heading.group(2))
                count = seen.get(slug, 0)
                seen[slug] = count + 1
                anchor = slug if count == 0 else f"{slug}-{count}"
                # A label right above a heading of the same slug is one id.
                if anchor not in pending:
                    page.anchors.append(anchor)
                if alias := section_id(heading.group(2)):
                    page.aliases.append(alias)
            if target:
                page.anchors.append(target.group(1))
                page.labels.append(target.group(1))
                pending.append(target.group(1))
            elif line.strip():
                pending = []
            add_markup(line, first + number)
            # A table is a row with a pipe above a delimiter row of as many
            # cells; its body runs to a line without a pipe or one that starts
            # another block. A piped row outside any table is a headerless row.
            cells = table_cells(line) if "|" in line else []
            following = lines[number] if number < len(lines) else ""
            if delimiter:
                delimiter = False
            elif header is not None and "|" in line and not TABLE_END_RE.match(line):
                add_row(cells, header)
            elif cells and len(cells) == delimiter_width(following):
                header, delimiter, last_key = tuple(cells), True, ""
            elif TABLE_ROW_RE.match(line) and not delimiter_width(line):
                add_row(cells, ())
            else:
                header, last_key = None, ""
            continue
        # As in CommonMark, up to the opening fence's indentation is removed.
        spaces = len(line) - len(line.lstrip(" "))
        content = line[min(spaces, indent) :]
        inner = FENCE_RE.match(content)
        bare = inner is not None and not inner.group(2).strip()
        # A bare fence as long as the outer one closes it, as CommonMark reads
        # a fence body raw.
        if bare and inner.group(1)[0] == fence[0] and len(inner.group(1)) >= len(fence):
            close_fence()
            fence = None
        else:
            body.append(content)
    if fence is not None:
        close_fence()
    else:
        pass
    return page


class GitError(RuntimeError):
    """A revision or file could not be read, so no comparison was made."""


class InputError(RuntimeError):
    """An argument names nothing that can be compared, so no comparison was made."""


class Tree:
    """Read files from a git revision or from the working tree, each file once.

    The revision must name a commit. A path it lacks reads as None, and a
    failed git command raises GitError.
    """

    def __init__(self, repo: Path, revision: str) -> None:
        self.repo = repo
        self.revision = revision
        self.commit = ""
        self.texts: dict[str, str | None] = {}
        self.pages: dict[str, Page | None] = {}
        self.kinds: dict[str, str] | None = None
        self.types: dict[str, str] = {}
        self.names: dict[Path, set[str]] = {}
        if revision != WORKTREE:
            self.commit = (
                self.git(
                    "rev-parse",
                    "--verify",
                    "--quiet",
                    f"{revision}^{{commit}}",
                    error=(
                        f"{revision} is not a commit in {repo}; fetch it first "
                        "(a shallow clone may not contain the merge base)"
                    ),
                )
                .decode()
                .strip()
            )

    def git(self, *args: str, error: str, data: bytes | None = None) -> bytes:
        try:
            result = subprocess.run(
                ["git", "-C", str(self.repo), *args], input=data, capture_output=True
            )
        except OSError as failure:
            raise GitError(f"cannot run git: {failure}") from failure
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"{error}: {detail}" if detail else error)
        return result.stdout

    def listing(self) -> dict[str, str]:
        """Map every path in the commit, directories included, to its object type."""
        if self.kinds is None:
            output = self.git(
                "ls-tree",
                "-r",
                "-t",
                "-z",
                "--full-tree",
                self.commit,
                error=f"cannot list the files at {self.revision}",
            )
            self.kinds = {}
            for entry in output.decode("utf-8", errors="replace").split("\0"):
                meta, _, name = entry.partition("\t")
                if name:
                    self.kinds[name] = meta.split()[1]
        return self.kinds

    def read_many(self, paths: list[str]) -> None:
        """Read every path not read yet, with one git call for all of them."""
        wanted = [path for path in dict.fromkeys(paths) if path not in self.texts]
        for path in wanted:
            self.texts[path] = None
        if self.revision == WORKTREE:
            for path in wanted:
                file = self.worktree_path(path)
                if file is not None and file.is_dir():
                    self.types[path] = "tree"
                elif file is not None:
                    self.types[path] = "blob"
                    self.texts[path] = file.read_bytes().decode(
                        "utf-8", errors="replace"
                    )
            return
        names = [path for path in wanted if path and "\n" not in path]
        if not names:
            return
        output = self.git(
            "cat-file",
            "--batch",
            data="".join(f"{self.commit}:{path}\n" for path in names).encode(),
            error=f"cannot read {len(names)} file(s) at {self.revision}",
        )
        # Each object is a header line, its content and a newline; a path the
        # commit lacks is one line ending in missing or ambiguous.
        position = 0
        missing = []
        for path in names:
            end = output.index(b"\n", position)
            header = output[position:end]
            position = end + 1
            if header.endswith((b" missing", b" ambiguous")):
                missing.append(path)
                continue
            _, kind, size = header.split()
            body = output[position : position + int(size)]
            position += int(size) + 1
            self.types[path] = kind.decode()
            if kind == b"blob":
                self.texts[path] = body.decode("utf-8", errors="replace")
        # Git also says missing for a listed file whose object it cannot read,
        # as in a partial clone, and that file must not pass as a new page.
        for path in missing:
            if self.listing().get(path) not in (None, "commit"):
                raise GitError(
                    f"{path} is in {self.revision} but git cannot read its "
                    "contents; fetch the missing objects (a partial or damaged "
                    "clone lacks them)"
                )

    def read(self, path: str) -> str | None:
        self.read_many([path])
        return self.texts[path]

    def page(self, path: str) -> Page | None:
        """Parse a file once; None when the revision lacks it."""
        if path not in self.pages:
            source = self.read(path)
            self.pages[path] = None if source is None else parse_page(path, source)
        return self.pages[path]

    def exists(self, path: str) -> bool:
        if self.texts.get(path) is not None:
            return True
        if self.revision == WORKTREE:
            return self.worktree_path(path) is not None
        return path in self.listing()

    def is_directory(self, path: str) -> bool:
        if path == ".":
            return True
        if self.revision == WORKTREE:
            file = self.worktree_path(path)
            return file is not None and file.is_dir()
        return self.listing().get(path) == "tree"

    def worktree_path(self, path: str) -> Path | None:
        """Return the file only if every part of path matches its spelling on disk.

        A case-insensitive file system would otherwise accept a path git does not have.
        """
        current = self.repo
        for part in path.split("/"):
            if current not in self.names:
                self.names[current] = (
                    set(os.listdir(current)) if current.is_dir() else set()
                )
            if part not in self.names[current]:
                return None
            current = current / part
        return current

    def documents(self, root: str) -> list[str]:
        if self.revision == WORKTREE:
            base = self.repo / root
            if not base.is_dir():
                return []
            return sorted(
                p.relative_to(self.repo).as_posix()
                for p in base.rglob("*")
                if p.suffix in {".md", ".rst"} and "_build" not in p.parts
            )
        prefix = "" if root == "." else f"{root}/"
        return sorted(
            path
            for path, kind in self.listing().items()
            if kind == "blob"
            and path.startswith(prefix)
            and path.endswith((".md", ".rst"))
        )


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)


def first_line(text: str) -> str:
    for line in text.split("\n"):
        if line.strip():
            return line.strip()[:80]
    return "<empty>"


def command_lines(body: str) -> list[str]:
    """Return the lines that are not blank, and a blank line that ends a continued line.

    After a trailing backslash a blank line ends the command, unless only blank lines follow.
    """
    lines = body.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    return [
        line if line.strip() else ""
        for index, line in enumerate(lines)
        if line.strip() or (index and lines[index - 1].rstrip().endswith("\\"))
    ]


def tiling(
    target: list[str], pieces: list[list[str]], pages: list[str] | None = None
) -> list[int] | None:
    """Return indexes of two or more pieces that join into target.

    Every target line must appear exactly once and in its original order. Pieces
    on the same page keep their order on it; pieces on different pages may come in any order.
    """
    names = list(dict.fromkeys(pages or [""] * len(pieces)))
    group = [names.index(page) for page in pages] if pages else [0] * len(pieces)
    keys = [(page, tuple(lines)) for page, lines in zip(group, pieces)]
    # Pages holding the same pieces in the same order are interchangeable, so a
    # failure is remembered by what each kind of page has left, not by page.
    content = [
        tuple(key[1] for key in keys if key[0] == page) for page in range(len(names))
    ]
    kind = [content.index(lines) for lines in content]
    left = [
        sum(1 for g in group[index:] if g == page) for index, page in enumerate(group)
    ]
    failed: set[tuple[int, tuple[tuple[int, int], ...]]] = set()

    def search(
        position: int, last: tuple[int, ...], chosen: list[int]
    ) -> list[int] | None:
        if position == len(target):
            return chosen if len(chosen) >= 2 else None
        state = (
            position,
            tuple(
                sorted(
                    (kind[page], left[index] - 1 if index >= 0 else len(content[page]))
                    for page, index in enumerate(last)
                )
            ),
        )
        if state in failed:
            return None
        tried: set[tuple[int, tuple[str, ...]]] = set()
        for index, lines in enumerate(pieces):
            page = group[index]
            # A later piece with the same lines on the same page has fewer
            # pieces left after it, so it cannot succeed where this one failed.
            if index <= last[page] or not lines or keys[index] in tried:
                continue
            tried.add(keys[index])
            if target[position : position + len(lines)] == lines:
                after = last[:page] + (index,) + last[page + 1 :]
                found = search(position + len(lines), after, [*chosen, index])
                if found is not None:
                    return found
        # Past the first piece every completion has two pieces, so a failure
        # from this state holds for every path that reaches it.
        if position:
            failed.add(state)
        return None

    return search(0, (-1,) * len(names), []) if target else None


@dataclass(frozen=True)
class Block:
    """A fenced block, the page it is on and its place among that page's blocks."""

    info: str
    body: str
    path: str
    position: int

    @cached_property
    def lines(self) -> list[str]:
        return command_lines(self.body)

    @cached_property
    def language(self) -> str:
        """The language the info string names, without case, directive or alias."""
        words = self.info.lower().split()
        directive = re.fullmatch(r"\{([\w:-]+)\}", words[0]) if words else None
        if directive and directive.group(1) in CODE_DIRECTIVES:
            words = words[1:]
        else:
            pass
        name = words[0] if words else ""
        return LANGUAGE_ALIASES.get(name, name)

    @property
    def label(self) -> str:
        return f"({self.info or 'no language'}): {first_line(self.body)}"


# The gap between two kept blocks of a page that a removed or added block sits in.
Gaps = dict[Block, tuple[str, int]]


def page_blocks(pages: list[Page]) -> list[Block]:
    return [
        Block(info, body, page.path, position)
        for page in pages
        for position, (info, body) in enumerate(page.fences)
    ]


def block_diff(old: str, new: str) -> str:
    diff = difflib.unified_diff(
        old.split("\n"), new.split("\n"), "base", "head", lineterm="", n=0
    )
    return "\n      ".join(line for line in diff if not line.startswith(("---", "+++")))


def joined(pieces: list[Block]) -> str:
    """Describe how pieces were joined: in order, or in order on each page they span."""
    paths = list(dict.fromkeys(piece.path for piece in pieces))
    if len(paths) < 2:
        return "every line kept in order"
    return f"across {', '.join(paths)}, every line kept in order on each page"


def kept_pairs(old: list[Block], new: list[Block]) -> list[tuple[int, int]]:
    """Pair the most blocks of two pages that hold the same lines, in page order.

    Among equal choices, leave the most blocks of one language facing each other
    between the same kept blocks, so a replaced copy stays beside its replacement.
    """
    a = [tuple(block.lines) for block in old]
    b = [tuple(block.lines) for block in new]
    # A common start and end always belong to a best pairing.
    start = end = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    while start + end < min(len(a), len(b)) and a[-1 - end] == b[-1 - end]:
        end += 1
    x, y = a[start : len(a) - end], b[start : len(b) - end]
    x_info = [block.language for block in old[start : len(old) - end]]
    y_info = [block.language for block in new[start : len(new) - end]]
    # score[i][j] rates x[i:] against y[j:]; one kept block outweighs every facing pair.
    weight = min(len(x), len(y)) + 1
    score = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i in reversed(range(len(x))):
        row, below = score[i], score[i + 1]
        for j in reversed(range(len(y))):
            if x[i] == y[j]:
                step = below[j + 1] + weight
            else:
                step = below[j + 1] + (x_info[i] == y_info[j])
            row[j] = max(step, below[j], row[j + 1])
    pairs = [(k, k) for k in range(start)]
    i = j = 0
    while i < len(x) and j < len(y):
        if x[i] == y[j] and score[i][j] == score[i + 1][j + 1] + weight:
            pairs.append((start + i, start + j))
            i, j = i + 1, j + 1
        elif score[i][j] == score[i + 1][j]:
            i += 1
        elif score[i][j] == score[i][j + 1]:
            j += 1
        else:
            i, j = i + 1, j + 1
    pairs.extend((len(a) - end + k, len(b) - end + k) for k in range(end))
    return pairs


def align_pages(
    base_pages: list[Page], head_pages: list[Page]
) -> tuple[list[tuple[Block, Block]], Gaps, Gaps]:
    """Pair the blocks each base page kept in place on the head page of that path.

    Also map every other block of those pages to the gap between kept blocks it sits in.
    """
    heads = {page.path: page for page in head_pages}
    kept: list[tuple[Block, Block]] = []
    old_gap: Gaps = {}
    new_gap: Gaps = {}
    for page in base_pages:
        if page.path not in heads:
            continue
        old, new = page_blocks([page]), page_blocks([heads[page.path]])
        i = j = 0
        pairs = [*kept_pairs(old, new), (len(old), len(new))]
        for gap, (x, y) in enumerate(pairs):
            old_gap.update((block, (page.path, gap)) for block in old[i:x])
            new_gap.update((block, (page.path, gap)) for block in new[j:y])
            if x < len(old):
                kept.append((old[x], new[y]))
            i, j = x + 1, y + 1
    return kept, old_gap, new_gap


def replaced_in_place(
    removed: list[Block],
    added: list[Block],
    old_gap: Gaps,
    new_gap: Gaps,
) -> list[tuple[Block, Block]]:
    """Pair removed and added blocks of one language between the same kept blocks of a page.

    The most similar pairs are taken first, so the order of the removed blocks does not decide.
    """
    ranked = sorted(
        (-difflib.SequenceMatcher(None, block.body, other.body).ratio(), i, j)
        for i, block in enumerate(removed)
        for j, other in enumerate(added)
        if old_gap.get(block)
        and new_gap.get(other) == old_gap.get(block)
        and other.language == block.language
    )
    partners: dict[int, int] = {}
    for _, i, j in ranked:
        if i not in partners and j not in partners.values():
            partners[i] = j
        else:
            pass
    return [(removed[i], added[partners[i]]) for i in sorted(partners)]


def compare_fences(
    base_pages: list[Page], head_pages: list[Page], report: Report
) -> None:
    """Compare the blocks of the named pages that exist at the base with the head pages."""
    kept, old_gap, new_gap = align_pages(base_pages, head_pages)
    for block, other in kept:
        if block.body != other.body:
            report.note(f"fenced block changed only in blank lines {block.label}")
    stayed = {block for block, _ in kept}
    matched = {other for _, other in kept}
    added = [block for block in page_blocks(head_pages) if block not in matched]
    removed = [block for block in page_blocks(base_pages) if block not in stayed]
    # A block that left its place may have moved, so it is matched to the same
    # block anywhere. Copies whose place a new block took go last, after every
    # other copy had its exact, blank-line and split match: when one copy moved
    # and another was replaced, the replaced one is left over.
    places = {(new_gap[b], b.language) for b in added if b in new_gap}
    replaced = [b for b in removed if (old_gap.get(b), b.language) in places]
    moved: list[Block] = []
    for bucket in ([b for b in removed if b not in replaced], replaced):
        for block in bucket:
            same = next((i for i, b in enumerate(added) if b.body == block.body), None)
            if same is not None:
                removed.remove(block)
                moved.append(block)
                del added[same]
            else:
                pass
        for block in [b for b in bucket if b in removed]:
            same = next(
                (i for i, b in enumerate(added) if b.lines == block.lines), None
            )
            if same is not None:
                removed.remove(block)
                moved.append(block)
                del added[same]
                report.note(f"fenced block changed only in blank lines {block.label}")
            else:
                pass
        for block in [b for b in bucket if b in removed]:
            parts = tiling(
                block.lines, [b.lines for b in added], [b.path for b in added]
            )
            if parts:
                pieces = [added[i] for i in parts]
                removed.remove(block)
                # A block split where it stood has not left its place.
                if all(new_gap.get(piece) != old_gap.get(block) for piece in pieces):
                    moved.append(block)
                else:
                    pass
                for i in sorted(parts, reverse=True):
                    del added[i]
                report.warn(
                    f"fenced block split into {len(parts)} blocks, {joined(pieces)} {block.label}"
                )
            else:
                pass
    index = 0
    while index < len(added):
        block = added[index]
        parts = tiling(
            block.lines, [b.lines for b in removed], [b.path for b in removed]
        )
        if parts:
            pieces = [removed[i] for i in parts]
            for i in sorted(parts, reverse=True):
                del removed[i]
            del added[index]
            report.warn(
                f"{len(parts)} fenced blocks merged into one, {joined(pieces)} {block.label}"
            )
        else:
            index += 1
    unpaired: list[Block] = []
    for block in removed:
        best, ratio = None, 0.0
        for candidate in added:
            score = difflib.SequenceMatcher(None, block.body, candidate.body).ratio()
            if score > ratio:
                best, ratio = candidate, score
        if best is not None and ratio >= CHANGED_RATIO:
            added.remove(best)
            report.fail(
                f"fenced block changed {block.label}\n      {block_diff(block.body, best.body)}"
            )
        else:
            unpaired.append(block)
    # A block rewritten too far to look similar still sits where the old one did.
    for block, other in replaced_in_place(unpaired, added, old_gap, new_gap):
        unpaired.remove(block)
        added.remove(other)
        report.fail(
            f"fenced block replaced in place {block.label}\n      {block_diff(block.body, other.body)}"
        )
    for block in unpaired:
        report.warn(f"fenced block removed {block.label}")
    # A new block where a moved one stood may be a move plus a new command or a
    # replacement whose old text survives elsewhere; a reviewer has to decide.
    # One as similar to the moved block as a changed block is an edited copy.
    for block, other in replaced_in_place(moved, added, old_gap, new_gap):
        added.remove(other)
        diff = block_diff(block.body, other.body)
        ratio = difflib.SequenceMatcher(None, block.body, other.body).ratio()
        if ratio >= CHANGED_RATIO:
            report.fail(
                f"fenced block moved and an edited copy took its place {block.label}"
                f"\n      {diff}"
            )
        else:
            report.warn(
                f"fenced block moved and a new block of the same language took its place"
                f" {block.label}; confirm the new block is not a replacement"
                f"\n      {diff}"
            )
    for block in added:
        report.note(f"fenced block added: {first_line(block.body)}")


def column_names(row: Row) -> list[str]:
    """Name each cell of a row by its column title, so tables compare by column.

    A cell past the header, which the renderer drops, is named by its position.
    """
    names: list[str] = []
    counts: dict[str, int] = {}
    for index in range(1, max(len(row.header), len(row.cells)) + 1):
        name = title_name(row.header[index - 1]) if index <= len(row.header) else ""
        if name in PROSE_COLUMNS:
            name = "description"
        name = name or f"column {index}"
        counts[name] = counts.get(name, 0) + 1
        names.append(name if counts[name] == 1 else f"{name} {counts[name]}")
    return names


def columns(row: Row) -> dict[str, str]:
    names = column_names(row)
    cells = list(row.cells) + [""] * (len(names) - len(row.cells))
    return dict(zip(names, cells))


def is_prose(name: str) -> bool:
    return name == "description" or name.startswith("description ")


def same_wording(old: str, new: str) -> bool:
    """Treat markup, whitespace and a trailing full stop, colon or semicolon as layout."""

    def normalize(text: str) -> str:
        return plain(text).rstrip(".;:").rstrip()

    return normalize(old) == normalize(new)


def renamed_columns(row: Row, other: Row) -> dict[str, str]:
    """Pair value columns that only one row has and that sit at the same position."""
    before, after = column_names(row), column_names(other)
    return {
        old: new
        for old, new in zip(before, after)
        if old not in after
        and new not in before
        and not is_prose(old)
        and not is_prose(new)
    }


def row_distance(row: Row, other: Row) -> tuple[int, int, int]:
    """Rank a head row as the partner of a base row, lowest first.

    A changed value and a value column the head row lacks count alike, then
    columns whose title only one row has (a rename counts once), then changed descriptions.
    """
    before, after = column_names(row), column_names(other)
    renamed = renamed_columns(row, other)
    lost = [name for name in before if name not in after and name not in renamed]
    gained = [n for n in after if n not in before and n not in renamed.values()]
    values, prose, _ = cell_changes(row, other)
    hidden = sum(1 for name in lost if not is_prose(name))
    return len(values) + hidden, len(lost) + len(gained) + len(renamed), len(prose)


def cell_changes(row: Row, other: Row) -> tuple[list[str], list[str], list[str]]:
    """Return the changed value, description and layout-only cells of two rows."""
    before, after = columns(row), columns(other)
    renamed = renamed_columns(row, other)
    values: list[str] = []
    prose: list[str] = []
    layout: list[str] = []
    for name, old in before.items():
        target = renamed.get(name, name)
        if target not in after or after[target] == old:
            continue
        label = name if target == name else f"{name} (now {target})"
        change = f"{label}: {old} -> {after[target]}"
        if not is_prose(name):
            if plain(old) == plain(after[target]):
                layout.append(label)
            else:
                values.append(change)
        elif same_wording(old, after[target]):
            layout.append(label)
        else:
            prose.append(change)
    return values, prose, layout


def column_titles(row: Row) -> dict[str, str]:
    names = column_names(row)
    return dict(zip(names, (*row.header, *names[len(row.header) :])))


def report_columns(
    dropped: dict[tuple[tuple[str, ...], str], list[str]],
    added: dict[tuple[tuple[str, ...], str], int],
    renamed: dict[tuple[tuple[str, ...], str, str], int],
    report: Report,
) -> None:
    """Report each dropped, renamed or added column once per table instead of per row."""
    for (header, old, new), count in renamed.items():
        report.warn(
            f"table column {old} renamed to {new} in the table headed "
            f"{cell_text(header)} ({count} matched row(s)); its values were compared "
            "under the new title; confirm the new title means the same"
        )
    for (header, title), cells in dropped.items():
        values = list(dict.fromkeys(cell for cell in cells if cell))
        shown = ", ".join(values[:6]) + (", ..." if len(values) > 6 else "")
        report.warn(
            f"table column {title} dropped from the table headed "
            f"{cell_text(header)} ({len(cells)} matched row(s); values: "
            f"{shown or 'none'}); confirm each value is still stated or no longer applies"
        )
    for (header, title), count in added.items():
        report.note(
            f"table column {title} added to the table headed "
            f"{cell_text(header)} ({count} matched row(s))"
        )


def compare_rows(base: Page, head_pages: list[Page], report: Report) -> None:
    dropped: dict[tuple[tuple[str, ...], str], list[str]] = {}
    added: dict[tuple[tuple[str, ...], str], int] = {}
    renamed: dict[tuple[tuple[str, ...], str, str], int] = {}
    # Keys are matched without markup, so a key that only gains or loses
    # backticks or emphasis still compares its row.
    head_rows: dict[str, list[Row]] = {}
    for page in head_pages:
        for key, rows in page.rows.items():
            head_rows.setdefault(plain(key), []).extend(rows)
    base_rows: dict[str, tuple[str, list[Row]]] = {}
    for key, rows in base.rows.items():
        base_rows.setdefault(plain(key), (key, []))[1].extend(rows)
    for group, (key, rows) in base_rows.items():
        kept = head_rows.get(group, [])
        unmatched: list[Row] = []
        # Match unchanged rows first, by column title and value rather than by
        # row text, so swapped headers above the same cells count as a change.
        for row in rows:
            same = next(
                (other for other in kept if columns(other) == columns(row)), None
            )
            if same is None:
                unmatched.append(row)
            else:
                kept.remove(same)
        # Pair the closest rows first over the whole group, so neither the
        # order of the tables nor of the pages decides which rows pair.
        ranked = sorted(
            (row_distance(row, other), i, j)
            for i, row in enumerate(unmatched)
            for j, other in enumerate(kept)
        )
        partners: dict[int, int] = {}
        for _, i, j in ranked:
            if i not in partners and j not in partners.values():
                partners[i] = j
            else:
                pass
        for i, row in enumerate(unmatched):
            if i not in partners:
                report.warn(f"table row removed: {row.text}")
                continue
            else:
                other = kept[partners[i]]
            before, after = columns(row), columns(other)
            pairs = renamed_columns(row, other)
            old_titles, new_titles = column_titles(row), column_titles(other)
            for old, new in pairs.items():
                key_renamed = (row.header, old_titles[old], new_titles[new])
                renamed[key_renamed] = renamed.get(key_renamed, 0) + 1
            for name, title in old_titles.items():
                if name not in after and name not in pairs:
                    dropped.setdefault((row.header, title), []).append(before[name])
            for name, title in new_titles.items():
                if name not in before and name not in pairs.values():
                    key_added = (other.header, title)
                    added[key_added] = added.get(key_added, 0) + 1
            values, prose, layout = cell_changes(row, other)
            rows_diff = f"\n      - {row.text}\n      + {other.text}"
            if row.header != other.header:
                rows_diff = (
                    f"\n      - {cell_text(row.header)}: {row.text}"
                    f"\n      + {cell_text(other.header)}: {other.text}"
                )
            if values:
                report.fail(
                    f"table row changed for {key} ({'; '.join(values)}):{rows_diff}"
                )
            elif prose:
                report.warn(f"table row description changed for {key}:{rows_diff}")
            elif layout:
                report.note(
                    f"table row {key}: only punctuation, spacing or markup changed in "
                    f"{', '.join(layout)}"
                )
        for j in sorted(partners.values(), reverse=True):
            del kept[j]
    report_columns(dropped, added, renamed, report)
    # Every head row still listed was not matched to a base row.
    for rows in head_rows.values():
        for row in rows:
            report.note(f"table row added: {row.text}")


def link_target(source: str, link: str, docs_root: str) -> tuple[str, str] | None:
    """Resolve a link as MyST does: percent-decoded, from the document's directory.

    A path starting with / is under the documentation root. A URL gives None.
    """
    if re.match(r"^[a-z][a-z0-9+.-]*:", link, re.I) or link.startswith("//"):
        return None
    path, _, fragment = link.partition("#")
    path, fragment = unquote(path), unquote(fragment)
    if not path:
        return source, fragment
    start = docs_root if path.startswith("/") else posixpath.dirname(source)
    return posixpath.normpath(posixpath.join(start, path.lstrip("/"))), fragment


def source_path(tree: Tree, target: str) -> str:
    """Name the document Sphinx publishes as a missing target.html, if there is one."""
    stem, suffix = posixpath.splitext(target)
    if suffix == ".html" and not tree.exists(target):
        for source in (f"{stem}.md", f"{stem}.rst"):
            if tree.exists(source):
                return source
    return target


@dataclass
class Incoming:
    """What the head documents point at.

    Links are mapped by Markdown page, then fragment; labels are global in Sphinx.
    """

    links: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    refs: dict[str, list[str]] = field(default_factory=dict)
    labels: set[str] = field(default_factory=set)


def incoming_links(tree: Tree, docs_root: str, named: list[str]) -> Incoming:
    """Index the links, {ref} roles and labels of every head document.

    Links resolve from the linking document, so pages sharing a file name stay apart.
    """
    paths = list(dict.fromkeys([*named, *tree.documents(docs_root)]))
    tree.read_many(paths)
    found = Incoming()
    for page in filter(None, map(tree.page, paths)):
        found.labels.update(label.lower() for label in page.labels)
        for _, label in page.refs:
            found.refs.setdefault(label.lower(), []).append(page.path)
        for _, link in page.links:
            resolved = link_target(page.path, link, docs_root)
            if resolved is None or not resolved[1]:
                continue
            target = source_path(tree, resolved[0])
            if target.endswith(".md"):
                users = found.links.setdefault(target, {}).setdefault(resolved[1], [])
                users.append(page.path)
    return found


def check_anchors(
    base: Page | None,
    head: Page,
    incoming: Incoming,
    named: set[str],
    report: Report,
) -> None:
    """Check the anchors a page lost since the base and the links into the page."""
    head_anchors = head.targets
    linked = incoming.links.get(head.path, {})
    # A label is lost when no head document defines it, even if a heading of
    # the same name still gives the page that anchor: a {ref} needs the label.
    lost_labels = {
        label.lower(): label
        for label in (base.labels if base else [])
        if label.lower() not in incoming.labels
    }
    used = {key for key in lost_labels if incoming.refs.get(key)}
    lost = [
        anchor
        for anchor in dict.fromkeys(base.anchors if base else [])
        if anchor not in head_anchors
    ]
    for anchor in lost:
        users = sorted(set(linked.get(anchor, [])) - {head.path})
        if users:
            report.fail(
                f"{head.path}: anchor #{anchor} removed but linked from {', '.join(users)}"
            )
        elif anchor in linked:
            report.fail(
                f"{head.path}: anchor #{anchor} removed but the page still links to it"
            )
        elif anchor.lower() not in used:
            report.warn(
                f"{head.path}: anchor #{anchor} no longer defined "
                "(preserve it with <span id> if it was published)"
            )
    for key in sorted(used):
        report.fail(
            f"{head.path}: label {lost_labels[key]} removed but {{ref}} roles in "
            f"{', '.join(sorted(set(incoming.refs[key])))} still use it"
        )
    # The link checks of the named pages already report their own broken links.
    for fragment, users in sorted(linked.items()):
        others = sorted(set(users) - named)
        if fragment not in head_anchors and fragment not in lost and others:
            report.fail(
                f"{head.path}: inbound link to #{fragment} from {', '.join(others)} "
                "has no target"
            )


def check_duplicate_anchors(page: Page, report: Report) -> None:
    duplicates = {a for a in page.anchors if page.anchors.count(a) > 1}
    for anchor in sorted(duplicates):
        report.fail(f"anchor #{anchor} is defined more than once in {page.path}")


def check_links(page: Page, tree: Tree, docs_root: str, report: Report) -> None:
    anchors = page.targets
    for number, link in page.links:
        where = f"{page.path} line {number}"
        resolved = link_target(page.path, link, docs_root)
        if resolved is None:
            continue
        target, fragment = resolved
        if link.startswith("#"):
            if fragment and fragment not in anchors:
                report.fail(f"{where}: link #{fragment} has no target on the page")
            continue
        if target == ".." or target.startswith("../"):
            path = link.partition("#")[0]
            report.fail(f"{where}: link target {path} is outside the repository")
            continue
        target = source_path(tree, target)
        if not target.endswith((".md", ".rst")):
            if not tree.exists(target):
                report.fail(f"{where}: link target {target} does not exist")
            continue
        target_page = tree.page(target)
        if target_page is None:
            report.fail(f"{where}: link target {target} does not exist")
        elif (
            fragment and target.endswith(".md") and fragment not in target_page.targets
        ):
            report.fail(f"{where}: {target} has no anchor #{fragment}")


def repo_path(path: str) -> str:
    """Spell a repository path the way git lists it: forward slashes, no dot parts."""
    return posixpath.normpath(path.replace("\\", "/"))


def run(
    repo: Path,
    base_rev: str,
    head_rev: str,
    page_path: str,
    extra: list[str],
    docs_root: str,
) -> Report:
    report = Report()
    # Pages are checked in path order, so the order they are named in does not matter.
    paths = sorted({repo_path(path) for path in [page_path, *extra]})
    docs_root = repo_path(docs_root)
    base_tree, head_tree = Tree(repo, base_rev), Tree(repo, head_rev)
    if not head_tree.is_directory(docs_root):
        raise InputError(f"the docs root {docs_root} is not a directory at {head_rev}")
    base_tree.read_many(paths)
    incoming = incoming_links(head_tree, docs_root, paths)
    for tree in (base_tree, head_tree):
        for path in paths:
            if tree.types.get(path) == "tree":
                raise InputError(
                    f"{path} is a directory at {tree.revision}; name its page files"
                )
    base = {path: page for path in paths if (page := base_tree.page(path)) is not None}
    head = {path: page for path in paths if (page := head_tree.page(path)) is not None}
    for path in paths:
        if path not in head:
            report.fail(f"{path} does not exist at {head_rev}")
        elif path not in base:
            report.note(
                f"{path} does not exist at {base_rev}; it is checked as a new page, "
                + (
                    "so blocks and rows on it count as moved from the other named pages"
                    if base
                    else "so only the link and duplicate anchor checks apply"
                )
            )
    if base:
        # Every named page that already existed contributes its base blocks and
        # rows, so a changed copy on any named page is compared, not added.
        pooled = Page(paths[0])
        for old in base.values():
            for key, rows in old.rows.items():
                pooled.rows.setdefault(key, []).extend(rows)
        compare_fences(list(base.values()), list(head.values()), report)
        compare_rows(pooled, list(head.values()), report)
    for path, page in head.items():
        check_anchors(base.get(path), page, incoming, set(head), report)
    # Every head page is published, whether or not it existed at the base.
    for page in head.values():
        check_duplicate_anchors(page, report)
        check_links(page, head_tree, docs_root, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", help="merge base revision")
    parser.add_argument(
        "head", help=f"head revision, or {WORKTREE} for the working tree"
    )
    parser.add_argument("page", help="repository path of the refactored page")
    parser.add_argument(
        "extra", nargs="*", help="head paths that received moved material"
    )
    parser.add_argument(
        "--repo", default=".", type=Path, help="repository root (default: .)"
    )
    parser.add_argument(
        "--docs-root", default="docs", help="documentation root for inbound links"
    )
    args = parser.parse_args(argv)
    try:
        report = run(
            args.repo.resolve(),
            args.base,
            args.head,
            args.page,
            args.extra,
            args.docs_root,
        )
    except (GitError, InputError, OSError) as error:
        # An OSError is a file that git or the working tree could not read.
        print(f"ERROR: {error}; nothing was compared", file=sys.stderr)
        return 2
    for title, items in (
        ("FAIL", report.failures),
        ("WARN", report.warnings),
        ("INFO", report.notes),
    ):
        for item in items:
            print(f"{title}: {item}")
    print(
        f"{len(report.failures)} failure(s), {len(report.warnings)} warning(s), "
        f"{len(report.notes)} note(s) for {args.page} ({args.base} -> {args.head})"
    )
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
