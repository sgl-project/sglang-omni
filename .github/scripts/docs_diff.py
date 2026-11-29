"""Write a rendered diff of two Sphinx HTML builds for pull request review.

Docs Check builds the documentation twice, once from the pull request's base
commit and once from the pull request, and runs this script on the two output
directories. For every page whose article text differs, the script writes the
two rendered articles side by side under OUT_DIR/pages/, with the added,
removed, changed and moved blocks highlighted and the two panes scrolling in
step, plus an index of the changed, added and removed pages at
OUT_DIR/index.html. Docs Preview publishes the result next to the preview, so a
reviewer reads only what changed instead of the whole page.

Only the Python standard library is used.

Usage: python .github/scripts/docs_diff.py BASE_HTML PR_HTML OUT_DIR
"""

from __future__ import annotations

import difflib
import html
import json
import posixpath
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

# Pages that Sphinx generates from the others; their changes are noise.
SKIP_PAGES = {"genindex.html", "search.html", "py-modindex.html"}

BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "blockquote",
    "section",
    "article",
    "table",
    "dt",
    "dd",
    "br",
    "figcaption",
}
TEXT_FREE_TAGS = {"script", "style", "noscript"}
# Elements without an end tag; they must not change the nesting depth.
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
# The sphinx_book_theme wraps the page body in this element.
ARTICLE_TAG, ARTICLE_CLASS = "article", "bd-article"
# Sphinx adds a "#" link after every heading; it is not content.
HEADER_LINK_CLASS = "headerlink"
# The blocks the side-by-side view compares and highlights as units.
LEAF_TAGS = {
    "p",
    "pre",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "dt",
    "dd",
    "figcaption",
    "tr",
    "caption",
}
# Two differing blocks this similar are shown as one changed block.
CHANGED_RATIO = 0.45


class ArticleText(HTMLParser):
    """Collect the visible text of the article as one line per block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._current: list[str] = []
        self._depth = 0  # nesting depth inside the article, 0 when outside
        self._skip = 0  # nesting depth inside script/style/headerlink

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if self._depth == 0:
            if tag == ARTICLE_TAG and ARTICLE_CLASS in classes:
                self._depth = 1
            return
        if tag in VOID_TAGS:
            if tag == "br":
                self._flush()
            elif tag == "img" and not self._skip:
                self._current.append(
                    f"[image: {attributes.get('alt') or attributes.get('src') or ''}]"
                )
            return
        self._depth += 1
        if tag in TEXT_FREE_TAGS or HEADER_LINK_CLASS in classes:
            self._skip = self._depth
        if tag in BLOCK_TAGS:
            self._flush()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # A self-closing tag is a void element here, never a container.
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._depth == 0 or tag in VOID_TAGS:
            return
        if tag in BLOCK_TAGS:
            self._flush()
        if self._skip and self._depth <= self._skip:
            self._skip = 0
        self._depth -= 1
        if self._depth == 0:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._depth and not self._skip:
            self._current.append(data)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._current)).strip()
        if text:
            self.lines.append(text)
        self._current = []

    @classmethod
    def extract(cls, page: Path) -> list[str]:
        parser = cls()
        parser.feed(page.read_text(encoding="utf-8", errors="replace"))
        parser.close()
        parser._flush()
        return parser.lines


def page_title(lines: list[str], rel: str) -> str:
    return lines[0] if lines else rel


def list_pages(root: Path) -> dict[str, Path]:
    pages = {}
    for path in sorted(root.rglob("*.html")):
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_PAGES or rel.startswith(("_static/", "_sources/", "_diff/")):
            continue
        pages[rel] = path
    return pages


# --- Side-by-side rendering -------------------------------------------------


@dataclass
class Block:
    """One leaf block of an article: where its start tag sits and what it says."""

    tag: str
    start: int
    raw: str
    end: int = 0
    text: str = ""
    mark: str | None = None
    partner: Block | None = field(default=None, repr=False)
    eq: int | None = None


class Leaves(HTMLParser):
    """Record each leaf block's start offset, raw start tag and visible text."""

    def __init__(self, src: str) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self._line_starts = [0]
        for index, char in enumerate(src):
            if char == "\n":
                self._line_starts.append(index + 1)
        self._open: Block | None = None
        self._parts: list[str] = []
        self._depth = 0

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._line_starts[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in VOID_TAGS:
            return
        if self._open is None:
            if tag in LEAF_TAGS:
                self._open = Block(
                    tag=tag, start=self._offset(), raw=self.get_starttag_text() or ""
                )
                self._parts = []
                self._depth = 1
        else:
            self._depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID_TAGS or self._open is None:
            return
        self._depth -= 1
        if self._depth == 0:
            block = self._open
            block.end = self._offset() + len(f"</{tag}>")
            block.text = re.sub(r"\s+", " ", "".join(self._parts)).strip()
            if block.text:
                self.blocks.append(block)
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self._parts.append(data)

    @classmethod
    def parse(cls, src: str) -> list[Block]:
        parser = cls(src)
        parser.feed(src)
        parser.close()
        return parser.blocks


def article_html(page: Path) -> str:
    """Return the article's inner HTML with the pieces the view must not run."""
    source = page.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"<article\b[^>]*\bclass=\"[^\"]*\bbd-article\b[^\"]*\"[^>]*>(.*?)</article>",
        source,
        re.S,
    )
    body = match.group(1) if match else ""
    body = re.sub(r'<a class="headerlink"[^>]*>.*?</a>', "", body, flags=re.S)
    # The pull request's HTML is untrusted; the view keeps its own script and
    # styles so a page cannot hide or restyle its own changes.
    body = re.sub(
        r"<(script|style|noscript|iframe|object|embed|template)\b.*?</\1\s*>",
        "",
        body,
        flags=re.S | re.I,
    )
    body = re.sub(r"<(?:iframe|object|embed)\b[^>]*>", "", body, flags=re.I)
    body = re.sub(
        r"""\s+(?:on[a-z]+|style)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
        "",
        body,
        flags=re.I,
    )
    body = re.sub(r"\s+hidden(?=[\s>/])", "", body, flags=re.I)
    body = re.sub(
        r"""(href|src)\s*=\s*"\s*(?:javascript|vbscript|data):[^"]*\"""",
        r'\1="#"',
        body,
        flags=re.I,
    )
    return body.strip()


def sections(blocks: list[Block]) -> list[tuple[str, list[Block]]]:
    """Split the blocks at every h1/h2 so sections compare with sections."""
    groups: list[tuple[str, list[Block]]] = [("", [])]
    for block in blocks:
        if block.tag in {"h1", "h2"}:
            groups.append((block.text, []))
        groups[-1][1].append(block)
    return [group for group in groups if group[1]]


def diff_blocks(
    before: list[Block],
    after: list[Block],
    removed: list[Block],
    added: list[Block],
    counter: list[int],
) -> None:
    matcher = difflib.SequenceMatcher(
        None, [b.text for b in before], [b.text for b in after], autojunk=False
    )
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            # Equal blocks anchor the synchronized scrolling of the two panes.
            for k in range(i2 - i1):
                counter[0] += 1
                before[i1 + k].eq = after[j1 + k].eq = counter[0]
            continue
        old, new = before[i1:i2], after[j1:j2]
        for block in old:
            block.mark = "del"
        for block in new:
            block.mark = "add"
        if op == "replace":
            # Pair the most similar texts as changed; the rest stay removed/added.
            ranked = sorted(
                (
                    (
                        difflib.SequenceMatcher(
                            None, x.text, y.text, autojunk=False
                        ).ratio(),
                        i,
                        j,
                    )
                    for i, x in enumerate(old)
                    for j, y in enumerate(new)
                ),
                reverse=True,
            )
            used_old: set[int] = set()
            used_new: set[int] = set()
            for ratio, i, j in ranked:
                if ratio < CHANGED_RATIO:
                    break
                if i in used_old or j in used_new:
                    continue
                used_old.add(i)
                used_new.add(j)
                old[i].mark = new[j].mark = "chg"
                old[i].partner, new[j].partner = new[j], old[i]
        removed += old
        added += new


def classify(before: list[Block], after: list[Block]) -> None:
    """Mark every block del/add/chg/mov or leave it unmarked (equal).

    Sections with the same heading are compared block by block; the blocks of a
    section present on one side only are removed or added, and identical text
    that reappears elsewhere is paired as moved.
    """
    removed: list[Block] = []
    added: list[Block] = []
    counter = [0]
    after_sections = dict(sections(after))
    seen: set[str] = set()
    for title, blocks in sections(before):
        if title in after_sections:
            seen.add(title)
            diff_blocks(blocks, after_sections[title], removed, added, counter)
        else:
            for block in blocks:
                block.mark = "del"
            removed += blocks
    for title, blocks in sections(after):
        if title not in seen:
            for block in blocks:
                block.mark = "add"
            added += blocks
    # Identical text that only moved: pair removed with added.
    pool: dict[str, list[Block]] = {}
    for block in removed:
        pool.setdefault(block.text, []).append(block)
    for block in added:
        candidates = pool.get(block.text)
        if not candidates:
            continue
        other = candidates.pop(0)
        # Undo any "changed" pairing the two blocks had with other blocks.
        if other.partner is not None and other.partner is not block:
            other.partner.mark = "add"
            other.partner.partner = None
        if block.partner is not None and block.partner is not other:
            block.partner.mark = "del"
            block.partner.partner = None
        other.mark = block.mark = "mov"
        other.partner, block.partner = block, other


def annotate(src: str, blocks: list[Block], side: str) -> str:
    """Inject the mark classes and scroll anchors into the leaf start tags."""
    out = src
    for block in sorted(blocks, key=lambda b: b.start, reverse=True):
        if block.mark is None and block.eq is None:
            continue
        new = block.raw
        if block.mark:
            classes = f"mk mk-{block.mark}"
            if 'class="' in new:
                new = new.replace('class="', f'class="{classes} ', 1)
            else:
                new = new[:-1] + f' class="{classes}">'
            new = new[:-1] + f' data-mk="{side}-{block.start}">'
        if block.eq is not None:
            new = new[:-1] + f' data-eq="{block.eq}">'
        out = out[: block.start] + new + out[block.start + len(block.raw) :]
    return out


def relocate(src: str, rel: str, side: str) -> str:
    """Prefix ids per pane and point relative links and images at the preview."""
    src = re.sub(r'\sid="([^"]+)"', lambda m: f' id="{side}-{m.group(1)}"', src)
    site = "../" * (rel.count("/") + 2)
    page_dir = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""

    def fix(match: re.Match[str]) -> str:
        attribute, value = match.group(1), match.group(2)
        if value == "#":
            return match.group(0)
        if value.startswith("#"):
            return f'{attribute}="#{side}-{value[1:]}"'
        if not value or re.match(r"^[a-z][a-z0-9+.-]*:|^//", value, re.I):
            return match.group(0)
        parts = re.split(r"([?#])", value, maxsplit=1)
        path, suffix = parts[0], "".join(parts[1:])
        if not path:
            return match.group(0)
        target = posixpath.normpath(page_dir + path)
        return f'{attribute}="{site}{target}{suffix}"'

    return re.sub(r'\b(href|src)="([^"]*)"', fix, src)


STYLE = """
:root { --bg: #fbfbf9; --fg: #1d2126; --muted: #5f6872; --line: #d9dcd6; --panel: #fff; --accent: #2b6f8f; --code-bg: #f1f3ef;
  --add-bg: #e3f5e6; --add-line: #2f9e4f; --del-bg: #fbe7e6; --del-line: #d1434b; --chg-bg: #fdf3d2; --chg-line: #d19a12; --mov-bg: #e6eefb; --mov-line: #3b6fd1; }
@media (prefers-color-scheme: dark) { :root { --bg: #15181c; --fg: #e4e7ea; --muted: #99a3ad; --line: #2e343b; --panel: #1b1f24; --accent: #7cbbd9; --code-bg: #20252b;
  --add-bg: #173424; --add-line: #4fc26f; --del-bg: #3a1c1e; --del-line: #f07178; --chg-bg: #3a3014; --chg-line: #e3b341; --mov-bg: #1a2740; --mov-line: #6c9ef0; color-scheme: dark; } }
* { box-sizing: border-box; }
body { margin: 0; padding: 0 16px 16px; background: var(--bg); color: var(--fg); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.toolbar { display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center; padding: 10px 0 8px; border-bottom: 1px solid var(--line); }
.toolbar h1 { font-size: 1rem; margin: 0; font-weight: 600; word-break: break-all; }
.toolbar .links { font-size: 0.85rem; color: var(--muted); }
.toolbar a { color: var(--accent); }
.legend { display: flex; flex-wrap: wrap; gap: 6px; font-size: 0.8rem; }
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px 2px 6px; border-radius: 999px; border: 1px solid var(--line); background: var(--panel); font-variant-numeric: tabular-nums; }
.chip i { width: 10px; height: 10px; border-radius: 2px; border-left: 3px solid var(--l); background: var(--b); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-left: auto; font-size: 0.82rem; }
button { font: inherit; font-size: 0.82rem; color: var(--fg); background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button:hover { border-color: var(--accent); }
button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.counter { min-width: 4.5em; text-align: center; font-variant-numeric: tabular-nums; color: var(--muted); }
.panes { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }
.pane { min-width: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; }
.pane-head { padding: 8px 14px; border-bottom: 1px solid var(--line); font-size: 0.8rem; color: var(--muted); }
.pane-head strong { color: var(--fg); }
.pane-body { height: calc(100vh - var(--top, 160px) - 16px); min-height: 240px; overflow: auto; padding: 4px 18px 40px; }
.empty { color: var(--muted); font-style: italic; padding: 24px 0; }
@media (max-width: 900px) { .panes { grid-template-columns: 1fr; } .pane-body { height: auto; max-height: 70vh; } .controls { margin-left: 0; } }
.article { max-width: 72ch; }
.article h1 { font-size: 1.6rem; margin: 0.9em 0 0.4em; }
.article h2 { font-size: 1.25rem; margin: 1.6em 0 0.5em; padding-top: 0.6em; border-top: 1px solid var(--line); }
.article h3 { font-size: 1.05rem; margin: 1.3em 0 0.4em; }
.article p { margin: 0.55em 0; }
.article a { color: var(--accent); }
.article ul, .article ol { padding-left: 1.3em; }
.article li > p { margin: 0.15em 0; }
.article code { font-family: ui-monospace, Consolas, monospace; font-size: 0.86em; background: var(--code-bg); padding: 0.08em 0.3em; border-radius: 4px; }
.article pre { font-family: ui-monospace, Consolas, monospace; font-size: 0.8rem; line-height: 1.5; background: var(--code-bg); padding: 10px 12px; border-radius: 6px; overflow-x: auto; margin: 0.6em 0; }
.article pre code, .article pre span { background: none; padding: 0; font-size: inherit; }
.article table { border-collapse: collapse; width: 100%; font-size: 0.86rem; margin: 0.6em 0; }
.article th, .article td { border: 1px solid var(--line); padding: 0.3rem 0.5rem; vertical-align: top; text-align: left; }
.article th { background: var(--code-bg); }
.article td p, .article th p { margin: 0; }
.article img { max-width: 100%; }
.mk { --mk-bg: transparent; --mk-line: transparent; position: relative; background: var(--mk-bg); box-shadow: inset 4px 0 0 var(--mk-line); padding-left: 10px; margin-left: -14px; border-radius: 3px; }
.mk-add { --mk-bg: var(--add-bg); --mk-line: var(--add-line); } .mk-del { --mk-bg: var(--del-bg); --mk-line: var(--del-line); }
.mk-chg { --mk-bg: var(--chg-bg); --mk-line: var(--chg-line); } .mk-mov { --mk-bg: var(--mov-bg); --mk-line: var(--mov-line); }
p.mk, h1.mk, h2.mk, h3.mk, h4.mk, dd.mk, dt.mk { padding-top: 3px; padding-bottom: 3px; padding-right: 3.6em; }
.mk::after { content: ""; position: absolute; top: 3px; right: 6px; font-size: 0.64rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--mk-line); }
.mk-add::after { content: "added"; } .mk-del::after { content: "removed"; } .mk-chg::after { content: "changed"; } .mk-mov::after { content: "moved"; }
pre.mk { padding-left: 12px; margin-left: -14px; padding-right: 12px; }
tr.mk { background: none; box-shadow: none; padding: 0; margin: 0; } tr.mk::after { content: none; }
tr.mk td, tr.mk th { background: var(--mk-bg); } tr.mk td:first-child, tr.mk th:first-child { box-shadow: inset 4px 0 0 var(--mk-line); }
.mk.focus { outline: 2px solid var(--accent); outline-offset: 2px; }
.mk[data-partner] { cursor: pointer; }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; } }
"""

SCRIPT = """
(function () {
  var left = document.getElementById('left'), right = document.getElementById('right');
  var partners = {}, byKey = {};
  try {
    JSON.parse(document.getElementById('partners').textContent).forEach(function (p) { partners[p[0]] = p[1]; partners[p[1]] = p[0]; });
  } catch (e) {}
  document.querySelectorAll('[data-mk]').forEach(function (el) {
    var key = el.getAttribute('data-mk');
    byKey[key] = el;
    if (partners[key]) el.setAttribute('data-partner', partners[key]);
  });
  var stops = Array.prototype.slice.call(right.querySelectorAll('[data-mk]')).concat(Array.prototype.slice.call(left.querySelectorAll('.mk-del')));
  var idx = -1, counter = document.getElementById('counter'), sync = document.getElementById('sync');
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches, programmatic = 0, lock = false, anchors = [];
  function quiet(ms) { programmatic += 1; setTimeout(function () { programmatic -= 1; }, ms); }
  function top(el, pane) { return el.getBoundingClientRect().top - pane.getBoundingClientRect().top + pane.scrollTop; }
  function buildAnchors() {
    var leftEq = {}, pairs = [];
    left.querySelectorAll('[data-eq]').forEach(function (el) { leftEq[el.getAttribute('data-eq')] = el; });
    right.querySelectorAll('[data-eq]').forEach(function (el) { var l = leftEq[el.getAttribute('data-eq')]; if (l) pairs.push([el, l]); });
    right.querySelectorAll('.mk-chg[data-partner]').forEach(function (el) { var l = byKey[el.getAttribute('data-partner')]; if (l) pairs.push([el, l]); });
    pairs = pairs.map(function (p) { return { r: top(p[0], right), l: top(p[1], left) }; }).sort(function (a, b) { return a.r - b.r; });
    anchors = [{ r: 0, l: 0 }];
    pairs.forEach(function (p) { var last = anchors[anchors.length - 1]; if (p.r > last.r && p.l >= last.l) anchors.push(p); });
    anchors.push({ r: right.scrollHeight, l: left.scrollHeight });
  }
  function mapPos(y, from, to) {
    for (var i = 1; i < anchors.length; i++) {
      var a = anchors[i - 1], b = anchors[i];
      if (y <= b[from]) { var span = b[from] - a[from]; return a[to] + (span > 0 ? (y - a[from]) / span : 0) * (b[to] - a[to]); }
    }
    return anchors[anchors.length - 1][to];
  }
  function align(src, dst) {
    var target = mapPos(src.scrollTop, src === right ? 'r' : 'l', src === right ? 'l' : 'r');
    dst.scrollTop = Math.max(0, Math.min(target, dst.scrollHeight - dst.clientHeight));
  }
  function show(el) {
    document.querySelectorAll('.mk.focus').forEach(function (m) { m.classList.remove('focus'); });
    el.classList.add('focus');
    quiet(reduced ? 150 : 900);
    el.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' });
    var p = partners[el.getAttribute('data-mk')];
    if (p && byKey[p]) { byKey[p].classList.add('focus'); byKey[p].scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' }); }
    else if (sync.checked) { var src = el.closest('.pane-body') === right ? right : left; setTimeout(function () { align(src, src === right ? left : right); }, reduced ? 160 : 950); }
  }
  function go(step) {
    if (!stops.length) return;
    idx = (idx + step + stops.length) % stops.length;
    counter.textContent = (idx + 1) + ' / ' + stops.length;
    show(stops[idx]);
  }
  counter.textContent = '0 / ' + stops.length;
  document.getElementById('next').addEventListener('click', function () { go(1); });
  document.getElementById('prev').addEventListener('click', function () { go(-1); });
  document.addEventListener('keydown', function (e) {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'j') { go(1); e.preventDefault(); }
    if (e.key === 'k') { go(-1); e.preventDefault(); }
  });
  document.querySelectorAll('.mk[data-partner]').forEach(function (el) {
    el.addEventListener('click', function () { var i = stops.indexOf(el); if (i >= 0) { idx = i; counter.textContent = (i + 1) + ' / ' + stops.length; } show(el); });
  });
  function follow(src, dst) {
    return function () {
      if (!sync.checked || lock || programmatic) return;
      lock = true;
      align(src, dst);
      requestAnimationFrame(function () { lock = false; });
    };
  }
  left.addEventListener('scroll', follow(left, right));
  right.addEventListener('scroll', follow(right, left));
  var pending;
  function layout() {
    var panes = document.querySelector('.panes');
    document.documentElement.style.setProperty('--top', Math.round(panes.getBoundingClientRect().top + window.scrollY) + 'px');
    buildAnchors();
  }
  function schedule() { clearTimeout(pending); pending = setTimeout(layout, 150); }
  window.addEventListener('resize', schedule);
  window.addEventListener('load', schedule);
  layout();
})();
"""


def write_page_diff(
    rel: str, base_page: Path | None, pr_page: Path, out: Path, preview_href: str
) -> None:
    """Write the two rendered articles side by side with the changes marked."""
    base_src = article_html(base_page) if base_page is not None else ""
    pr_src = article_html(pr_page)
    before, after = Leaves.parse(base_src), Leaves.parse(pr_src)
    classify(before, after)
    counts = {
        "add": sum(b.mark == "add" for b in after),
        "del": sum(b.mark == "del" for b in before),
        "chg": sum(b.mark == "chg" for b in after),
        "mov": sum(b.mark == "mov" for b in after),
    }
    partners = [
        [f"h-{b.start}", f"b-{b.partner.start}"]
        for b in after
        if b.mark and b.partner is not None
    ]
    base_html = relocate(annotate(base_src, before, "b"), rel, "b")
    pr_html = relocate(annotate(pr_src, after, "h"), rel, "h")
    if base_page is None:
        base_html = '<p class="empty">This page does not exist in the base build.</p>'
    elif not base_src:
        base_html = '<p class="empty">The base page has no article content.</p>'
    chips = "".join(
        f'<span class="chip" style="--b:var(--{kind}-bg);--l:var(--{kind}-line)"><i></i>{counts[kind]} {label}</span>'
        for kind, label in (
            ("add", "added"),
            ("del", "removed"),
            ("chg", "changed"),
            ("mov", "moved unchanged"),
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Diff: {html.escape(rel)}</title><style>{STYLE}</style></head><body>"
        '<div class="toolbar"><div>'
        f"<h1>{html.escape(rel)}</h1>"
        f'<p class="links"><a href="{html.escape(index_href(rel))}">All changed pages</a> &middot; '
        f'<a href="{html.escape(preview_href)}">Open the rendered page</a> &middot; '
        "left is the base build, right is this pull request; blocks are compared section by section</p>"
        f'</div><div class="legend">{chips}</div>'
        '<div class="controls"><button type="button" id="prev">&#8593; Prev</button>'
        '<span class="counter" id="counter">0 / 0</span>'
        '<button type="button" id="next">Next &#8595;</button>'
        '<label><input type="checkbox" id="sync" checked> Sync scroll</label></div></div>'
        '<div class="panes">'
        '<section class="pane"><div class="pane-head"><strong>Base</strong> &middot; removed and changed blocks marked</div>'
        f'<div class="pane-body" id="left"><div class="article">{base_html}</div></div></section>'
        '<section class="pane"><div class="pane-head"><strong>This pull request</strong> &middot; added, changed and moved blocks marked</div>'
        f'<div class="pane-body" id="right"><div class="article">{pr_html}</div></div></section>'
        "</div>"
        f'<script type="application/json" id="partners">{json.dumps(partners)}</script>'
        f"<script>{SCRIPT}</script></body></html>",
        encoding="utf-8",
    )


def index_href(rel: str) -> str:
    # Diff pages live under OUT_DIR/pages/, one level below the index.
    return "../" * (rel.count("/") + 1) + "index.html"


def preview_href(rel: str) -> str:
    # From OUT_DIR/pages/<rel> up to the site root, then down to the page.
    return "../" * (rel.count("/") + 2) + rel


def main(base_dir: str, pr_dir: str, out_dir: str) -> int:
    base_root, pr_root, out_root = Path(base_dir), Path(pr_dir), Path(out_dir)
    base_pages, pr_pages = list_pages(base_root), list_pages(pr_root)

    changed: list[dict] = []
    added = sorted(set(pr_pages) - set(base_pages))
    removed = sorted(set(base_pages) - set(pr_pages))

    for rel in sorted(set(base_pages) & set(pr_pages)):
        before, after = ArticleText.extract(base_pages[rel]), ArticleText.extract(
            pr_pages[rel]
        )
        if before == after:
            continue
        ratio = difflib.SequenceMatcher(None, before, after, autojunk=False)
        plus = minus = 0
        for op, i1, i2, j1, j2 in ratio.get_opcodes():
            if op != "equal":
                minus += i2 - i1
                plus += j2 - j1
        # The diff page mirrors the preview page's path under pages/.
        write_page_diff(
            rel,
            base_pages[rel],
            pr_pages[rel],
            out_root / "pages" / rel,
            preview_href(rel),
        )
        changed.append(
            {
                "page": rel,
                "title": page_title(after, rel),
                "added": plus,
                "removed": minus,
            }
        )

    for rel in added:
        write_page_diff(
            rel, None, pr_pages[rel], out_root / "pages" / rel, preview_href(rel)
        )

    out_root.mkdir(parents=True, exist_ok=True)
    items = []
    for entry in changed:
        rel = entry["page"]
        items.append(
            f"<li><a href=\"pages/{html.escape(rel)}\">{html.escape(entry['title'])}</a> "
            f"<code>{html.escape(rel)}</code> <span class=\"tag\">+{entry['added']} &minus;{entry['removed']} lines</span> "
            f'&middot; <a href="../{html.escape(rel)}">rendered</a></li>'
        )
    for rel in added:
        items.append(
            f'<li><a href="pages/{html.escape(rel)}">{html.escape(page_title(ArticleText.extract(pr_pages[rel]), rel))}</a> '
            f'<code>{html.escape(rel)}</code> <span class="tag">new page</span> '
            f'&middot; <a href="../{html.escape(rel)}">rendered</a></li>'
        )
    for rel in removed:
        items.append(
            f'<li><code>{html.escape(rel)}</code> <span class="tag">removed</span></li>'
        )
    body = (
        '<ul class="summary">' + "".join(items) + "</ul>"
        if items
        else "<p>No rendered page changed.</p>"
    )
    (out_root / "index.html").write_text(
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Changed pages</title>'
        f"<style>{STYLE}</style></head><body><h1>Changed pages</h1>"
        "<p>Pages whose visible text differs from the pull request's base. "
        "Each link opens the two rendered pages side by side with the changes marked; "
        "<em>rendered</em> opens the page in the preview.</p>"
        f'{body}<p><a href="../index.html">Back to the preview</a></p></body></html>',
        encoding="utf-8",
    )
    (out_root / "pages.json").write_text(
        json.dumps({"changed": changed, "added": added, "removed": removed}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"{len(changed)} changed, {len(added)} added, {len(removed)} removed page(s); written to {out_root}"
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
