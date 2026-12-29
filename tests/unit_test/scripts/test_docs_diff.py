# SPDX-License-Identifier: Apache-2.0
"""The rendered docs diff reports changed, added and removed pages from two HTML builds."""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCS_DIFF = REPO_ROOT / ".github/scripts/docs_diff.py"


def write_page(
    root: Path, rel: str, title: str, paragraphs: list[str], extra: str = ""
) -> None:
    body = "".join(f"<p>{text}</p>" for text in paragraphs)
    page = root / rel
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        "<html><body><nav>Sidebar text that changes between builds</nav>"
        f'<article class="bd-article"><h1 id="top">{title}<a class="headerlink" href="#top">#</a></h1>'
        '<img src="a.png" alt="Figure"><audio><source src="x.wav"></audio>'
        f"{body}{extra}<script>var noise = 1;</script></article>"
        "<footer>Last updated on a date that differs per build</footer></body></html>",
        encoding="utf-8",
    )


def run_docs_diff(base: Path, pr: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DOCS_DIFF), str(base), str(pr), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )


def visible(html_text: str) -> str:
    return re.sub(r"<[^>]+>", "", html_text)


def pane(html_text: str, side: str) -> str:
    """Return the HTML of the left (base) or right (pull request) pane."""
    left, right = html_text.split('id="left"', 1)[1].split('id="right"', 1)
    return left if side == "left" else right


def marked(pane_html: str, mark: str) -> list[str]:
    """Visible text of the blocks carrying one mark class, in page order."""
    return [
        visible(m.group(1)).strip()
        for m in re.finditer(
            rf'class="mk mk-{mark}[^"]*"[^>]*>(.*?)</(?:p|h\d|tr|pre)>', pane_html, re.S
        )
    ]


def test_reports_changed_added_and_removed_pages(tmp_path: Path) -> None:
    base, pr, out = tmp_path / "base", tmp_path / "pr", tmp_path / "out"
    write_page(base, "index.html", "Welcome", ["Old intro."])
    write_page(pr, "index.html", "Welcome", ["New intro."])
    write_page(
        base, "cookbook/model.html", "Model", ["Old sentence.", "Kept sentence."]
    )
    write_page(
        pr,
        "cookbook/model.html",
        "Model",
        ["New sentence.", "Kept sentence.", "Extra."],
    )
    write_page(base, "cookbook/gone.html", "Gone", ["Bye."])
    write_page(pr, "cookbook/fresh.html", "Fresh", ["Hello."])
    write_page(base, "genindex.html", "Index", ["a"])
    write_page(pr, "genindex.html", "Index", ["b"])

    result = run_docs_diff(base, pr, out)

    assert result.returncode == 0, result.stderr
    pages = json.loads((out / "pages.json").read_text(encoding="utf-8"))
    assert [entry["page"] for entry in pages["changed"]] == [
        "cookbook/model.html",
        "index.html",
    ]
    assert pages["changed"][0]["title"] == "Model"
    assert pages["changed"][0]["added"] == 2
    assert pages["changed"][0]["removed"] == 1
    assert pages["added"] == ["cookbook/fresh.html"]
    assert pages["removed"] == ["cookbook/gone.html"]

    diff_page = (out / "pages/cookbook/model.html").read_text(encoding="utf-8")
    left, right = pane(diff_page, "left"), pane(diff_page, "right")
    # Both rendered articles are embedded; the changed pair and the addition are marked.
    assert marked(left, "chg") == ["Old sentence."]
    assert marked(right, "chg") == ["New sentence."]
    assert marked(right, "add") == ["Extra."]
    assert marked(left, "del") == []
    # Unchanged blocks on both sides share a scroll anchor.
    anchors_left = set(re.findall(r'data-eq="(\d+)"', left))
    anchors_right = set(re.findall(r'data-eq="(\d+)"', right))
    assert anchors_left == anchors_right and len(anchors_left) == 2
    # Images stay rendered and relative links point back into the preview site.
    assert 'src="../../../cookbook/a.png" alt="Figure"' in right
    assert 'href="../../../cookbook/model.html"' in diff_page
    assert 'href="../../index.html"' in diff_page
    # Ids are unique per pane and the chrome outside the article is left out.
    assert 'id="b-' in left and 'id="h-' in right
    diff_text = visible(diff_page)
    assert "Sidebar text" not in diff_text
    assert "Last updated" not in diff_text
    assert "noise" not in diff_text
    # The site's own index.html diff must not collide with the listing.
    assert "New intro." in visible(
        (out / "pages/index.html").read_text(encoding="utf-8")
    )
    index = (out / "index.html").read_text(encoding="utf-8")
    assert 'href="pages/cookbook/model.html"' in index
    assert 'href="pages/index.html"' in index
    assert "new page" in index
    assert "removed" in index
    fresh = (out / "pages/cookbook/fresh.html").read_text(encoding="utf-8")
    assert "does not exist in the base build" in pane(fresh, "left")
    assert marked(pane(fresh, "right"), "add") == ["Fresh", "Hello."]


def test_moved_blocks_and_untrusted_markup(tmp_path: Path) -> None:
    base, pr, out = tmp_path / "base", tmp_path / "pr", tmp_path / "out"
    table = (
        "<table><tr><th>Option</th><th>Default</th></tr>"
        "<tr><td>dtype</td><td>float32</td></tr></table>"
    )
    write_page(
        base,
        "guide.html",
        "Guide",
        ["Launch it."],
        extra=f"<h2>Server</h2>{table}<p>Then request.</p>",
    )
    write_page(
        pr,
        "guide.html",
        "Guide",
        ["Launch it."],
        extra=(
            "<h2>Server</h2><p>Then request.</p>"
            f"<h2>Tuning</h2>{table}"
            '<p onclick="alert(1)" style="display:none">Hidden note.</p>'
            "<style>.mk{display:none}</style>"
            '<a href="javascript:alert(2)">bad</a>'
        ),
    )

    result = run_docs_diff(base, pr, out)

    assert result.returncode == 0, result.stderr
    diff_page = (out / "pages/guide.html").read_text(encoding="utf-8")
    left, right = pane(diff_page, "left"), pane(diff_page, "right")
    # The table rows moved to a new section are paired, not shown as removed and added.
    assert len(marked(left, "mov")) == 2 and len(marked(right, "mov")) == 2
    assert marked(left, "del") == []
    assert marked(right, "add") == ["Tuning", "Hidden note."]
    # Scripts, styles, inline handlers and script URLs from the page are dropped.
    assert "onclick" not in right
    assert "display:none" not in right
    assert "javascript:" not in right
    assert 'href="#"' in right


def test_identical_builds_report_nothing(tmp_path: Path) -> None:
    base, pr, out = tmp_path / "base", tmp_path / "pr", tmp_path / "out"
    write_page(base, "index.html", "Welcome", ["Same intro."])
    write_page(pr, "index.html", "Welcome", ["Same intro."])

    result = run_docs_diff(base, pr, out)

    assert result.returncode == 0, result.stderr
    pages = json.loads((out / "pages.json").read_text(encoding="utf-8"))
    assert pages == {"changed": [], "added": [], "removed": []}
    assert "No rendered page changed." in (out / "index.html").read_text(
        encoding="utf-8"
    )
