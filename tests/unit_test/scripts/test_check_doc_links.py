# SPDX-License-Identifier: Apache-2.0
"""Exercise the relative link checker on synthetic documentation trees."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_doc_links import check_source, iter_link_targets

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/check_doc_links.py"


@pytest.fixture
def docs_root(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "cookbook").mkdir(parents=True)
    (root / "other_platforms").mkdir()
    (root / "other_platforms" / "installation_npu.md").write_text("# NPU\n")
    (root / "cookbook" / "model.md").write_text("# Model\n")
    (root / "cookbook" / "image.png").write_bytes(b"")
    (tmp_path / "examples" / "configs").mkdir(parents=True)
    (tmp_path / "examples" / "configs" / "model.yaml").write_text("a: 1\n")
    return root


def check(docs_root: Path, source: str) -> list[str]:
    page = docs_root / "cookbook" / "page.md"
    return [v.target for v in check_source(page, source, docs_root=docs_root)]


def test_existing_relative_links_pass(docs_root: Path) -> None:
    source = (
        "See [NPU](../other_platforms/installation_npu.md) and [model](model.md).\n"
        "![diagram](image.png)\n"
        "Config: [yaml](../../examples/configs/model.yaml)\n"
    )
    assert check(docs_root, source) == []


def test_missing_relative_link_is_reported(docs_root: Path) -> None:
    source = "Prepare [NPU](../get_started/installation_npu.md).\n"
    assert check(docs_root, source) == ["../get_started/installation_npu.md"]


def test_violation_carries_line_and_fix_hint(docs_root: Path) -> None:
    page = docs_root / "cookbook" / "page.md"
    source = "# Title\n\nPrepare [NPU](../get_started/installation_npu.md).\n"
    [violation] = check_source(page, source, docs_root=docs_root)
    assert violation.lineno == 3
    assert "does not exist" in violation.detail


def test_fragment_and_query_are_stripped(docs_root: Path) -> None:
    source = "[a](model.md#usage) [b](../other_platforms/installation_npu.md?x=1#top)\n"
    assert check(docs_root, source) == []


def test_anchor_only_external_and_mail_links_are_skipped(docs_root: Path) -> None:
    source = (
        "[a](#local) [b](https://example.com/x.md) [c](http://x) "
        "[d](mailto:a@b.c) [e](//cdn.example.com/x.js)\n"
    )
    assert check(docs_root, source) == []


def test_docs_root_absolute_link(docs_root: Path) -> None:
    source = "[a](/other_platforms/installation_npu.md) [b](/get_started/gone.md)\n"
    assert check(docs_root, source) == ["/get_started/gone.md"]


def test_links_inside_fenced_code_are_ignored(docs_root: Path) -> None:
    source = "```markdown\n[x](missing.md)\n```\n~~~\n[y](missing.md)\n~~~\n"
    assert check(docs_root, source) == []


def test_links_inside_inline_code_are_ignored(docs_root: Path) -> None:
    source = "Write `[x](missing.md)` to link.\n"
    assert check(docs_root, source) == []


def test_link_title_and_angle_brackets(docs_root: Path) -> None:
    source = '[a](model.md "Model page") [b](<missing file.md>)\n'
    assert check(docs_root, source) == ["missing file.md"]


def test_url_encoded_target(docs_root: Path) -> None:
    (docs_root / "cookbook" / "a b.md").write_text("# A\n")
    assert check(docs_root, "[a](a%20b.md)\n") == []


def test_reference_definition_is_checked(docs_root: Path) -> None:
    source = "[npu]: ../get_started/installation_npu.md\n[ok]: model.md\n"
    assert check(docs_root, source) == ["../get_started/installation_npu.md"]


def test_footnote_definition_is_not_a_link(docs_root: Path) -> None:
    source = "[^note]: **Realtime streaming.** See [m](model.md).\n"
    assert check(docs_root, source) == []


def test_iter_link_targets_reports_line_numbers() -> None:
    source = "one\n[a](x.md) and [b](y.md)\n"
    assert [(n, t) for n, _, t in iter_link_targets(source)] == [
        (2, "x.md"),
        (2, "y.md"),
    ]


def test_cli_exit_codes(docs_root: Path) -> None:
    good = docs_root / "cookbook" / "good.md"
    good.write_text("# Good\n\n[m](model.md)\n")
    bad = docs_root / "cookbook" / "bad.md"
    bad.write_text("# Bad\n\n[m](missing.md)\n")
    base = [sys.executable, str(SCRIPT), "--docs-root", str(docs_root)]

    ok = subprocess.run(base + [str(good)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr

    failed = subprocess.run(base + [str(bad)], capture_output=True, text=True)
    assert failed.returncode == 1
    assert "bad.md:3:" in failed.stderr
    assert "missing.md" in failed.stderr
    assert "docs/README.md" in failed.stderr
