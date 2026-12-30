# SPDX-License-Identifier: Apache-2.0
"""Tests for the Cookbook refactor checker shipped with the cookbook skill."""

from __future__ import annotations

import importlib.util
import itertools
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".claude"
    / "skills"
    / "sglang-omni-cookbook"
    / "scripts"
    / "check_cookbook_refactor.py"
)
spec = importlib.util.spec_from_file_location("check_cookbook_refactor", SCRIPT)
checker = importlib.util.module_from_spec(spec)
assert spec.loader is not None
# The script's dataclasses resolve their module through sys.modules while the class body runs.
sys.modules[spec.name] = checker
spec.loader.exec_module(checker)

BASE_PAGE = """# Demo ASR

Intro. See [Tuning](#tuning) and [ASR usage](../basic_usage/asr.md#use-python).

## Server Configuration

```bash
sgl-omni serve \\
  --model-path demo/asr \\
  --port 8000
```

## Request Parameters

| Parameter | Default | Description |
|---|---|---|
| `file` | required | Audio file |
| `language` | `auto` | Locale or `auto` |
| `temperature` | `0` | Greedy only |

## Tuning

```bash
curl http://localhost:8000/health
```

## Known Limitations

- Transcription only.
"""

HEAD_PAGE = """# Demo ASR

Intro. See [Tuning](#tuning) and [ASR usage](../basic_usage/asr.md#use-python).

## Server Configuration

```bash
sgl-omni serve \\
  --model-path demo/asr \\
  --port 8000
```

## Request Parameters

| Parameter | Default | Description |
|---|---|---|
| `language` | `auto` | Locale or `auto` |
| `temperature` | `0` | Greedy only |

## Tuning

```bash
curl http://localhost:8000/health
```

The response shape:

```json
{"text": "..."}
```

## Known Limitations

- Transcription only.
"""

SHARED_GUIDE = """# ASR Model Usage

## Use Python

Client text.
"""


def test_slugify_matches_myst_anchors() -> None:
    assert checker.slugify("Server Configuration") == "server-configuration"
    assert (
        checker.slugify("Streaming encoder CUDA graphs")
        == "streaming-encoder-cuda-graphs"
    )
    assert checker.slugify("Use `--enable-realtime`") == "use---enable-realtime"
    assert checker.slugify("Nemotron 3.5 ASR") == "nemotron-35-asr"
    assert checker.slugify("[Link](x.md) and *emphasis*") == "link-and-emphasis"


def test_parse_page_collects_fences_rows_anchors_and_links() -> None:
    page = checker.parse_page("docs/cookbook/demo.md", BASE_PAGE)
    assert [info for info, _ in page.fences] == ["bash", "bash"]
    assert page.fences[0][1].startswith("sgl-omni serve")
    assert set(page.rows) == {"`file`", "`language`", "`temperature`"}
    assert page.rows["`file`"][0].header == ("Parameter", "Default", "Description")
    assert page.rows["`file`"][0].cells == ("`file`", "required", "Audio file")
    assert page.anchors == [
        "demo-asr",
        "server-configuration",
        "request-parameters",
        "tuning",
        "known-limitations",
    ]
    assert [link for _, link in page.links] == [
        "#tuning",
        "../basic_usage/asr.md#use-python",
    ]


def test_duplicate_headings_get_numbered_anchors() -> None:
    page = checker.parse_page(
        "x.md", '# A\n\n## Notes\n\n## Notes\n\n<span id="kept"></span>\n'
    )
    assert page.anchors == ["a", "notes", "notes-1", "kept"]


def test_headings_and_tables_inside_fences_are_ignored() -> None:
    page = checker.parse_page(
        "x.md", "# A\n\n```text\n## not a heading\n| a | b |\n```\n"
    )
    assert page.anchors == ["a"]
    assert page.rows == {}
    assert page.fences == [("text", "## not a heading\n| a | b |")]


def test_header_rows_are_not_compared_as_rows() -> None:
    base = checker.parse_page("p.md", "| Parameter | Type | Default |\n|---|---|---|\n")
    head = checker.parse_page("p.md", "| Parameter | Default |\n|---|---|\n")
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert base.rows == {} and head.rows == {}
    assert report.failures == [] and report.warnings == [] and report.notes == []


def test_a_row_without_separator_is_kept_as_a_headerless_row() -> None:
    page = checker.parse_page("p.md", "Text\n\n| `a` | 1 |\n\nMore\n")
    assert page.rows == {"`a`": [checker.Row((), ("`a`", "1"))]}


def test_compare_fences_reports_changed_split_removed_and_added() -> None:
    base = checker.parse_page(
        "p.md", "```bash\na\nb\n```\n\n```bash\nc --x\n```\n\n```bash\ngone\n```\n"
    )
    head = checker.parse_page(
        "p.md",
        "```bash\na\n```\n\n```bash\nb\n```\n\n```bash\nc --y\n```\n\n```json\n{}\n```\n",
    )
    report = checker.Report()
    checker.compare_fences([base], [head], report)
    assert any("changed" in f and "c --x" in f for f in report.failures)
    assert len(report.failures) == 1
    assert any(
        "split into 2 blocks, every line kept in order" in w for w in report.warnings
    )
    assert any("removed" in w and "gone" in w for w in report.warnings)
    assert report.notes == ["fenced block added: {}"]


LAUNCH = "```bash\nsgl-omni serve \\\n  --model-path demo/asr \\\n  --port 8000\n```\n"


def test_compare_fences_fails_on_a_line_inserted_into_one_block() -> None:
    base = checker.parse_page("p.md", LAUNCH)
    head = checker.parse_page(
        "p.md", LAUNCH.replace("  --port", "  --tp-size 2 \\\n  --port")
    )
    report = checker.Report()
    checker.compare_fences([base], [head], report)
    assert len(report.failures) == 1
    assert "fenced block changed (bash)" in report.failures[0]
    assert "+  --tp-size 2 \\" in report.failures[0]
    assert report.warnings == [] and report.notes == []


def test_compare_fences_accepts_a_merge_that_keeps_every_line_in_order() -> None:
    base = checker.parse_page("p.md", "```bash\nhf download x\n```\n\n" + LAUNCH)
    head = checker.parse_page(
        "p.md", LAUNCH.replace("sgl-omni serve", "hf download x\n\nsgl-omni serve")
    )
    report = checker.Report()
    checker.compare_fences([base], [head], report)
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        "2 fenced blocks merged into one, every line kept in order (bash): hf download x"
    ]


def test_compare_fences_rejects_a_split_that_reorders_or_drops_lines() -> None:
    base = checker.parse_page("p.md", "```bash\na\nb\nb\n```\n")
    # Reordered pieces, and pieces that keep each distinct line but drop a copy.
    for head_source in (
        "```bash\nb\nb\n```\n\n```bash\na\n```\n",
        "```bash\na\n```\n\n```bash\nb\n```\n",
    ):
        report = checker.Report()
        checker.compare_fences(
            [base], [checker.parse_page("p.md", head_source)], report
        )
        assert not any("split" in w for w in report.warnings), head_source


def test_compare_fences_notes_a_change_in_blank_lines_only() -> None:
    base = checker.parse_page("p.md", "```bash\nhf download x\n\nsgl-omni serve\n```\n")
    head = checker.parse_page("p.md", "```bash\nhf download x\nsgl-omni serve\n```\n")
    report = checker.Report()
    checker.compare_fences([base], [head], report)
    assert report.failures == [] and report.warnings == []
    assert report.notes == [
        "fenced block changed only in blank lines (bash): hf download x"
    ]


def test_compare_fences_ignores_trailing_blank_lines_and_counts_subpages() -> None:
    base = checker.parse_page("p.md", "```bash\nrun\n\n```\n\n```bash\nmoved\n```\n")
    head = checker.parse_page("p.md", "```bash\nrun\n```\n")
    subpage = checker.parse_page("p/sub.md", "```bash\nmoved\n```\n")
    report = checker.Report()
    checker.compare_fences([base], [head, subpage], report)
    assert report.failures == [] and report.warnings == [] and report.notes == []


def test_compare_rows_reports_changed_removed_and_added() -> None:
    base = checker.parse_page(
        "p.md", "| k | v |\n|---|---|\n| `a` | 1 |\n| `b` | 2 |\n"
    )
    head = checker.parse_page(
        "p.md", "| k | v |\n|---|---|\n| `a` | 9 |\n| `c` | 3 |\n"
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1 and "`a`" in report.failures[0]
    assert report.warnings == ["table row removed: `b` | 2"]
    assert report.notes == ["table row added: `c` | 3"]


TYPED_TABLE = """| Parameter | Type | Default | Description |
|---|---|---|---|
| `top_k` | int | `30` | Top-k sampling |
| `top_p` | float | `0.8` | Top-p sampling |
"""


def test_compare_rows_fails_on_a_changed_value_column() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    head = checker.parse_page("p.md", TYPED_TABLE.replace("`30`", "`20`"))
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1
    assert "`top_k` (default: `30` -> `20`)" in report.failures[0]
    assert report.warnings == [] and report.notes == []


def test_compare_rows_warns_on_a_changed_description() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    head = checker.parse_page(
        "p.md", TYPED_TABLE.replace("Top-p sampling", "Nucleus sampling threshold")
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert report.failures == [] and report.notes == []
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith("table row description changed for `top_p`")


def test_compare_rows_matches_columns_by_title_and_prose_synonyms() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    head = checker.parse_page(
        "p.md",
        "| Parameter | Usage | Default value |\n|---|---|---|\n"
        "| `top_k` | Top-k sampling | `30` |\n| `top_p` | Top-p sampling | `0.9` |\n",
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1
    assert "`top_p` (default: `0.8` -> `0.9`)" in report.failures[0]
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith("table column Type dropped")


def test_compare_rows_notes_a_punctuation_only_description_change() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    head = checker.parse_page(
        "p.md", TYPED_TABLE.replace("Top-k sampling |", "Top-k  sampling. |")
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert report.failures == [] and report.warnings == []
    assert report.notes == [
        "table row `top_k`: only punctuation, spacing or markup changed in description"
    ]


def test_compare_rows_reports_a_dropped_column_once_per_table() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    head = checker.parse_page(
        "p.md",
        "| Parameter | Default | Description | Range |\n|---|---|---|---|\n"
        "| `top_k` | `30` | Top-k sampling | 1-30 |\n| `top_p` | `0.8` | Top-p sampling | 0-1 |\n",
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert report.failures == []
    assert report.warnings == [
        "table column Type dropped from the table headed Parameter | Type | Default"
        " | Description (2 matched row(s); values: int, float); confirm each value"
        " is still stated or no longer applies"
    ]
    assert report.notes == [
        "table column Range added to the table headed Parameter | Default |"
        " Description | Range (2 matched row(s))"
    ]


def test_compare_rows_fails_when_column_titles_are_swapped_above_the_same_row() -> None:
    base = checker.parse_page(
        "p.md",
        "| Parameter | Type | Default |\n|---|---|---|\n| `top_k` | int | 30 |\n",
    )
    head = checker.parse_page(
        "p.md",
        "| Parameter | Default | Type |\n|---|---|---|\n| `top_k` | int | 30 |\n",
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1
    assert "`top_k` (type: int -> 30; default: 30 -> int)" in report.failures[0]


def test_compare_rows_keys_rows_by_the_parameter_column_wherever_it_sits() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    moved = (
        "| Description | Default | Parameter | Type |\n|---|---|---|---|\n"
        "| Top-k sampling | `30` | `top_k` | int |\n"
        "| Top-p sampling | `0.8` | `top_p` | float |\n"
    )
    report = checker.Report()
    checker.compare_rows(base, [checker.parse_page("p.md", moved)], report)
    assert report.failures == [] and report.warnings == [] and report.notes == []
    report = checker.Report()
    changed = checker.parse_page("p.md", moved.replace("`30`", "`20`"))
    checker.compare_rows(base, [changed], report)
    assert len(report.failures) == 1
    assert "`top_k` (default: `30` -> `20`)" in report.failures[0]
    assert report.warnings == [] and report.notes == []


def test_compare_rows_compares_a_renamed_value_column_under_its_new_title() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    renamed = TYPED_TABLE.replace("| Default |", "| Value |")
    report = checker.Report()
    checker.compare_rows(base, [checker.parse_page("p.md", renamed)], report)
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        "table column Default renamed to Value in the table headed Parameter | Type"
        " | Default | Description (2 matched row(s)); its values were compared under"
        " the new title; confirm the new title means the same"
    ]
    report = checker.Report()
    changed = checker.parse_page("p.md", renamed.replace("`30`", "`20`"))
    checker.compare_rows(base, [changed], report)
    assert len(report.failures) == 1
    assert "`top_k` (default (now value): `30` -> `20`)" in report.failures[0]
    # Markup and a trailing colon in a title are formatting, not a rename.
    report = checker.Report()
    retitled = TYPED_TABLE.replace("| Default |", "| **Default value:** |")
    checker.compare_rows(base, [checker.parse_page("p.md", retitled)], report)
    assert report.failures == [] and report.warnings == [] and report.notes == []


DEFAULT_TABLE = (
    "| Parameter | {title} | Description |\n|---|---|---|\n"
    "| `temperature` | `{default}` | Sampling temperature |\n"
)
NOTES_TABLE = "| Parameter | Description |\n|---|---|\n| `temperature` | {note} |\n"


def table_pages(*sources: str) -> list[checker.Page]:
    return [
        checker.parse_page(path, f"# P\n\n{source}")
        for path, source in zip(("p.md", "p/sub.md"), sources)
    ]


def test_a_changed_default_is_not_hidden_by_a_same_named_row_of_another_table() -> None:
    """A row of a table without the Default column used to pair with the row whose default changed, which exited 0."""
    base = table_pages(
        DEFAULT_TABLE.format(title="Default", default="0")
        + "\n"
        + NOTES_TABLE.format(note="Applies to the decoder")
    )[0]
    changed = DEFAULT_TABLE.format(title="Default", default="0.7")
    reworded = NOTES_TABLE.format(note="Applies to the decoder only")
    # A new table that repeats the row name without the Default column must
    # not take the row either.
    summary = "| Parameter | Description |\n|---|---|\n| `temperature` | Sampling |\n"
    for head in (
        table_pages(f"{changed}\n{reworded}"),
        table_pages(changed, reworded),
        table_pages(f"{changed}\n{reworded}", summary),
    ):
        report = checker.Report()
        checker.compare_rows(base, head, report)
        assert len(report.failures) == 1, report
        assert "`temperature` (default: `0` -> `0.7`)" in report.failures[0]
        assert not [m for m in report.warnings + report.notes if "column" in m]
    # Controls: the second table moved to a subpage unchanged, and the first
    # table's Default column renamed in place, still pair within their tables.
    kept = DEFAULT_TABLE.format(title="Default", default="0")
    unchanged = NOTES_TABLE.format(note="Applies to the decoder")
    report = checker.Report()
    checker.compare_rows(base, table_pages(kept, unchanged), report)
    assert quiet(report), report
    renamed = DEFAULT_TABLE.format(title="Value", default="0")
    report = checker.Report()
    checker.compare_rows(base, table_pages(f"{renamed}\n{unchanged}"), report)
    assert report.failures == [] and report.notes == [], report
    assert [w.split(" in the table")[0] for w in report.warnings] == [
        "table column Default renamed to Value"
    ]


def test_a_row_pairs_with_its_own_table_over_a_new_table_of_the_same_width() -> None:
    """A row of a table that gained a column pairs with its own table, not with a new table of the old width whose titles all differ."""
    base = checker.parse_page(
        "p.md",
        "# P\n\n| Slice | RTF | Latency |\n|---|---|---|\n| text | 0.2 | 1.0 |\n",
    )
    head = checker.parse_page(
        "p.md",
        "# P\n\n| Slice | RTF | Latency | First audio |\n|---|---|---|---|\n"
        "| text | 0.1 | 0.5 | 0.3 |\n\n| Slice | P95 | C50 |\n|---|---|---|\n| text | 0 | 4 |\n",
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1, report
    assert "(rtf: 0.2 -> 0.1; latency: 1.0 -> 0.5)" in report.failures[0]
    assert not [w for w in report.warnings if "renamed" in w], report


def test_columns_added_to_two_tables_with_the_same_row_name_pass_in_any_order() -> None:
    """Adding a column to two tables that share a row name passes whatever order the tables and pages come in."""
    wide = "| Parameter | Default | Type |\n|---|---|---|\n| --x | 2 | int |\n"
    narrow = "| Parameter | Default |\n|---|---|\n| --x | 1 |\n"
    wider = wide.replace("| Type |", "| Type | Description |").replace(
        "|---|---|---|", "|---|---|---|---|"
    )
    wider = wider.replace("| int |", "| int | d |")
    typed = "| Parameter | Default | Type |\n|---|---|---|\n| --x | 1 | int |\n"
    for first, second, new_first, new_second in (
        (wide, narrow, wider, typed),
        (narrow, wide, typed, wider),
    ):
        base = checker.parse_page("p.md", f"# P\n\n{first}\n{second}")
        for head in (
            table_pages(f"{new_first}\n{new_second}"),
            table_pages(new_first, new_second),
            table_pages(new_second, new_first),
        ):
            report = checker.Report()
            checker.compare_rows(base, head, report)
            assert report.failures == [] and report.warnings == [], report
            assert len(report.notes) == 2, report


def test_rows_pair_by_the_closest_match_over_every_table_with_the_name() -> None:
    """Rows pair by the closest match over every table with the name, so a row whose partner only gained markup keeps it."""
    narrow = "| Parameter | Default |\n|---|---|\n| --x | 1 |\n"
    typed = "| Parameter | Default | Type |\n|---|---|---|\n| --x | 1 | int |\n"
    widened = (
        "| Parameter | Default | Type | Description |\n|---|---|---|---|\n"
        "| --x | 1 | float | d |\n"
    )
    marked = typed.replace("| 1 | int |", "| `1` | int |")
    base = checker.parse_page("p.md", f"# P\n\n{narrow}\n{typed}")
    report = checker.Report()
    checker.compare_rows(base, table_pages(f"{widened}\n{marked}"), report)
    assert report.failures == [] and report.warnings == [], report


def test_compare_rows_ignores_markup_in_keys_and_values() -> None:
    base = checker.parse_page("p.md", TYPED_TABLE)
    for head_source, failed in (
        (TYPED_TABLE.replace("`top_k`", "top_k").replace("`30`", "`20`"), True),
        (TYPED_TABLE.replace("`top_k`", "**`top_k`**").replace("`30`", "`20`"), True),
        (TYPED_TABLE.replace("`top_k`", "[`top_k`](#top-k)"), False),
        (TYPED_TABLE.replace("`30`", "30"), False),
    ):
        report = checker.Report()
        checker.compare_rows(base, [checker.parse_page("p.md", head_source)], report)
        assert report.warnings == [], head_source
        if failed:
            assert len(report.failures) == 1, head_source
            assert "`top_k` (default: `30` -> `20`)" in report.failures[0]
        else:
            assert report.failures == [], head_source
            assert len(report.notes) == 1
            assert "only punctuation, spacing or markup changed" in report.notes[0]


def test_a_grouped_row_with_an_empty_key_cell_is_compared() -> None:
    table = (
        "| Audio | Concurrency | req/s |\n|---|---:|---:|\n"
        "| Fresh | 1 | 8.76 |\n| | 8 | 35.66 |\n"
        "| Repeated | 1 | 9.10 |\n| | 8 | 40.00 |\n"
    )
    base = checker.parse_page("p.md", table)
    assert [len(rows) for rows in base.rows.values()] == [2, 2]
    report = checker.Report()
    checker.compare_rows(base, [checker.parse_page("p.md", table)], report)
    assert report.failures == [] and report.warnings == [] and report.notes == []
    head = checker.parse_page("p.md", table.replace("35.66", "36.00"))
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1
    assert "Fresh (req/s: 35.66 -> 36.00)" in report.failures[0]


SPLIT_BASE = "```bash\nhf download x\nsgl-omni serve x\n```\n"


def test_compare_fences_accepts_a_split_whose_first_half_moved_to_a_subpage() -> None:
    base = checker.parse_page("p.md", SPLIT_BASE)
    page = checker.parse_page("p.md", "```bash\nsgl-omni serve x\n```\n")
    subpage = checker.parse_page("p/setup.md", "```bash\nhf download x\n```\n")
    report = checker.Report()
    checker.compare_fences([base], [page, subpage], report)
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        "fenced block split into 2 blocks, across p/setup.md, p.md, every line kept"
        " in order on each page (bash): hf download x"
    ]
    # Pieces on one page still have to keep their order there.
    base = checker.parse_page("p.md", "```bash\na\nb\nc\n```\n")
    page = checker.parse_page("p.md", "```bash\nb\n```\n")
    subpage = checker.parse_page("p/s.md", "```bash\nc\n```\n\n```bash\na\n```\n")
    report = checker.Report()
    checker.compare_fences([base], [page, subpage], report)
    assert not any("split" in warning for warning in report.warnings)
    assert len(report.failures) == 1


SHORT_COMMANDS = (
    "```bash\nsgl-omni serve x\n```\n\nCheck it:\n\n```bash\n{}\n```\n\n"
    "Then:\n\n```bash\ncurl -s localhost:8000/v1/models\n```\n"
)


def test_compare_fences_fails_on_a_short_command_rewritten_in_place() -> None:
    base = checker.parse_page(
        "p.md", SHORT_COMMANDS.format("curl http://localhost:8000/health")
    )
    rewritten = SHORT_COMMANDS.format("wget -qO- 127.0.0.1:9000/ready")
    report = checker.Report()
    checker.compare_fences([base], [checker.parse_page("p.md", rewritten)], report)
    assert report.warnings == [] and report.notes == []
    assert len(report.failures) == 1
    assert report.failures[0].startswith(
        "fenced block replaced in place (bash): curl http://localhost:8000/health"
    )
    assert "+wget -qO- 127.0.0.1:9000/ready" in report.failures[0]
    # A block deleted with nothing in its place is still a removal to confirm.
    deleted = SHORT_COMMANDS.replace("Check it:\n\n```bash\n{}\n```\n\n", "")
    report = checker.Report()
    checker.compare_fences([base], [checker.parse_page("p.md", deleted)], report)
    assert report.failures == []
    assert report.warnings == [
        "fenced block removed (bash): curl http://localhost:8000/health"
    ]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "docs" / "cookbook").mkdir(parents=True)
    (tmp_path / "docs" / "basic_usage").mkdir()
    (tmp_path / "docs" / "cookbook" / "demo.md").write_text(BASE_PAGE, encoding="utf-8")
    (tmp_path / "docs" / "basic_usage" / "asr.md").write_text(
        SHARED_GUIDE, encoding="utf-8"
    )
    (tmp_path / "docs" / "index.md").write_text(
        "See [tuning](cookbook/demo.md#tuning) and [params](cookbook/demo.md#request-parameters).\n",
        encoding="utf-8",
    )
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "tag", "base")
    return tmp_path


def test_end_to_end_accepts_a_clean_refactor(repo: Path) -> None:
    (repo / "docs" / "cookbook" / "demo.md").write_text(HEAD_PAGE, encoding="utf-8")
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/demo.md", [], "docs"
    )
    assert report.failures == []
    assert report.warnings == ["table row removed: `file` | required | Audio file"]
    assert report.notes == ['fenced block added: {"text": "..."}']


def test_end_to_end_fails_on_lost_linked_anchor_and_broken_link(repo: Path) -> None:
    broken = HEAD_PAGE.replace("## Tuning", "## Performance").replace(
        "../basic_usage/asr.md#use-python", "../basic_usage/asr.md#python"
    )
    (repo / "docs" / "cookbook" / "demo.md").write_text(broken, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "head")
    report = checker.run(repo, "base", "HEAD", "docs/cookbook/demo.md", [], "docs")
    messages = "\n".join(report.failures)
    assert "anchor #tuning removed but linked from docs/index.md" in messages
    assert "docs/basic_usage/asr.md has no anchor #python" in messages
    assert "link #tuning has no target on the page" in messages


def test_end_to_end_reports_changed_command(repo: Path) -> None:
    changed = BASE_PAGE.replace("--port 8000", "--port 8001")
    (repo / "docs" / "cookbook" / "demo.md").write_text(changed, encoding="utf-8")
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/demo.md", [], "docs"
    )
    assert len(report.failures) == 1
    assert "fenced block changed (bash)" in report.failures[0]
    assert (
        "-  --port 8000" in report.failures[0]
        and "+  --port 8001" in report.failures[0]
    )


def test_main_exit_status(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / "docs" / "cookbook" / "demo.md").write_text(HEAD_PAGE, encoding="utf-8")
    assert (
        checker.main(
            ["base", checker.WORKTREE, "docs/cookbook/demo.md", "--repo", str(repo)]
        )
        == 0
    )
    (repo / "docs" / "cookbook" / "demo.md").write_text(
        BASE_PAGE.replace("8000", "9000"), encoding="utf-8"
    )
    assert (
        checker.main(
            ["base", checker.WORKTREE, "docs/cookbook/demo.md", "--repo", str(repo)]
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "FAIL: fenced block changed" in out


def test_an_unknown_base_stops_the_check(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(checker.GitError, match="nonexistent-base is not a commit"):
        checker.run(
            repo,
            "nonexistent-base",
            checker.WORKTREE,
            "docs/cookbook/demo.md",
            [],
            "docs",
        )
    argv = ["nonexistent-base", checker.WORKTREE, "docs/cookbook/demo.md"]
    assert checker.main([*argv, "--repo", str(repo)]) == 2
    captured = capsys.readouterr()
    assert "ERROR: nonexistent-base is not a commit" in captured.err
    assert "nothing was compared" in captured.err
    assert captured.out == ""


def test_a_page_absent_at_a_valid_base_is_checked_as_new(repo: Path) -> None:
    (repo / "docs" / "cookbook" / "fresh.md").write_text(
        "# Fresh\n\n```bash\nrun\n```\n", encoding="utf-8"
    )
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/fresh.md", [], "docs"
    )
    assert report.failures == [] and report.warnings == []
    assert report.notes == [
        "docs/cookbook/fresh.md does not exist at base; it is checked as a new page,"
        " so only the link and duplicate anchor checks apply"
    ]


def test_every_head_page_gets_link_and_duplicate_anchor_checks(repo: Path) -> None:
    subpage = repo / "docs" / "cookbook" / "demo" / "tuning.md"
    subpage.parent.mkdir()
    subpage.write_text(
        '# Tuning\n\nSee [missing](missing.md).\n\n## Setup\n\n<span id="setup"></span>\n',
        encoding="utf-8",
    )
    (repo / "docs" / "cookbook" / "fresh.md").write_text(
        '# Fresh\n\n## Notes\n\n<span id="notes"></span>\n[x](#nowhere)\n',
        encoding="utf-8",
    )
    sub = "docs/cookbook/demo/tuning.md"
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/demo.md", [sub], "docs"
    )
    assert report.failures == [
        "anchor #setup is defined more than once in docs/cookbook/demo/tuning.md",
        "docs/cookbook/demo/tuning.md line 3: link target"
        " docs/cookbook/demo/missing.md does not exist",
    ]
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/fresh.md", [], "docs"
    )
    assert report.failures == [
        "anchor #notes is defined more than once in docs/cookbook/fresh.md",
        "docs/cookbook/fresh.md line 6: link #nowhere has no target on the page",
    ]


def test_another_spelling_of_the_page_path_is_still_compared(repo: Path) -> None:
    changed = BASE_PAGE.replace("--port 8000", "--port 8001")
    (repo / "docs" / "cookbook" / "demo.md").write_text(changed, encoding="utf-8")
    for spelling in ("./docs/cookbook/demo.md", "docs\\cookbook\\demo.md"):
        report = checker.run(repo, "base", checker.WORKTREE, spelling, [], "docs")
        assert len(report.failures) == 1, spelling
        assert "fenced block changed (bash)" in report.failures[0]
    report = checker.run(
        repo, "base", checker.WORKTREE, "docs/cookbook/Demo.md", [], "docs"
    )
    assert report.failures == ["docs/cookbook/Demo.md does not exist at WORKTREE"]


def test_an_existing_subpage_does_not_hide_a_changed_command_or_row(
    repo: Path,
) -> None:
    subpage = repo / "docs" / "cookbook" / "demo" / "ref.md"
    subpage.parent.mkdir()
    subpage.write_text(
        "# Ref\n\n```bash\nserve --port 8000\n```\n\n"
        "| Parameter | Default |\n|---|---|\n| `top_k` | `30` |\n",
        encoding="utf-8",
    )
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "subpage")
    subpage.write_text(
        "# Ref\n\n```bash\nserve --port 9000\n```\n\n"
        "| Parameter | Default |\n|---|---|\n| `top_k` | `20` |\n",
        encoding="utf-8",
    )
    sub = "docs/cookbook/demo/ref.md"
    report = checker.run(
        repo, "HEAD", checker.WORKTREE, "docs/cookbook/demo.md", [sub], "docs"
    )
    assert len(report.failures) == 2
    assert "fenced block changed (bash): serve --port 8000" in report.failures[0]
    assert "`top_k` (default: `30` -> `20`)" in report.failures[1]
    assert report.warnings == [] and report.notes == []


def test_blocks_from_the_page_and_an_existing_subpage_merge_in_any_page_order(
    repo: Path,
) -> None:
    page = repo / "docs" / "cookbook" / "demo.md"
    subpage = repo / "docs" / "cookbook" / "demo" / "setup.md"
    subpage.parent.mkdir()
    headings = "# Demo\n\n## Request Parameters\n\n## Tuning\n\n"
    page.write_text(headings + "```bash\nsgl-omni serve x\n```\n", encoding="utf-8")
    subpage.write_text("# Setup\n\n```bash\nhf download x\n```\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "split")
    page.write_text(
        headings + "```bash\nhf download x\nsgl-omni serve x\n```\n", encoding="utf-8"
    )
    subpage.write_text("# Setup\n", encoding="utf-8")
    sub = "docs/cookbook/demo/setup.md"
    report = checker.run(
        repo, "HEAD", checker.WORKTREE, "docs/cookbook/demo.md", [sub], "docs"
    )
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        "2 fenced blocks merged into one, across docs/cookbook/demo/setup.md,"
        " docs/cookbook/demo.md, every line kept in order on each page (bash):"
        " hf download x"
    ]


def test_compare_rows_keys_rows_by_a_name_column() -> None:
    base = checker.parse_page(
        "p.md", "| Name | Type | Default |\n|---|---|---|\n| top_k | int | 30 |\n"
    )
    head = checker.parse_page(
        "p.md", "| Type | Default | Name |\n|---|---|---|\n| int | 20 | top_k |\n"
    )
    report = checker.Report()
    checker.compare_rows(base, [head], report)
    assert len(report.failures) == 1 and "default: 30 -> 20" in report.failures[0]


def test_tiling_stays_fast_on_many_identical_blocks() -> None:
    target = ["echo ok"] * 18 + ["done"]
    pieces = [["echo ok"]] * 26
    started = time.perf_counter()
    assert checker.tiling(target, pieces) is None
    # Without memoization this search visits millions of states.
    assert time.perf_counter() - started < 2
    assert checker.tiling(["a", "b"], [["a"], ["b"]]) == [0, 1]
    pages = [f"p{index % 3}.md" for index in range(27)]
    started = time.perf_counter()
    assert checker.tiling(target, [["echo ok"]] * 27, pages) is None
    assert time.perf_counter() - started < 2


def test_a_file_that_is_not_utf8_does_not_crash(repo: Path) -> None:
    subpage = repo / "docs" / "cookbook" / "latin1.md"
    subpage.write_bytes("# Caf\xe9\n".encode("latin-1"))
    report = checker.run(
        repo,
        "base",
        checker.WORKTREE,
        "docs/cookbook/demo.md",
        ["docs/cookbook/latin1.md"],
        "docs",
    )
    assert report.failures == []


# Duplicate block occurrences

SERVE = "sgl-omni serve \\\n  --model-path demo/asr \\\n  --port 8000"
READY = "wget -qO- 127.0.0.1:9000/ready"
FETCH = "hf download demo/asr"
HEALTH = "curl http://localhost:8000/health"
MODELS = "curl -s localhost:8000/v1/models"
SERVE_LABEL = "(bash): sgl-omni serve \\"
SERVE_HALVES = ["sgl-omni serve \\\n  --model-path demo/asr \\", "  --port 8000"]


def bash_page(path: str, *bodies: str) -> checker.Page:
    return checker.Page(path, fences=[("bash", body) for body in bodies])


def fences_report(base: list[checker.Page], head: list[checker.Page]) -> checker.Report:
    report = checker.Report()
    checker.compare_fences(base, head, report)
    return report


def quiet(report: checker.Report) -> bool:
    return not (report.failures or report.warnings or report.notes)


def assert_serve_replaced(report: checker.Report, new: str) -> None:
    assert report.warnings == [] and report.notes == [], report
    assert len(report.failures) == 1, report.failures
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    assert f"+{new}" in report.failures[0]


def with_copy(layout: list[str], copy: int, new: str | None) -> list[str]:
    """Replace, or with None delete, one copy of SERVE in a layout."""
    index = [i for i, body in enumerate(layout) if body == SERVE][copy]
    return layout[:index] + ([new] if new is not None else []) + layout[index + 1 :]


@pytest.mark.parametrize(
    "layout",
    [
        [SERVE, SERVE],
        [FETCH, SERVE, SERVE, HEALTH],
        [FETCH, SERVE, HEALTH, SERVE, MODELS],
    ],
)
@pytest.mark.parametrize("copy", [0, 1])
def test_replacing_either_copy_of_a_repeated_command_fails(
    layout: list[str], copy: int
) -> None:
    head = with_copy(layout, copy, READY)
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert_serve_replaced(report, READY)


@pytest.mark.parametrize(
    "layout", [[SERVE, SERVE, SERVE], [SERVE, HEALTH, SERVE, HEALTH, SERVE]]
)
@pytest.mark.parametrize("copy", [0, 1, 2])
def test_replacing_any_of_three_copies_fails(layout: list[str], copy: int) -> None:
    head = with_copy(layout, copy, READY)
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert_serve_replaced(report, READY)


@pytest.mark.parametrize("copy", [0, 1])
def test_copies_with_different_neighbours_are_told_apart(copy: int) -> None:
    layout = [FETCH, SERVE, HEALTH, MODELS, SERVE, "sgl-omni stop"]
    # New blocks ahead of both copies shift every position and ordinal.
    extra = ["nvidia-smi", "uv pip install sglang-omni", "export HF_HOME=/data"]
    head = extra + with_copy(layout, copy, READY)
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert len(report.failures) == 1 and report.warnings == []
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    assert report.notes == [f"fenced block added: {body}" for body in extra]


def test_a_repeated_command_moved_to_another_section_passes() -> None:
    base = bash_page("p.md", FETCH, SERVE, HEALTH, SERVE, MODELS)
    for head in (
        [FETCH, HEALTH, SERVE, MODELS, SERVE],
        [SERVE, FETCH, HEALTH, MODELS, SERVE],
        [FETCH, SERVE, SERVE, HEALTH, MODELS],
    ):
        assert quiet(fences_report([base], [bash_page("p.md", *head)])), head


def test_a_replaced_copy_fails_when_its_twin_moved_without_a_blank_line() -> None:
    """When one copy of a command moved to a subpage without a blank line and the other was replaced where it stood, the check exited 0."""
    base = [bash_page("p.md", FETCH, SERVE, HEALTH, f"\n{SERVE}")]
    head = [bash_page("p.md", FETCH, READY, HEALTH), bash_page("p/sub.md", SERVE)]
    report = fences_report(base, head)
    assert len(report.failures) == 1, report
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    assert f"+{READY}" in report.failures[0]
    assert report.notes == [f"fenced block changed only in blank lines {SERVE_LABEL}"]
    # Control: with no new block in the first copy's place, both copies moved.
    head = [bash_page("p.md", FETCH, HEALTH), bash_page("p/sub.md", SERVE, SERVE)]
    report = fences_report(base, head)
    assert report.failures == [] and report.warnings == [], report


def test_a_repeated_command_moved_to_a_subpage_passes() -> None:
    base = bash_page("p.md", FETCH, SERVE, HEALTH, SERVE)
    for page, sub in (
        ([FETCH, HEALTH, SERVE], [SERVE]),
        ([FETCH, SERVE, HEALTH], [SERVE]),
        ([FETCH, HEALTH], [SERVE, SERVE]),
    ):
        head = [bash_page("p.md", *page), bash_page("p/sub.md", *sub)]
        assert quiet(fences_report([base], head)), (page, sub)
        assert quiet(fences_report([base], head[::-1])), (page, sub)
    # A subpage that existed at the base is aligned with its head copy too.
    old_sub = bash_page("p/sub.md", MODELS)
    head = [
        bash_page("p.md", FETCH, HEALTH, SERVE),
        bash_page("p/sub.md", SERVE, MODELS),
    ]
    assert quiet(fences_report([base, old_sub], head))


@pytest.mark.parametrize("layout", [[SERVE, SERVE], [FETCH, SERVE, HEALTH, SERVE]])
@pytest.mark.parametrize("copy", [0, 1])
def test_a_removed_copy_of_a_repeated_command_is_a_warning(
    layout: list[str], copy: int
) -> None:
    head = with_copy(layout, copy, None)
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert report.failures == [] and report.notes == []
    assert report.warnings == [f"fenced block removed {SERVE_LABEL}"]


def test_reordering_repeated_commands_passes() -> None:
    layout = [SERVE, HEALTH, SERVE, MODELS]
    base = bash_page("p.md", *layout)
    for order in itertools.permutations(layout):
        assert quiet(fences_report([base], [bash_page("p.md", *order)])), order


@pytest.mark.parametrize("copy", [0, 1])
def test_splitting_one_copy_of_a_repeated_command_is_a_warning(copy: int) -> None:
    layout = [SERVE, HEALTH, SERVE]
    index = [0, 2][copy]
    head = layout[:index] + SERVE_HALVES + layout[index + 1 :]
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        f"fenced block split into 2 blocks, every line kept in order {SERVE_LABEL}"
    ]


def test_a_merge_must_keep_every_repeated_line() -> None:
    first = "export MODEL=demo/asr\necho ready"
    second = "echo ready\nsgl-omni serve --model-path $MODEL"
    base = bash_page("p.md", HEALTH, first, second, MODELS)
    merged = bash_page("p.md", HEALTH, f"{first}\n{second}", MODELS)
    report = fences_report([base], [merged])
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        "2 fenced blocks merged into one, every line kept in order (bash):"
        " export MODEL=demo/asr"
    ]
    dropped = "export MODEL=demo/asr\necho ready\nsgl-omni serve --model-path $MODEL"
    report = fences_report([base], [bash_page("p.md", HEALTH, dropped, MODELS)])
    assert report.failures and not any("merged" in w for w in report.warnings)
    # Two copies of one command merged into one block keep both copies.
    report = fences_report(
        [bash_page("p.md", SERVE, SERVE)], [bash_page("p.md", f"{SERVE}\n{SERVE}")]
    )
    assert report.failures == [] and report.notes == []
    assert report.warnings == [
        f"2 fenced blocks merged into one, every line kept in order {SERVE_LABEL}"
    ]


def test_a_block_between_unchanged_copies_is_compared() -> None:
    base = bash_page("p.md", SERVE, HEALTH, SERVE)
    changed = bash_page("p.md", SERVE, HEALTH.replace("8000", "8001"), SERVE)
    report = fences_report([base], [changed])
    assert report.warnings == [] and report.notes == []
    assert len(report.failures) == 1
    assert report.failures[0].startswith(f"fenced block changed (bash): {HEALTH}")
    inserted = bash_page("p.md", SERVE, HEALTH, MODELS, SERVE)
    report = fences_report([base], [inserted])
    assert report.failures == [] and report.warnings == []
    assert report.notes == [f"fenced block added: {MODELS}"]
    # A changed copy added between two kept copies is an addition, not a change.
    variant = SERVE.replace("8000", "8001")
    report = fences_report(
        [bash_page("p.md", SERVE, SERVE)], [bash_page("p.md", SERVE, variant, SERVE)]
    )
    assert report.failures == [] and report.warnings == []
    assert report.notes == ["fenced block added: sgl-omni serve \\"]


def test_a_moved_copy_beside_a_replaced_copy() -> None:
    # The first copy was replaced in place and the second moved to the end.
    base = bash_page("p.md", FETCH, SERVE, HEALTH, SERVE, MODELS)
    head = bash_page("p.md", FETCH, READY, HEALTH, MODELS, SERVE)
    assert_serve_replaced(fences_report([base], [head]), READY)
    # The moved copy may also be split or gain a blank line on its way.
    head = bash_page("p.md", FETCH, READY, HEALTH, MODELS, *SERVE_HALVES)
    report = fences_report([base], [head])
    assert len(report.failures) == 1 and report.notes == []
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    assert report.warnings == [
        f"fenced block split into 2 blocks, every line kept in order {SERVE_LABEL}"
    ]
    spaced = f"\n{SERVE}\n  \n"
    head = bash_page("p.md", FETCH, READY, HEALTH, MODELS, spaced)
    report = fences_report([base], [head])
    assert len(report.failures) == 1 and report.warnings == []
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    assert report.notes == [f"fenced block changed only in blank lines {SERVE_LABEL}"]
    # Here a copy may have moved and the other been replaced, or a copy been
    # deleted and a block added: no new block sits where a removed one did, so
    # the removal is a warning to confirm and the addition a note.
    base = bash_page("p.md", SERVE, HEALTH, SERVE)
    head = bash_page("p.md", HEALTH, SERVE, READY)
    report = fences_report([base], [head])
    assert report.failures == []
    assert report.warnings == [f"fenced block removed {SERVE_LABEL}"]
    assert report.notes == [f"fenced block added: {READY}"]


def test_a_replaced_copy_is_found_among_other_changes() -> None:
    # Both neighbours changed too, so only the best alignment of the copies
    # leaves the replaced one facing its replacement.
    base = bash_page("p.md", HEALTH, SERVE, SERVE, MODELS)
    head = bash_page("p.md", "nvidia-smi", SERVE, READY, "uv pip install sglang-omni")
    report = fences_report([base], [head])
    assert report.warnings == [] and report.notes == []
    assert [failure.split("\n")[0] for failure in report.failures] == [
        f"fenced block replaced in place (bash): {HEALTH}",
        f"fenced block replaced in place {SERVE_LABEL}",
        f"fenced block replaced in place (bash): {MODELS}",
    ]
    # A block of another language added beside the copies does not count as
    # the replacement of the bash copy.
    base = bash_page("p.md", SERVE, SERVE)
    head = checker.Page(
        "p.md", fences=[("bash", READY), ("bash", SERVE), ("json", '{"text": "..."}')]
    )
    report = fences_report([base], [head])
    assert report.warnings == [] and report.notes == [
        'fenced block added: {"text": "..."}'
    ]
    assert len(report.failures) == 1
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )


def test_a_removal_and_an_addition_on_different_pages_are_not_a_replacement() -> None:
    base = [bash_page("p.md", FETCH, SERVE), bash_page("p/s.md", HEALTH)]
    head = [bash_page("p.md", SERVE), bash_page("p/s.md", READY, HEALTH)]
    report = fences_report(base, head)
    assert report.failures == []
    assert report.warnings == [f"fenced block removed (bash): {FETCH}"]
    assert report.notes == [f"fenced block added: {READY}"]


@pytest.mark.parametrize("layout", [[FETCH, SERVE], [SERVE, FETCH]])
def test_a_block_replaced_by_a_copy_of_its_neighbour_fails(layout: list[str]) -> None:
    head = [SERVE, SERVE]
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert report.warnings == [] and report.notes == []
    assert len(report.failures) == 1
    assert report.failures[0].startswith(
        f"fenced block replaced in place (bash): {FETCH}"
    )
    assert "+sgl-omni serve" in report.failures[0]


@pytest.mark.parametrize("copy", [0, 1])
@pytest.mark.parametrize("new", ["ls", "echo " + "x" * 200])
def test_a_copy_rewritten_beyond_recognition_fails(copy: int, new: str) -> None:
    layout = [FETCH, SERVE, SERVE, HEALTH]
    head = with_copy(layout, copy, new)
    report = fences_report([bash_page("p.md", *layout)], [bash_page("p.md", *head)])
    assert_serve_replaced(report, new)


def test_diagnostics_are_the_same_on_every_run() -> None:
    base = [
        bash_page("p.md", FETCH, SERVE, HEALTH, SERVE, MODELS, SERVE),
        bash_page("p/sub.md", HEALTH, SERVE),
    ]
    head = [
        bash_page("p.md", SERVE, READY, HEALTH, "ls", MODELS),
        bash_page("p/sub.md", SERVE, SERVE.replace("8000", "8001"), FETCH),
    ]
    first = fences_report(base, head)
    assert first.failures and first.warnings
    assert all(fences_report(base, head) == first for _ in range(3))


QWEN_LAYOUT = """# Demo ASR

## Installation

```bash
hf download demo/asr
```

## Server Configuration

Start the default server:

```bash
{first}
```

Async decode is enabled by default.

```bash
{second}
```

For a single consumer GPU:

```bash
sgl-omni serve --config consumer.yaml
```

## Request Parameters

```bash
curl -s localhost:8000/v1/models
```

## Tuning
{tuning}"""


def test_end_to_end_fails_when_either_copy_of_a_launch_command_is_replaced(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = repo / "docs" / "cookbook" / "demo.md"
    page.write_text(
        QWEN_LAYOUT.format(first=SERVE, second=SERVE, tuning=""), encoding="utf-8"
    )
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "two launch blocks")
    argv = ["HEAD", checker.WORKTREE, "docs/cookbook/demo.md", "--repo", str(repo)]
    for first, second in ((READY, SERVE), (SERVE, READY)):
        source = QWEN_LAYOUT.format(first=first, second=second, tuning="")
        page.write_text(source, encoding="utf-8")
        assert checker.main(argv) == 1
        out = capsys.readouterr().out
        assert f"FAIL: fenced block replaced in place {SERVE_LABEL}" in out
        assert f"+{READY}" in out
    # The output does not depend on the interpreter's string hashing.
    run = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "1"},
    )
    assert run.returncode == 1 and run.stdout == out
    # Moving the second copy to another section is not a change.
    moved = QWEN_LAYOUT.format(
        first=SERVE, second="", tuning=f"\n```bash\n{SERVE}\n```\n"
    ).replace("```bash\n\n```\n", "")
    page.write_text(moved, encoding="utf-8")
    assert checker.main(argv) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and "WARN" not in out


# Property tests over small block sequences, checked against expectations that
# do not depend on how the checker pairs blocks.

ALPHABET = (SERVE, HEALTH, FETCH)
SMALL_SEQUENCES = [
    list(sequence)
    for length in range(1, 5)
    for sequence in itertools.product(ALPHABET, repeat=length)
]
# Longer sequences hold the periodic repeats, such as A B A B A B, that fool a
# greedy longest-match alignment.
SEQUENCE_RNG = random.Random(2)
SEQUENCES = (
    SMALL_SEQUENCES
    + [
        [SEQUENCE_RNG.choice(ALPHABET) for _ in range(SEQUENCE_RNG.randrange(5, 9))]
        for _ in range(60)
    ]
    + [[SERVE, HEALTH] * 3, [SERVE, SERVE, HEALTH] * 2]
)


def test_property_any_rearrangement_of_the_same_blocks_is_quiet() -> None:
    rng = random.Random(1)
    for sequence in SMALL_SEQUENCES:
        base = bash_page("p.md", *sequence)
        for order in dict.fromkeys(itertools.permutations(sequence)):
            assert quiet(fences_report([base], [bash_page("p.md", *order)])), order
            # The same blocks spread over the page and a new or existing subpage.
            cut, old_cut = rng.randrange(len(order) + 1), rng.randrange(len(order) + 1)
            head = [bash_page("p.md", *order[:cut]), bash_page("p/s.md", *order[cut:])]
            assert quiet(fences_report([base], head)), (order, cut)
            old = [
                bash_page("p.md", *sequence[:old_cut]),
                bash_page("p/s.md", *sequence[old_cut:]),
            ]
            assert quiet(fences_report(old, head[::-1])), (order, cut, old_cut)


def test_property_replacing_any_one_occurrence_fails_once() -> None:
    subpage = ("p/s.md", [bash_page("p.md", MODELS)])
    for sequence in SEQUENCES:
        for index in range(len(sequence)):
            label = f"(bash): {checker.first_line(sequence[index])}"
            # A long and a short replacement, on the page and on an existing subpage.
            for new, (path, others) in ((READY, ("p.md", [])), ("ls", subpage)):
                head = sequence[:index] + [new] + sequence[index + 1 :]
                report = fences_report(
                    [*others, bash_page(path, *sequence)],
                    [*others, bash_page(path, *head)],
                )
                assert report.warnings == [] and report.notes == [], (head, report)
                assert len(report.failures) == 1, (head, report)
                failure = report.failures[0]
                assert failure.startswith(
                    (
                        f"fenced block replaced in place {label}",
                        f"fenced block changed {label}",
                    )
                ), (head, failure)
                assert f"+{new}" in failure


def test_property_deleting_any_one_occurrence_is_one_warning() -> None:
    for sequence in SEQUENCES:
        for index in range(len(sequence)):
            head = sequence[:index] + sequence[index + 1 :]
            report = fences_report(
                [bash_page("p.md", *sequence)], [bash_page("p.md", *head)]
            )
            label = f"(bash): {checker.first_line(sequence[index])}"
            assert report.failures == [] and report.notes == [], (head, report)
            assert report.warnings == [f"fenced block removed {label}"], head


def test_property_inserting_a_block_anywhere_is_one_note() -> None:
    for sequence in SMALL_SEQUENCES:
        for index in range(len(sequence) + 1):
            head = sequence[:index] + [MODELS] + sequence[index:]
            report = fences_report(
                [bash_page("p.md", *sequence)], [bash_page("p.md", *head)]
            )
            assert report.failures == [] and report.warnings == [], head
            assert report.notes == [f"fenced block added: {MODELS}"], head


def test_property_a_blank_line_change_in_any_occurrence_is_one_note() -> None:
    for sequence in SMALL_SEQUENCES:
        for index in range(len(sequence)):
            # Lines that end in a backslash continue, so blank lines go around the block.
            spaced = f"\n{sequence[index]}\n  \n"
            head = sequence[:index] + [spaced] + sequence[index + 1 :]
            report = fences_report(
                [bash_page("p.md", *sequence)], [bash_page("p.md", *head)]
            )
            label = f"(bash): {checker.first_line(sequence[index])}"
            assert report.failures == [] and report.warnings == [], head
            assert report.notes == [
                f"fenced block changed only in blank lines {label}"
            ], head


def test_property_random_edits_give_the_same_diagnostics_every_run() -> None:
    for seed in range(200):
        rng = random.Random(seed)
        pool = [*ALPHABET, READY, MODELS]
        base = [rng.choice(pool) for _ in range(rng.randrange(1, 8))]
        head = list(base)
        for _ in range(rng.randrange(1, 4)):
            spot = rng.randrange(len(head) + 1)
            edit = rng.choice(("replace", "delete", "insert", "move"))
            if edit == "insert" or not head:
                head.insert(spot, rng.choice([*pool, "ls"]))
            elif edit == "replace":
                head[min(spot, len(head) - 1)] = rng.choice([*pool, "ls"])
            elif edit == "delete":
                del head[min(spot, len(head) - 1)]
            else:
                head.insert(spot, head.pop(rng.randrange(len(head))))
        cut = rng.randrange(len(head) + 1)
        pages = [bash_page("p.md", *head[:cut]), bash_page("p/s.md", *head[cut:])]
        first = fences_report([bash_page("p.md", *base)], pages)
        assert fences_report([bash_page("p.md", *base)], pages) == first, seed


SPLIT_LINES = [
    FETCH,
    "sgl-omni serve demo/asr",
    "echo ok",
    "echo ok",
    "curl localhost:8000/health",
]


def cuts(lines: list[str]) -> list[list[list[str]]]:
    """Every way to cut lines into two or more pieces, each in order."""
    found = []
    for mask in range(1, 2 ** (len(lines) - 1)):
        pieces, start = [], 0
        for index in range(1, len(lines)):
            if mask >> (index - 1) & 1:
                pieces.append(lines[start:index])
                start = index
        found.append([*pieces, lines[start:]])
    return found


def without_line(pieces: list[list[str]], line: int) -> list[list[str]]:
    """Drop the line at one index of the joined pieces, and any piece left empty."""
    kept, start = [], 0
    for piece in pieces:
        rest = [text for at, text in enumerate(piece, start) if at != line]
        start += len(piece)
        if rest:
            kept.append(rest)
    return kept


def test_property_a_split_or_merge_keeps_every_line_once_in_order() -> None:
    whole = "\n".join(SPLIT_LINES)
    label = f"(bash): {FETCH}"
    for pieces in cuts(SPLIT_LINES):
        bodies = ["\n".join(piece) for piece in pieces]
        split = fences_report(
            [bash_page("p.md", MODELS, whole, "sgl-omni stop")],
            [bash_page("p.md", MODELS, *bodies, "sgl-omni stop")],
        )
        assert split.failures == [] and split.notes == [], pieces
        assert split.warnings == [
            f"fenced block split into {len(pieces)} blocks, every line kept in order"
            f" {label}"
        ]
        merge = fences_report(
            [bash_page("p.md", MODELS, *bodies, "sgl-omni stop")],
            [bash_page("p.md", MODELS, whole, "sgl-omni stop")],
        )
        assert merge.failures == [] and merge.notes == [], pieces
        assert merge.warnings == [
            f"{len(pieces)} fenced blocks merged into one, every line kept in order"
            f" {label}"
        ]
        for line in range(len(SPLIT_LINES)):
            # A split that loses a line is a changed block.
            shorter = ["\n".join(piece) for piece in without_line(pieces, line)]
            report = fences_report(
                [bash_page("p.md", MODELS, whole, "sgl-omni stop")],
                [bash_page("p.md", MODELS, *shorter, "sgl-omni stop")],
            )
            assert report.failures, (pieces, line)
            assert not any("split" in w for w in report.warnings), (pieces, line)
            # A merge that loses a line fails, or the lost line was a whole block
            # whose removal is a warning; it is never only a merge.
            merged = "\n".join(t for at, t in enumerate(SPLIT_LINES) if at != line)
            report = fences_report(
                [bash_page("p.md", MODELS, *bodies, "sgl-omni stop")],
                [bash_page("p.md", MODELS, merged, "sgl-omni stop")],
            )
            removed = [
                w for w in report.warnings if w.startswith("fenced block removed")
            ]
            assert report.failures or removed, (pieces, line)
        for k in range(len(pieces) - 1):
            if pieces[k] + pieces[k + 1] == pieces[k + 1] + pieces[k]:
                continue
            # Pieces on one page that swap places reorder lines.
            swapped = bodies[:k] + [bodies[k + 1], bodies[k]] + bodies[k + 2 :]
            report = fences_report(
                [bash_page("p.md", MODELS, whole, "sgl-omni stop")],
                [bash_page("p.md", MODELS, *swapped, "sgl-omni stop")],
            )
            assert report.failures, (pieces, k)
            assert not any("split" in w for w in report.warnings), (pieces, k)


def test_property_a_split_may_span_the_page_and_a_subpage_in_any_order() -> None:
    lines = SPLIT_LINES[:2] + SPLIT_LINES[3:]
    whole = "\n".join(lines)
    for pieces in cuts(lines):
        bodies = ["\n".join(piece) for piece in pieces]
        for owners in itertools.product((0, 1), repeat=len(bodies)):
            on_page = [body for body, owner in zip(bodies, owners) if owner == 0]
            on_sub = [body for body, owner in zip(bodies, owners) if owner == 1]
            page = bash_page("p.md", MODELS, *on_page, "sgl-omni stop")
            for old_sub, sub in (
                ([], bash_page("p/s.md", *on_sub)),
                ([bash_page("p/s.md", HEALTH)], bash_page("p/s.md", HEALTH, *on_sub)),
            ):
                base = [bash_page("p.md", MODELS, whole, "sgl-omni stop"), *old_sub]
                for head in ([page, sub], [sub, page]):
                    report = fences_report(base, head)
                    assert report.failures == [] and report.notes == [], owners
                    assert len(report.warnings) == 1, (owners, report.warnings)
                    assert report.warnings[0].startswith(
                        f"fenced block split into {len(pieces)} blocks"
                    )


# Escaped pipes and table cells

PIPE_TABLE = "| Parameter | Type | Default |\n| --- | --- | --- |\n| mode | str \\| None | 30 |\n"


def compare_tables(base_source: str, head_source: str) -> checker.Report:
    report = checker.Report()
    base = checker.parse_page("p.md", base_source)
    checker.compare_rows(base, [checker.parse_page("p.md", head_source)], report)
    return report


def rendered_cells(source: str) -> list[tuple[str, ...]]:
    """Return each body row cut or padded to its header, as the renderer shows it."""
    page = checker.parse_page("p.md", source)
    return [
        tuple((list(row.cells) + [""] * len(row.header))[: len(row.header)])
        for rows in page.rows.values()
        for row in rows
    ]


def test_an_escaped_pipe_keeps_the_changed_default_in_its_column() -> None:
    page = checker.parse_page("p.md", PIPE_TABLE)
    assert page.rows["mode"][0].cells == ("mode", "str | None", "30")
    report = compare_tables(PIPE_TABLE, PIPE_TABLE.replace("| 30 |", "| 20 |"))
    assert report.failures == [
        "table row changed for mode (default: 30 -> 20):"
        "\n      - mode | str \\| None | 30\n      + mode | str \\| None | 20"
    ]
    assert report.warnings == [] and report.notes == []
    assert compare_tables(PIPE_TABLE, PIPE_TABLE).failures == []


def test_main_exits_1_on_a_default_changed_beside_an_escaped_pipe(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = repo / "docs" / "cookbook" / "pipes.md"
    page.write_text("# Pipes\n\n" + PIPE_TABLE, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "pipes")
    argv = ["HEAD", checker.WORKTREE, "docs/cookbook/pipes.md", "--repo", str(repo)]
    assert checker.main(argv) == 0
    page.write_text("# Pipes\n\n" + PIPE_TABLE.replace("| 30 |", "| 20 |"), "utf-8")
    capsys.readouterr()
    assert checker.main(argv) == 1
    out = capsys.readouterr().out
    assert "FAIL: table row changed for mode (default: 30 -> 20)" in out
    assert "1 failure(s), 0 warning(s), 0 note(s)" in out


# Each row sits under the header | A | B | and expects the cells markdown-it
# renders: a pipe after any number of backslashes stays in its cell and loses
# one backslash, and a code span does not protect an unescaped pipe.
@pytest.mark.parametrize(
    "row, cells",
    [
        ("| a \\| b | c |", ("a | b", "c")),
        ("| a\\|b\\|c | d \\| e |", ("a|b|c", "d | e")),
        ("| a\\\\|b | c |", ("a\\|b", "c")),
        ("| a\\\\\\|b | c |", ("a\\\\|b", "c")),
        ("| a\\\\ | c |", ("a\\\\", "c")),
        ("| `<\\|x\\|>` | c |", ("`<|x|>`", "c")),
        ("| `a|b` | c |", ("`a", "b`")),
        ("| ``a|b`` | c |", ("``a", "b``")),
        ("| a | b \\|", ("a", "b |")),
        ("a | b", ("a", "b")),
        ("| a | b", ("a", "b")),
        ("a | b |", ("a", "b")),
        ("|| b |", ("", "b")),
        ("| a | b | c |", ("a", "b")),
        ("| a |", ("a", "")),
    ],
)
def test_table_cells_follow_the_renderer(row: str, cells: tuple[str, ...]) -> None:
    assert rendered_cells(f"| A | B |\n|---|---|\n{row}\n") == [cells]


def test_tables_without_outer_pipes_are_compared() -> None:
    bare = "Parameter | Type | Default\n:-- | --- | --:\nmode | str \\| None | 30\n"
    assert rendered_cells(bare) == [("mode", "str | None", "30")]
    report = compare_tables(PIPE_TABLE, bare)
    assert report.failures == [] and report.warnings == [] and report.notes == []
    report = compare_tables(bare, bare.replace("| 30", "| 20"))
    assert len(report.failures) == 1
    assert "mode (default: 30 -> 20)" in report.failures[0]


def test_a_table_needs_a_delimiter_row_as_wide_as_its_header() -> None:
    # The renderer shows neither as a table, so the rows have no header.
    for source in (
        "| A | B | C |\n|---|---|\n| a | b | c |\n",
        "| A |\n-\n| a |\n",
    ):
        page = checker.parse_page("p.md", source)
        assert all(not row.header for rows in page.rows.values() for row in rows)
    # A one-dash delimiter is enough when the row has a pipe.
    assert rendered_cells("| A | B |\n|-|-|\n| a | b |\n") == [("a", "b")]
    # Text right after a table without a blank line is still a row.
    source = "| A | B |\n|---|---|\n| a | b |\nc | d\n# Next | heading\n"
    assert rendered_cells(source) == [("a", "b"), ("c", "d")]


def test_escaped_pipes_in_titles_keys_types_and_defaults() -> None:
    table = (
        "| Option \\| alias | Type \\| kind | Default |\n|---|---|---|\n"
        '| `a\\|b` | int \\| str \\| None | `"x\\|y"` |\n'
        "| `c` | bool | `true \\| false` |\n"
    )
    page = checker.parse_page("p.md", table)
    assert list(page.rows) == ["`a|b`", "`c`"]
    assert page.rows["`a|b`"][0].header == ("Option | alias", "Type | kind", "Default")
    assert page.rows["`a|b`"][0].cells == ("`a|b`", "int | str | None", '`"x|y"`')
    assert compare_tables(table, table).failures == []
    report = compare_tables(table, table.replace('"x\\|y"', '"x\\|z"'))
    assert report.failures == [
        'table row changed for `a|b` (default: `"x|y"` -> `"x|z"`):'
        '\n      - `a\\|b` | int \\| str \\| None | `"x\\|y"`'
        '\n      + `a\\|b` | int \\| str \\| None | `"x\\|z"`'
    ]
    report = compare_tables(table, table.replace("int \\| str \\| None", "int \\| str"))
    assert len(report.failures) == 1
    assert "type | kind: int | str | None -> int | str" in report.failures[0]
    report = compare_tables(table, table.replace("true \\| false", "true"))
    assert len(report.failures) == 1 and "`c` (default:" in report.failures[0]


def test_only_escaping_or_markup_around_an_escaped_pipe_is_not_a_failure() -> None:
    for head in (
        PIPE_TABLE.replace("str \\| None", "`str \\| None`"),
        PIPE_TABLE.replace("str \\| None", "str  \\|  None"),
        PIPE_TABLE.replace("| mode |", "| **mode** |"),
    ):
        report = compare_tables(PIPE_TABLE, head)
        assert report.failures == [] and report.warnings == [], head


def test_an_unescaped_pipe_in_a_code_span_shifts_the_cells() -> None:
    base = "| Token | Type | Default |\n|---|---|---|\n| `<\\|x\\|>` | str | 30 |\n"
    head = base.replace("`<\\|x\\|>`", "`<|x|>`")
    report = compare_tables(base, head)
    # The renderer splits the code span, so the published row loses its default.
    assert report.warnings == ["table row removed: `<\\|x\\|>` | str | 30"]
    assert report.notes == ["table row added: `< | x | >` | str | 30"]


def test_escaped_pipe_tables_keep_grouped_rows_and_columns() -> None:
    table = (
        "| Parameter | Type | Default | Description |\n|---|---|---|---|\n"
        "| `mode` | str \\| None | 30 | Mode |\n"
        "| | int \\| None | 8 | Grouped |\n"
        "| `size` |  | 1 \\| 2 | Size |\n"
    )
    page = checker.parse_page("p.md", table)
    assert [len(page.rows[key]) for key in ("`mode`", "`size`")] == [2, 1]
    assert page.rows["`size`"][0].cells == ("`size`", "", "1 | 2", "Size")
    report = compare_tables(table, table.replace("| 8 |", "| 9 |"))
    assert len(report.failures) == 1
    assert "`mode` (default: 8 -> 9)" in report.failures[0]
    # Reordered columns compare by title.
    moved = (
        "| Default | Description | Parameter | Type |\n|---|---|---|---|\n"
        "| 30 | Mode | `mode` | str \\| None |\n"
        "| 8 | Grouped | | int \\| None |\n"
        "| 1 \\| 2 | Size | `size` |  |\n"
    )
    report = compare_tables(table, moved)
    assert report.failures == [] and report.warnings == [] and report.notes == []
    # A renamed value column is still compared, under its new title.
    renamed = table.replace("| Default |", "| Value |")
    report = compare_tables(table, renamed.replace("1 \\| 2", "1 \\| 3"))
    assert len(report.failures) == 1
    assert "`size` (default (now value): 1 | 2 -> 1 | 3)" in report.failures[0]
    assert len(report.warnings) == 1 and "renamed to Value" in report.warnings[0]
    # Swapped Type and Default titles above the same cells fail.
    swapped = table.replace("| Type | Default |", "| Default | Type |")
    report = compare_tables(table, swapped)
    assert len(report.failures) == 3
    assert "type: str | None -> 30; default: 30 -> str | None" in report.failures[0]


def test_cells_past_the_header_are_compared_by_position() -> None:
    # The renderer drops the fourth cell, but a change to it still fails.
    wide = "| Parameter | Type | Default |\n|---|---|---|\n| mode | str | None | 30 |\n"
    assert compare_tables(wide, wide).failures == []
    report = compare_tables(wide, wide.replace("| 30 |", "| 20 |"))
    assert len(report.failures) == 1
    assert "mode (column 4: 30 -> 20)" in report.failures[0]
    # Losing the escape moves the default out of its column.
    report = compare_tables(PIPE_TABLE, wide)
    assert len(report.failures) == 1
    assert "type: str | None -> str; default: 30 -> None" in report.failures[0]
    assert report.notes[-1].startswith("table column column 4 added")
    # A short row reads its missing cells as empty, as the renderer shows them.
    short = "| Parameter | Type | Default |\n|---|---|---|\n| mode | str |\n"
    report = compare_tables(short, short.replace("| str |", "| str | 30 |"))
    assert len(report.failures) == 1 and "default:  -> 30" in report.failures[0]


def test_a_row_without_a_name_keeps_the_pipes_in_its_cells() -> None:
    # With no name column and an empty first cell, the row is named by its cells.
    table = "| | Value |\n|---|---|\n| | \\|\\| |\n"
    page = checker.parse_page("p.md", table)
    assert list(page.rows) == ["\\|\\|"]
    report = compare_tables(table, table.replace("\\|\\| |", "\\| |"))
    assert report.warnings == ["table row removed:  | \\|\\|"]


EMOTIONS = (
    "**Emotion**\n\n| Token | Description |\n|---|---|\n"
    "| `<\\|emotion:elation\\|>` | Elation / joy |\n"
    "| `<\\|emotion:amusement\\|>` | Amusement / playful laughter |\n"
    "| `<\\|emotion:pride\\|>` | Pride / confidence |\n"
)


def test_an_unchanged_escaped_pipe_table_has_no_findings() -> None:
    page = checker.parse_page("p.md", EMOTIONS)
    assert list(page.rows) == [
        "`<|emotion:elation|>`",
        "`<|emotion:amusement|>`",
        "`<|emotion:pride|>`",
    ]
    report = compare_tables(EMOTIONS, EMOTIONS)
    assert report.failures == [] and report.warnings == [] and report.notes == []
    report = compare_tables(EMOTIONS, EMOTIONS.replace("amusement", "amused"))
    assert report.failures == []
    assert report.warnings == [
        "table row removed: `<\\|emotion:amusement\\|>` | Amusement / playful laughter"
    ]
    assert report.notes == [
        "table row added: `<\\|emotion:amused\\|>` | Amusement / playful laughter"
    ]
    sounds = (
        "| Token | Description | Suggested onomatopoeia |\n|---|---|---|\n"
        "| `<\\|sfx:cough\\|>` | Cough | Ahem |\n| `<\\|sfx:sigh\\|>` | Sigh | Uh |\n"
    )
    assert compare_tables(sounds, sounds).failures == []
    report = compare_tables(sounds, sounds.replace("Ahem", "Ahh"))
    assert len(report.failures) == 1
    assert report.failures[0].startswith(
        "table row changed for `<|sfx:cough|>` (suggested onomatopoeia: Ahem -> Ahh)"
    )


KEY_TITLES = ("Parameter", "Option", "Name", "Flag")
VALUE_TITLES = ("Type", "Default", "Range", "Unit", "Allowed a|b")
VALUES = ("30", "0.8", "str | None", "int | list[int]", "<|a|>", "a|b|c", "auto", "")


SEEDS = 60


def random_table(rng: random.Random) -> tuple[list[str], list[list[str]]]:
    """Return column titles and rows; a grouped row has an empty key cell."""
    titles = [rng.choice(KEY_TITLES), *rng.sample(VALUE_TITLES, rng.randint(1, 3))]
    if rng.random() < 0.5:
        titles.append("Description")
    rng.shuffle(titles)
    rows = []
    for number in range(rng.randint(1, 5)):
        for grouped in range(rng.choice((1, 1, 2, 3))):
            key = "" if grouped else rng.choice((f"k{number}", f"k{number}|x"))
            rows.append(
                [
                    (
                        key
                        if title in KEY_TITLES
                        else (
                            f"Text {rng.randint(0, 3)}"
                            if title == "Description"
                            else rng.choice(VALUES)
                        )
                    )
                    for title in titles
                ]
            )
    return titles, rows


def table_markdown(
    titles: list[str], rows: list[list[str]], seed: int
) -> tuple[str, list[list[str]]]:
    """Write the table with random markup, spacing and outer pipes.

    Return the Markdown and the cells the renderer shows, computed from the data.
    """
    rng = random.Random(seed)
    lines, shown = [], []
    for number, row in enumerate([titles, None, *rows]):
        lead, trail = rng.random() < 0.7, rng.random() < 0.7
        if row is None:
            marks = [rng.choice(("---", ":--", "--:", ":-:", "-")) for _ in titles]
            if not lead:
                marks = ["---" if mark == "-" else mark for mark in marks]
            cells = marks
        else:
            cells, written = [], []
            for cell in row:
                markup, pad = rng.random(), " " * rng.randint(0, 2)
                if cell and number and markup < 0.3:
                    cell = f"`{cell}`"
                elif cell and number and markup < 0.45:
                    cell = f"**{cell}**"
                cells.append(cell)
                written.append(pad + cell.replace("|", "\\|") + pad)
            if number:
                shown.append(cells)
            cells = written
        # An empty first or last cell needs its outer pipe, or it is not a cell.
        lead = lead or not cells[0].strip()
        trail = trail or not cells[-1].strip()
        lines.append(
            ("| " if lead else "") + " | ".join(cells) + (" |" if trail else "")
        )
    return "\n".join(lines) + "\n", shown


def value_titles(titles: list[str]) -> list[str]:
    return [t for t in titles if t not in KEY_TITLES and t != "Description"]


def check_random_tables_keep_cells_under_their_headers(seed: int) -> None:
    rng = random.Random(seed)
    titles, rows = random_table(rng)
    source, shown = table_markdown(titles, rows, seed)
    page = checker.parse_page("p.md", source)
    parsed = [row for group in page.rows.values() for row in group]
    # Groups are contiguous and keys distinct, so page order is generation order.
    assert [row.cells for row in parsed] == [tuple(cells) for cells in shown], source
    assert all(row.header == tuple(titles) for row in parsed), source
    key = titles.index(next(t for t in titles if t in KEY_TITLES))
    assert list(page.rows) == [cells[key] for cells in shown if cells[key]], source
    # Other markup, spacing and outer pipes are layout only.
    report = compare_tables(source, table_markdown(titles, rows, seed + 1000)[0])
    assert report.failures == [] and report.warnings == [], source
    # Reordered columns are compared by title.
    order = rng.sample(range(len(titles)), len(titles))
    moved = table_markdown(
        [titles[i] for i in order], [[row[i] for i in order] for row in rows], seed
    )[0]
    report = compare_tables(source, moved)
    assert report.failures == [] and report.warnings == [], moved


def test_random_tables_keep_cells_under_their_headers() -> None:
    for seed in range(SEEDS):
        check_random_tables_keep_cells_under_their_headers(seed)


def check_random_tables_fail_on_one_changed_value(seed: int) -> None:
    rng = random.Random(seed)
    titles, rows = random_table(rng)
    source = table_markdown(titles, rows, seed)[0]
    title = rng.choice(value_titles(titles))
    column = titles.index(title)
    # Grouped rows, with an empty key cell, are picked as often as named ones.
    row = rng.choice(rows)
    old = row[column]
    changed = [list(cells) for cells in rows]
    changed[rows.index(row)][column] = rng.choice([v for v in VALUES if v != old])
    report = compare_tables(source, table_markdown(titles, changed, seed)[0])
    assert len(report.failures) == 1, source
    assert f"{checker.title_name(title)}: " in report.failures[0]
    assert report.warnings == []
    # A value column renamed in place is still compared, under its new title.
    # Rows of one group are then paired by fewest value changes, which can
    # report a description against the other row of the pair.
    renamed = [("Value" if t == title else t) for t in titles]
    report = compare_tables(source, table_markdown(renamed, changed, seed)[0])
    assert len(report.failures) == 1, source
    assert f"{checker.title_name(title)} (now value): " in report.failures[0]
    assert "renamed to Value" in report.warnings[-1]
    report = compare_tables(source, table_markdown(renamed, rows, seed)[0])
    assert report.failures == [] and len(report.warnings) == 1


def test_random_tables_fail_on_one_changed_value() -> None:
    for seed in range(SEEDS):
        check_random_tables_fail_on_one_changed_value(seed)


def check_random_tables_fail_when_two_titles_swap(seed: int) -> None:
    rng = random.Random(seed)
    titles, rows = random_table(rng)
    if len(titles) < 3:
        titles, rows = titles + ["Description"], [row + ["Text"] for row in rows]
    first, second = rng.sample([t for t in titles if t not in KEY_TITLES], 2)
    swapped = [second if t == first else first if t == second else t for t in titles]
    source = table_markdown(titles, rows, seed)[0]
    report = compare_tables(source, table_markdown(swapped, rows, seed)[0])
    # The reference: some group no longer holds the same title and value pairs.
    key = titles.index(next(t for t in titles if t in KEY_TITLES))

    def groups(header: list[str]) -> dict[str, list[list[tuple[str, str]]]]:
        found: dict[str, list[list[tuple[str, str]]]] = {}
        name = ""
        for cells in rows:
            name = cells[key] or name
            found.setdefault(name, []).append(sorted(zip(header, cells)))
        return {name: sorted(pairs) for name, pairs in found.items()}

    assert bool(report.failures) == (groups(titles) != groups(swapped)), source


def test_random_tables_fail_when_two_titles_swap() -> None:
    for seed in range(SEEDS):
        check_random_tables_fail_when_two_titles_swap(seed)


# Incoming links and named pages


TUNING_HEADINGS = ["Published", *[f"Form {n}" for n in range(1, 12)], "Café"]
TUNING = (
    "# Tuning\n\n"
    + "".join(f"## {title}\n\n" for title in TUNING_HEADINGS)
    + '(explicit-target)=\n\n## Explicit\n\n<span id="kept-id"></span>\n\n'
    "See [form 10](#form-10).\n\n```bash\nserve --port 8000\n```\n\n"
    "| Parameter | Default |\n|---|---|\n| `top_k` | `30` |\n"
)
MODEL = "# Model\n\nSee [tuning](model/tuning.md).\n\n```bash\nhf download demo/model\n```\n"
REFERENCE = "# Reference\n\n```bash\ncurl localhost:8000/health\n```\n"
LINKS = {
    "docs/model.md": MODEL,
    "docs/model/tuning.md": TUNING,
    "docs/model/reference.md": REFERENCE,
    "docs/other.md": "# Other\n\n[link](model/tuning.md#published)\n"
    "[3](model/tuning.md#form-3)\n[e](model/tuning.md#explicit-target)\n\n"
    "```md\n[fenced](model/tuning.md#form-9)\n```\n",
    "docs/model/notes.md": "# Notes\n\n[1](tuning.md#form-1) [2](./tuning.md#form-2)\n",
    "docs/nested/deep/page.md": "# Deep\n\n[4](../../model/tuning.md#form-4)"
    " [k](../../model/tuning.md#kept-id)\n",
    "docs/index.md": "# Index\n\n[5](model/../model/./tuning.md#form-5)"
    " [6](model/tuning.html#form-6) [7](/model/tuning.md#form-7)"
    " [c](model/tuning.md#caf%C3%A9) [8](model/Tuning.md#form-8)"
    " [11](../../model/tuning.md#form-11)\n",
    "docs/qwen/tuning.md": "# Tuning\n\n## Shared\n",
    "docs/drama/tuning.md": "# Tuning\n\n## Shared\n\n## Drama only\n",
    "docs/qwen.md": "# Qwen\n\n[q](qwen/tuning.md#shared)\n",
    "docs/drama.md": "# Drama\n\n[d](drama/tuning.md#drama-only)"
    " [s](./drama/tuning.md#shared)\n",
}
NEW = "# New\n\nSee [tuning](model/tuning.md).\n"
SUB = "docs/model/tuning.md"


def write_files(root: Path, files: dict[str, str | None]) -> None:
    for name, text in files.items():
        path = root / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")


def commit_all(root: Path, message: str) -> None:
    git(root, "add", "-A")
    git(
        root,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=T",
        "commit",
        "-qm",
        message,
    )


@pytest.fixture(scope="module")
def links_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("links") / "repo"
    write_files(root, LINKS)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "core.autocrlf", "false")
    commit_all(root, "base")
    return root


@pytest.fixture
def links(links_template: Path, tmp_path: Path) -> Path:
    """A copy of a committed docs tree that a test may change and commit."""
    return Path(shutil.copytree(links_template, tmp_path / "repo"))


def new_note(path: str, moved: bool = True) -> str:
    rest = (
        "so blocks and rows on it count as moved from the other named pages"
        if moved
        else "so only the link and duplicate anchor checks apply"
    )
    return f"{path} does not exist at HEAD; it is checked as a new page, {rest}"


def assert_messages(actual: list[str], expected: list[str]) -> None:
    """Match messages one by one; an expected message may end before a diff."""
    assert len(actual) == len(expected), actual
    for message, start in zip(actual, expected):
        assert message.startswith(start), (message, start)


def lost(anchor: str, *users: str) -> str:
    return f"{SUB}: anchor #{anchor} removed but linked from {', '.join(users)}"


def test_batched_reads_keep_missing_directories_and_undecodable_files_apart(
    links: Path,
) -> None:
    write_files(links, {"docs/with space.md": "# Spaced\n", "docs/copy.md": MODEL})
    (links / "docs" / "latin1.md").write_bytes("# Caf\xe9\n".encode("latin-1"))
    commit_all(links, "more")
    tree = checker.Tree(links, "HEAD")
    paths = ["docs/with space.md", "docs/latin1.md", "docs/model", "docs/missing.md"]
    tree.read_many([*paths, "docs/model.md", "docs/copy.md", "docs/Model.md"])
    assert tree.texts["docs/with space.md"] == "# Spaced\n"
    assert tree.texts["docs/latin1.md"] == "# Caf\ufffd\n"
    assert tree.texts["docs/model"] is None and tree.texts["docs/missing.md"] is None
    assert tree.texts["docs/model.md"] == tree.texts["docs/copy.md"] == MODEL
    assert tree.texts["docs/Model.md"] is None
    assert tree.exists("docs/model") and not tree.exists("docs/missing.md")
    assert "docs/latin1.md" in tree.documents("docs")


@pytest.mark.parametrize("committed", [False, True])
def test_every_link_form_into_a_named_subpage_is_checked(
    links: Path, committed: bool
) -> None:
    broken = TUNING
    for title in TUNING_HEADINGS[1:]:
        broken = broken.replace(f"## {title}\n\n", "")
    broken = broken.replace("(explicit-target)=\n\n", "").replace(
        '<span id="kept-id"></span>\n\n', ""
    )
    write_files(links, {SUB: broken})
    head = checker.WORKTREE
    if committed:
        commit_all(links, "head")
        head = "HEAD"
    base = "HEAD~1" if committed else "HEAD"
    report = checker.run(links, base, head, "docs/model.md", [SUB], "docs")
    line = broken.split("\n").index("See [form 10](#form-10).") + 1
    assert report.failures == [
        lost("form-1", "docs/model/notes.md"),
        lost("form-2", "docs/model/notes.md"),
        lost("form-3", "docs/other.md"),
        lost("form-4", "docs/nested/deep/page.md"),
        lost("form-5", "docs/index.md"),
        lost("form-6", "docs/index.md"),
        lost("form-7", "docs/index.md"),
        f"{SUB}: anchor #form-10 removed but the page still links to it",
        lost("café", "docs/index.md"),
        lost("explicit-target", "docs/other.md"),
        lost("kept-id", "docs/nested/deep/page.md"),
        f"{SUB} line {line}: link #form-10 has no target on the page",
    ]
    # Another case of the file name, a fenced link and a link leaving the
    # repository do not reach the page.
    assert report.warnings == [
        f"{SUB}: anchor #{anchor} no longer defined (preserve it with <span id> if"
        " it was published)"
        for anchor in ("form-8", "form-9", "form-11")
    ]
    assert report.notes == []


def test_the_renamed_heading_of_a_named_subpage_fails(links: Path) -> None:
    write_files(links, {SUB: TUNING.replace("## Published", "## Renamed")})
    report = checker.run(
        links, "HEAD", checker.WORKTREE, "docs/model.md", [SUB], "docs"
    )
    assert report.failures == [lost("published", "docs/other.md")]
    assert report.warnings == [] and report.notes == []
    assert (
        checker.main(["HEAD", "WORKTREE", "docs/model.md", SUB, "--repo", str(links)])
        == 1
    )


def test_pages_that_share_a_file_name_keep_their_incoming_links_apart(
    links: Path,
) -> None:
    pages = ["docs/qwen/tuning.md", "docs/drama/tuning.md"]
    # Committed heads are indexed from git, working trees from the disk.
    for head, named in (("HEAD", [pages[0]]), (checker.WORKTREE, pages[::-1])):
        report = checker.run(links, "HEAD", head, named[0], named[1:], "docs")
        assert report.failures == [] and report.warnings == [], named
        assert report.notes == [], named
    renamed = {path: LINKS[path].replace("## Shared", "## Common") for path in pages}
    write_files(links, {pages[0]: renamed[pages[0]]})
    report = checker.run(links, "HEAD", checker.WORKTREE, pages[0], [], "docs")
    assert report.failures == [
        "docs/qwen/tuning.md: anchor #shared removed but linked from docs/qwen.md"
    ]
    write_files(links, {pages[0]: LINKS[pages[0]], pages[1]: renamed[pages[1]]})
    report = checker.run(links, "HEAD", checker.WORKTREE, pages[0], [pages[1]], "docs")
    assert report.failures == [
        "docs/drama/tuning.md: anchor #shared removed but linked from docs/drama.md"
    ]


def test_fenced_removed_and_updated_incoming_links_do_not_fail(links: Path) -> None:
    other = LINKS["docs/other.md"]
    for files, gone in (
        # The only link to #form-9 is inside a fenced block.
        ({SUB: TUNING.replace("## Form 9", "## Form nine")}, "form-9"),
        # The link is removed together with the heading.
        (
            {
                SUB: TUNING.replace("## Published", "## Renamed"),
                "docs/other.md": other.replace(
                    "[link](model/tuning.md#published)\n", ""
                ),
            },
            "published",
        ),
        # The link follows the renamed heading.
        (
            {
                SUB: TUNING.replace("## Published", "## Renamed"),
                "docs/other.md": other.replace("#published", "#renamed"),
            },
            "published",
        ),
    ):
        write_files(links, {**LINKS, **files})
        report = checker.run(links, "HEAD", checker.WORKTREE, SUB, [], "docs")
        assert report.failures == [], files
        assert report.warnings == [
            f"{SUB}: anchor #{gone} no longer defined (preserve it with <span id> if"
            " it was published)"
        ]


def test_broken_links_and_duplicate_anchors_fail_on_new_and_existing_subpages(
    links: Path,
) -> None:
    setup = (
        "# Setup\n\n[a](../nowhere.md#x) [b](../../../x.md)\n\n"
        "[ok](tuning.html#published) [ok](tuning.md#caf%C3%A9) [ok](/model/tuning.md#form-1)"
        " [ok](../qwen/tuning.md#shared) [ok](reference.md)\n"
    )
    tuning = TUNING.replace(
        "## Explicit", '## Explicit\n\n<span id="published"></span>'
    )
    tuning += "\nSee [gone](missing.md).\n"
    write_files(links, {"docs/model/setup.md": setup, SUB: tuning})
    named = [SUB, "docs/model/setup.md"]
    report = checker.run(
        links, "HEAD", checker.WORKTREE, "docs/model.md", named, "docs"
    )
    assert sorted(report.failures) == [
        "anchor #published is defined more than once in docs/model/tuning.md",
        "docs/model/setup.md line 3: link target ../../../x.md is outside the repository",
        "docs/model/setup.md line 3: link target docs/nowhere.md does not exist",
        f"{SUB} line {tuning.count(chr(10))}: link target docs/model/missing.md does not exist",
    ]
    assert report.notes == [new_note("docs/model/setup.md")]


def test_link_target_resolves_like_myst() -> None:
    resolve = checker.link_target
    page = "docs/cookbook/qwen3_tts/tuning.md"
    assert resolve(page, "#a", "docs") == (page, "a")
    assert resolve(page, "reference.md#b", "docs") == (
        "docs/cookbook/qwen3_tts/reference.md",
        "b",
    )
    assert resolve(page, "./x/../reference.md", "docs") == (
        "docs/cookbook/qwen3_tts/reference.md",
        "",
    )
    assert resolve(page, "../fishaudio_drama3/tuning.md#c", "docs") == (
        "docs/cookbook/fishaudio_drama3/tuning.md",
        "c",
    )
    assert resolve(page, "/basic_usage/tts.md#d", "docs") == (
        "docs/basic_usage/tts.md",
        "d",
    )
    assert resolve(page, "my%20page.md#caf%C3%A9", "docs") == (
        "docs/cookbook/qwen3_tts/my page.md",
        "café",
    )
    assert resolve(page, "../../../../x.md", "docs") == ("../x.md", "")
    assert resolve(page, "Tuning.md", "docs") == (
        "docs/cookbook/qwen3_tts/Tuning.md",
        "",
    )
    for url in ("https://example.com/x.md#a", "mailto:a@b.c", "//cdn/x.md"):
        assert resolve(page, url, "docs") is None


def reference_target(root: str, source: str, link: str) -> tuple[str, str] | None:
    """Resolve a link segment by segment, independently of the checker."""
    path, _, fragment = link.partition("#")
    if not path:
        return source, fragment
    parts = root.split("/") if path.startswith("/") else source.split("/")[:-1]
    for segment in path.split("/"):
        if segment == "..":
            if not parts:
                return None
            parts.pop()
        elif segment not in ("", "."):
            parts.append(segment)
    return "/".join(parts), fragment


def random_link(rng: random.Random, root: str, source: str, target: str) -> str:
    """Spell a link from source to target with random ./, ../ and detour parts."""
    if source == target and rng.random() < 0.3:
        return ""
    if rng.random() < 0.2:
        return "/" + target[len(root) + 1 :]
    here, there = source.split("/")[:-1], target.split("/")
    common = 0
    while common < min(len(here), len(there) - 1) and here[common] == there[common]:
        common += 1
    parts = [".."] * (len(here) - common) + there[common:]
    if rng.random() < 0.4:
        parts.insert(rng.randrange(len(parts)), ".")
    if rng.random() < 0.4:
        index = rng.randrange(len(parts))
        parts[index:index] = [rng.choice(["a", "b", "c", "x"]), ".."]
    return "/".join(parts)


SECTIONS = ["Alpha", "Beta", "Gamma"]


def random_docs(
    seed: int,
) -> tuple[str, dict[str, str], list[tuple[str, int, str, bool]]]:
    """Build a docs tree with repeated file names and random links between its pages."""
    rng = random.Random(seed)
    root = f"docs{seed}"
    docs = [
        "/".join(filter(None, [root, folder, name]))
        for folder in ["", "a", "b", "a/c", "b/c"]
        for name in rng.sample(["tuning.md", "index.md", "page.md"], rng.randint(1, 2))
    ]
    files, links = {}, []
    for source in docs:
        lines = ["# Title", ""] + [
            line for title in SECTIONS for line in (f"## {title}", "")
        ]
        for _ in range(rng.randint(2, 5)):
            target, section = rng.choice(docs), rng.choice(SECTIONS)
            link = random_link(rng, root, source, target) + f"#{section.lower()}"
            fenced = rng.random() < 0.15
            lines += ["```md"] if fenced else []
            lines.append(f"[{section}]({link})")
            links.append((source, len(lines), link, fenced))
            lines += ["```", ""] if fenced else [""]
        files[source] = "\n".join(lines)
    return root, files, links


def test_property_links_resolve_like_a_segment_by_segment_resolver() -> None:
    for seed in range(300):
        root, _, links = random_docs(seed)
        for source, _, link, _ in links:
            expected = reference_target(root, source, link)
            assert checker.link_target(source, link, root) == expected, (seed, link)


NEW_SCENARIOS = {
    "new page and unchanged subpage": (
        {"docs/new.md": NEW},
        ["docs/new.md", SUB],
        [],
        [],
        [new_note("docs/new.md")],
    ),
    "new page and changed subpage command": (
        {"docs/new.md": NEW, SUB: TUNING.replace("8000", "9000")},
        ["docs/new.md", SUB],
        ["fenced block changed (bash): serve --port 8000"],
        [],
        [new_note("docs/new.md")],
    ),
    "new page in path order first and changed subpage command": (
        {"docs/a.md": NEW, SUB: TUNING.replace("8000", "9000")},
        ["docs/a.md", SUB],
        ["fenced block changed (bash): serve --port 8000"],
        [],
        [new_note("docs/a.md")],
    ),
    "new page and changed subpage row": (
        {"docs/new.md": NEW, SUB: TUNING.replace("`30`", "`20`")},
        ["docs/new.md", SUB],
        ["table row changed for `top_k` (default: `30` -> `20`)"],
        [],
        [new_note("docs/new.md")],
    ),
    "new page and lost linked subpage anchor": (
        {"docs/new.md": NEW, SUB: TUNING.replace("## Form 3", "## Form three")},
        ["docs/new.md", SUB],
        [lost("form-3", "docs/other.md")],
        [],
        [new_note("docs/new.md")],
    ),
    "new page and broken subpage link": (
        {"docs/new.md": NEW, SUB: TUNING + "\nSee [gone](gone.md).\n"},
        ["docs/new.md", SUB],
        [
            f"{SUB} line {TUNING.count(chr(10)) + 2}: link target docs/model/gone.md does not exist"
        ],
        [],
        [new_note("docs/new.md")],
    ),
    "existing page and new subpage": (
        {
            "docs/model.md": MODEL.split("```")[0],
            "docs/model/setup.md": "# Setup\n\n```bash\nhf download demo/model\n```\n",
        },
        ["docs/model.md", "docs/model/setup.md"],
        [],
        [],
        [new_note("docs/model/setup.md")],
    ),
    "existing page and changed subpage": (
        {SUB: TUNING.replace("8000", "9000")},
        ["docs/model.md", SUB],
        ["fenced block changed (bash): serve --port 8000"],
        [],
        [],
    ),
    "existing and new subpages": (
        {
            "docs/new.md": NEW,
            "docs/model.md": MODEL.split("```")[0],
            "docs/model/setup.md": "# Setup\n\n```bash\nhf download demo/model\n```\n",
            SUB: TUNING.replace("8000", "9000"),
        },
        [
            "docs/new.md",
            "docs/model.md",
            SUB,
            "docs/model/reference.md",
            "docs/model/setup.md",
        ],
        ["fenced block changed (bash): serve --port 8000"],
        [],
        [new_note("docs/model/setup.md"), new_note("docs/new.md")],
    ),
    "every page new": (
        {"docs/new.md": NEW, "docs/new/sub.md": "# Sub\n\n[x](#nowhere)\n"},
        ["docs/new.md", "docs/new/sub.md"],
        ["docs/new/sub.md line 3: link #nowhere has no target on the page"],
        [],
        [new_note("docs/new.md", False), new_note("docs/new/sub.md", False)],
    ),
    "existing subpage removed": (
        {"docs/model/reference.md": None},
        ["docs/model.md", "docs/model/reference.md"],
        ["docs/model/reference.md does not exist at WORKTREE"],
        ["fenced block removed (bash): curl localhost:8000/health"],
        [],
    ),
    "existing page removed after its block moved": (
        {
            "docs/model.md": None,
            SUB: TUNING + "\n```bash\nhf download demo/model\n```\n",
        },
        ["docs/model.md", SUB],
        ["docs/model.md does not exist at WORKTREE"],
        [],
        [],
    ),
    "commands moved from a subpage into a new page": (
        {
            "docs/new.md": NEW + "\n" + REFERENCE.split("\n", 2)[2],
            "docs/model/reference.md": "# Reference\n",
        },
        ["docs/new.md", "docs/model/reference.md"],
        [],
        [],
        [new_note("docs/new.md")],
    ),
    "blocks of two existing pages merged on a new page": (
        {
            "docs/new.md": NEW
            + "\n```bash\nhf download demo/model\nserve --port 8000\n```\n",
            "docs/model.md": MODEL.split("```")[0],
            SUB: TUNING.replace("```bash\nserve --port 8000\n```\n\n", ""),
        },
        ["docs/new.md", "docs/model.md", SUB],
        [],
        [
            "2 fenced blocks merged into one, across docs/model.md, docs/model/tuning.md,"
            " every line kept in order on each page (bash): hf download demo/model"
        ],
        [new_note("docs/new.md")],
    ),
}


@pytest.mark.parametrize("name", NEW_SCENARIOS)
def test_named_pages_are_compared_whichever_page_is_new(links: Path, name: str) -> None:
    files, named, failures, warnings, notes = NEW_SCENARIOS[name]
    write_files(links, files)
    report = checker.run(links, "HEAD", checker.WORKTREE, named[0], named[1:], "docs")
    assert_messages(report.failures, failures)
    assert_messages(report.warnings, warnings)
    assert report.notes == notes


def test_a_changed_port_on_an_existing_subpage_of_a_new_page_exits_1(
    links: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_files(links, {"docs/new.md": NEW, SUB: TUNING.replace("8000", "9000")})
    argv = ["HEAD", "WORKTREE", "docs/new.md", SUB, "--repo", str(links)]
    assert checker.main(argv) == 1
    assert (
        "FAIL: fenced block changed (bash): serve --port 8000"
        in capsys.readouterr().out
    )


def test_results_do_not_depend_on_the_order_pages_are_named(links: Path) -> None:
    files, named, *_ = NEW_SCENARIOS["existing and new subpages"]
    write_files(links, {**files, "docs/model/reference.md": "# Reference\n"})
    results = set()
    orders = [
        named,
        named[::-1],
        *(random.Random(seed).sample(named, len(named)) for seed in range(3)),
    ]
    for order in orders:
        report = checker.run(
            links, "HEAD", checker.WORKTREE, order[0], order[1:], "docs"
        )
        results.add(
            (tuple(report.failures), tuple(report.warnings), tuple(report.notes))
        )
    assert len(results) == 1
    failures, warnings, _ = results.pop()
    assert len(failures) == 1 and warnings == (
        "fenced block removed (bash): curl localhost:8000/health",
    )


def test_every_spelling_of_a_subpage_path_is_compared(links: Path) -> None:
    write_files(links, {SUB: TUNING.replace("## Published", "## Renamed")})
    for spelling in (
        "docs\\model\\tuning.md",
        ".\\docs\\model\\tuning.md",
        "./docs/model/../model//tuning.md",
    ):
        report = checker.run(
            links, "HEAD", checker.WORKTREE, "docs/model.md", [spelling], "docs"
        )
        assert report.failures == [lost("published", "docs/other.md")], spelling
    # Naming a page twice compares it once.
    report = checker.run(
        links, "HEAD", checker.WORKTREE, SUB, [SUB, "./" + SUB], "docs"
    )
    assert report.failures == [lost("published", "docs/other.md")]
    assert report.notes == []
    for head in (checker.WORKTREE, "HEAD"):
        report = checker.run(
            links, "HEAD", head, "docs/model.md", ["docs/model/Tuning.md"], "docs"
        )
        assert report.failures == [f"docs/model/Tuning.md does not exist at {head}"]


def test_an_invalid_revision_with_subpages_exits_2(
    links: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for revisions in (["missing-base", "HEAD"], ["HEAD", "missing-head"]):
        argv = [*revisions, "docs/new.md", SUB, "docs/model.md", "--repo", str(links)]
        assert checker.main(argv) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "nothing was compared" in captured.err


def test_git_calls_do_not_grow_with_the_number_of_documents(
    links: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    real = subprocess.run

    def counting(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(args)
        return real(args, **kwargs)

    monkeypatch.setattr(checker.subprocess, "run", counting)
    named = [
        SUB,
        "docs/model/reference.md",
        "docs/qwen/tuning.md",
        "docs/drama/tuning.md",
    ]
    report = checker.run(links, "HEAD", "HEAD", "docs/model.md", named, "docs")
    assert report.failures == []
    # Two revisions, one listing and one batch read for each revision.
    assert len(calls) == 5, calls
    calls.clear()
    checker.run(links, "HEAD", checker.WORKTREE, "docs/model.md", named, "docs")
    assert len(calls) == 2, calls


@pytest.fixture(scope="module")
def random_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("random") / "repo"
    for seed in range(4):
        write_files(root, random_docs(seed)[1])
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "core.autocrlf", "false")
    commit_all(root, "base")
    return root


@pytest.mark.parametrize("seed", range(4))
def test_property_breaking_one_anchor_fails_exactly_the_links_to_it(
    random_repo: Path, seed: int
) -> None:
    root, files, links = random_docs(seed)
    docs = sorted(files)
    report = checker.run(random_repo, "HEAD", checker.WORKTREE, docs[0], docs[1:], root)
    assert report.failures == [] and report.warnings == []
    rng = random.Random(seed)
    page, section = rng.choice(docs), rng.choice(SECTIONS)
    anchor = section.lower()
    resolved = [
        (source, number, link)
        for source, number, link, fenced in links
        if not fenced and reference_target(root, source, link) == (page, anchor)
    ]
    users = sorted({source for source, _, _ in resolved} - {page})
    write_files(random_repo, {page: files[page].replace(f"## {section}", "## Renamed")})
    shuffled = rng.sample(docs, len(docs))
    outcomes = []
    try:
        for named in ([page], docs, shuffled):
            report = checker.run(
                random_repo, "HEAD", checker.WORKTREE, named[0], named[1:], root
            )
            expected = [
                f"{source} line {number}: "
                + (
                    f"link #{anchor} has no target on the page"
                    if link.startswith("#")
                    else f"{page} has no anchor #{anchor}"
                )
                for source, number, link in resolved
                if source in named
            ]
            if users:
                expected.append(
                    f"{page}: anchor #{anchor} removed but linked from {', '.join(users)}"
                )
            elif resolved:
                expected.append(
                    f"{page}: anchor #{anchor} removed but the page still links to it"
                )
            assert sorted(report.failures) == sorted(expected), named
            assert len(report.warnings) == (0 if resolved else 1)
            outcomes.append((report.failures, report.warnings, report.notes))
        assert outcomes[1] == outcomes[2]
    finally:
        write_files(random_repo, {page: files[page]})


def test_a_broken_link_into_a_named_page_is_reported_once(links: Path) -> None:
    setup = "# Setup\n\n[a](tuning.md#never-there)\n"
    other = LINKS["docs/other.md"] + "\n[n](model/tuning.md#never-there)\n"
    write_files(links, {"docs/model/setup.md": setup, "docs/other.md": other})
    named = ["docs/model/setup.md", SUB]
    report = checker.run(links, "HEAD", checker.WORKTREE, named[0], named[1:], "docs")
    # The named page's own link check reports its link; the incoming link
    # check reports only the documents that are not named.
    assert report.failures == [
        f"{SUB}: inbound link to #never-there from docs/other.md has no target",
        f"docs/model/setup.md line 3: {SUB} has no anchor #never-there",
    ]


# Round 2b fenced blocks

MOVED_WARNING = (
    "fenced block moved and a new block of the same language took its place {};"
    " confirm the new block is not a replacement"
)


def test_a_new_block_where_a_moved_block_stood_is_a_warning() -> None:
    # The replaced copy's text survives on a new subpage, so the change reads as
    # a move plus a new command or as a replacement; a reviewer decides.
    base = [bash_page("p.md", FETCH, SERVE, SERVE, HEALTH)]
    head = [bash_page("p.md", FETCH, READY, SERVE, HEALTH), bash_page("p/q.md", SERVE)]
    report = fences_report(base, head)
    assert report.failures == [] and report.notes == []
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith(MOVED_WARNING.format(SERVE_LABEL))
    assert f"+{READY}" in report.warnings[0]
    # The same holds for a block that appears once, moved on the page or to a
    # subpage, also when it gained a blank line or was split on the way.
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    for head in (
        [bash_page("p.md", FETCH, READY, HEALTH), bash_page("p/q.md", SERVE)],
        [bash_page("p.md", SERVE, FETCH, READY, HEALTH)],
        [bash_page("p.md", FETCH, READY, HEALTH), bash_page("p/q.md", f"\n{SERVE}")],
        [bash_page("p.md", FETCH, READY, HEALTH), bash_page("p/q.md", *SERVE_HALVES)],
    ):
        report = fences_report(base, head)
        assert report.failures == [], head
        assert not any(note.startswith("fenced block added") for note in report.notes)
        moved = [w for w in report.warnings if w.startswith("fenced block moved")]
        assert len(moved) == 1 and f"+{READY}" in moved[0], report.warnings


@pytest.mark.parametrize("info", ["sh", "BASH", "{code-block} bash", "console"])
def test_a_command_replaced_under_another_tag_for_the_same_language_fails(
    info: str,
) -> None:
    """A command replaced where it stood by a block tagged sh, BASH, a code-block directive or console used to pass as a removal plus an addition."""
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    retagged = checker.Page(
        "p.md", fences=[("bash", FETCH), (info, READY), ("bash", HEALTH)]
    )
    report = fences_report(base, [retagged])
    assert len(report.failures) == 1, report
    assert report.failures[0].startswith(
        f"fenced block replaced in place {SERVE_LABEL}"
    )
    # Moved to a subpage instead, the original still explains the new block.
    report = fences_report(base, [retagged, bash_page("p/sub.md", SERVE)])
    assert report.failures == [], report
    moved = [w for w in report.warnings if w.startswith("fenced block moved")]
    assert len(moved) == 1 and f"+{READY}" in moved[0], report


def test_a_block_of_another_language_in_a_commands_place_is_not_a_replacement() -> None:
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    other = checker.Page(
        "p.md", fences=[("bash", FETCH), ("python", "import x"), ("bash", HEALTH)]
    )
    report = fences_report(base, [other])
    assert report.failures == [], report
    assert report.warnings == [f"fenced block removed {SERVE_LABEL}"]
    assert report.notes == ["fenced block added: import x"]


def test_an_edited_copy_left_where_a_moved_command_stood_fails() -> None:
    """A launch command moved to a subpage while a copy with another port stayed in its place used to be only a warning."""
    edited = SERVE.replace("8000", "9000")
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    head = [bash_page("p.md", FETCH, edited, HEALTH), bash_page("p/sub.md", SERVE)]
    report = fences_report(base, head)
    assert report.warnings == [], report
    assert len(report.failures) == 1, report
    assert report.failures[0].startswith(
        f"fenced block moved and an edited copy took its place {SERVE_LABEL}"
    )
    assert "-  --port 8000\n      +  --port 9000" in report.failures[0]


def test_an_edited_copy_fails_whichever_moved_block_comes_first() -> None:
    """With a health check and a launch command moved together and an edited launch command in their place, the check passed when the health check came first."""
    edited = SERVE.replace("8000", "9000")
    for moved in ((HEALTH, SERVE), (SERVE, HEALTH)):
        base = [bash_page("p.md", FETCH, *moved, MODELS)]
        head = [bash_page("p.md", FETCH, edited, MODELS), bash_page("p/sub.md", *moved)]
        report = fences_report(base, head)
        assert len(report.failures) == 1, (moved, report)
        assert report.failures[0].startswith(
            f"fenced block moved and an edited copy took its place {SERVE_LABEL}"
        )


def test_each_moved_block_explains_at_most_one_new_block() -> None:
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    head = [
        bash_page("p.md", FETCH, READY, "ls", HEALTH),
        bash_page("p/q.md", SERVE),
    ]
    report = fences_report(base, head)
    assert report.failures == []
    assert len(report.warnings) == 1
    assert report.warnings[0].startswith(MOVED_WARNING.format(SERVE_LABEL))
    assert len(report.notes) == 1 and report.notes[0].startswith("fenced block added")


def test_a_move_beside_new_blocks_elsewhere_stays_quiet_or_a_note() -> None:
    base = [bash_page("p.md", FETCH, SERVE, HEALTH)]
    # A pure move leaves no new block behind.
    head = [bash_page("p.md", FETCH, HEALTH), bash_page("p/q.md", SERVE)]
    assert quiet(fences_report(base, head))
    # A new block of another language, or one in another gap, is only added.
    json_page = checker.Page(
        "p.md", fences=[("bash", FETCH), ("json", "{}"), ("bash", HEALTH)]
    )
    for head in (
        [json_page, bash_page("p/q.md", SERVE)],
        [bash_page("p.md", FETCH, HEALTH, READY), bash_page("p/q.md", SERVE)],
    ):
        report = fences_report(base, head)
        assert report.failures == [] and report.warnings == [], head
        assert len(report.notes) == 1 and report.notes[0].startswith(
            "fenced block added"
        )


def test_a_block_split_where_it_stood_beside_a_new_block_is_not_moved() -> None:
    base = bash_page("p.md", FETCH, SERVE, HEALTH)
    head = bash_page("p.md", FETCH, *SERVE_HALVES, READY, HEALTH)
    report = fences_report([base], [head])
    assert report.failures == []
    assert report.warnings == [
        f"fenced block split into 2 blocks, every line kept in order {SERVE_LABEL}"
    ]
    assert report.notes == [f"fenced block added: {READY}"]


def test_a_blank_line_after_a_continued_line_is_a_change() -> None:
    assert checker.command_lines("a \\\n\nb") == ["a \\", "", "b"]
    assert checker.command_lines("a \\\n  \n\nb") == ["a \\", "", "b"]
    assert checker.command_lines("a \\\nb\n\n") == ["a \\", "b"]
    assert checker.command_lines("a\n\nb\n  ") == ["a", "b"]
    broken = SERVE.replace("\\\n", "\\\n\n", 1)
    report = fences_report([bash_page("p.md", SERVE)], [bash_page("p.md", broken)])
    assert report.warnings == [] and report.notes == []
    assert len(report.failures) == 1
    assert report.failures[0].startswith(f"fenced block changed {SERVE_LABEL}")
    # Blank lines elsewhere, or after the last line, are still layout.
    for spaced in (f"\n{SERVE}", f"{SERVE}\n\n", "hf download x\n\nsgl-omni serve"):
        original = spaced.strip("\n").replace("\n\n", "\n")
        report = fences_report(
            [bash_page("p.md", original)], [bash_page("p.md", spaced)]
        )
        assert report.failures == [] and report.warnings == [], spaced
        assert len(report.notes) == 1 and "only in blank lines" in report.notes[0]


def test_tiling_stays_fast_on_identical_blocks_over_many_pages() -> None:
    for page_count, per_page in ((3, 20), (6, 8)):
        count = page_count * per_page
        pages = [f"p{index % page_count}.md" for index in range(count)]
        pieces = [["echo ok"]] * count
        started = time.perf_counter()
        assert (
            checker.tiling(["echo ok"] * (count - 2) + ["done"], pieces, pages) is None
        )
        assert len(checker.tiling(["echo ok"] * count, pieces, pages) or []) == count
        assert time.perf_counter() - started < 2, (page_count, per_page)


def reference_tiling(
    target: list[str], pieces: list[list[str]], pages: list[str]
) -> bool:
    """Try every ordered choice of two or more pieces, keeping page order on each page."""
    for count in range(2, len(pieces) + 1):
        for chosen in itertools.permutations(range(len(pieces)), count):
            ordered = all(
                chosen[p] < chosen[q]
                for p, q in itertools.combinations(range(count), 2)
                if pages[chosen[p]] == pages[chosen[q]]
            )
            joined = [line for index in chosen for line in pieces[index]]
            if ordered and joined == target:
                return True
    return False


def test_property_tiling_agrees_with_an_exhaustive_search() -> None:
    rng = random.Random(3)
    for _ in range(300):
        pieces = [
            [rng.choice("ab") for _ in range(rng.randrange(1, 3))]
            for _ in range(rng.randrange(2, 6))
        ]
        pages = [rng.choice(["p.md", "q.md", "r.md"]) for _ in pieces]
        target = [rng.choice("ab") for _ in range(rng.randrange(2, 6))]
        found = checker.tiling(target, pieces, pages)
        assert (found is not None) == reference_tiling(target, pieces, pages), (
            target,
            pieces,
            pages,
        )
        if found is not None:
            assert len(found) >= 2 and len(set(found)) == len(found)
            assert [line for index in found for line in pieces[index]] == target
            for a, b in itertools.combinations(range(len(found)), 2):
                if pages[found[a]] == pages[found[b]]:
                    assert found[a] < found[b]


# Round 2b page parsing and anchors


def committed_docs(tmp_path: Path, files: dict[str, str]) -> Path:
    """Commit files to a new repository; the test then changes the working tree."""
    root = tmp_path / "docs-repo"
    write_files(root, files)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "core.autocrlf", "false")
    commit_all(root, "base")
    return root


def check_worktree(root: Path, *pages: str) -> checker.Report:
    return checker.run(
        root, "HEAD", checker.WORKTREE, pages[0], list(pages[1:]), "docs"
    )


LABELLED = (
    "# Guide\n\n(configuration)=\n\n### Configuration\n\n"
    "(first)=\n(second)=\n\n## Second\n\nText.\n"
)


def test_a_label_above_a_heading_of_its_slug_is_one_anchor() -> None:
    page = checker.parse_page("p.md", LABELLED)
    assert page.anchors == ["guide", "configuration", "first", "second"]
    assert page.labels == ["configuration", "first", "second"]
    report = checker.Report()
    checker.check_duplicate_anchors(page, report)
    assert report.failures == []


@pytest.mark.parametrize(
    "source",
    [
        '<span id="configuration"></span>\n\n## Configuration\n',
        "(configuration)=\n<span></span>\n## Configuration\n",
        "(configuration)=\n% a comment\n## Configuration\n",
        "(configuration)=\n(configuration)=\n## Other\n",
        "(configuration)=\n\nText.\n\n## Configuration\n",
    ],
)
def test_an_id_defined_twice_still_fails(source: str) -> None:
    # Sphinx renders each of these ids twice: the label does not join the heading.
    report = checker.Report()
    checker.check_duplicate_anchors(checker.parse_page("p.md", source), report)
    assert report.failures == [
        "anchor #configuration is defined more than once in p.md"
    ]


@pytest.mark.parametrize(
    "title, section",
    [
        ("pip / uv", "pip-uv"),
        ("Use `--enable-realtime`", "use-enable-realtime"),
        ("Café & Ünïcode 1.2", "cafe-unicode-1-2"),
        ("中文 标题", ""),
        ("1.2 Release notes", "release-notes"),
        ("[Link](x.md) and *emphasis*", "link-and-emphasis"),
        ("A_b.C  d", "a-b-c-d"),
    ],
)
def test_section_ids_match_docutils(title: str, section: str) -> None:
    # Each value is what docutils.nodes.make_id returns for the rendered title.
    assert checker.section_id(title) == section


def test_links_reach_the_docutils_section_id_of_a_heading(tmp_path: Path) -> None:
    page = checker.parse_page("p.md", "[a](#pip-uv) [b](#pip--uv)\n\n## pip / uv\n")
    assert page.anchors == ["pip--uv"] and page.aliases == ["pip-uv"]
    report = checker.Report()
    checker.check_links(page, None, "docs", report)
    assert report.failures == []
    # Only the myst anchors and explicit ids must be unique.
    page = checker.parse_page("p.md", "## pip / uv\n\n## pip / uv\n")
    checker.check_duplicate_anchors(page, report)
    assert report.failures == []
    root = committed_docs(
        tmp_path,
        {
            "docs/page.md": "# Page\n\n## pip uv\n",
            "docs/other.md": "[x](page.md#pip-uv)\n",
        },
    )
    write_files(root, {"docs/page.md": "# Page\n\n## pip / uv\n"})
    report = check_worktree(root, "docs/page.md")
    # The old anchor is the new heading's section id, so nothing was lost.
    assert report.failures == [] and report.warnings == []
    write_files(root, {"docs/page.md": "# Page\n\n## Use `--enable-realtime`\n"})
    report = check_worktree(root, "docs/page.md")
    assert report.failures == [
        "docs/page.md: anchor #pip-uv removed but linked from docs/other.md"
    ]


def test_ref_roles_are_collected_outside_code_fences() -> None:
    page = checker.parse_page(
        "p.md",
        "See {ref}`the setup <setup-label>` and {ref}`plain-label`.\n\n"
        "```bash\necho {ref}`fenced-label`\n```\n\n"
        "```{note}\nAlso {ref}`noted-label`.\n```\n",
    )
    assert page.refs == [(1, "setup-label"), (1, "plain-label"), (8, "noted-label")]


def test_a_removed_label_that_ref_roles_use_fails(tmp_path: Path) -> None:
    guide = "# Guide\n\n(realtime-label)=\n\n## Realtime\n\nText.\n"
    root = committed_docs(
        tmp_path,
        {
            "docs/guide.md": guide,
            "docs/user.md": "See {ref}`realtime <realtime-label>`.\n",
            "docs/plain.md": "See {ref}`realtime-label`.\n",
        },
    )
    write_files(
        root, {"docs/guide.md": guide.replace("(realtime-label)=", "(renamed)=")}
    )
    report = check_worktree(root, "docs/guide.md")
    assert report.failures == [
        "docs/guide.md: label realtime-label removed but {ref} roles in "
        "docs/plain.md, docs/user.md still use it"
    ]
    # Labels are global, so a label that moved to another document still resolves.
    write_files(root, {"docs/elsewhere.md": "(realtime-label)=\n\n## Moved\n"})
    report = check_worktree(root, "docs/guide.md")
    assert report.failures == []
    assert report.warnings == [
        "docs/guide.md: anchor #realtime-label no longer defined "
        "(preserve it with <span id> if it was published)"
    ]


def test_a_label_removed_above_its_own_heading_fails_when_ref_roles_use_it(
    tmp_path: Path,
) -> None:
    guide = "# Guide\n\n(services)=\n\n## Services\n\nSee {ref}`services`.\n"
    root = committed_docs(tmp_path, {"docs/guide.md": guide})
    write_files(root, {"docs/guide.md": guide.replace("(services)=\n\n", "")})
    report = check_worktree(root, "docs/guide.md")
    # The heading still gives the page the anchor, but a {ref} needs the label.
    assert report.failures == [
        "docs/guide.md: label services removed but {ref} roles in "
        "docs/guide.md still use it"
    ]
    assert report.warnings == []


def test_a_prose_line_like_a_reference_definition_is_not_a_link() -> None:
    page = checker.parse_page(
        "p.md",
        "[Experimental]: this API may change.\n\n"
        "[r]: a.md#plain\n[t]: a.md#titled \"Title\"\n[u]: <a b.md#angle> 'T'\n",
    )
    assert page.links == [(3, "a.md#plain"), (4, "a.md#titled"), (5, "a b.md#angle")]


def test_a_mixed_case_label_that_moved_is_not_lost(tmp_path: Path) -> None:
    guide = "# Guide\n\n(Tuning-Knobs)=\n\n## Knobs\n"
    root = committed_docs(
        tmp_path,
        {"docs/guide.md": guide, "docs/user.md": "See {ref}`Tuning-Knobs`.\n"},
    )
    write_files(
        root,
        {
            "docs/guide.md": "# Guide\n\n## Knobs\n",
            "docs/elsewhere.md": "(Tuning-Knobs)=\n\n## Moved\n",
        },
    )
    report = check_worktree(root, "docs/guide.md")
    assert report.failures == []
    assert len(report.warnings) == 1


def test_content_after_a_nested_fence_stays_in_the_outer_directive() -> None:
    page = checker.parse_page(
        "p.md",
        "# Page\n\n````{tip}\n```bash\necho hi\n```\n## Not a heading\n"
        "[after](a.md#after)\n````\n\n## Real\n",
    )
    assert page.anchors == ["page", "real"]
    assert page.links == [(8, "a.md#after")]
    # The tip holds prose; the code block inside it is the only block.
    assert page.fences == [("bash", "echo hi")]


DIRECTIVES = """# P

```{note}
Use the default port.
```

`````{tabs}
  ````{group-tab} pip
    ```bash
    pip install sglang-omni
    ```
  ````
````{group-tab} uv
| Parameter | Default |
|---|---|
| port | 8000 |
````
`````

- Step:

  ````{tip}
    ```python
    import sglang_omni
      print(sglang_omni)
    ```
  ````

```{note}
```bash
sgl-omni serve --port 8000
```
"""


def test_a_markdown_directive_is_prose_and_its_blocks_and_tables_are_compared() -> None:
    """A wording edit inside a note failed as a changed block, and a command inside a tip was compared only as part of the whole tip."""
    page = checker.parse_page("p.md", DIRECTIVES)
    # The last note is closed by its inner block's closing fence, as CommonMark
    # reads a fence body raw, and the inner block ends with it.
    assert page.fences == [
        ("bash", "pip install sglang-omni"),
        ("python", "import sglang_omni\n  print(sglang_omni)"),
        ("bash", "sgl-omni serve --port 8000"),
    ]
    assert list(page.rows) == ["port"]
    reworded = DIRECTIVES.replace("Use the default port.", "Use port 8000.")
    assert quiet(fences_report([page], [checker.parse_page("p.md", reworded)]))
    for old, new, failure in (
        ("install sglang-omni\n", "install sglang-omni==0.1\n", "fenced block changed"),
        ("| port | 8000 |", "| port | 9000 |", "table row changed for port"),
    ):
        head = checker.parse_page("p.md", DIRECTIVES.replace(old, new))
        report = fences_report([page], [head])
        checker.compare_rows(page, [head], report)
        assert len(report.failures) == 1 and report.failures[0].startswith(failure)


def test_a_bare_fence_closes_the_directive_it_matches_inside_tabs() -> None:
    page = checker.parse_page(
        "p.md",
        "# P\n\n`````{tabs}\n````{tab} A\n```bash\nx\n````\n````\n"
        "[l](missing.md)\n````\n`````\n",
    )
    # As Sphinx builds it: the tab ends at its own closing fence, and the
    # bare fence after it opens a code block, so the link is code.
    assert page.fences == [("bash", "x"), ("", "[l](missing.md)")]
    assert page.links == []


def test_a_line_opening_with_an_inline_code_span_is_not_a_fence() -> None:
    """A line starting with a three-backtick code span opened a fence that hid the headings, tables and blocks after it."""
    source = (
        "# P\n\n```foo``` starts this paragraph.\n\n## Options\n\nSome prose.\n\n"
        "| Parameter | Default |\n|---|---|\n| mode | 1 |\n\n~~~ `x`\nbody\n~~~\n"
    )
    page = checker.parse_page("p.md", source)
    assert page.anchors == ["p", "options"]
    assert list(page.rows) == ["mode"]
    # A tilde fence may hold backticks in its info string.
    assert page.fences == [("`x`", "body")]
    reworded = checker.parse_page("p.md", source.replace("Some prose.", "New prose."))
    assert quiet(fences_report([page], [reworded]))


LINK_FORMS = """# Page

[titled](a.md#titled "Title") [single](a.md#single 'Title') [angle](<a b.md#angle>)
[ref][r] and a footnote[^f].

[r]: a.md#definition
[^f]: Not a link definition.

<a href="a.html#html">html</a>

```{note}
[in note](a.md#note)
```

````{tabs}
```{tab} First
[in tab](a.md#tab)
```
```{code-tab} py
[in code tab](a.md#code-tab)
```
````

````{warning}
```bash
[in bash](a.md#bash)
```
[after bash](a.md#after-bash)
````

```{code-block} md
[in code-block](a.md#code-block)
```

```{toctree}
a
```
"""


def test_every_link_form_is_collected_and_code_is_not() -> None:
    page = checker.parse_page("p.md", LINK_FORMS)
    assert page.links == [
        (3, "a.md#titled"),
        (3, "a.md#single"),
        (3, "a b.md#angle"),
        (6, "a.md#definition"),
        (9, "a.html#html"),
        (12, "a.md#note"),
        (17, "a.md#tab"),
        (28, "a.md#after-bash"),
    ]


def test_a_lost_anchor_linked_by_a_titled_link_fails(tmp_path: Path) -> None:
    page = "# Page\n\n## Server\n"
    linked = {
        "docs/titled.md": '[s](page.md#server "Server")\n',
        "docs/defined.md": "[s][srv]\n\n[srv]: page.md#server\n",
        "docs/html.md": '<a href="page.html#server">s</a>\n',
        "docs/note.md": "```{note}\n[s](page.md#server)\n```\n",
    }
    root = committed_docs(tmp_path, {"docs/page.md": page, **linked})
    write_files(root, {"docs/page.md": "# Page\n\n## Renamed\n"})
    report = check_worktree(root, "docs/page.md")
    assert report.failures == [
        "docs/page.md: anchor #server removed but linked from "
        + ", ".join(sorted(linked))
    ]


INDENTED = (
    "- **verbose_json**, the OpenAI shape:\n\n"
    '  ```json\n  {\n    "task": "transcribe",\n    "text": "..."\n  }\n  ```\n'
)


def test_a_fence_indented_in_a_list_item_compares_without_its_indentation() -> None:
    base = checker.parse_page("p.md", INDENTED)
    assert base.fences == [("json", '{\n  "task": "transcribe",\n  "text": "..."\n}')]
    dedented = INDENTED.replace("\n  ", "\n").replace(
        "- **verbose_json**", "**verbose_json**"
    )
    report = checker.Report()
    checker.compare_fences([base], [checker.parse_page("p.md", dedented)], report)
    assert report.failures == [] and report.warnings == [] and report.notes == []


def test_a_byte_order_mark_does_not_hide_the_first_heading(tmp_path: Path) -> None:
    assert checker.parse_page("p.md", "\ufeff# Title\n").anchors == ["title"]
    root = committed_docs(
        tmp_path,
        {"docs/page.md": "# Title\n", "docs/other.md": "[t](page.md#title)\n"},
    )
    (root / "docs" / "page.md").write_bytes("\ufeff# Title\n".encode("utf-8"))
    report = check_worktree(root, "docs/page.md")
    assert report.failures == [] and report.warnings == []


def test_a_heading_link_with_bracketed_words_keeps_only_its_text() -> None:
    title = "[2026-05-11 — PR #428: [Feat][Higgs-TTS] Add TTS](https://github.com/a/b/pull/428)"
    # The ids Sphinx renders for this heading.
    assert checker.slugify(title) == "2026-05-11--pr-428-feathiggs-tts-add-tts"
    assert checker.section_id(title) == "pr-428-feat-higgs-tts-add-tts"


# Round 2b revisions and exit status


def run_main(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    status = checker.main(argv)
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def assert_stopped(result: tuple[int, str, str], reason: str) -> None:
    """Exit 2, an ERROR line naming the reason, and no comparison output."""
    status, out, err = result
    assert status == 2, (out, err)
    assert out == ""
    assert err.startswith("ERROR: ") and reason in err, err
    assert err.rstrip().endswith("nothing was compared"), err


def test_a_listed_page_whose_object_git_cannot_read_stops_the_check(
    links: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    oid = git(links, "rev-parse", f"HEAD:{SUB}")
    loose = links / ".git" / "objects" / oid[:2] / oid[2:]
    os.chmod(loose, 0o644)
    loose.unlink()
    write_files(links, {SUB: TUNING.replace("8000", "9000").replace("`30`", "`20`")})
    argv = ["HEAD", "WORKTREE", "docs/model.md", SUB, "--repo", str(links)]
    assert_stopped(run_main(argv, capsys), f"{SUB} is in HEAD but git cannot read")
    # A page the base does not list is still a new page.
    write_files(links, {"docs/new.md": NEW})
    report = checker.run(links, "HEAD", checker.WORKTREE, "docs/new.md", [], "docs")
    assert report.failures == [] and report.notes == [new_note("docs/new.md", False)]


def test_a_partial_clone_without_the_page_objects_stops_the_check(
    links: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    git(links, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "clone"
    git(
        tmp_path,
        "clone",
        "-q",
        "--filter=blob:none",
        "--no-checkout",
        links.as_uri(),
        str(clone),
    )
    monkeypatch.setenv("GIT_NO_LAZY_FETCH", "1")
    argv = ["HEAD", "HEAD", "docs/model.md", SUB, "--repo", str(clone)]
    # Newer git reports the object as missing; older git, such as 2.43, makes
    # the whole batch read fail. Either way nothing may be compared.
    assert_stopped(run_main(argv, capsys), "cannot read")


def test_a_docs_root_absent_at_the_head_stops_the_check(
    links: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for head in ("WORKTREE", "HEAD"):
        for root in ("nodocs", "docs/model.md", "Docs"):
            argv = [
                "HEAD",
                head,
                "docs/model.md",
                "--repo",
                str(links),
                "--docs-root",
                root,
            ]
            assert_stopped(
                run_main(argv, capsys),
                f"the docs root {root} is not a directory at {head}",
            )
        argv = [
            "HEAD",
            head,
            "docs/model.md",
            "--repo",
            str(links),
            "--docs-root",
            "./docs/",
        ]
        assert run_main(argv, capsys)[0] == 0


def test_a_named_directory_is_an_input_error(
    links: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for head in ("WORKTREE", "HEAD"):
        for named in (["docs/model.md", "docs/model"], ["docs/model"]):
            argv = ["HEAD", head, *named, "--repo", str(links)]
            assert_stopped(run_main(argv, capsys), "docs/model is a directory at HEAD")
    # A directory that only the working tree has is reported at the head.
    (links / "docs" / "fresh").mkdir()
    argv = ["HEAD", "WORKTREE", "docs/fresh", "--repo", str(links)]
    assert_stopped(run_main(argv, capsys), "docs/fresh is a directory at WORKTREE")


def test_git_missing_from_the_path_exits_2(
    links: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "")
    argv = ["HEAD", "WORKTREE", "docs/model.md", SUB, "--repo", str(links)]
    assert_stopped(run_main(argv, capsys), "cannot run git")


def test_an_unreadable_working_tree_file_exits_2(
    links: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    read_bytes = Path.read_bytes

    def refuse(path: Path) -> bytes:
        if path.name == "tuning.md":
            raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", refuse)
    argv = ["HEAD", "WORKTREE", "docs/model.md", SUB, "--repo", str(links)]
    assert_stopped(run_main(argv, capsys), "Permission denied")


def test_only_a_page_absent_at_the_base_costs_one_more_git_call(
    links: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_files(links, {"docs/new.md": NEW})
    commit_all(links, "new page")
    calls: list[list[str]] = []
    real = subprocess.run

    def counting(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(args)
        return real(args, **kwargs)

    monkeypatch.setattr(checker.subprocess, "run", counting)
    report = checker.run(links, "HEAD~1", "HEAD", "docs/model.md", [SUB], "docs")
    assert report.failures == [] and len(calls) == 5, calls
    calls.clear()
    report = checker.run(links, "HEAD~1", "HEAD", "docs/new.md", [SUB], "docs")
    assert report.notes == [new_note("docs/new.md").replace("at HEAD;", "at HEAD~1;")]
    # The base lists its files once to tell an absent page from an unreadable one.
    assert len(calls) == 6, calls
