# SPDX-License-Identifier: Apache-2.0
"""Exercise the Python comment and docstring backtick lint checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_comment_backticks import (
    REPO_ROOT,
    check_source,
    format_violation,
    is_in_scope,
    main,
)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("# Use `foo` here.\n", [(1, 7, "comment")]),
        ("# Double ``bar`` in comment.\n", [(1, 10, "comment")]),
        ("value = 1  # inline `baz`\n", [(1, 21, "comment")]),
        ('"""Module `doc`."""\n', [(1, 11, "docstring")]),
        (
            'class Example:\n    """Class ``doc``."""\n',
            [(2, 14, "docstring")],
        ),
        (
            'def example() -> None:\n    """Line one.\n    Line with `code`.\n    """\n',
            [(3, 15, "docstring")],
        ),
        (
            'async def example() -> None:\n    """Async ``doc``."""\n',
            [(2, 14, "docstring")],
        ),
        (
            'class Config:\n    field: int\n    """Attribute `doc`."""\n',
            [(3, 18, "docstring")],
        ),
        (
            'def example() -> None:\n    (\n        "first "\n        "second `part`"\n    )\n',
            [(4, 17, "docstring")],
        ),
        (
            '"""Doc `a`."""  # comment `b`\n',
            [(1, 8, "docstring"), (1, 27, "comment")],
        ),
        (
            "# Two `a` and `b` on one line.\n",
            [(1, 7, "comment")],
        ),
        (
            'message = "—"; """Unicode prefix `x`."""\n',
            [(1, 34, "docstring")],
        ),
    ],
)
def test_check_source_flags_backticks_in_comments_and_docstrings(
    source: str, expected: list[tuple[int, int, str]]
) -> None:
    violations = check_source(Path("sample.py"), source)

    assert [
        (violation.line_number, violation.column, violation.kind)
        for violation in violations
    ] == expected


@pytest.mark.parametrize(
    "source",
    [
        "# Plain comment mentioning conv2 without markup.\n",
        '"""Valid frame counts after the encoder stride-2 conv2."""\n',
        'pattern = r"`[^`]+`"\n',
        'markdown_line = "Use `pre-commit` # not a comment"\n',
        'def render(name: str) -> str:\n    return f"`{name}`"\n',
        'items = ["``double``", "`single`"]\n',
    ],
)
def test_check_source_ignores_clean_comments_docstrings_and_code_strings(
    source: str,
) -> None:
    assert check_source(Path("sample.py"), source) == []


@pytest.mark.parametrize(
    "relative_path, expected",
    [
        ("sglang_omni/example.py", True),
        ("tests/unit_test/example.py", True),
        ("benchmarks/example.py", True),
        ("examples/example.py", True),
        ("scripts/example.py", True),
        ("playground/example.py", True),
        ("sglang_omni/vendor/third_party.py", False),
        ("sglang_omni/readme.md", False),
        ("docs/conf.py", False),
        ("Voxt/replay/score.py", False),
    ],
)
def test_is_in_scope_matches_configured_roots_and_excludes_vendor(
    relative_path: str, expected: bool
) -> None:
    assert is_in_scope(REPO_ROOT / relative_path) is expected


def test_error_output_directs_reader_to_agents_md(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_file = tmp_path / "sample.py"
    sample_file.write_text("# Do not use `backticks`.\n", encoding="utf-8")

    violations = check_source(sample_file, sample_file.read_text(encoding="utf-8"))
    assert len(violations) == 1
    formatted = format_violation(violations[0])
    assert "AGENTS.md" in formatted
    assert ":1:14:" in formatted

    exit_code = main([str(REPO_ROOT / "scripts" / "check_comment_backticks.py")])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""


def test_cli_reports_agents_md_and_nonzero_exit_on_violation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample_file = tmp_path / "bad_comment.py"
    sample_file.write_text('"""Uses ``markdown``."""\n', encoding="utf-8")
    monkeypatch.setattr("scripts.check_comment_backticks.LINTED_ROOTS", (tmp_path,))

    exit_code = main([str(sample_file)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "AGENTS.md" in captured.err
    assert "bad_comment.py:1:9:" in captured.err


def test_cli_returns_parse_error_exit_code_on_invalid_python(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken_file = tmp_path / "broken.py"
    broken_file.write_text("def broken(:  # `bad`\n", encoding="utf-8")
    monkeypatch.setattr("scripts.check_comment_backticks.LINTED_ROOTS", (tmp_path,))

    exit_code = main([str(broken_file)])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "failed to parse" in captured.err
