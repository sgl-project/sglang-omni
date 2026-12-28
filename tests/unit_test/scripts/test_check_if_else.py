# SPDX-License-Identifier: Apache-2.0
"""Exercise the if-else lint checker and its AGENTS.md diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_if_else import (
    REPO_ROOT,
    check_source,
    fix_file,
    format_violation,
    is_in_scope,
    report_violations,
)


def test_check_source_flags_bare_if_and_allows_complete_chains() -> None:
    source = (
        "def run(flag: bool, second: bool) -> int:\n"
        "    if flag:\n"
        "        return 1\n"
        "    if second:\n"
        "        return 2\n"
        "    else:\n"
        "        return 0\n"
    )
    violations = check_source(Path("sample.py"), source)

    assert len(violations) == 1
    assert violations[0].lineno == 2


def test_format_and_summary_direct_reader_to_agents_md(
    capsys: pytest.CaptureFixture[str],
) -> None:
    violations = check_source(
        REPO_ROOT / "sglang_omni" / "sample.py",
        "if True:\n    pass\n",
    )

    assert len(violations) == 1
    assert "AGENTS.md" in format_violation(violations[0])
    exit_code = report_violations(violations)
    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "AGENTS.md" in stderr
    assert "sglang_omni/sample.py:1:0:" in stderr


def test_fix_file_inserts_else_pass_and_clears_violations(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.py"
    sample_file.write_text("if True:\n    value = 1\n", encoding="utf-8")

    filled, leftover = fix_file(sample_file)

    assert filled == 1
    assert leftover == []
    assert "else:\n    pass\n" in sample_file.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "relative_path, expected",
    [
        ("sglang_omni/example.py", True),
        ("sglang_omni/vendor/third_party.py", False),
        ("tests/unit_test/example.py", False),
        ("scripts/check_if_else.py", False),
    ],
)
def test_is_in_scope_limits_to_non_vendor_source(
    relative_path: str, expected: bool
) -> None:
    assert is_in_scope(REPO_ROOT / relative_path) is expected
