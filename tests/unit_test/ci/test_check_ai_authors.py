# SPDX-License-Identifier: Apache-2.0
"""Exercise commit attribution checks against real Git history."""

import subprocess
import sys
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[3] / ".github/scripts/check_ai_authors.py"


def test_only_new_author_and_coauthor_credits_fail(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def commit(message: str, author: str = "Alex <alex@example.org>") -> str:
        git("commit", "--allow-empty", "--author", author, "-m", message)
        return git("rev-parse", "--short=12", "HEAD")

    git("init", "-q")
    git("config", "user.name", "Alex")
    git("config", "user.email", "alex@example.org")
    base = commit("Already merged\n\nCo-authored-by: Claude <noreply@anthropic.com>")
    clean = commit(
        "Document Claude Code\n\nCo-authored-by: Codex <noreply@openai.com>\n\n"
        "The line above is a quoted example.\n\nCo-authored-by: Claude <claude@example.org>"
    )
    command = [sys.executable, str(CHECKER), base, "HEAD"]
    subprocess.run(command, cwd=tmp_path, check=True)

    flagged = [commit("Change by Cursor", "Cursor <cursoragent@cursor.com>")]
    for identity in (
        "Assistant <NOREPLY@ANTHROPIC.COM>",
        "Claude Code <custom@example.org>",
        "Codex <noreply@openai.com>",
        "Amp <amp@ampcode.com>",
        "Kimi <noreply@moonshot.cn>",
        "Copilot App <123+Copilot@users.noreply.github.com>",
        "Gemini <gemini-code-assist[bot]@users.noreply.github.com>",
    ):
        flagged.append(
            commit(
                f"Change\n\nCo-authored-by: Pat <pat@example.org>\nCo-Authored-By: {identity}"
            )
        )
    flagged.append(
        commit(
            "Shared change\n\nCo-authored-by: Grok Build <cursoragent@cursor.com>\n"
            "Co-authored-by: Copilot Autofix <123+github-code-quality[bot]@users.noreply.github.com>"
        )
    )
    last = commit("Follow-up")

    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    for revision in flagged:
        assert result.stderr.count(revision) == 1
    for revision in (base, clean, last):
        assert revision not in result.stderr
