# SPDX-License-Identifier: Apache-2.0
"""Reject AI authors and co-authors in the commits introduced by a change."""

import subprocess
import sys

AI_EMAILS = {
    "amp@ampcode.com",
    "cursoragent@cursor.com",
    "noreply@anthropic.com",
    "noreply@moonshot.cn",
    "noreply@openai.com",
}
AI_GITHUB_LOGINS = {
    "ampagent",
    "claude",
    "codex",
    "copilot",
    "cursoragent",
    "gemini-code-assist[bot]",
    "github-code-quality[bot]",
}


def is_ai_author(identity: str) -> bool:
    name, _, address = identity.casefold().rpartition("<")
    email = address.removesuffix(">")
    local, _, domain = email.partition("@")
    return (
        name.strip() == "claude code"
        or email in AI_EMAILS
        or (
            domain == "users.noreply.github.com"
            and local.split("+")[-1] in AI_GITHUB_LOGINS
        )
    )


def main(base: str, head: str) -> None:
    history = subprocess.check_output(
        [
            "git",
            "log",
            "-z",
            "--format=%H%n%an <%ae>%n%(trailers:key=Co-authored-by,valueonly,unfold)",
            f"{base}..{head}",
            "--",
        ],
        text=True,
        errors="replace",
    )
    flagged = [
        commit[:12]
        for commit in history.split("\0")
        if any(is_ai_author(author) for author in commit.splitlines()[1:])
    ]
    if flagged:
        sys.exit(
            f"Remove AI author or Co-authored-by credits from commits {', '.join(flagged)}. "
            "Keep human co-authors."
        )
    else:
        pass


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
