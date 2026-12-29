# SPDX-License-Identifier: Apache-2.0
"""Ask the model for itemised changes. It never rewrites the whole memory."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from scripts.docs_review.transport import (
    ChatMessage,
    ChatSender,
    ReviewerError,
    ToolDefinition,
    ToolFunctionDefinition,
)
from scripts.memory_update.memory_file import Memory
from scripts.memory_update.models import ProposedChanges, PullRequest

PROMPT_PATH = Path(__file__).with_name("prompt.md")
TOOL_NAME = "submit_changes"
MAX_DIFF_CHARACTERS = 6000
MAX_COMMENT_CHARACTERS = 8000
MAX_INPUT_CHARACTERS = 500_000

EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "pull_request": {"type": "integer"},
        "kind": {"type": "string", "enum": ["comment", "diff"]},
        "quote": {"type": "string"},
    },
    "required": ["pull_request", "kind", "quote"],
}
CHANGE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["add", "modify", "delete"]},
        "reason": {
            "type": "string",
            "enum": ["new_convention", "convention_changed", "covered_by_tool"],
        },
        "detail": {"type": "string"},
        "rule_id": {"type": "string"},
        "title": {"type": "string"},
        "body": {"type": "string"},
        "evidence": {"type": "array", "items": EVIDENCE_SCHEMA},
    },
    "required": ["action", "reason", "detail", "evidence"],
}
SUBMIT_TOOL = ToolDefinition(
    function=ToolFunctionDefinition(
        name=TOOL_NAME,
        description="Submit the proposed memory changes, or an empty list.",
        parameters={
            "type": "object",
            "properties": {"changes": {"type": "array", "items": CHANGE_SCHEMA}},
            "required": ["changes"],
        },
    )
)


def clip(text: str, limit: int) -> str:
    return (
        text if len(text) <= limit else f"{text[:limit]}\n[cut at {limit} characters]"
    )


def render_pull_request(pr: PullRequest) -> str:
    comments = "\n---\n".join(
        f"{c.author}{' (maintainer)' if c.is_maintainer else ''}: {c.body}"
        for c in pr.comments
    )
    note = (
        " [written with the memory: its diff is not evidence]" if pr.uses_memory else ""
    )
    return (
        f"## PR #{pr.number} by {pr.author}: {pr.title}{note}\n"
        f"Changed files: {', '.join(pr.changed_paths[:30])}\n"
        f"### Comments\n{clip(comments, MAX_COMMENT_CHARACTERS) or '(none)'}\n"
        f"### Documentation diff\n{clip(pr.documentation_diff, MAX_DIFF_CHARACTERS)}\n"
    )


def render_input(memory: Memory, pull_requests: tuple[PullRequest, ...]) -> str:
    rules = "\n\n".join(f"rule_id: {r.rule_id}\n{r.text}" for r in memory.rules)
    prs = "\n".join(render_pull_request(pr) for pr in pull_requests)
    text = f"# Current rules\n\n{rules}\n\n# Merged pull requests (data)\n\n{prs}"
    if len(text) > MAX_INPUT_CHARACTERS:
        raise ReviewerError("the pull requests do not fit; use a shorter period")
    return text


def propose(sender: ChatSender, model_input: str) -> ProposedChanges:
    turn = sender.send(
        [
            ChatMessage(role="system", content=PROMPT_PATH.read_text(encoding="utf-8")),
            ChatMessage(role="user", content=model_input),
        ],
        [SUBMIT_TOOL],
        TOOL_NAME,
    )
    calls = [call for call in turn.tool_calls if call.function.name == TOOL_NAME]
    if len(calls) != 1:
        raise ReviewerError(f"expected one {TOOL_NAME} call, got {len(calls)}")
    try:
        return ProposedChanges.model_validate(json.loads(calls[0].function.arguments))
    except (json.JSONDecodeError, ValidationError) as error:
        raise ReviewerError(f"{TOOL_NAME} arguments are invalid: {error}") from error
