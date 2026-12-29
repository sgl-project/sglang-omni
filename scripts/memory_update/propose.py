# SPDX-License-Identifier: Apache-2.0
"""Ask the model for itemised changes. It never rewrites the whole memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from scripts.docs_review.transport import (
    ChatMessage,
    ChatSender,
    ReviewerError,
    ToolDefinition,
    ToolFunctionDefinition,
)
from scripts.memory_update.memory_file import Memory
from scripts.memory_update.models import ProposedChanges, PullRequest, Reason

PROMPT_PATH = Path(__file__).with_name("prompt.md")
TOOL_NAME = "submit_changes"
MAX_DIFF_CHARACTERS = 3000
MAX_LISTED_PATHS = 30
MAX_COMMENT_CHARACTERS = 8000
MAX_INPUT_CHARACTERS = 500_000

EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "pull_request": {"type": "integer"},
        "kind": {"type": "string", "enum": ["comment", "diff"]},
        "quote": {"type": "string"},
        "author": {"type": "string", "description": "who wrote the quoted comment"},
    },
    "required": ["pull_request", "kind", "quote"],
}
CHANGE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["add", "delete"]},
        "reason": {
            "type": "string",
            "enum": list(get_args(Reason)),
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


def render_pull_request(pull_request: PullRequest) -> str:
    comments = "\n---\n".join(
        f"{comment.author} on {comment.path or 'the pull request'}: {comment.body}"
        for comment in pull_request.comments
    )
    return (
        f"## PR #{pull_request.number} by {pull_request.author}: {pull_request.title}\n"
        f"Changed files: {', '.join(pull_request.changed_paths[:MAX_LISTED_PATHS])}\n"
        f"### Maintainer comments\n{clip(comments, MAX_COMMENT_CHARACTERS)}\n"
        f"### Diff\n{clip(pull_request.diff, MAX_DIFF_CHARACTERS)}\n"
    )


def render_input(
    memory: Memory,
    pull_requests: tuple[PullRequest, ...],
    ablated_rules: frozenset[str] = frozenset(),
) -> str:
    rules = "\n\n".join(
        f"rule_id: {rule.rule_id}\n{rule.text}" for rule in memory.rules
    )
    rendered = "\n".join(map(render_pull_request, pull_requests))
    ablated = ", ".join(sorted(ablated_rules)) or "none"
    text = f"# Current rules\n\n{rules}\n\n# Rules not needed\n\n{ablated}\n\n# Merged pull requests (data)\n\n{rendered}"
    if len(text) > MAX_INPUT_CHARACTERS:
        raise ReviewerError("the pull requests do not fit; use a shorter period")
    else:
        pass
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
    else:
        pass
    try:
        return ProposedChanges.model_validate(json.loads(calls[0].function.arguments))
    except (json.JSONDecodeError, ValidationError) as error:
        raise ReviewerError(f"{TOOL_NAME} arguments are invalid: {error}") from error
