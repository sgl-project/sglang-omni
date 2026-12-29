# SPDX-License-Identifier: Apache-2.0
"""Decide which proposals may change memory.md. The model proposes; this code verifies."""

from __future__ import annotations

import re

from scripts.memory_update.memory_file import Memory, slug
from scripts.memory_update.models import (
    CheckedChange,
    Evidence,
    ProposedChange,
    PullRequest,
)

MAX_ADDED_RULES = 3
MIN_PULL_REQUESTS = 2
MIN_MAINTAINERS = 2
MIN_QUOTE_CHARACTERS = 12
MAX_TITLE_CHARACTERS = 120
MAX_BODY_CHARACTERS = 800
TOOL_PATHS = ("scripts/", ".github/", ".pre-commit-config.yaml")
MARKUP_IN_RULE = re.compile(r"\*\*|<!--|^\s*(#|\d+\. )", re.MULTILINE)
REASONS = {
    "add": {"new_convention"},
    "modify": {"convention_changed"},
    "delete": {"convention_changed", "covered_by_tool", "agent_already_catches"},
}


def squash(text: str) -> str:
    return " ".join(text.split())


def commenters(item: Evidence, pull_request: PullRequest) -> set[str]:
    quote = squash(item.quote)
    return {c.author for c in pull_request.comments if quote in squash(c.body)}


def is_verified(item: Evidence, pull_requests: dict[int, PullRequest]) -> bool:
    """The quote must appear in the named pull request."""
    pull_request = pull_requests.get(item.pull_request)
    if pull_request is None or len(squash(item.quote)) < MIN_QUOTE_CHARACTERS:
        return False
    if item.kind == "comment":
        return bool(commenters(item, pull_request))
    return any(
        squash(item.quote) in squash(line[1:])
        for line in pull_request.diff.splitlines()
        if line.startswith("+")
    )


def evidence_problem(
    change: ProposedChange,
    evidence: tuple[Evidence, ...],
    prs: dict[int, PullRequest],
    ablated_rules: frozenset[str],
) -> str | None:
    """Only maintainer comments support a rule; a diff may follow the memory itself."""
    if change.reason == "agent_already_catches":
        known = change.rule_id in ablated_rules
        return None if known else "no with/without comparison for this rule"
    if not evidence:
        return "no evidence quote was found in the collected pull requests"
    if change.reason == "covered_by_tool":
        cited = {item.pull_request for item in evidence}
        paths = [path for number in cited for path in prs[number].changed_paths]
        is_tool = any(path.startswith(TOOL_PATHS) for path in paths)
        return None if is_tool else "no cited pull request changes a check or CI file"
    comments = [item for item in evidence if item.kind == "comment"]
    if change.reason == "convention_changed":
        return None if comments else "needs a maintainer comment"
    numbers = {item.pull_request for item in comments}
    people = {
        name for item in comments for name in commenters(item, prs[item.pull_request])
    }
    if len(numbers) >= MIN_PULL_REQUESTS and len(people) >= MIN_MAINTAINERS:
        return None
    return "needs comments from 2 maintainers on 2 pull requests"


def shape_problem(change: ProposedChange, memory: Memory) -> str | None:
    if change.reason not in REASONS[change.action]:
        return f"reason {change.reason} is not allowed for {change.action}"
    if change.action != "add" and memory.find(change.rule_id or "") is None:
        return f"unknown rule {change.rule_id}"
    if change.action == "delete":
        return None
    title, body = (change.title or "").strip(), (change.body or "").strip()
    if not title or not body:
        return "title and body are required"
    if len(title) > MAX_TITLE_CHARACTERS or len(body) > MAX_BODY_CHARACTERS:
        return "title or body is too long"
    if "\n" in title or MARKUP_IN_RULE.search(title) or MARKUP_IN_RULE.search(body):
        return "title or body contains structural Markdown"
    existing = memory.find(slug(title))
    if existing is not None and existing.rule_id != change.rule_id:
        return "a rule with this title already exists"
    return None


def check_changes(
    changes: tuple[ProposedChange, ...],
    memory: Memory,
    pull_requests: tuple[PullRequest, ...],
    ablated_rules: frozenset[str] = frozenset(),
) -> tuple[CheckedChange, ...]:
    prs = {pr.number: pr for pr in pull_requests}
    checked: tuple[CheckedChange, ...] = ()
    for change in changes:
        evidence = tuple(item for item in change.evidence if is_verified(item, prs))
        accepted = [c.change for c in checked if c.rejected_because is None]
        added = [c for c in accepted if c.action == "add"]
        problem = shape_problem(change, memory) or evidence_problem(
            change, evidence, prs, ablated_rules
        )
        if problem is None and change.action == "add" and len(added) >= MAX_ADDED_RULES:
            problem = f"already adding {MAX_ADDED_RULES} rules in this run"
        targets = {c.rule_id for c in accepted if c.rule_id}
        titles = {slug(c.title) for c in accepted if c.title}
        if problem is None and (
            change.rule_id in targets or (change.title and slug(change.title) in titles)
        ):
            problem = "another change in this run touches the same rule"
        checked = (
            *checked,
            CheckedChange(change=change, evidence=evidence, rejected_because=problem),
        )
    return checked
