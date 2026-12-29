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
MIN_PULL_REQUESTS = 3
MIN_PEOPLE = 2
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


def matching_comments(item: Evidence, pull_request: PullRequest) -> list:
    quote = squash(item.quote)
    return [c for c in pull_request.comments if quote in squash(c.body)]


def is_verified(item: Evidence, pull_requests: dict[int, PullRequest]) -> bool:
    """The quote must appear in the named PR. Diffs written from the memory do not count."""
    pull_request = pull_requests.get(item.pull_request)
    if pull_request is None or len(squash(item.quote)) < MIN_QUOTE_CHARACTERS:
        return False
    if item.kind == "comment":
        return bool(matching_comments(item, pull_request))
    return not pull_request.uses_memory and any(
        squash(item.quote) in squash(line[1:])
        for line in pull_request.documentation_diff.splitlines()
        if line.startswith("+")
    )


def people(evidence: tuple[Evidence, ...], prs: dict[int, PullRequest]) -> set[str]:
    commenters = {
        comment.author
        for item in evidence
        if item.kind == "comment"
        for comment in matching_comments(item, prs[item.pull_request])
    }
    authors = {prs[e.pull_request].author for e in evidence if e.kind == "diff"}
    return commenters | authors


def has_maintainer(evidence: tuple[Evidence, ...], prs: dict[int, PullRequest]) -> bool:
    return any(
        comment.is_maintainer
        for item in evidence
        if item.kind == "comment"
        for comment in matching_comments(item, prs[item.pull_request])
    )


def evidence_problem(
    change: ProposedChange,
    evidence: tuple[Evidence, ...],
    prs: dict[int, PullRequest],
    ablated_rules: frozenset[str],
) -> str | None:
    if change.reason == "agent_already_catches":
        known = change.rule_id in ablated_rules
        return None if known else "no with/without comparison for this rule"
    if not evidence:
        return "no evidence quote was found in the collected pull requests"
    numbers = {item.pull_request for item in evidence}
    if change.reason == "covered_by_tool":
        paths = [path for number in numbers for path in prs[number].changed_paths]
        is_tool = any(path.startswith(TOOL_PATHS) for path in paths)
        return None if is_tool else "no cited pull request changes a check or CI file"
    enough = (
        len(numbers) >= MIN_PULL_REQUESTS and len(people(evidence, prs)) >= MIN_PEOPLE
    )
    if change.reason == "convention_changed":
        ok = enough or has_maintainer(evidence, prs)
        return (
            None
            if ok
            else "needs a maintainer comment, or 3 pull requests from 2 people"
        )
    return None if enough else "needs 3 pull requests and 2 people"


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
