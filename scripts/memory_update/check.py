# SPDX-License-Identifier: Apache-2.0
"""Decide which proposals may change memory.md. The model proposes; this code verifies."""

from __future__ import annotations

import re

from scripts.memory_update.memory_file import Memory, make_rule, slug
from scripts.memory_update.models import (
    CheckedChange,
    Evidence,
    ProposedChange,
    PullRequest,
)

MAX_ADDED_RULES = 3
# A rule needs this many maintainers, or one maintainer on this many pull requests.
MIN_MAINTAINERS = 2
MIN_PULL_REQUESTS_BY_ONE = 3
MIN_QUOTE_CHARACTERS = 12
MAX_TITLE_CHARACTERS = 120
MAX_BODY_CHARACTERS = 800
TOOL_PATHS = ("scripts/", ".github/", ".pre-commit-config.yaml")
MARKUP_IN_RULE = re.compile(r"\*\*|<!--|^\s*(#|\d+\. )", re.MULTILINE)
REASONS = {
    "add": {"new_convention"},
    "delete": {"convention_changed", "covered_by_tool", "agent_already_catches"},
}


def squash(text: str) -> str:
    return " ".join(text.split())


def commenters(item: Evidence, pull_request: PullRequest) -> set[str]:
    quote = squash(item.quote)
    return {c.author for c in pull_request.comments if quote in squash(c.body)}


def maintainers(
    evidence: tuple[Evidence, ...], prs: dict[int, PullRequest]
) -> tuple[str, ...]:
    names = {
        name
        for item in evidence
        if item.kind == "comment"
        for name in commenters(item, prs[item.pull_request])
    }
    return tuple(sorted(names))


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
    pull_requests_by_person: dict[str, set[int]] = {}
    for item in comments:
        for name in commenters(item, prs[item.pull_request]):
            earlier = pull_requests_by_person.get(name, set())
            pull_requests_by_person[name] = {*earlier, item.pull_request}
    most = max(map(len, pull_requests_by_person.values()), default=0)
    if (
        len(pull_requests_by_person) >= MIN_MAINTAINERS
        or most >= MIN_PULL_REQUESTS_BY_ONE
    ):
        return None
    return "needs comments from 2 maintainers, or from 1 on 3 pull requests"


def shape_problem(change: ProposedChange, memory: Memory) -> str | None:
    if change.reason not in REASONS[change.action]:
        return f"reason {change.reason} is not allowed for {change.action}"
    if change.action == "delete":
        known = memory.find(change.rule_id or "") is not None
        return None if known else f"unknown rule {change.rule_id}"
    title, body = (change.title or "").strip(), (change.body or "").strip()
    if not title or not body:
        return "title and body are required"
    if len(title) > MAX_TITLE_CHARACTERS or len(body) > MAX_BODY_CHARACTERS:
        return "title or body is too long"
    if "\n" in title or MARKUP_IN_RULE.search(title) or MARKUP_IN_RULE.search(body):
        return "title or body contains structural Markdown"
    if memory.find(slug(title)) is not None:
        return "a rule with this title already exists"
    return None


def check_changes(
    changes: tuple[ProposedChange, ...],
    memory: Memory,
    pull_requests: tuple[PullRequest, ...],
    ablated_rules: frozenset[str] = frozenset(),
) -> tuple[CheckedChange, ...]:
    """Check deletions first, so an added rule can take the place of a deleted one."""
    prs = {pr.number: pr for pr in pull_requests}
    checked: tuple[CheckedChange, ...] = ()
    added = 0
    for change in sorted(changes, key=lambda change: change.action == "add"):
        evidence = tuple(item for item in change.evidence if is_verified(item, prs))
        problem = shape_problem(change, memory) or evidence_problem(
            change, evidence, prs, ablated_rules
        )
        if problem is None and change.action == "add" and added >= MAX_ADDED_RULES:
            problem = f"already adding {MAX_ADDED_RULES} rules in this run"
        item = CheckedChange(
            change=change,
            evidence=evidence,
            maintainers=maintainers(evidence, prs),
            rejected_because=problem,
        )
        checked = (*checked, item)
        if problem is None and change.action == "add":
            added += 1
            sources = [e.pull_request for e in evidence]
            memory = memory.add(
                make_rule(change.title or "", change.body or "", sources)
            )
        elif problem is None:
            memory = memory.delete(change.rule_id or "")
    return checked
