# SPDX-License-Identifier: Apache-2.0
"""Decide which proposals may change memory.md. The model proposes; this code verifies."""

from __future__ import annotations

import re

from scripts.memory_update.memory_file import Memory, make_rule, slug
from scripts.memory_update.models import (
    Action,
    CheckedChange,
    Evidence,
    EvidenceKind,
    ProposedChange,
    PullRequest,
    Reason,
)

MAX_ADDED_RULES = 3
MAX_DELETED_RULES = 3
# A rule needs this many maintainers, or one maintainer on this many pull requests.
MIN_MAINTAINERS = 2
MIN_PULL_REQUESTS_BY_ONE = 3
# Long enough that a stock phrase such as "Looks good to me" is no evidence.
MIN_QUOTE_CHARACTERS = 20
MAX_TITLE_CHARACTERS = 120
MAX_BODY_CHARACTERS = 800
TOOL_PATHS = ("scripts/", ".github/", ".pre-commit-config.yaml")
MARKUP_IN_RULE = re.compile(r"\*\*|<!--|^\s*(#|\d+\. )", re.MULTILINE)
# Pull request number, kind, and the position of the comment or added line in it.
QuotedSource = tuple[int, EvidenceKind, int]
REASONS: dict[Action, set[Reason]] = {
    "add": {"new_convention"},
    "delete": {"convention_changed", "covered_by_tool", "agent_already_catches"},
}


def squash(text: str) -> str:
    return " ".join(text.split())


def own_words(body: str) -> str:
    """The comment without the lines it quotes from someone else."""
    lines = body.splitlines()
    return squash(
        "\n".join(line for line in lines if not line.lstrip().startswith(">"))
    )


def added_lines(diff: str) -> list[tuple[str, str]]:
    """(path, text) of every added line. collect.py starts each file with '=== path'."""
    path = ""
    found: list[tuple[str, str]] = []
    for line in diff.splitlines():
        if line.startswith("=== "):
            path = line[4:]
        elif line.startswith("+"):
            found = [*found, (path, squash(line[1:]))]
        else:
            pass
    return found


def maintainers(evidence: tuple[Evidence, ...]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                quotation.author
                for quotation in evidence
                if quotation.kind == "comment" and quotation.author
            }
        )
    )


def quoted_sources(
    quotation: Evidence, pull_requests: dict[int, PullRequest]
) -> frozenset[QuotedSource]:
    """The comments or added lines of the named pull request that hold the quote."""
    pull_request = pull_requests.get(quotation.pull_request)
    quote = squash(quotation.quote)
    if pull_request is None or len(quote) < MIN_QUOTE_CHARACTERS:
        return frozenset()
    else:
        pass
    if quotation.kind == "comment":
        found = [
            index
            for index, comment in enumerate(pull_request.comments)
            if comment.author == quotation.author and quote in own_words(comment.body)
        ]
    else:
        found = [
            index
            for index, (_, text) in enumerate(added_lines(pull_request.diff))
            if quote in text
        ]
    return frozenset((pull_request.number, quotation.kind, index) for index in found)


def quotes_a_check(
    quotation: Evidence, pull_requests_by_number: dict[int, PullRequest]
) -> bool:
    return quotation.kind == "diff" and any(
        path.startswith(TOOL_PATHS) and squash(quotation.quote) in text
        for path, text in added_lines(
            pull_requests_by_number[quotation.pull_request].diff
        )
    )


def evidence_problem(
    change: ProposedChange,
    evidence: tuple[Evidence, ...],
    pull_requests_by_number: dict[int, PullRequest],
    ablated_rules: frozenset[str],
) -> str | None:
    """Only maintainer comments support a rule; a diff may follow the memory itself."""
    if change.reason == "agent_already_catches":
        known = change.rule_id in ablated_rules
        return None if known else "no with/without comparison for this rule"
    else:
        pass
    if not evidence:
        return "no evidence quote was found in the collected pull requests"
    else:
        pass
    if change.reason == "covered_by_tool":
        is_tool = any(
            quotes_a_check(quotation, pull_requests_by_number) for quotation in evidence
        )
        return None if is_tool else "no quote comes from a check or CI file"
    else:
        pass
    comments = [quotation for quotation in evidence if quotation.kind == "comment"]
    if change.reason == "convention_changed":
        return None if comments else "needs a maintainer comment"
    else:
        pass
    pull_requests_by_person: dict[str, set[int]] = {}
    for quotation in comments:
        name = quotation.author or ""
        earlier = pull_requests_by_person.get(name, set())
        pull_requests_by_person = {
            **pull_requests_by_person,
            name: {*earlier, quotation.pull_request},
        }
    most = max(map(len, pull_requests_by_person.values()), default=0)
    if (
        len(pull_requests_by_person) >= MIN_MAINTAINERS
        or most >= MIN_PULL_REQUESTS_BY_ONE
    ):
        return None
    else:
        pass
    return "needs comments from 2 maintainers, or from 1 on 3 pull requests"


def shape_problem(change: ProposedChange, memory: Memory) -> str | None:
    if change.reason not in REASONS[change.action]:
        return f"reason {change.reason} is not allowed for {change.action}"
    else:
        pass
    if change.action == "delete":
        known = memory.find(change.rule_id or "") is not None
        return None if known else f"unknown rule {change.rule_id}"
    else:
        pass
    title, body = (change.title or "").strip(), (change.body or "").strip()
    if not slug(title) or not body:
        return "a title with letters or digits and a body are required"
    else:
        pass
    if len(title) > MAX_TITLE_CHARACTERS or len(body) > MAX_BODY_CHARACTERS:
        return "title or body is too long"
    else:
        pass
    if "\n" in title or MARKUP_IN_RULE.search(title) or MARKUP_IN_RULE.search(body):
        return "title or body contains structural Markdown"
    else:
        pass
    if memory.find(slug(title)) is not None:
        return "a rule with this title already exists"
    else:
        pass
    return None


def limit_problem(
    action: Action, accepted: dict[Action, int], memory: Memory
) -> str | None:
    if action == "add" and accepted["add"] >= MAX_ADDED_RULES:
        return f"already adding {MAX_ADDED_RULES} rules in this run"
    else:
        pass
    if action == "delete" and accepted["delete"] >= MAX_DELETED_RULES:
        return f"already deleting {MAX_DELETED_RULES} rules in this run"
    else:
        pass
    if action == "delete" and len(memory.rules) == 1:
        return "the last rule is never deleted"
    else:
        pass
    return None


def check_changes(
    changes: tuple[ProposedChange, ...],
    memory: Memory,
    pull_requests: tuple[PullRequest, ...],
    ablated_rules: frozenset[str] = frozenset(),
) -> tuple[CheckedChange, ...]:
    """Check deletions first, so an added rule can take the place of a deleted one."""
    pull_requests_by_number = {
        pull_request.number: pull_request for pull_request in pull_requests
    }
    checked: tuple[CheckedChange, ...] = ()
    accepted: dict[Action, int] = {"add": 0, "delete": 0}
    used: frozenset[QuotedSource] = frozenset()
    for change in sorted(changes, key=lambda change: change.action == "add"):
        evidence = tuple(
            quotation
            for quotation in change.evidence
            if (sources := quoted_sources(quotation, pull_requests_by_number))
            # One comment deletes one rule. The rule that replaces it may cite it again.
            and (change.action == "add" or not sources & used)
        )
        problem = (
            shape_problem(change, memory)
            or evidence_problem(
                change, evidence, pull_requests_by_number, ablated_rules
            )
            or limit_problem(change.action, accepted, memory)
        )
        checked_change = CheckedChange(
            change=change,
            evidence=evidence,
            maintainers=maintainers(evidence),
            rejected_because=problem,
        )
        checked = (*checked, checked_change)
        if problem is not None:
            continue
        else:
            pass
        accepted = {**accepted, change.action: accepted[change.action] + 1}
        if change.action == "add":
            numbers = [quotation.pull_request for quotation in evidence]
            memory = memory.add(
                make_rule(change.title or "", change.body or "", numbers)
            )
        else:
            used = used.union(
                *(
                    quoted_sources(quotation, pull_requests_by_number)
                    for quotation in evidence
                )
            )
            memory = memory.delete(change.rule_id or "")
    return checked
