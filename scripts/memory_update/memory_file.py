# SPDX-License-Identifier: Apache-2.0
"""Parse memory.md and apply itemised changes. Untouched rules keep their exact text."""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, replace

RULE_START = re.compile(r"^\d+\. (?=\*\*)", re.MULTILINE)
TITLE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
COVERED_UNTIL = re.compile(r"(merged before )\d{4}-\d{2}-\d{2}")
LINE_WIDTH = 96
INDENT = "   "


class MemoryFormatError(ValueError):
    """memory.md does not have the expected numbered rules."""


@dataclass(frozen=True)
class Rule:
    rule_id: str
    text: str
    """Everything after the rule number, without trailing blank lines."""


@dataclass(frozen=True)
class Memory:
    header: str
    rules: tuple[Rule, ...]

    def find(self, rule_id: str) -> Rule | None:
        return next((rule for rule in self.rules if rule.rule_id == rule_id), None)

    def add(self, rule: Rule) -> Memory:
        return replace(self, rules=(*self.rules, rule))

    def modify(self, rule_id: str, rule: Rule) -> Memory:
        return replace(
            self,
            rules=tuple(rule if old.rule_id == rule_id else old for old in self.rules),
        )

    def delete(self, rule_id: str) -> Memory:
        return replace(
            self, rules=tuple(rule for rule in self.rules if rule.rule_id != rule_id)
        )

    def covered_until(self, date: str) -> Memory:
        return replace(self, header=COVERED_UNTIL.sub(rf"\g<1>{date}", self.header))

    def render(self) -> str:
        rules = [f"{n}. {rule.text}" for n, rule in enumerate(self.rules, start=1)]
        return "\n\n".join([self.header.rstrip(), *rules]) + "\n"


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def parse_memory(text: str) -> Memory:
    starts = list(RULE_START.finditer(text))
    if not starts:
        raise MemoryFormatError("memory.md has no numbered rules with a bold title")
    ends = [match.start() for match in starts[1:]] + [len(text)]
    rules = tuple(
        make_parsed_rule(text[start.end() : end].rstrip())
        for start, end in zip(starts, ends)
    )
    if len({rule.rule_id for rule in rules}) != len(rules):
        raise MemoryFormatError("memory.md has two rules with the same title")
    return Memory(header=text[: starts[0].start()], rules=rules)


def make_parsed_rule(text: str) -> Rule:
    title = TITLE.match(text)
    if title is None:
        raise MemoryFormatError(f"rule has no bold title: {text[:80]!r}")
    return Rule(rule_id=slug(title[1]), text=text)


def make_rule(title: str, body: str, sources: list[int]) -> Rule:
    title = " ".join(title.split()).rstrip(".")
    source = ", ".join(f"#{number}" for number in sorted(set(sources)))
    wrapped = textwrap.fill(
        f"{' '.join(body.split())} Source: {source}.",
        width=LINE_WIDTH,
        initial_indent=INDENT,
        subsequent_indent=INDENT,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return Rule(rule_id=slug(title), text=f"**{title}.**\n{wrapped}")
