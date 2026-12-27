"""Exact physical matching for the task's configured stop shortcut."""

from __future__ import annotations

from collections.abc import Mapping, Set

from gateway.executor.actions import split_shortcut

MODIFIER_FAMILIES = {
    "control": "control",
    "ctrl": "control",
    "option": "option",
    "alt": "option",
    "shift": "shift",
    "command": "command",
    "cmd": "command",
    "win": "command",
    "windows": "command",
    "meta": "command",
    "super": "command",
}


def matches(
    combo: str,
    key_code: int,
    pressed_modifiers: Set[str],
    key_codes: Mapping[str, int],
) -> bool:
    """Match one key down and exactly its configured modifier families."""
    modifiers, key = split_shortcut(combo)
    expected = set()
    for name in modifiers:
        family = MODIFIER_FAMILIES.get(name)
        if family is None:
            return False
        expected.add(family)
    return expected == pressed_modifiers and key_code == key_codes.get(key)
