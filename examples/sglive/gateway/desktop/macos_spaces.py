"""Identify ordinary desktops separately from full-screen applications."""

from __future__ import annotations

from dataclasses import dataclass

import CoreFoundation
import objc
from playwright.async_api import Error as PlaywrightError


@dataclass(frozen=True)
class Spaces:
    current: int
    ordered: tuple[int, ...]
    desktops: tuple[int, ...]

    def resolve(self, requested: str, removing: bool) -> int:
        if requested in ("next", "previous", "current") and removing == (
            requested == "current"
        ):
            if self.current not in self.desktops:
                raise PlaywrightError("The current Space is not an ordinary desktop")
            number = (
                self.desktops.index(self.current)
                + 1
                + {"previous": -1, "current": 0, "next": 1}[requested]
            )
        elif requested.isascii() and requested.isdecimal() and len(requested) <= 3:
            number = int(requested)
        else:
            raise PlaywrightError("Specify one desktop number")
        if not 1 <= number <= len(self.desktops):
            raise PlaywrightError("No such desktop on the floating bar's display")
        if removing and len(self.desktops) == 1:
            raise PlaywrightError("Cannot remove the last desktop")
        return number


def read_spaces(display_id: int) -> Spaces:
    functions = {}
    # Mission Control exposes buttons but no stable identity for a desktop across changes to the desktop list.
    objc.loadBundleFunctions(
        None,
        functions,
        [
            ("CGSMainConnectionID", b"i"),
            (
                "CGSCopyManagedDisplaySpaces",
                b"@i",
                "",
                {"retval": {"already_retained": True}},
            ),
            (
                "CGDisplayCreateUUIDFromDisplayID",
                b"@I",
                "",
                {"retval": {"already_retained": True}},
            ),
        ],
    )
    if len(functions) != 3:
        raise PlaywrightError("macOS Space identifiers unavailable")
    identifier = functions["CGDisplayCreateUUIDFromDisplayID"](display_id)
    if not identifier:
        raise PlaywrightError("Display disconnected")
    uuid = CoreFoundation.CFUUIDCreateString(None, identifier)
    connection = functions["CGSMainConnectionID"]()
    for display in functions["CGSCopyManagedDisplaySpaces"](connection) or ():
        if display.get("Display Identifier") != uuid:
            continue
        entries = display["Spaces"]
        return Spaces(
            display["Current Space"]["ManagedSpaceID"],
            tuple(entry["ManagedSpaceID"] for entry in entries),
            tuple(entry["ManagedSpaceID"] for entry in entries if entry["type"] == 0),
        )
    raise PlaywrightError("Cannot identify Spaces on the floating bar's display")
