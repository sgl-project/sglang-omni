"""Resolve Finder display names within standard macOS application folders."""

import os
import time
import unicodedata

import Foundation
import objc

APP_LOOKUP_TIMEOUT_S = 3

# Skip common package directories, which may contain private helpers.
PACKAGE_SUFFIXES = (
    ".app",
    ".bundle",
    ".framework",
    ".plugin",
    ".xpc",
    ".appex",
    ".prefpane",
    ".kext",
    ".pkg",
)

# Finder shows curly apostrophes, and non-breaking hyphens that NFKC turns into U+2010.
PLAIN_MARKS = str.maketrans("\u2019\u2010", "'-")


def raise_unless_permission_error(error: OSError) -> None:
    # Finder cannot show this user the apps in an unreadable folder either.
    if not isinstance(error, PermissionError):
        raise error


def comparable_app_name(name: str) -> str:
    # Finder names can hold soft hyphens, direction marks and non-breaking spaces.
    visible_name = "".join(
        character
        for character in unicodedata.normalize("NFKC", name).translate(PLAIN_MARKS)
        if unicodedata.category(character) != "Cf"
    )
    # Finder can be set to show the .app extension in every display name.
    return visible_name.casefold().removesuffix(".app")


def names_in_every_language(path: str) -> set[str]:
    """The comparable names an app gives itself in each of its languages."""
    resources = os.path.join(path, "Contents", "Resources")
    try:
        entries = os.listdir(resources)
    except OSError:
        return set()
    read = Foundation.NSDictionary.dictionaryWithContentsOfFile_
    tables = []
    for entry in entries:
        if entry.casefold().endswith(".lproj"):
            tables.append(read(os.path.join(resources, entry, "InfoPlist.strings")))
        elif entry == "InfoPlist.loctable":
            # Apple's own apps keep every language in this one file.
            by_language = read(os.path.join(resources, entry)) or {}
            tables += by_language.values()
    return {
        comparable_app_name(str(table[key]))
        for table in tables
        if isinstance(table, Foundation.NSDictionary)
        for key in ("CFBundleDisplayName", "CFBundleName")
        if table.get(key)
    }


def openable_app(path: str) -> tuple[bool, bool]:
    """Whether the app can be opened, and whether it has a Dock icon."""
    bundle = Foundation.NSBundle.bundleWithPath_(path)
    if not bundle:
        return False, False
    executable = bundle.executablePath()
    info = bundle.infoDictionary() or {}
    # Some apps store these flags as text, so NO and 0 are truthy.
    has_no_dock_icon, is_background = (
        str(info.get(flag)).casefold() in ("1", "true", "yes")
        for flag in ("LSUIElement", "LSBackgroundOnly")
    )
    can_open = (
        not is_background
        and bool(executable)
        and os.path.isfile(executable)
        and os.access(executable, os.X_OK)
    )
    return can_open, not has_no_dock_icon


def find_app_by_display_name(name: str) -> str | None:
    """Return the only app with this name, or None when lookup is uncertain.

    The Finder shows the name in the language of the Mac. The user may say it in
    another one, so the app's other names count when no app is shown with this one.
    """
    if not name:
        return None

    requested_name = comparable_app_name(name)
    deadline = time.monotonic() + APP_LOOKUP_TIMEOUT_S

    # Foundation objects created by the worker thread need an autorelease pool.
    with objc.autorelease_pool():
        roots = Foundation.NSSearchPathForDirectoriesInDomains(
            Foundation.NSApplicationDirectory,
            Foundation.NSUserDomainMask
            | Foundation.NSLocalDomainMask
            | Foundation.NSSystemDomainMask,
            True,
        )
        manager = Foundation.NSFileManager.defaultManager()
        matches = set()
        agents = set()
        others = []
        try:
            for root in roots:
                try:
                    os.stat(root)
                except FileNotFoundError:
                    continue
                for current, dirs, _ in os.walk(
                    root, onerror=raise_unless_permission_error, followlinks=False
                ):
                    if time.monotonic() >= deadline:
                        return None
                    apps = [d for d in dirs if d.casefold().endswith(".app")]
                    dirs[:] = [
                        d for d in dirs if not d.casefold().endswith(PACKAGE_SUFFIXES)
                    ]
                    for entry in apps:
                        if time.monotonic() >= deadline:
                            return None
                        path = os.path.join(current, entry)
                        resolved = os.path.realpath(path)
                        # A symlink must not expose a helper inside another package.
                        if any(
                            part.casefold().endswith(PACKAGE_SUFFIXES)
                            for part in resolved.split(os.sep)[:-1]
                        ):
                            continue
                        display_name = manager.displayNameAtPath_(path)
                        if (
                            not display_name
                            or comparable_app_name(display_name) != requested_name
                        ):
                            others.append((path, resolved))
                            continue
                        can_open, has_dock_icon = openable_app(path)
                        # Time Machine, Screenshot and System Information set LSUIElement.
                        if can_open:
                            (matches if has_dock_icon else agents).add(resolved)
            if not matches and not agents:
                for path, resolved in others:
                    if time.monotonic() >= deadline:
                        return None
                    if requested_name not in names_in_every_language(path):
                        continue
                    can_open, has_dock_icon = openable_app(path)
                    if can_open:
                        (matches if has_dock_icon else agents).add(resolved)
        except (OSError, ValueError, UnicodeError):
            # An incomplete scan cannot establish uniqueness safely.
            return None
        if time.monotonic() >= deadline:
            return None
        # An app without a Dock icon is opened only when no other app has the name.
        found = matches or agents
        return next(iter(found)) if len(found) == 1 else None
