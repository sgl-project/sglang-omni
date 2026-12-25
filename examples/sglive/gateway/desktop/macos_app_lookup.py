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


def find_app_by_display_name(name: str) -> str | None:
    """Return the only app with this name, or None when lookup is uncertain."""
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
        localized = set()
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
                        if not display_name:
                            continue
                        shown = comparable_app_name(display_name)
                        is_feishu = requested_name == "飞书" and shown == "feishu"
                        if shown != requested_name and not is_feishu:
                            continue
                        bundle = Foundation.NSBundle.bundleWithPath_(path)
                        if not bundle:
                            continue
                        executable = bundle.executablePath()
                        info = bundle.infoDictionary() or {}
                        # Some apps store these flags as text, so NO and 0 are truthy.
                        has_no_dock_icon, is_background = (
                            str(info.get(flag)).casefold() in ("1", "true", "yes")
                            for flag in ("LSUIElement", "LSBackgroundOnly")
                        )
                        if (
                            is_background
                            or not executable
                            or not os.path.isfile(executable)
                            or not os.access(executable, os.X_OK)
                        ):
                            continue
                        if is_feishu:
                            if (
                                not has_no_dock_icon
                                and info.get("CFBundleIdentifier")
                                == "com.electron.lark"
                            ):
                                localized.add(resolved)
                            continue
                        # Time Machine, Screenshot and System Information set LSUIElement.
                        (agents if has_no_dock_icon else matches).add(resolved)
        except (OSError, ValueError, UnicodeError):
            # An incomplete scan cannot establish uniqueness safely.
            return None
        if time.monotonic() >= deadline:
            return None
        # An app without a Dock icon is opened only when no other app has the name.
        found = matches or agents or localized
        return next(iter(found)) if len(found) == 1 else None
