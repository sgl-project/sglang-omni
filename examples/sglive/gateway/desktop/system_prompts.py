"""The dialogs in which macOS or Windows asks the user for a permission, a password or credentials."""

from __future__ import annotations

import ntpath
from collections.abc import Callable, Iterable

# The processes that show them. Voxt/helper/Sources/VoxtNewHelperKit/SystemPrompts.swift says what each asks,
# and SystemPromptsTests.swift holds both lists to the same ids.
SYSTEM_PROMPT_APPS = frozenset(
    (
        "com.apple.SecurityAgent",
        "com.apple.UserNotificationCenter",
        "com.apple.accessibility.universalAccessAuthWarn",
        "com.apple.CoreLocationAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.LocalAuthenticationRemoteService",
        "com.apple.AuthenticationServicesCore.AuthenticationServicesAgent",
        "com.apple.NetAuthAgent",
        "com.apple.wifi.WiFiAgent",
        "com.apple.BluetoothUIServer",
        "com.apple.coreservices.uiagent",
    )
)
SYSTEM_PROMPT_MESSAGE = (
    "macOS is asking you something in a system dialog, which only you may answer. "
    "Answer it, then try again."
)

# Dedicated Windows system dialog executables (lowercase basenames).
# Shell hosts such as explorer.exe, ShellExperienceHost.exe, SecHealthUI.exe and LockApp.exe are excluded.
WINDOWS_SYSTEM_PROMPT_APPS = frozenset(
    (
        "consent.exe",  # User Account Control elevation prompt (non-dimmed desktop)
        "credentialuibroker.exe",  # Windows Security and Windows Hello credential broker
        "creddialoghost.exe",  # Windows Security, Windows Hello and passkey prompt UI
        "chxsmartscreen.exe",  # Windows Defender SmartScreen app warning UI
        "smartscreen.exe",  # Windows Defender SmartScreen fallback UI
        "credwiz.exe",  # Stored User Names and Passwords wizard
        "bioenrollmenthost.exe",  # Windows Hello biometric enrollment dialog
        "pinenrollmentbroker.exe",  # Windows Hello PIN enrollment dialog
        "authhost.exe",  # Windows authentication host dialog
    )
)
# Language-independent Win32 top-level window classes for system security dialogs hosted inside a calling app's process.
WINDOWS_SYSTEM_PROMPT_CLASSES = frozenset(
    (
        "credential dialog xaml host",  # CredUIPromptForWindowsCredentialsW (Windows Security / Windows Hello)
    )
)
WINDOWS_SYSTEM_PROMPT_MESSAGE = (
    "Windows is asking you something in a system dialog, which only you may answer. "
    "Answer it, then try again."
)


def system_asks(
    front_pid: int, windows: Iterable[dict], bundle_id: Callable[[int], str | None]
) -> bool:
    """Whether such a dialog shows. It need not be the app in front. windows are those on screen."""
    owners = {front_pid}
    for window in windows:
        bounds = window["kCGWindowBounds"]
        if (
            window.get("kCGWindowAlpha", 1) > 0
            and bounds["Width"] > 1
            and bounds["Height"] > 1
        ):
            owners.add(window["kCGWindowOwnerPID"])
    return any(bundle_id(pid) in SYSTEM_PROMPT_APPS for pid in owners)


def windows_system_asks(
    front_pid: int,
    windows: Iterable[dict],
    process_name: Callable[[int], str | None],
    *,
    front_class: str | None = None,
    secure_desktop: bool = False,
) -> bool:
    """Whether Windows shows a UAC, security, SmartScreen or credential dialog, or switched to the secure desktop."""
    if secure_desktop:
        return True
    if front_class and front_class.lower() in WINDOWS_SYSTEM_PROMPT_CLASSES:
        return True
    owners = {front_pid} if front_pid else set()
    for window in windows:
        if (
            window.get("visible", True)
            and not window.get("minimized", False)
            and not window.get("cloaked", False)
            and window.get("width", 0) > 1
            and window.get("height", 0) > 1
        ):
            window_class = window.get("class_name")
            if window_class and window_class.lower() in WINDOWS_SYSTEM_PROMPT_CLASSES:
                return True
            for key in ("pid", "hosted_pid"):
                pid = window.get(key)
                if pid:
                    owners.add(pid)
    for pid in owners:
        name = process_name(pid)
        if name and ntpath.basename(name).lower() in WINDOWS_SYSTEM_PROMPT_APPS:
            return True
    return False
