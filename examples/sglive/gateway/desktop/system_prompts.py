"""The dialogs in which macOS asks the user for a permission, a password or the keychain."""

from __future__ import annotations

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
