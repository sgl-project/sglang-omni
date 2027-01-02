"""Exercise Mission Control with simulated windows and accessibility events."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import gateway.desktop
import pytest
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patched_all
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.desktop import macos
else:
    # The gateway CI job runs on Linux. Keep the framework substitutes local to this import.
    frameworks = (
        "AppKit",
        "ApplicationServices",
        "CoreMedia",
        "Foundation",
        "Quartz",
        "ScreenCaptureKit",
        "objc",
        "gateway.desktop.accessibility",
        "gateway.desktop.macos_keyboard_layout",
        "gateway.desktop.screen_stream",
    )
    with (
        patch.dict(sys.modules, {name: MagicMock() for name in frameworks}),
        patch.dict(vars(gateway.desktop)),
    ):
        from gateway.desktop import macos


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        "added",
        "unchanged",
        "stopped",
        "missing",
        "switch",
        "delete",
        "changed",
    ],
)
async def test_create_desktop_presses_once_and_checks_the_display(
    outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed, stopped = asyncio.Event(), asyncio.Event()
    allowed.set()
    button = Mock(AXIdentifier="mc.spaces.add")
    listing = Mock(AXIdentifier="mc.spaces.list", AXChildren=[1])
    spaces = Mock(AXIdentifier="mc.spaces", AXChildren=[listing, button])
    display = Mock(AXIdentifier="mc.display", AXDisplayID=7, AXChildren=[spaces])
    other = Mock(AXIdentifier="mc.display", AXDisplayID=8, AXChildren=[])
    control = Mock(AXIdentifier="mc", AXChildren=[other, display])
    dock = Mock(AXChildren=[])
    framework = Mock(kAXErrorSuccess=0)
    framework.AXUIElementCreateApplication.return_value = dock
    apps = MagicMock()
    workspace = apps.NSWorkspace.sharedWorkspace.return_value

    def open_control(url: str) -> bool:
        if outcome == "stopped":
            stopped.set()
        if outcome != "missing":
            dock.AXChildren = [control]
        return True

    def press(element: Mock, action: str) -> int:
        if outcome == "added":
            listing.AXChildren.append(2)
        return 0

    workspace.openURL_.side_effect = open_control
    framework.AXUIElementPerformAction.side_effect = press
    monkeypatch.setattr(macos, "AX", framework)
    monkeypatch.setattr(macos, "AppKit", apps)
    monkeypatch.setattr(macos, "ax", Mock(attribute=getattr))
    monkeypatch.setattr(macos, "MISSION_CONTROL_SETTLE", 0)
    monkeypatch.setattr(macos, "MISSION_CONTROL_TIMEOUT", 0.05)
    monkeypatch.setattr(macos, "MISSION_CONTROL_POLL", 0.01)
    display_id = 7
    snapshot = None
    action = {"action": "create_desktop"}
    if outcome in ("switch", "delete", "changed"):
        listing.AXChildren = [1, 22, 3]
        snapshot = macos.Spaces(1, (1, 22, 3), (1, 3))
        assert snapshot.resolve("next", False) == 2
        assert snapshot.resolve("current", True) == 1
        switched = outcome == "switch"
        action = {
            "action": "switch_desktop" if switched else "delete_desktop",
            "desktop": 2,
        }
        after = (
            macos.Spaces(3, (1, 22, 3), (1, 3))
            if switched
            else macos.Spaces(1, (1, 22), (1,))
        )
        with pytest.raises(PlaywrightError):
            macos.Spaces(1, (1, 22), (1,)).resolve("current", True)
        monkeypatch.setattr(
            macos,
            "read_spaces",
            Mock(
                side_effect=[
                    snapshot,
                    after if outcome == "changed" else snapshot,
                    after,
                ]
            ),
        )
    task = macos.DesktopPage.manage_desktop(
        Mock(), display_id, action, snapshot, allowed, stopped
    )
    if outcome == "added":
        assert await task
    elif outcome == "unchanged":
        with pytest.raises(macos.Unanswered):
            await task
    elif outcome == "missing":
        with pytest.raises(PlaywrightError, match="did not appear"):
            await task
    elif outcome == "changed":
        with pytest.raises(PlaywrightError, match="changed"):
            await task
    elif outcome in ("switch", "delete"):
        assert await task
        framework.AXUIElementPerformAction.assert_called_once_with(
            3, "AXPress" if outcome == "switch" else "AXRemoveDesktop"
        )
        return
    else:
        assert not await task
    if outcome in ("added", "unchanged"):
        framework.AXUIElementPerformAction.assert_called_once_with(button, "AXPress")
    else:
        framework.AXUIElementPerformAction.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("approve_all", [False, True])
async def test_delete_desktop_is_independent_of_the_foreground_window(
    approve_all: bool,
) -> None:
    confirm = AsyncMock(return_value=False)
    desktop = Mock()
    desktop.foreground.return_value = 2
    desktop.action_hits = AsyncMock(return_value=())
    desktop.security_switch.return_value = None
    desktop.buttons_within.return_value = []
    desktop.presses_checkout.return_value = False
    runner = Executor("", "", Tabs([desktop]), AsyncMock(), confirm)
    runner.approves_all = approve_all
    runner.may_act.set()
    with patched_all("executor", DESKTOP=True, MACOS=True, WINDOWS=False):
        assert await runner.allowed({"action": "delete_desktop", "desktop": 2}, 1, 2)
    confirm.assert_not_awaited()


def test_desktop_display_tracks_only_the_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    displays = {7: (0, 0, 800, 600), 9: (-800, 0, 0, 600)}
    monkeypatch.setattr(macos, "active_displays", lambda: displays)
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.pointer_bar = Mock()
    page.pointer_bar.process.pid = 42
    page.pointer_bar.process.poll.return_value = None

    def window(pid: int, title: str, x: int) -> dict:
        return {
            "kCGWindowOwnerPID": pid,
            "kCGWindowName": title,
            "kCGWindowBounds": {"X": x, "Y": 20, "Width": 100, "Height": 40},
        }

    panel = window(42, macos.BAR_WINDOW_NAME, -80)
    windows = [
        window(42, "SGLive Request", 50),
        window(42, "SGLive Task Box", 20),
        window(43, macos.BAR_WINDOW_NAME, 30),
        panel,
    ]
    query = Mock(return_value=windows)
    monkeypatch.setattr(macos.Q, "CGWindowListCopyWindowInfo", query)
    assert page.desktop_display() == 9
    query.assert_called_once_with(
        macos.Q.kCGWindowListOptionAll, macos.Q.kCGNullWindowID
    )
    panel["kCGWindowBounds"]["X"] = 40
    assert page.desktop_display() == 7
    for candidates in (
        [panel, panel],
        [window(42, macos.BAR_WINDOW_NAME, 900)],
        windows[:-1],
    ):
        query.return_value = candidates
        with pytest.raises(PlaywrightError, match="target display"):
            page.desktop_display()
    displays.pop(9)
    assert page.desktop_display() == 7
