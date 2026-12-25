"""macOS asks for a permission, a password or the keychain in dialogs of its own: SGLive leaves them to the user."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.desktop.system_prompts import SYSTEM_PROMPT_MESSAGE, system_asks
from gateway.executor import checks, executor
from gateway.session import failures
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.desktop import macos

APPS = {
    5: "com.apple.TextEdit",
    6: "com.apple.SecurityAgent",
    7: "com.apple.UserNotificationCenter",
    8: "com.apple.loginwindow",
    9: None,
}
ON_MACOS = pytest.mark.skipif(sys.platform != "darwin", reason="macOS desktop")


def window(pid: int, *, side: int = 300, alpha: float = 1, layer: int = 0) -> dict:
    return {
        "kCGWindowOwnerPID": pid,
        "kCGWindowLayer": layer,
        "kCGWindowAlpha": alpha,
        "kCGWindowNumber": pid * 10,
        "kCGWindowBounds": {"X": 100, "Y": 100, "Width": side, "Height": side},
    }


@pytest.mark.parametrize(
    "front,windows,asks",
    [
        (5, [window(5)], False),
        (6, [], True),
        (5, [window(5), window(6)], True),  # it need not be the app in front
        (5, [window(5), window(7, layer=1000)], True),
        (5, [window(5), window(7, alpha=0)], False),
        (5, [window(5), window(7, side=1)], False),
        (5, [window(5), window(8, layer=2001), window(9)], False),
    ],
)
def test_a_system_prompt_is_known_by_the_process_of_its_window(
    front: int, windows: list[dict], asks: bool
) -> None:
    assert system_asks(front, windows, APPS.get) is asks


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """The windows of a pretend screen with TextEdit in front."""
    windows = [window(5)]
    front = Mock()
    front.processIdentifier.return_value = 5
    workspace = Mock()
    workspace.sharedWorkspace.return_value.frontmostApplication.return_value = front
    monkeypatch.setattr(macos.AppKit, "NSWorkspace", workspace)
    monkeypatch.setattr(macos, "on_screen_windows", lambda: list(windows))
    monkeypatch.setattr(macos, "bundle_id", APPS.get)
    monkeypatch.setattr(macos.Q, "CGEventTapIsEnabled", lambda tap: True)
    monkeypatch.setattr(macos.Q, "CGPreflightScreenCaptureAccess", lambda: True)
    monkeypatch.setattr(macos.AX, "AXIsProcessTrusted", lambda: True)
    return windows


def desktop_page(monkeypatch: pytest.MonkeyPatch) -> tuple:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = Mock(generation=0)
    page.hidden_process_id = None
    target = macos.Target(5, 50, (100, 100, 400, 400), 1, (0, 0, 800, 600), 0)
    monkeypatch.setattr(page, "foreground", lambda: target)
    return page, target


@ON_MACOS
@pytest.mark.parametrize("comes", ["never", "before", "during the capture"])
def test_no_picture_is_taken_while_macos_asks(
    screen: list[dict], monkeypatch: pytest.MonkeyPatch, comes: str
) -> None:
    page, target = desktop_page(monkeypatch)
    captures = []

    def capture(*_, **__) -> bytes:
        captures.append(1)
        if comes == "during the capture":
            screen.append(window(6))
        return b"picture"

    monkeypatch.setattr(macos, "screenshot", capture)
    if comes == "never":
        assert asyncio.run(page.screenshot(target=target)) == b"picture"
        return
    if comes == "before":
        screen.append(window(6))
    with pytest.raises(PlaywrightError, match="system dialog"):
        asyncio.run(page.screenshot(target=target))
    assert len(captures) == (0 if comes == "before" else 1)


@ON_MACOS
@pytest.mark.parametrize(
    "action",
    [
        {"action": "click", "x": 300, "y": 300},
        {"action": "key", "key": "Enter"},
        {"action": "type", "text": "hello"},
    ],
)
def test_nothing_is_done_when_the_dialog_came_after_the_look(
    screen: list[dict], monkeypatch: pytest.MonkeyPatch, action: dict
) -> None:
    page, target = desktop_page(monkeypatch)
    posted = Mock()
    monkeypatch.setattr(macos.Q, "CGEventPost", posted)
    page.check(target)
    screen.append(window(7, layer=1000))
    with pytest.raises(PlaywrightError, match="system dialog"):
        asyncio.run(page.act(target, action))
    posted.assert_not_called()


@ON_MACOS
@pytest.mark.parametrize("dialog", [True, False])
def test_a_routed_action_says_why_the_front_changed(
    screen: list[dict], monkeypatch: pytest.MonkeyPatch, dialog: bool
) -> None:
    """It has no later look that would say it, and the dialog can be in front by then."""
    page, target = desktop_page(monkeypatch)
    for module in (executor, checks):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", True)
    run = executor.Executor(
        "", "fake", executor.Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
    )
    run.may_act.set()
    monkeypatch.setattr(run, "is_risky", AsyncMock(return_value=False))
    monkeypatch.setattr(page, "action_hits", AsyncMock(return_value=()))
    monkeypatch.setattr(page, "security_switch", lambda *_: None)
    monkeypatch.setattr(page, "buttons_within", lambda *_: [])
    monkeypatch.setattr(page, "foreground", lambda: None)
    if dialog:
        screen.append(window(6))
    with pytest.raises(
        PlaywrightError, match="system dialog" if dialog else "Foreground window"
    ):
        asyncio.run(run.allowed({"action": "press_key", "key": "Command+S"}, target))


@ON_MACOS
def test_the_task_ends_and_says_why(
    screen: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    page, _ = desktop_page(monkeypatch)
    monkeypatch.setattr(page, "page_ready", AsyncMock(return_value=False))
    monkeypatch.setattr(page, "focus", lambda target: None)
    monkeypatch.setattr(page, "elements", AsyncMock(return_value=[]))
    monkeypatch.setattr(executor, "DESKTOP", True)
    monkeypatch.setattr(executor, "MACOS", True)
    screen.append(window(6))
    asked = []

    class Model(executor.Executor):
        async def deltas(self, client, image, text):
            asked.append(image)
            yield "done ok\n"

    run = Model(
        "", "fake", executor.Tabs([page]), AsyncMock(), AsyncMock(return_value=False)
    )
    run.may_act.set()
    with pytest.raises(PlaywrightError) as error:
        asyncio.run(run.run("Save"))
    assert str(error.value) == SYSTEM_PROMPT_MESSAGE
    assert failures.error_code(error.value) == "screen"
    assert asked == []
