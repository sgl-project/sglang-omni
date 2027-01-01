"""macOS and Windows ask for permissions, passwords or credentials in system dialogs: SGLive leaves them to the user."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.desktop.system_prompts import (
    SYSTEM_PROMPT_MESSAGE,
    WINDOWS_SYSTEM_PROMPT_MESSAGE,
    system_asks,
    windows_system_asks,
)
from gateway.executor import browser, checks, executor
from gateway.session import failures
from PIL import Image
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.desktop import macos
elif sys.platform == "win32":
    from gateway.desktop import windows as windows_desktop

APPS = {
    5: "com.apple.TextEdit",
    6: "com.apple.SecurityAgent",
    7: "com.apple.UserNotificationCenter",
    8: "com.apple.loginwindow",
    9: None,
}
WINDOWS_APPS = {
    5: "notepad.exe",
    6: "C:\\Windows\\System32\\consent.exe",
    7: "CredDialogHost.exe",
    8: "CHXSmartScreen.exe",
    9: "LockApp.exe",
    10: "ShellExperienceHost.exe",
    11: "SecHealthUI.exe",
    12: None,
}
ON_MACOS = pytest.mark.skipif(sys.platform != "darwin", reason="macOS desktop")
ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")


def win_window(
    pid: int,
    *,
    hosted_pid: int | None = None,
    class_name: str = "",
    side: int = 300,
    visible: bool = True,
    minimized: bool = False,
    cloaked: bool = False,
) -> dict:
    return {
        "hwnd": pid * 10,
        "pid": pid,
        "hosted_pid": hosted_pid,
        "class_name": class_name,
        "visible": visible,
        "minimized": minimized,
        "cloaked": cloaked,
        "width": side,
        "height": side,
    }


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
    page.screen_stream = Mock(generation=0)
    page.building = set()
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


@pytest.mark.parametrize(
    "front,front_class,windows,secure_desktop,asks",
    [
        (5, None, [win_window(5)], False, False),
        (6, None, [], False, True),
        (5, "Credential Dialog Xaml Host", [win_window(5)], False, True),
        (
            5,
            None,
            [
                win_window(5),
                win_window(5, class_name="Credential Dialog Xaml Host"),
            ],
            False,
            True,
        ),
        (
            5,
            None,
            [
                win_window(5),
                win_window(5, class_name="Credential Dialog Xaml Host", cloaked=True),
            ],
            False,
            False,
        ),
        (5, None, [win_window(5), win_window(6)], False, True),
        (5, None, [win_window(5), win_window(7)], False, True),
        (5, None, [win_window(5), win_window(8)], False, True),
        (
            5,
            None,
            [
                win_window(5),
                win_window(12, hosted_pid=8, class_name="ApplicationFrameWindow"),
            ],
            False,
            True,
        ),
        (
            5,
            None,
            [
                win_window(5),
                win_window(
                    12,
                    hosted_pid=8,
                    class_name="ApplicationFrameWindow",
                    cloaked=True,
                ),
            ],
            False,
            False,
        ),
        (5, None, [win_window(5), win_window(7, cloaked=True)], False, False),
        (5, None, [win_window(5), win_window(7, minimized=True)], False, False),
        (5, None, [win_window(5), win_window(7, visible=False)], False, False),
        (5, None, [win_window(5), win_window(7, side=1)], False, False),
        (
            5,
            None,
            [
                win_window(5),
                win_window(9),
                win_window(10),
                win_window(11),
                win_window(12),
            ],
            False,
            False,
        ),
        (5, None, [win_window(5)], True, True),
    ],
)
def test_a_windows_system_prompt_is_known_by_its_process_or_secure_desktop(
    front: int,
    front_class: str | None,
    windows: list[dict],
    secure_desktop: bool,
    asks: bool,
) -> None:
    assert (
        windows_system_asks(
            front,
            windows,
            WINDOWS_APPS.get,
            front_class=front_class,
            secure_desktop=secure_desktop,
        )
        is asks
    )


@pytest.fixture
def windows_screen(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Pretend Windows desktop with Notepad in front on the normal desktop."""
    state = {"front_hwnd": 50, "windows": [win_window(5)], "secure": False}
    hwnd_pids = {50: 5, 60: 6, 70: 7}
    monkeypatch.setattr(windows_desktop, "is_secure_desktop", lambda: state["secure"])
    monkeypatch.setattr(
        windows_desktop, "on_screen_windows", lambda: list(state["windows"])
    )
    monkeypatch.setattr(
        windows_desktop, "window_process_id", lambda hwnd: hwnd_pids.get(hwnd)
    )
    monkeypatch.setattr(windows_desktop, "window_class_name", lambda hwnd: None)
    monkeypatch.setattr(
        windows_desktop,
        "process_name",
        lambda pid, cache=None: WINDOWS_APPS.get(pid),
    )
    return state


def windows_desktop_page(monkeypatch: pytest.MonkeyPatch, state: dict) -> tuple:
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    page.monitor = None
    page.no_controls = set()
    mouse_ctrl = Mock()
    keyboard_ctrl = Mock()
    mouse_obj = windows_desktop.DesktopMouse.__new__(windows_desktop.DesktopMouse)
    mouse_obj.controller = mouse_ctrl
    mouse_obj.size = (1280, 720)
    mouse_obj.guard = page.leave_system_prompts
    mouse_obj.bar = None
    keyboard_obj = windows_desktop.DesktopKeyboard.__new__(
        windows_desktop.DesktopKeyboard
    )
    keyboard_obj.controller = keyboard_ctrl
    keyboard_obj.guard = page.leave_system_prompts
    page.mouse = mouse_obj
    page.keyboard = keyboard_obj
    monkeypatch.setattr(page, "front_window", lambda: state["front_hwnd"])
    return page, mouse_ctrl, keyboard_ctrl


@ON_WINDOWS
@pytest.mark.parametrize(
    "comes", ["never", "before", "during the capture", "secure desktop on error"]
)
def test_no_picture_is_taken_while_windows_asks(
    windows_screen: dict, monkeypatch: pytest.MonkeyPatch, comes: str
) -> None:
    page, _, _ = windows_desktop_page(monkeypatch, windows_screen)
    captures = []

    def capture() -> Image.Image:
        captures.append(1)
        if comes == "during the capture":
            windows_screen["windows"].append(win_window(7))
        elif comes == "secure desktop on error":
            windows_screen["secure"] = True
            raise OSError("screen grab failed")
        return Image.new("RGB", (1280, 720))

    monkeypatch.setattr(windows_desktop.ImageGrab, "grab", capture)
    if comes == "never":
        assert asyncio.run(page.screenshot())
        return
    if comes == "before":
        windows_screen["windows"].append(win_window(6))
    with pytest.raises(PlaywrightError, match="system dialog"):
        asyncio.run(page.screenshot())
    assert len(captures) == (0 if comes == "before" else 1)


@ON_WINDOWS
@pytest.mark.parametrize(
    "kind", ["click", "dblclick", "drag", "wheel", "key", "type", "open_app"]
)
def test_nothing_is_done_on_windows_when_a_system_dialog_shows(
    windows_screen: dict, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    page, mouse_ctrl, keyboard_ctrl = windows_desktop_page(monkeypatch, windows_screen)
    swap = Mock()
    monkeypatch.setattr(windows_desktop, "swap_clipboard", swap)
    windows_screen["windows"].append(win_window(7))

    async def run() -> None:
        if kind == "click":
            await page.mouse.click(300, 300)
        elif kind == "dblclick":
            await page.mouse.dblclick(300, 300)
        elif kind == "drag":
            await page.mouse.drag(100, 100, 300, 300)
        elif kind == "wheel":
            await page.mouse.wheel(0, 120)
        elif kind == "key":
            await page.keyboard.press("Enter")
        elif kind == "type":
            await page.keyboard.type("hello")
        elif kind == "open_app":
            await page.open_app("notepad")

    with pytest.raises(PlaywrightError, match="system dialog"):
        asyncio.run(run())
    mouse_ctrl.press.assert_not_called()
    mouse_ctrl.click.assert_not_called()
    mouse_ctrl.scroll.assert_not_called()
    keyboard_ctrl.press.assert_not_called()
    keyboard_ctrl.type.assert_not_called()
    swap.assert_not_called()


@ON_WINDOWS
@pytest.mark.parametrize("dialog", [True, False])
def test_windows_routed_action_says_why_the_front_changed(
    windows_screen: dict, monkeypatch: pytest.MonkeyPatch, dialog: bool
) -> None:
    """A routed Windows action reports a system dialog instead of a generic foreground change."""
    page, _, _ = windows_desktop_page(monkeypatch, windows_screen)
    for module in (executor, checks):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
    run = executor.Executor(
        "", "fake", executor.Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
    )
    run.may_act.set()
    monkeypatch.setattr(run, "is_risky", AsyncMock(return_value=False))
    windows_screen["front_hwnd"] = 60 if dialog else 99
    if dialog:
        windows_screen["windows"].append(win_window(6))
    with pytest.raises(
        PlaywrightError, match="system dialog" if dialog else "Foreground window"
    ):
        asyncio.run(run.allowed({"action": "press_key", "key": "Control+S"}, 50))


@ON_WINDOWS
def test_windows_task_ends_and_says_why(
    windows_screen: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    page, _, _ = windows_desktop_page(monkeypatch, windows_screen)
    monkeypatch.setattr(page, "elements", AsyncMock(return_value=[]))
    monkeypatch.setattr(page, "title", AsyncMock(return_value="Notepad"))
    for module in (executor, browser):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
    windows_screen["windows"].append(win_window(6))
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
    assert str(error.value) == WINDOWS_SYSTEM_PROMPT_MESSAGE
    assert failures.error_code(error.value) == "screen"
    assert asked == []


@ON_WINDOWS
def test_windows_process_name_falls_back_to_snapshot_for_elevated_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Elevated processes such as consent.exe deny OpenProcess and resolve via Toolhelp32."""
    kernel32 = Mock()
    kernel32.OpenProcess.return_value = 0
    monkeypatch.setattr(windows_desktop, "kernel32", kernel32)
    snapshot = Mock(return_value={6: "consent.exe", 7: "CredDialogHost.exe"})
    monkeypatch.setattr(windows_desktop, "snapshot_process_names", snapshot)
    cache: list[dict[int, str] | None] = [None]
    assert windows_desktop.process_name(6, cache) == "consent.exe"
    assert windows_desktop.process_name(7, cache) == "CredDialogHost.exe"
    snapshot.assert_called_once()


@ON_WINDOWS
@pytest.mark.parametrize(
    "station,desktop_handle,desktop_name,expected",
    [
        ("Service-0x0-3e7$", 0, None, False),
        ("WinSta0", 100, "Default", False),
        ("WinSta0", 0, None, True),
        ("WinSta0", 100, "Winlogon", True),
    ],
)
def test_windows_is_secure_desktop_checks_station_and_input_desktop(
    monkeypatch: pytest.MonkeyPatch,
    station: str,
    desktop_handle: int,
    desktop_name: str | None,
    expected: bool,
) -> None:
    user32 = Mock()
    user32.GetProcessWindowStation.return_value = 1
    user32.OpenInputDesktop.return_value = desktop_handle
    monkeypatch.setattr(windows_desktop, "user32", user32)
    names = {1: station, 100: desktop_name}
    monkeypatch.setattr(windows_desktop, "user_object_name", names.get)
    assert windows_desktop.is_secure_desktop() is expected
    if desktop_handle:
        user32.CloseDesktop.assert_called_once_with(desktop_handle)
    else:
        user32.CloseDesktop.assert_not_called()


@ON_WINDOWS
def test_windows_hosted_uwp_process_id_reads_core_window_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active ApplicationFrameWindow hosts expose their UWP app pid on the child CoreWindow."""
    user32 = Mock()
    user32.FindWindowExW.return_value = 900

    def get_pid(window: int, out_pid) -> int:
        out_pid._obj.value = 8 if window == 900 else 12
        return 1

    user32.GetWindowThreadProcessId.side_effect = get_pid
    monkeypatch.setattr(windows_desktop, "user32", user32)

    assert windows_desktop.hosted_uwp_process_id(500, "ApplicationFrameWindow") == 8
    user32.FindWindowExW.assert_called_once_with(
        500, 0, "Windows.UI.Core.CoreWindow", None
    )
    assert windows_desktop.hosted_uwp_process_id(500, "Notepad") is None
