"""What the executor reads about the windows in a desktop screenshot."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock, patch

import pytest
from gateway.desktop.window_list import MAX_HIDDEN_APPS, MAX_WINDOWS, describe_windows
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patched_all
from test_tasks import ScriptedMac

DISPLAY = (0, 0, 1000, 500)
GRID = (1000, 1000)
APPS = {1: "Notes", 2: "TextEdit", 3: "Mail"}


def window(pid: int, left: float, top: float, right: float, bottom: float, **values):
    bounds = {"X": left, "Y": top, "Width": right - left, "Height": bottom - top}
    return {
        "kCGWindowNumber": pid * 10,
        "kCGWindowOwnerPID": pid,
        "kCGWindowOwnerName": f"process {pid}",
        "kCGWindowName": "Salary of Dana",
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1,
        "kCGWindowBounds": bounds,
        **values,
    }


FRONT = window(2, 100, 50, 600, 450)
UNDER = window(1, 150, 100, 550, 400)


def test_windows_are_listed_front_to_back_without_their_titles() -> None:
    beside = window(3, 500, 100, 1000, 400)
    assert describe_windows([FRONT, UNDER, beside], 20, DISPLAY, GRID, APPS) == (
        "\nWindows from front to back, as X1 Y1 X2 Y2:\n"
        "TextEdit: 100 100 600 900 (active)\n"
        "Notes: 150 200 550 800 (mostly covered)\n"
        "Mail: 500 200 1000 800"
    )


def test_places_are_in_the_coordinates_of_the_model() -> None:
    beyond = window(1, 1900, -50, 2500, 250)
    text = describe_windows(
        [window(2, 1000, 0, 1500, 250), beyond],
        20,
        (1000, 0, 2000, 500),
        (1280, 640),
        APPS,
    )
    assert "TextEdit: 0 0 640 320 (active)\nNotes: 1152 0 1280 320" in text


def test_an_open_application_without_a_window_is_named() -> None:
    text = describe_windows([FRONT, UNDER], 20, DISPLAY, GRID, APPS)
    assert text.endswith("\nOpen, but no window on screen: Mail")


@pytest.mark.parametrize(
    "windows",
    [
        [],
        [FRONT],
        [FRONT, window(9, 0, 0, 900, 400)],
        [FRONT, window(1, 0, 0, 900, 24, kCGWindowLayer=25)],
        [FRONT, window(1, 0, 0, 900, 400, kCGWindowAlpha=0)],
        [FRONT, window(1, 0, 0, 1, 1)],
        [FRONT, window(1, 1100, 0, 1900, 400)],
    ],
)
def test_a_single_window_adds_nothing(windows: list[dict]) -> None:
    assert describe_windows(windows, 20, DISPLAY, GRID, APPS) == ""


def test_an_application_on_another_display_is_not_called_hidden() -> None:
    windows = [FRONT, UNDER, window(3, 1100, 0, 1900, 400)]
    assert "Mail" not in describe_windows(windows, 20, DISPLAY, GRID, APPS)


def test_the_list_has_a_limit() -> None:
    apps = {pid: f"App {pid}" for pid in range(1, 60)}
    windows = [window(pid, pid, 0, 400 + pid, 400) for pid in range(1, 30)]
    text = describe_windows(windows, 10, DISPLAY, GRID, apps)
    *shown, hidden = text.splitlines()[2:]
    assert len(shown) == MAX_WINDOWS
    assert hidden.count("App") == MAX_HIDDEN_APPS and "App 30," in hidden


@pytest.mark.parametrize(
    "model, size", [("Qwen/Qwen3.8-27B", (1000, 1000)), ("kimi-k3", (1280, 720))]
)
def test_a_step_on_a_mac_names_the_windows(model: str, size: tuple[int, int]) -> None:
    page = ScriptedMac("Notes")
    agent = Executor("", model, Tabs([page]), AsyncMock(), AsyncMock())
    agent.image_size = (1280, 720)
    with (
        patched_all("executor", DESKTOP=True, MACOS=True),
        patch.object(page, "windows_on_screen", Mock(return_value="\nWINDOWS")) as read,
    ):
        text = asyncio.run(agent.step_text("Save it", []))
    assert "Active window: Notes\nWINDOWS\n" in text
    read.assert_called_once_with(size)


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the applications of a Mac")
def test_the_list_needs_no_read_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    from gateway.desktop import macos

    apps = []
    for pid, name in APPS.items():
        app = Mock()
        app.processIdentifier.return_value = pid
        app.localizedName.return_value = name
        app.activationPolicy.return_value = (
            macos.AppKit.NSApplicationActivationPolicyRegular
        )
        apps.append(app)
    workspace = Mock()
    workspace.sharedWorkspace.return_value.runningApplications.return_value = apps
    read = Mock(return_value=[FRONT, UNDER])
    monkeypatch.setattr(macos.AppKit, "NSWorkspace", workspace)
    monkeypatch.setattr(macos, "front_app", lambda: apps[1])
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(macos.ax, "attribute", lambda element, name: None)
    monkeypatch.setattr(macos, "active_displays", lambda: {1: DISPLAY})
    monkeypatch.setattr(macos, "on_screen_windows", read)
    page = object.__new__(macos.DesktopPage)
    page.monitor, page.asked, page.building = Mock(generation=0), set(), set()
    page.foreground()
    text = page.windows_on_screen(GRID)
    assert "TextEdit: 100 100 600 900 (active)\nNotes:" in text
    assert text.endswith("no window on screen: Mail")
    read.assert_called_once_with()


SAVE = {"role": "button", "name": "Save"}
NO_CONTROLS = "Controls:\nnone here; write click X Y NAME\n"


@pytest.mark.parametrize(
    "model, desktop, client, controls, expected",
    [
        ("deepseek-test", True, False, [], NO_CONTROLS),
        ("deepseek-test", True, False, [SAVE], "#1 button Save\n"),
        ("deepseek-test", True, True, [], ""),
        ("deepseek-test", False, False, [], ""),
        ("anthropic/claude-sonnet-5-5", True, False, [], ""),
    ],
)
def test_a_kept_screen_without_controls_says_so(
    model: str, desktop: bool, client: bool, controls: list[dict], expected: str
) -> None:
    agent = Executor("", model, Tabs([ScriptedMac("Notes")]), AsyncMock(), AsyncMock())
    with (
        patched_all("executor", DESKTOP=desktop, CLIENT=client, MACOS=False),
        patch.object(agent, "offers", AsyncMock(return_value=("", "", ""))),
        patch.object(agent, "page_controls", AsyncMock(return_value="")),
        patch.object(Tabs, "describe_for_executor", AsyncMock(return_value="")),
    ):
        text = asyncio.run(agent.step_text("Save it", [], controls=controls))
    assert expected in text
    assert ("none here" in text) == expected.startswith("Controls:")
