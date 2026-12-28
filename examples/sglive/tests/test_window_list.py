"""What the executor reads about the windows in a desktop screenshot."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock, patch

import pytest
from gateway.desktop.window_list import (
    MAX_HIDDEN_APPS,
    MAX_WINDOWS,
    OpenApps,
    describe_windows,
)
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


REGULAR, ACCESSORY = 0, 1


class App:
    """Like the real ones in Python, where all have the same hash, so a dict would compare them one by one."""

    def __init__(self, pid: int, name: str, policy: int = REGULAR) -> None:
        self.pid, self.name, self.policy, self.asked = pid, name, policy, 0

    def __hash__(self) -> int:
        return 1

    def __eq__(self, other: object) -> bool:
        raise AssertionError("applications are compared in Python")

    def processIdentifier(self) -> int:
        return self.pid

    def localizedName(self) -> str:
        return self.name

    def activationPolicy(self) -> int:
        self.asked += 1
        return self.policy


class Running(list):
    """An NSArray of applications."""

    def isEqualToArray_(self, other: Running) -> bool:
        return [id(app) for app in self] == [id(app) for app in other]


def read_apps(apps: OpenApps, *running: App, windows: tuple[dict, ...] = ()):
    find = {app.pid: app for app in running}.get
    return apps.read(Running(running), windows, REGULAR, find)


def test_applications_are_asked_again_only_when_their_list_changes() -> None:
    apps, notes, helper = OpenApps(), App(1, "Notes"), App(9, "Helper", ACCESSORY)
    for _ in range(3):
        assert read_apps(apps, notes, helper, windows=(UNDER,)) == {1: "Notes"}
    assert (notes.asked, helper.asked) == (1, 1)
    assert read_apps(apps, notes, helper, App(3, "Mail")) == {1: "Notes", 3: "Mail"}


def test_a_process_number_that_returns_belongs_to_the_new_application() -> None:
    apps = OpenApps()
    assert read_apps(apps, App(1, "Notes")) == {1: "Notes"}
    assert read_apps(apps, App(1, "Mail")) == {1: "Mail"}


def test_an_application_that_gets_its_dock_icon_late_is_found_with_its_window() -> None:
    apps, notes, helper = OpenApps(), App(1, "Notes", ACCESSORY), App(9, "", ACCESSORY)
    assert read_apps(apps, notes, helper) == {}
    notes.policy = REGULAR
    assert read_apps(apps, notes, helper, windows=(UNDER,)) == {1: "Notes"}
    assert helper.asked == 1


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

    apps = Running(App(pid, name) for pid, name in APPS.items())
    workspace = Mock()
    workspace.sharedWorkspace.return_value.runningApplications.return_value = apps
    monkeypatch.setattr(
        macos.AppKit, "NSArray", Mock(arrayWithArray_=lambda array: array)
    )
    read = Mock(return_value=[FRONT, UNDER])
    monkeypatch.setattr(macos.AppKit, "NSWorkspace", workspace)
    monkeypatch.setattr(macos, "front_app", lambda: apps[1])
    monkeypatch.setattr(macos, "is_chromium", lambda pid: False)
    monkeypatch.setattr(macos.ax, "attribute", lambda element, name: None)
    monkeypatch.setattr(macos, "active_displays", lambda: {1: DISPLAY})
    monkeypatch.setattr(macos, "on_screen_windows", read)
    page = object.__new__(macos.DesktopPage)
    page.monitor, page.asked, page.building = Mock(generation=0), set(), set()
    page.open_apps = OpenApps()
    page.foreground()
    text = page.windows_on_screen(GRID)
    assert page.windows_on_screen(GRID) == text
    assert [app.asked for app in apps] == [1, 1, 1]
    assert "TextEdit: 100 100 600 900 (active)\nNotes:" in text
    assert text.endswith("no window on screen: Mail")
    read.assert_called_once_with()
