"""Configuration limits and macOS window identity for parallel tasks."""

import asyncio
import sys
from unittest.mock import Mock

import pytest
from gateway import config
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.desktop import accessibility as ax
    from gateway.desktop import macos, macos_input
    from gateway.parallel import macos as windows_api


def test_parallel_tasks_require_a_local_isolated_session():
    assert config.Settings().max_active_tasks == 1
    assert config.from_command_line(["--max-active-tasks", "2"]).max_active_tasks == 2
    for options in (
        {"host": "0.0.0.0"},
        {"headed": True},
        {"client_screen": True},
        {"cdp_port": 9222},
    ):
        with pytest.raises(ValueError):
            config.Settings(max_active_tasks=2, **options)


def test_supervised_parallel_desktop_uses_an_external_controller() -> None:
    options = ["--supervised", "--max-active-tasks", "2"]
    desktop = [*options, "--desktop"]
    if sys.platform == "darwin":
        settings = config.from_command_line(desktop)
        assert (
            settings.supervised and settings.desktop and settings.max_active_tasks == 2
        )
    else:
        with pytest.raises(SystemExit):
            config.from_command_line(desktop)
    for arguments in (
        [*options, "--client-screen"],
        [*desktop, "--native-client"],
        [*desktop, "--port", "8900"],
        [*desktop, "--host", "127.0.0.1"],
        options,
    ):
        with pytest.raises(SystemExit):
            config.from_command_line(arguments)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS screen capture")
def test_window_capture_shares_timeout_between_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content, image = Mock(), Mock()
    target = macos.WindowTarget(42, 7, (0, 0, 100, 100), 1, (0, 0, 100, 100), 0)
    display = Mock()
    display.displayID.return_value = target.display_id
    status_bar = Mock()
    status_bar.windowID.return_value = 7
    status_bar.owningApplication.return_value.processID.return_value = 42
    shareable = Mock(displays=lambda: [display], windows=lambda: [status_bar])
    content.result.return_value = (shareable, None)
    image.result.side_effect = TimeoutError
    monkeypatch.setattr(macos, "SC", Mock())
    monkeypatch.setattr(macos, "Future", Mock(side_effect=[content, image]))
    monkeypatch.setattr(macos, "time", Mock(monotonic=Mock(side_effect=[0, 0, 0.75])))

    with pytest.raises(PlaywrightError, match="timed out"):
        asyncio.run(
            macos.DesktopPage.screenshot(
                Mock(hidden_process_id=42), target=target, timeout=1000
            )
        )
    capture = macos.SC.SCContentFilter.alloc.return_value
    capture.initWithDesktopIndependentWindow_.assert_called_once_with(status_bar)
    stream = macos.SC.SCStreamConfiguration.new.return_value
    stream.setScalesToFit_.assert_called_once_with(True)
    stream.setIgnoreShadowsSingleWindow_.assert_called_once_with(True)
    capture.initWithDisplay_excludingWindows_.assert_not_called()
    content.result.assert_called_once_with(timeout=1)
    image.result.assert_called_once_with(timeout=0.25)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS window list")
def test_parallel_window_with_identical_bounds(monkeypatch) -> None:
    bounds = {"X": 0, "Y": 0, "Width": 600, "Height": 400}
    windows = [
        {
            "kCGWindowOwnerPID": 7,
            "kCGWindowLayer": 0,
            "kCGWindowNumber": number,
            "kCGWindowBounds": bounds,
            "kCGWindowName": title,
        }
        for number, title in [(1, "A"), (2, "B")]
    ]
    app, first, second = object(), object(), object()
    titles = {first: "A", second: "B"}
    monkeypatch.setattr(windows_api, "on_screen_windows", lambda: windows)
    monkeypatch.setattr(windows_api, "active_displays", lambda: {1: (0, 0, 900, 700)})
    monkeypatch.setattr(windows_api.AX, "AXUIElementCreateApplication", lambda pid: app)
    monkeypatch.setattr(ax, "bounds", lambda w: (0, 0, 600, 400))
    monkeypatch.setattr(
        ax,
        "attribute",
        lambda w, key: list(titles) if key == "AXWindows" else titles[w],
    )
    page = object.__new__(windows_api.WindowPage)
    page.pid, page.window, page.window_element = 7, 2, None
    page.app = Mock()
    page.app.isTerminated.return_value = False
    page.monitor = Mock(window_generations={}, generation=0)
    page.foreground()
    assert page.window_element is second

    for title in ("A", None):
        windows[1]["kCGWindowName"] = title
        with pytest.raises(PlaywrightError, match="uniquely"):
            page.foreground()
    windows[1]["kCGWindowName"] = "B"
    titles[first] = "B"
    with pytest.raises(PlaywrightError, match="uniquely"):
        page.foreground()
    titles[second] = "A"
    with pytest.raises(PlaywrightError, match="uniquely"):
        page.foreground()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS input monitor")
def test_background_input_only_invalidates_its_process(monkeypatch):
    q = macos_input.Q
    monitor = windows_api.WindowMonitor.__new__(windows_api.WindowMonitor)
    monitor.generation = 0
    monitor.ignored_process_id = monitor.client_process_id = None
    monitor.callback = Mock()
    monitor.window_generations = {11: 0, 22: 0}
    event = q.CGEventCreate(None)
    for pid, expected in [
        (11, {11: 1, 22: 0}),
        (33, {11: 1, 22: 0}),
        (None, {11: 3, 22: 3}),
    ]:
        monkeypatch.setattr(macos_input, "process_at", lambda x, y: pid)
        monitor.receive(None, q.kCGEventLeftMouseDown, event, None)
        assert monitor.window_generations == expected
    monitor.receive(None, q.kCGEventTapDisabledByUserInput, event, None)
    assert monitor.window_generations == {11: 4, 22: 4}
