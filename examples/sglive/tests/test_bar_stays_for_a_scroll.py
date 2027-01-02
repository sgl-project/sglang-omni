"""A scroll under the floating bar passes through it, so the bar and its boxes do not flash."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import pytest

if sys.platform != "darwin":
    pytest.skip("AppKit is only on macOS", allow_module_level=True)

from approved_desktop import CONNECTED, MIC, Desktop
from gateway.bar.state import Bar
from gateway.desktop import macos


def test_a_passing_lock_keeps_the_bar_and_lets_the_pointer_through() -> None:
    bar = Bar(chinese=True)
    bar.apply({"type": "session_state", "connected": True})
    view = bar.apply({"type": "pointer_lock", "id": 1, "pass_through": True})
    assert view.interactive and view.pointer_passes and view.pointer_ack_id == 1
    view = bar.apply({"type": "pointer_unlock", "id": 1})
    assert view.interactive and not view.pointer_passes
    view = bar.apply({"type": "pointer_lock", "id": 2})
    assert not view.interactive and not view.pointer_passes


def test_the_mac_windows_stay_for_a_scroll(monkeypatch: pytest.MonkeyPatch) -> None:
    desktop = Desktop(monkeypatch)

    def scenario() -> None:
        desktop.event(CONNECTED)
        desktop.event(MIC)
        desktop.ask("整理前两份报告")
        desktop.tick()
        desktop.panel.orderOut_.reset_mock()
        desktop.panel.setIgnoresMouseEvents_.reset_mock()
        redraw = desktop.refresh
        desktop.event({"type": "pointer_lock", "id": 1, "pass_through": True})
        # The acknowledgement waits on a timer of its own, which this desktop keeps as the last one.
        assert desktop.refresh is not redraw
        desktop.refresh = redraw
        desktop.panel.orderOut_.assert_not_called()
        desktop.panel.setIgnoresMouseEvents_.assert_called_with(True)
        assert desktop.input_box is not None
        desktop.event({"type": "pointer_unlock", "id": 1})
        desktop.panel.setIgnoresMouseEvents_.assert_called_with(False)

    desktop.run(scenario)


def test_a_scroll_under_the_bar_does_not_ask_it_to_hide() -> None:
    async def run() -> None:
        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.pointer_bar = Mock(lock_pointer=AsyncMock(return_value=7))
        page.panel_overlaps = Mock(return_value=True)
        page.check = Mock()
        page.focus = Mock(return_value=9)
        scroll = {"action": "scroll", "x": 500, "y": 500, "dy": 3}
        async with page.pointer_guard(Mock(), scroll):
            pass
        page.pointer_bar.lock_pointer.assert_awaited_once_with(pass_through=True)
        page.pointer_bar.unlock_pointer.assert_called_once_with(7)

    asyncio.run(run())
