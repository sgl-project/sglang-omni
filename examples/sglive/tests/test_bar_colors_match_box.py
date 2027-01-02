"""The floating bar of macOS has the colors of the input box under it."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "darwin":
    pytest.skip("AppKit is only on macOS", allow_module_level=True)

from approved_desktop import CONNECTED, MIC, Desktop
from gateway.bar import macos as bar_macos
from gateway.bar.colors import COLORS


def test_the_bar_is_as_dark_as_the_box_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = Desktop(monkeypatch)

    def scenario() -> None:
        desktop.event(CONNECTED)
        desktop.event(MIC)
        desktop.ask("整理前两份报告")
        desktop.speak("打开网站")
        desktop.tick()
        glass = desktop.input_box.box.panel.contentView().subviews()[0]
        box = glass.subviews()[0]
        tint = desktop.capsule.subviews()[1]
        colors = [view.layer().backgroundColor() for view in (box, tint)]
        assert bar_macos.Quartz.CGColorEqualToColor(*colors)
        assert bar_macos.CAPSULE_INK == COLORS.text

    desktop.run(scenario)
