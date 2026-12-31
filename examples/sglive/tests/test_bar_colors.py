"""The colors of the status bar: readable on each face, and passed on to its process."""

from __future__ import annotations

import asyncio
import subprocess
from unittest.mock import Mock

import pytest
from gateway import config
from gateway.bar.colors import bar_colors, colors_from, contrast
from gateway.session import bar_control
from gateway.session.gateway import Gateway


@pytest.mark.parametrize("theme", ["light", "dark", "black"])
@pytest.mark.parametrize("accent", [None, "#000000", "#ffffff", "#0000ff", "#ffe14d"])
def test_text_and_accent_can_be_read_on_the_face(
    theme: str, accent: str | None
) -> None:
    colors = bar_colors(theme, accent)
    for color in (colors.text, colors.secondary, colors.accent):
        assert contrast(color, colors.face) >= 4.5, color


def test_a_readable_accent_is_kept() -> None:
    assert bar_colors("dark", "#ff7ab8").accent == "#ff7ab8"


def start_bar() -> None:
    async def run() -> None:
        gateway = Gateway()
        gateway.start_bar()
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("theme", ["light", "black"])
def test_the_bar_starts_with_the_colors_of_the_settings(
    monkeypatch: pytest.MonkeyPatch, theme: str
) -> None:
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(bar_control, "BarProcess", Mock())
    chosen = bar_control.settings.model_copy(
        update={"bar_theme": theme, "bar_color": "#c2185b"}
    )
    monkeypatch.setattr(bar_control, "settings", chosen)
    start_bar()
    assert colors_from(start.call_args.args[0]) == bar_colors(theme, "#c2185b")


@pytest.mark.parametrize(
    "platform,large,enabled",
    [
        ("darwin", False, False),
        ("darwin", True, True),
        ("win32", True, True),
        ("win32", False, False),
    ],
)
def test_large_bar_is_opt_in_on_both_desktops(
    monkeypatch: pytest.MonkeyPatch, platform: str, large: bool, enabled: bool
) -> None:
    chosen = config.from_command_line(["--large-bar"] if large else [])
    monkeypatch.setattr(bar_control, "settings", chosen)
    monkeypatch.setattr(bar_control.sys, "platform", platform)
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(bar_control, "BarProcess", Mock())
    start_bar()
    args = start.call_args.args[0]
    assert ("--large-bar" in args) is enabled
    assert args[args.index("--bar-font") + 1] == chosen.bar_font
