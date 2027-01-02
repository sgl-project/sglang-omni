"""The colors of SGLive's windows, which are those of Voxt (Voxt/app/ui_tokens.go)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

BarTheme = Literal["light", "dark", "black"]
# WCAG asks this much of small text.
MIN_CONTRAST = 4.5


@dataclass(kw_only=True, frozen=True)
class BarColors:
    is_dark: bool
    face: str
    ink: str
    accent: str
    warning: str
    danger: str
    dictation: str

    @property
    def text(self) -> str:
        return mix(self.ink, self.face, 0.88)

    @property
    def secondary(self) -> str:
        return mix(self.ink, self.face, 0.7)

    @property
    def edge(self) -> str:
        return mix(self.ink, self.face, 0.14)

    @property
    def control(self) -> str:
        return mix(self.ink, self.face, 0.12)


def components(hex_color: str) -> tuple[float, float, float]:
    red, green, blue = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return red, green, blue


def mix(over: str, under: str, opacity: float) -> str:
    """One opaque color for a color that lies over another at this opacity."""
    return "#" + "".join(
        f"{round(int(over[i : i + 2], 16) * opacity + int(under[i : i + 2], 16) * (1 - opacity)):02x}"
        for i in (1, 3, 5)
    )


def contrast(one: str, other: str) -> float:
    def luminance(color: str) -> float:
        red, green, blue = (
            (
                channel / 12.92
                if channel <= 0.04045
                else ((channel + 0.055) / 1.055) ** 2.4
            )
            for channel in components(color)
        )
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    darker, lighter = sorted((luminance(one), luminance(other)))
    return (lighter + 0.05) / (darker + 0.05)


def legible(color: str, face: str, ink: str) -> str:
    """The color, or the nearest one toward the ink that can be read on the face."""
    return next(
        mixed
        for percent in range(0, 101, 5)
        if contrast(mixed := mix(ink, color, percent / 100), face) >= MIN_CONTRAST
    )


def bar_colors(theme: BarTheme, accent: str | None = None) -> BarColors:
    is_dark = theme != "light"
    face, ink = {
        "light": ("#ffffff", "#111111"),
        "dark": ("#232323", "#f2f2f2"),
        "black": ("#121212", "#ffffff"),
    }[theme]
    default_accent = "#5df0ce" if is_dark else "#007e68"
    return BarColors(
        is_dark=is_dark,
        face=face,
        ink=ink,
        accent=legible(accent, face, ink) if accent is not None else default_accent,
        warning="#ffb340" if is_dark else "#b86200",
        danger="#ff6961" if is_dark else "#d93025",
        dictation="#b3a3ff" if is_dark else "#6b4fd8",
    )


def colors_from(arguments: list[str]) -> BarColors:
    """The colors that the gateway starts the process of the bar with."""
    named = dict(zip(arguments, arguments[1:]))
    return bar_colors(named.get("--bar-theme", "dark"), named.get("--bar-color"))


COLORS = colors_from(sys.argv)
