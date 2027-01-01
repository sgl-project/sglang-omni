"""The font of the macOS status bar, which is the reading font of Voxt (Voxt/internal/settings/font.go)."""

from __future__ import annotations

import sys

import AppKit


def bar_font_name(arguments: list[str]) -> str:
    name = "--bar-font"
    return arguments[arguments.index(name) + 1] if name in arguments else "serif"


FONT_NAME = bar_font_name(sys.argv)
BAR_SCALE = 1.25 if "--large-bar" in sys.argv else 1


def bar_points(size: int) -> int:
    """The Mac bar and its text grow together, in screen points."""
    return round(size * BAR_SCALE)


def bar_font(size: float, is_medium: bool = False) -> AppKit.NSFont:
    size *= BAR_SCALE
    weight = AppKit.NSFontWeightMedium if is_medium else AppKit.NSFontWeightRegular
    if FONT_NAME == "serif":
        # Charter has no Chinese, and neither font has a medium weight.
        latin, chinese = (
            AppKit.NSFontDescriptor.fontDescriptorWithName_size_(name, size)
            for name in ("Charter-Roman", "STSongti-SC-Regular")
        )
        return AppKit.NSFont.fontWithDescriptor_size_(
            latin.fontDescriptorByAddingAttributes_(
                {AppKit.NSFontCascadeListAttribute: [chinese]}
            ),
            size,
        )
    elif FONT_NAME == "mono":
        return AppKit.NSFont.monospacedSystemFontOfSize_weight_(size, weight)
    else:
        return AppKit.NSFont.systemFontOfSize_weight_(size, weight)
