"""Measure complete native confirmation text and its bounded scroll viewport."""

from __future__ import annotations

import sys

import pytest
from gateway.bar.state import Bar, Phase

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import fonts
    from gateway.bar.confirmation import ConfirmationContent
    from gateway.bar.macos import confirmation_panel_frame, with_room

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")
LONG_TARGET = "Permanently delete this repository and all of its data"
GUIDANCE = 'Say "confirm" or "cancel"'


@pytest.fixture
def content() -> ConfirmationContent:
    return ConfirmationContent(
        AppKit.NSView.alloc().initWithFrame_(((0, 0), (340, 1))),
        AppKit.NSFont.systemFontOfSize_(13.5),
        AppKit.NSColor.whiteColor(),
        AppKit.NSColor.grayColor(),
    )


@pytest.mark.parametrize(
    "action", [LONG_TARGET, "永久删除这个仓库及其全部数据" * 20, "W" * 500]
)
def test_complete_action_wraps_below_separate_reply_guidance(
    content: ConfirmationContent, action: str
) -> None:
    height = content.layout(action, 340, 900, GUIDANCE)
    text = content.action_view
    manager = text.layoutManager()
    container = text.textContainer()
    manager.ensureLayoutForTextContainer_(container)
    assert text.string() == action
    assert (
        manager.glyphRangeForTextContainer_(container).length
        == manager.numberOfGlyphs()
    )
    required_height = manager.usedRectForTextContainer_(container).size.height
    assert required_height > text.font().pointSize() * 1.5
    assert text.frame().size.height >= required_height
    assert content.scroll_view.frame().size.height >= required_height
    assert not content.scroll_view.hasVerticalScroller()
    assert content.guidance.stringValue() == GUIDANCE
    guidance = content.guidance.frame()
    viewport = content.scroll_view.frame()
    assert guidance.origin.y > viewport.origin.y + viewport.size.height
    assert guidance.origin.y + guidance.size.height <= height


def test_the_scroller_is_beside_the_text_whatever_the_mouse(
    content: ConfirmationContent,
) -> None:
    """With a mouse macOS chose a wide scroller, which cut the lines or took their room."""
    for text in ("很长的回复 a long reply " * 100, "a long reply " * 200):
        for style in (AppKit.NSScrollerStyleLegacy, AppKit.NSScrollerStyleOverlay):
            content.scroll_view.setScrollerStyle_(style)
            assert content.layout(text, 340, 180, GUIDANCE) == 180
            assert content.scroll_view.scrollerStyle() == AppKit.NSScrollerStyleOverlay
            assert content.scroll_view.hasVerticalScroller()
            assert content.action_view.frame().size.width == 340 - 32
            assert content.scroll_view.contentSize().width == 340 - 32 + 12
            assert content.action_view.frame().size.height > 180


@pytest.mark.parametrize("scale", [1, 1.25])
@pytest.mark.parametrize("name", ["serif", "mono", "system"])
def test_the_letters_keep_the_chosen_font_after_a_chinese_text(
    monkeypatch: pytest.MonkeyPatch, name: str, scale: float
) -> None:
    """The next text was all in the font that macOS had put in for the first Chinese letter."""
    monkeypatch.setattr(fonts, "FONT_NAME", name)
    monkeypatch.setattr(fonts, "BAR_SCALE", scale)
    font = fonts.bar_font(14)
    white = AppKit.NSColor.whiteColor()
    content = ConfirmationContent(
        AppKit.NSView.alloc().initWithFrame_(((0, 0), (340, 1))), font, white, white
    )
    text = "甲 iiiiWWWW."
    for title in ("", "整理报告", ""):
        content.layout(text, 340, 180, title)
        storage = content.action_view.textStorage()
        for index in range(text.index("i"), len(text)):
            shown, _ = storage.attribute_atIndex_effectiveRange_(
                AppKit.NSFontAttributeName, index, None
            )
            assert shown.fontName() == font.fontName(), (title, index)
            assert shown.pointSize() == 14 * scale


def test_every_line_has_the_same_height_in_any_script(
    content: ConfirmationContent,
) -> None:
    heights = [
        content.layout(
            "\n".join(["很长的回复 reply", "reply", "回复"][:lines]), 508, 900, ""
        )
        for lines in (1, 2, 3)
    ]
    assert heights == [56, 80, 104]


def test_oversized_action_scrolls_while_reply_guidance_stays_pinned(
    content: ConfirmationContent,
) -> None:
    action = "Permanently delete this repository and all of its data. " * 200
    assert content.layout(action, 340, 180, GUIDANCE) == 180
    assert content.scroll_view.hasVerticalScroller()
    assert content.action_view.string() == action
    assert (
        content.action_view.frame().size.height
        > content.scroll_view.frame().size.height
    )
    guidance_frame = content.guidance.frame()
    clip = content.scroll_view.contentView()
    clip.scrollToPoint_((0, 50))
    assert clip.bounds().origin.y == 50
    content.layout(action, 340, 180, GUIDANCE)
    assert clip.bounds().origin.y == 50
    assert content.guidance.frame() == guidance_frame


def test_changed_action_remeasures_height_even_when_width_stays_the_same(
    content: ConfirmationContent,
) -> None:
    short_height = content.layout("Click Send", 340, 900, GUIDANCE)
    long_height = content.layout(LONG_TARGET, 340, 900, GUIDANCE)
    assert long_height > short_height
    assert content.view.frame().size.height == long_height
    assert content.layout("Click Send", 340, 900, GUIDANCE) == short_height
    assert content.view.frame().size.width == 340


def test_hearing_keeps_the_full_confirmation_in_the_native_card(
    content: ConfirmationContent,
) -> None:
    bar = Bar()
    initial = bar.apply(
        {
            "type": "confirm_request",
            "action": {"action": "click", "target": LONG_TARGET},
        }
    )
    height = content.layout(initial.confirmation_action, 340, 900, GUIDANCE)
    hearing = bar.apply({"type": "speech_started"})
    assert hearing.confirming and hearing.phase is Phase.HEARING
    assert content.layout(hearing.confirmation_action, 340, 900, GUIDANCE) == height
    assert LONG_TARGET in content.action_view.string()


@pytest.mark.parametrize("anchor", [(0, 0), (0.5, 0.5), (1, 1)])
def test_confirmation_panel_expands_with_base_capsule_anchor_and_restores_it(
    anchor: tuple[float, float],
) -> None:
    screen = (-1920, -180, 1920, 1080)
    original = confirmation_panel_frame(anchor, 340, 0, screen)
    expanded = confirmation_panel_frame(anchor, 340, 400, screen)
    assert confirmation_panel_frame(anchor, 340, 0, screen) == original
    (left, bottom), size = expanded
    origin = left, with_room(bottom, size[1], screen, 0, 0)
    assert screen[0] <= origin[0] <= screen[0] + screen[2] - size[0]
    assert screen[1] <= origin[1] <= screen[1] + screen[3] - size[1]
    if anchor[1] != 1:
        assert origin == original[0]


@pytest.mark.parametrize("first_character", [0, 300, None])
def test_a_long_text_shows_whole_lines_only(
    content: ConfirmationContent, first_character: int | None
) -> None:
    text = "把长任务拆成小步，每一步都能单独检查。" * 60
    for height in range(180, 200, 3):
        content.content = None
        content.layout(text, 340, height, "任务", first_character=first_character)
        manager = content.action_view.layoutManager()
        container = content.action_view.textContainer()
        shown = content.scroll_view.contentView().bounds()
        top, bottom = shown.origin.y, shown.origin.y + shown.size.height
        glyph = manager.glyphIndexForPoint_inTextContainer_((0, bottom - 1), container)
        line = manager.boundingRectForGlyphRange_inTextContainer_((glyph, 1), container)
        assert line.origin.y + line.size.height <= bottom + 1
        glyph = manager.glyphIndexForPoint_inTextContainer_((0, top + 1), container)
        line = manager.boundingRectForGlyphRange_inTextContainer_((glyph, 1), container)
        assert line.origin.y >= top - 1
