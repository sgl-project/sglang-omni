"""Subtitle bubbles follow displayed pointer positions without covering the hotspot."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import subtitle as bar_subtitle
    from gateway.bar.subtitle import AgentSubtitleOverlay, overlap_area, subtitle_frame

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Native macOS overlay")


class NativeAppKit(SimpleNamespace):
    def __getattr__(self, name: str) -> object:
        return getattr(AppKit, name)


@pytest.mark.parametrize(
    "point", [(10, 10), (990, 10), (10, 790), (990, 790), (500, 400), (-1900, 200)]
)
def test_subtitle_flips_and_stays_within_display_without_covering_pointer(
    point: tuple[float, float]
) -> None:
    screen = (-1920, 0, 1920, 1080) if point[0] < 0 else (0, 0, 1000, 800)
    origin, size = subtitle_frame(point, (320, 140), screen)
    assert origin[0] >= screen[0] and origin[1] >= screen[1]
    assert origin[0] + size[0] <= screen[0] + screen[2]
    assert origin[1] + size[1] <= screen[1] + screen[3]
    assert overlap_area((*origin, *size), (point[0] - 5, point[1] - 5, 10, 10)) == 0


def test_subtitle_chooses_free_side_of_capsule() -> None:
    point = 400, 400
    blocked = (418, 242, 320, 140)
    origin, size = subtitle_frame(point, (320, 140), (0, 0, 1000, 800), blocked)
    assert overlap_area((*origin, *size), blocked) == 0


def test_oversized_subtitle_leaves_pointer_hotspot_clear() -> None:
    origin, size = subtitle_frame((500, 400), (1000, 800), (0, 0, 1000, 800))
    assert size[1] < 400
    assert overlap_area((*origin, *size), (495, 395, 10, 10)) == 0


def test_overlay_wraps_complete_unicode_and_follows_animation_without_relayout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AppKit.NSApplication.sharedApplication()
    overlay = AgentSubtitleOverlay(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces)
    screen = Mock()
    screen.frame.return_value = AppKit.NSMakeRect(0, 0, 1440, 900)
    screen.visibleFrame.return_value = AppKit.NSMakeRect(0, 30, 1440, 850)
    monkeypatch.setattr(
        bar_subtitle,
        "AppKit",
        NativeAppKit(NSScreen=Mock(screens=Mock(return_value=[screen]))),
    )
    full_frame = (0, 0, 1440, 900)
    monkeypatch.setattr(
        bar_subtitle, "marker_location", lambda point: (point, full_frame)
    )
    monkeypatch.setattr(overlay.panel, "orderFrontRegardless", Mock())
    text = "需要你确认目标报告的时间范围与收件人。🙂 " * 12 + "完整末尾"
    try:
        overlay.show(text, "点击胶囊输入回复", (300, 500), overflow_hint="")
        initial = overlay.panel.frame().origin
        assert overlay.panel.ignoresMouseEvents()
        assert not overlay.background.isAccessibilityElement()
        assert not overlay.body.isAccessibilityElement()
        assert not overlay.guidance.isAccessibilityElement()
        assert (
            not overlay.panel.canBecomeKeyWindow()
            and not overlay.panel.canBecomeMainWindow()
        )
        assert overlay.body.string() == text
        layout = overlay.body.layoutManager()
        assert (
            layout.glyphRangeForTextContainer_(overlay.body.textContainer()).length
            == layout.numberOfGlyphs()
        )
        cache = overlay.content
        overlay.refresh((500, 500))
        moved = overlay.panel.frame().origin
        assert moved.x != initial.x and overlay.content == cache
        overlay.panel.orderFrontRegardless.assert_called_once()
        overlay.show("已找到报告", "", (500, 500), overflow_hint="")
        assert overlay.size_points[0] < bar_subtitle.TEXT_WIDTH_POINTS
        assert not overlay.overflowing
        screen.visibleFrame.return_value = AppKit.NSMakeRect(0, 30, 1440, 180)
        overlay.show(text * 2, "", (500, 500), overflow_hint="")
        assert overlay.size_points[0] > bar_subtitle.TEXT_WIDTH_POINTS
        assert not overlay.overflowing
        frame = overlay.panel.frame()
        assert frame.origin.y >= 30 and frame.origin.y + frame.size.height <= 210
        wide_content = overlay.content
        screen.visibleFrame.return_value = AppKit.NSMakeRect(0, 30, 720, 180)
        overlay.refresh((500, 150))
        assert overlay.content != wide_content
        assert overlay.size_points[0] == 720 - 2 * bar_subtitle.MARGIN_POINTS
        assert overlay.body.string() == text * 2
        overlay.show(text * 30, "", (500, 500), overflow_hint="Hover to read")
        assert overlay.overflowing and overlay.body.string() == text * 30
        assert overlay.guidance.stringValue() == "Hover to read"
        overlay.panel.orderFrontRegardless.assert_called_once()
        monkeypatch.setattr(overlay.panel, "orderOut_", Mock())
        overlay.hide()
        overlay.hide()
        overlay.panel.orderOut_.assert_called_once_with(None)
        overlay.refresh((700, 500))
        assert not overlay.is_shown and not overlay.panel.isVisible()
    finally:
        overlay.panel.close()


def test_missing_agent_point_uses_fixed_main_display_corner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AppKit.NSApplication.sharedApplication()
    overlay = AgentSubtitleOverlay(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces)
    screen = Mock()
    screen.visibleFrame.return_value = AppKit.NSMakeRect(100, 40, 1000, 700)
    mouse_location = Mock(
        side_effect=AssertionError("Physical mouse must not anchor subtitles")
    )
    monkeypatch.setattr(
        bar_subtitle,
        "AppKit",
        NativeAppKit(
            NSScreen=Mock(mainScreen=Mock(return_value=screen)),
            NSEvent=Mock(mouseLocation=mouse_location),
        ),
    )
    monkeypatch.setattr(overlay.panel, "orderFrontRegardless", Mock())
    try:
        overlay.show("Waiting for the agent", "", None, overflow_hint="")
        before = overlay.panel.frame()
        overlay.refresh(None)
        after = overlay.panel.frame()
        assert before == after
        assert 100 <= after.origin.x < 200
        assert 640 < after.origin.y + after.size.height <= 740
        mouse_location.assert_not_called()
    finally:
        overlay.panel.close()


def test_invalid_display_point_hides_instead_of_following_user_mouse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    AppKit.NSApplication.sharedApplication()
    overlay = AgentSubtitleOverlay(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces)
    monkeypatch.setattr(bar_subtitle, "marker_location", lambda point: None)
    monkeypatch.setattr(overlay.panel, "orderFrontRegardless", Mock())
    try:
        overlay.show("Question", "", (999999, 999999), overflow_hint="")
        assert not overlay.is_shown and not overlay.panel.isVisible()
        overlay.panel.orderFrontRegardless.assert_not_called()
    finally:
        overlay.panel.close()
