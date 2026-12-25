"""Click-through model subtitles positioned beside the agent's displayed pointer."""

from __future__ import annotations

import math
import sys

import AppKit
from gateway.bar.pointer import PointerPanel, marker_location

MARGIN_POINTS = 8.0
POINTER_GAP_POINTS = 18.0
PADDING_POINTS = 12.0
TEXT_WIDTH_POINTS = 320.0
GUIDANCE_HEIGHT_POINTS = 16.0
GUIDANCE_GAP_POINTS = 6.0
Frame = tuple[tuple[float, float], tuple[float, float]]
Rectangle = tuple[float, float, float, float]


def overlap_area(first: Rectangle, second: Rectangle) -> float:
    left = max(first[0], second[0])
    bottom = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    top = min(first[1] + first[3], second[1] + second[3])
    return max(0, right - left) * max(0, top - bottom)


def subtitle_frame(
    point: tuple[float, float],
    size: tuple[float, float],
    screen_frame: Rectangle,
    avoid_frame: Rectangle | None = None,
) -> Frame:
    """Flip at display edges and prefer positions clear of the pointer and controls."""
    left, bottom, screen_width, screen_height = screen_frame
    width = min(size[0], max(1, screen_width - 2 * MARGIN_POINTS))
    height = min(size[1], max(1, screen_height - 2 * MARGIN_POINTS))
    x, y = point
    candidates = (
        (x + POINTER_GAP_POINTS, y - height - POINTER_GAP_POINTS),
        (x - width - POINTER_GAP_POINTS, y - height - POINTER_GAP_POINTS),
        (x + POINTER_GAP_POINTS, y + POINTER_GAP_POINTS),
        (x - width - POINTER_GAP_POINTS, y + POINTER_GAP_POINTS),
    )
    hotspot = x - 5, y - 5, 10, 10
    ranked = []
    for rank, (preferred_x, preferred_y) in enumerate(candidates):
        origin = (
            max(
                left + MARGIN_POINTS,
                min(preferred_x, left + screen_width - MARGIN_POINTS - width),
            ),
            max(
                bottom + MARGIN_POINTS,
                min(preferred_y, bottom + screen_height - MARGIN_POINTS - height),
            ),
        )
        rectangle = origin[0], origin[1], width, height
        score = (
            overlap_area(rectangle, hotspot),
            overlap_area(rectangle, avoid_frame) if avoid_frame is not None else 0,
            math.dist(origin, (preferred_x, preferred_y)),
            rank,
        )
        ranked.append((score, origin))
    chosen = min(ranked)
    if chosen[0][0] and height > 1:
        clear_height = max(
            1,
            y - POINTER_GAP_POINTS - bottom - MARGIN_POINTS,
            bottom + screen_height - MARGIN_POINTS - y - POINTER_GAP_POINTS,
        )
        if clear_height < height:
            return subtitle_frame(
                point, (width, clear_height), screen_frame, avoid_frame
            )
    return chosen[1], (width, height)


class AgentSubtitleOverlay:
    def __init__(self, collection_behavior: int) -> None:
        self.panel = PointerPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (1, 1)),
            AppKit.NSWindowStyleMaskBorderless
            | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        self.panel.setTitle_("SGLive Agent Subtitle")
        self.panel.setLevel_(AppKit.NSStatusWindowLevel + 1)
        self.panel.setCollectionBehavior_(collection_behavior)
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        self.panel.setHasShadow_(False)
        self.background = self.panel.contentView()
        self.background.setAccessibilityElement_(False)
        self.background.setWantsLayer_(True)
        self.background.layer().setCornerRadius_(12)
        self.background.layer().setMasksToBounds_(True)
        self.background.layer().setBackgroundColor_(
            AppKit.NSColor.colorWithWhite_alpha_(0.045, 0.94).CGColor()
        )
        self.body = AppKit.NSTextView.alloc().initWithFrame_(((0, 0), (1, 1)))
        self.body.setEditable_(False)
        self.body.setSelectable_(False)
        self.body.setAccessibilityElement_(False)
        self.body.setRichText_(False)
        self.body.setDrawsBackground_(False)
        self.body.setFont_(AppKit.NSFont.systemFontOfSize_(14))
        self.body.setTextColor_(AppKit.NSColor.whiteColor())
        self.body.setTextContainerInset_((0, 0))
        self.body.setHorizontallyResizable_(False)
        self.body.textContainer().setLineFragmentPadding_(0)
        self.body.textContainer().setWidthTracksTextView_(True)
        paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
        paragraph.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        self.body.setDefaultParagraphStyle_(paragraph)
        self.guidance = AppKit.NSTextField.labelWithString_("")
        self.guidance.setAccessibilityElement_(False)
        self.guidance.setFont_(AppKit.NSFont.systemFontOfSize_(11))
        self.guidance.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.75, 1))
        self.background.addSubview_(self.body)
        self.background.addSubview_(self.guidance)
        self.text = ""
        self.hint = ""
        self.overflow_hint = ""
        self.is_shown = False
        self.ordered_visible = False
        self.content: tuple[str, str, float, float, float] | None = None
        self.size_points = (1.0, 1.0)
        self.required_height_points = 1.0
        self.text_height_points = 1.0
        self.preferred_width_points = TEXT_WIDTH_POINTS
        self.overflowing = False
        self.placed_frame: Frame | None = None

    def show(
        self,
        text: str,
        guidance: str,
        point: tuple[float, float] | None,
        *,
        overflow_hint: str,
        avoid_frame: Rectangle | None = None,
    ) -> None:
        self.overflow_hint = overflow_hint
        text = text.encode("utf-8", "ignore").decode()
        guidance = guidance.encode("utf-8", "ignore").decode()
        if (text, guidance) != (self.text, self.hint):
            self.text, self.hint = text, guidance
            natural_width = max(
                AppKit.NSAttributedString.alloc()
                .initWithString_attributes_(content, {AppKit.NSFontAttributeName: font})
                .size()
                .width
                for content, font in (
                    (self.text, self.body.font()),
                    (self.hint, self.guidance.font()),
                )
            )
            self.preferred_width_points = min(
                TEXT_WIDTH_POINTS,
                max(80, math.ceil(natural_width) + 2 * PADDING_POINTS),
            )
        if not self.text.strip():
            self.hide()
        else:
            self.is_shown = True
            self.refresh(point, avoid_frame=avoid_frame)
            if (
                self.is_shown
                and self.placed_frame is not None
                and not self.ordered_visible
            ):
                self.panel.orderFrontRegardless()
                self.ordered_visible = True

    def hide(self) -> None:
        self.is_shown = False
        if self.ordered_visible:
            self.panel.orderOut_(None)
            self.ordered_visible = False

    def refresh(
        self,
        point: tuple[float, float] | None,
        *,
        avoid_frame: Rectangle | None = None,
    ) -> None:
        if not self.is_shown:
            return
        location = marker_location(point) if point is not None else None
        if point is not None:
            if location is None:
                self.hide()
                return
            anchor, full_frame = location
            screen = next(
                (
                    screen
                    for screen in AppKit.NSScreen.screens()
                    if (
                        screen.frame().origin.x,
                        screen.frame().origin.y,
                        screen.frame().size.width,
                        screen.frame().size.height,
                    )
                    == full_frame
                ),
                None,
            )
            if screen is None:
                self.hide()
                return
            frame = screen.visibleFrame()
            location = anchor, (
                frame.origin.x,
                frame.origin.y,
                frame.size.width,
                frame.size.height,
            )
        else:
            screen = AppKit.NSScreen.mainScreen()
            if screen is None:
                self.hide()
                self.placed_frame = None
                return
            frame = screen.visibleFrame()
            location = (
                (
                    frame.origin.x + MARGIN_POINTS,
                    frame.origin.y + frame.size.height - MARGIN_POINTS,
                ),
                (frame.origin.x, frame.origin.y, frame.size.width, frame.size.height),
            )
        anchor, screen_frame = location
        available_width = max(1, screen_frame[2] - 2 * MARGIN_POINTS)
        width = min(self.preferred_width_points, available_width)
        maximum_height = max(1, screen_frame[3] - 2 * MARGIN_POINTS)
        content = self.text, self.hint, width, maximum_height, available_width
        content_changed = self.content != content
        if content_changed:
            self.content = content
            text_width = max(1, width - 2 * PADDING_POINTS)
            self.body.setString_(self.text)
            self.body.setFrameSize_((text_width, 1))
            container = self.body.textContainer()
            container.setContainerSize_((text_width, sys.float_info.max))
            layout = self.body.layoutManager()
            layout.ensureLayoutForTextContainer_(container)
            text_height = max(
                1, math.ceil(layout.usedRectForTextContainer_(container).size.height)
            )
            hint_height = (
                GUIDANCE_HEIGHT_POINTS + GUIDANCE_GAP_POINTS if self.hint else 0
            )
            if (
                text_height + hint_height + 2 * PADDING_POINTS > maximum_height
                and width < available_width
            ):
                width = available_width
                text_width = max(1, width - 2 * PADDING_POINTS)
                self.body.setFrameSize_((text_width, 1))
                container.setContainerSize_((text_width, sys.float_info.max))
                layout.ensureLayoutForTextContainer_(container)
                text_height = max(
                    1,
                    math.ceil(layout.usedRectForTextContainer_(container).size.height),
                )
            self.required_height_points = text_height + hint_height + 2 * PADDING_POINTS
            self.text_height_points = text_height
            height = min(maximum_height, self.required_height_points)
            self.size_points = width, height
            self.body.setFrame_(
                (
                    (PADDING_POINTS, height - PADDING_POINTS - text_height),
                    (text_width, text_height),
                )
            )
            self.guidance.setStringValue_(self.hint)
            self.guidance.setHidden_(not self.hint)
            self.guidance.setFrame_(
                ((PADDING_POINTS, PADDING_POINTS), (text_width, GUIDANCE_HEIGHT_POINTS))
            )
        frame = subtitle_frame(anchor, self.size_points, screen_frame, avoid_frame)
        self.overflowing = self.required_height_points > frame[1][1]
        hint = self.overflow_hint if self.overflowing else self.hint
        if (
            content_changed
            or self.placed_frame is None
            or frame[1] != self.placed_frame[1]
            or hint != self.guidance.stringValue()
        ):
            hint_height = GUIDANCE_HEIGHT_POINTS + GUIDANCE_GAP_POINTS if hint else 0
            self.guidance.setStringValue_(hint)
            self.guidance.setHidden_(not hint)
            self.body.setFrame_(
                (
                    (PADDING_POINTS, PADDING_POINTS + hint_height),
                    (
                        max(1, frame[1][0] - 2 * PADDING_POINTS),
                        min(
                            self.text_height_points,
                            max(1, frame[1][1] - 2 * PADDING_POINTS - hint_height),
                        ),
                    ),
                )
            )
        if frame != self.placed_frame:
            self.panel.setFrame_display_(frame, True)
            self.placed_frame = frame
