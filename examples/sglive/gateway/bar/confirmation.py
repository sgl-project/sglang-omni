"""A pinned line above and below a complete, scrollable native text."""

import math
import sys

import AppKit
from gateway.bar.colors import COLORS, components
from gateway.bar.fonts import bar_font, bar_points
from gateway.bar.state import (
    HINT_GAP,
    LINE_HEIGHT,
    PADDING,
    SELECTION_OPACITY,
    TITLE_GAP,
    TITLE_SIZE,
)

CAPTION_LINE_HEIGHT = bar_points(LINE_HEIGHT)
GUIDANCE_HEIGHT_POINTS = bar_points(17)
# The scroller is in the padding beside the text.
SCROLLER_ROOM_POINTS = 12
BASELINE_OFFSET_POINTS = 2


class ConfirmationContent:
    def __init__(
        self,
        view: AppKit.NSView,
        font: AppKit.NSFont,
        foreground: AppKit.NSColor,
        secondary: AppKit.NSColor,
    ) -> None:
        self.view = view
        self.font = font
        self.guidance = AppKit.NSTextField.labelWithString_("")
        self.guidance.setFont_(bar_font(TITLE_SIZE))
        self.guidance.setTextColor_(secondary)
        self.guidance.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        self.footer = AppKit.NSTextField.labelWithString_("")
        self.footer.setFont_(bar_font(TITLE_SIZE))
        self.footer.setTextColor_(foreground)
        self.scroll_view = AppKit.NSScrollView.alloc().initWithFrame_(((0, 0), (1, 1)))
        self.scroll_view.setBorderType_(AppKit.NSNoBorder)
        self.scroll_view.setDrawsBackground_(False)
        self.scroll_view.setHasHorizontalScroller_(False)
        self.scroll_view.setAutohidesScrollers_(True)
        self.action_view = AppKit.NSTextView.alloc().initWithFrame_(((0, 0), (1, 1)))
        self.action_view.setEditable_(False)
        self.action_view.setSelectable_(False)
        self.action_view.setRichText_(False)
        self.action_view.setDrawsBackground_(False)
        self.action_view.setFont_(font)
        self.action_view.setTextColor_(foreground)
        self.action_view.setTextContainerInset_((0, 0))
        self.action_view.setVerticallyResizable_(True)
        self.action_view.setHorizontallyResizable_(False)
        self.action_view.setMaxSize_((sys.float_info.max, sys.float_info.max))
        paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
        paragraph.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        paragraph.setMinimumLineHeight_(CAPTION_LINE_HEIGHT)
        paragraph.setMaximumLineHeight_(CAPTION_LINE_HEIGHT)
        self.paragraph = paragraph
        self.action_view.textContainer().setLineFragmentPadding_(0)
        self.action_view.textContainer().setWidthTracksTextView_(False)
        self.scroll_view.setDocumentView_(self.action_view)
        self.view.addSubview_(self.guidance)
        self.view.addSubview_(self.footer)
        self.view.addSubview_(self.scroll_view)
        self.content: tuple[str, float, float, str, str, float] | None = None
        self.height_points = 0.0
        # The start and the length of the selected text, in UTF-16 units.
        self.selection = 0, 0

    def unit_at(self, view: AppKit.NSView, point: tuple[float, float]) -> int:
        """Where a selection to this point of the view starts or ends."""
        place = self.action_view.convertPoint_fromView_(point, view)
        manager = self.action_view.layoutManager()
        unit, share = (
            manager.characterIndexForPoint_inTextContainer_fractionOfDistanceBetweenInsertionPoints_(
                place, self.action_view.textContainer(), None
            )
        )
        return unit + round(share)

    def is_at_text(self, view: AppKit.NSView, point: tuple[float, float]) -> bool:
        """Whether this point of the view is at a letter, and not at the empty end of a line."""
        if view.hitTest_(point) != self.action_view:
            return False
        else:
            pass
        place = self.action_view.convertPoint_fromView_(point, view)
        manager = self.action_view.layoutManager()
        glyph = manager.glyphIndexForPoint_inTextContainer_(
            place, self.action_view.textContainer()
        )
        line, _ = manager.lineFragmentUsedRectForGlyphAtIndex_effectiveRange_(
            glyph, None
        )
        return AppKit.NSPointInRect(place, line)

    def select(self, start: int, end: int) -> None:
        text = self.action_view.string()
        selection = min(start, end), abs(end - start)
        if selection[1]:
            # Both halves of an emoji.
            selection = tuple(
                text.rangeOfComposedCharacterSequencesForRange_(selection)
            )
        else:
            pass
        self.selection = selection
        manager = self.action_view.layoutManager()
        manager.removeTemporaryAttribute_forCharacterRange_(
            AppKit.NSBackgroundColorAttributeName, (0, text.length())
        )
        # A window that never takes the keyboard has no selection of its own.
        manager.addTemporaryAttribute_value_forCharacterRange_(
            AppKit.NSBackgroundColorAttributeName,
            AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(
                *components(COLORS.accent), SELECTION_OPACITY
            ),
            selection,
        )

    def selected_text(self) -> str:
        return str(self.action_view.string().substringWithRange_(self.selection))

    def is_at_end(self) -> bool:
        shown = self.scroll_view.contentView().bounds()
        end = self.action_view.frame().size.height
        return shown.origin.y + shown.size.height >= end - 1

    def first_shown_character(self) -> int:
        manager = self.action_view.layoutManager()
        top = self.scroll_view.contentView().bounds().origin.y
        glyph = manager.glyphIndexForPoint_inTextContainer_(
            (0, top + 1), self.action_view.textContainer()
        )
        units = 2 * manager.characterIndexForGlyphAtIndex_(glyph)
        text = str(self.action_view.string()).encode("utf-16-le")
        return len(text[:units].decode("utf-16-le", "ignore"))

    def wrap(self, width_points: float) -> float:
        """Breaks the text into lines of this width and returns their height."""
        self.action_view.setFrameSize_((width_points, 1))
        container = self.action_view.textContainer()
        container.setContainerSize_((width_points, sys.float_info.max))
        manager = self.action_view.layoutManager()
        manager.ensureLayoutForTextContainer_(container)
        return max(
            1, math.ceil(manager.usedRectForTextContainer_(container).size.height)
        )

    def layout(
        self,
        action: str,
        width_points: float,
        maximum_height_points: float,
        guidance: str,
        *,
        footer: str = "",
        first_character: int | None = 0,
        corner_points: float = 0,
    ) -> float:
        """Shows the text from this character on. Without one the reader stays where they are, or at the end.

        The lines end before the room of a button in the upper right corner.
        """
        # Note (Jiaxin Deng): with a mouse macOS turns to wide scrollers, also while the bar runs.
        self.scroll_view.setScrollerStyle_(AppKit.NSScrollerStyleOverlay)
        content = (
            action,
            width_points,
            maximum_height_points,
            guidance,
            footer,
            corner_points,
        )
        if content == self.content:
            return self.height_points
        self.content = content
        shown = self.scroll_view.contentView().bounds()
        was_at_end = self.is_at_end()
        # Restoring the previous request above the same reply changes its line breaks.
        if (
            first_character is None
            and not was_at_end
            and guidance != self.guidance.stringValue()
            and action == self.action_view.string()
        ):
            first_character = self.first_shown_character()
        else:
            pass
        self.footer.setStringValue_(footer)
        self.footer.setHidden_(not footer)
        self.guidance.setStringValue_(guidance)
        self.guidance.setHidden_(not guidance)
        # More of the same text leaves the selection.
        start, length = (
            self.selection
            if action.startswith(str(self.action_view.string()))
            else (0, 0)
        )
        text_width_points = max(1, width_points - PADDING - max(PADDING, corner_points))
        self.action_view.setString_(action)
        text = self.action_view.textStorage()
        # Note (Jiaxin Deng): AppKit puts the letters at the lower end of a high line.
        # It also gives a new text the font of the first letter before, which for Chinese is a substitute.
        text.addAttributes_range_(
            {
                AppKit.NSFontAttributeName: self.font,
                AppKit.NSParagraphStyleAttributeName: self.paragraph,
                AppKit.NSBaselineOffsetAttributeName: BASELINE_OFFSET_POINTS,
            },
            (0, text.length()),
        )
        self.select(start, start + length)
        self.action_view.setAccessibilityLabel_(action)
        text_height_points = self.wrap(text_width_points)
        footer_height_points = CAPTION_LINE_HEIGHT + HINT_GAP if footer else 0
        inset_height_points = (
            2 * PADDING
            + (CAPTION_LINE_HEIGHT + TITLE_GAP if guidance else 0)
            + footer_height_points
        )
        # In the middle of its line.
        label_inset_points = (
            PADDING + (CAPTION_LINE_HEIGHT - GUIDANCE_HEIGHT_POINTS) / 2
        )
        container = self.action_view.textContainer()
        manager = self.action_view.layoutManager()
        self.height_points = min(
            maximum_height_points, text_height_points + inset_height_points
        )
        viewport_height_points = max(1, self.height_points - inset_height_points)
        self.view.setFrameSize_((width_points, self.height_points))
        self.guidance.setFrame_(
            (
                (
                    PADDING,
                    self.height_points - label_inset_points - GUIDANCE_HEIGHT_POINTS,
                ),
                (text_width_points, GUIDANCE_HEIGHT_POINTS),
            )
        )
        self.footer.setFrame_(
            (
                (PADDING, label_inset_points),
                (text_width_points, GUIDANCE_HEIGHT_POINTS),
            )
        )
        self.scroll_view.setHasVerticalScroller_(
            text_height_points > viewport_height_points
        )
        last_offset = max(0, text_height_points - viewport_height_points)
        if first_character:
            # AppKit counts UTF-16 units, so an emoji is two.
            unit = len(action[:first_character].encode("utf-16-le")) // 2
            glyph = manager.glyphIndexForCharacterAtIndex_(unit)
            offset = manager.boundingRectForGlyphRange_inTextContainer_(
                (glyph, 1), container
            ).origin.y
        elif first_character is None:
            offset = last_offset if was_at_end else shown.origin.y
        else:
            offset = 0

        def line_at(y: float) -> tuple[float, float]:
            glyph = manager.glyphIndexForPoint_inTextContainer_((0, y), container)
            line = manager.boundingRectForGlyphRange_inTextContainer_(
                (glyph, 1), container
            )
            return line.origin.y, line.origin.y + line.size.height

        # Only whole lines show, so what is left of the height stays empty under them.
        room_points = viewport_height_points
        if not last_offset:
            offset = 0
        elif offset >= last_offset:
            line_top, line_bottom = line_at(last_offset)
            offset = line_bottom if line_top < last_offset else last_offset
            viewport_height_points = text_height_points - offset
        else:
            line_top, line_bottom = line_at(offset + viewport_height_points)
            if line_bottom > offset + viewport_height_points and line_top > offset:
                viewport_height_points = line_top - offset
            else:
                pass
        self.scroll_view.setFrame_(
            (
                (
                    PADDING,
                    PADDING
                    + footer_height_points
                    + room_points
                    - viewport_height_points,
                ),
                (
                    width_points - 2 * PADDING + SCROLLER_ROOM_POINTS,
                    viewport_height_points,
                ),
            )
        )
        self.action_view.setFrameSize_(
            (text_width_points, max(text_height_points, viewport_height_points))
        )
        self.scroll_view.contentView().scrollToPoint_((0, offset))
        self.scroll_view.reflectScrolledClipView_(self.scroll_view.contentView())
        return self.height_points
