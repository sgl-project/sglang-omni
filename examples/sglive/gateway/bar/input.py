"""The text field of the macOS capsule. It grows with its text, and scrolls once it has its largest size."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable

import AppKit
import objc
from gateway.bar.fonts import BAR_SCALE, bar_points

LINE_POINTS = bar_points(20)
# On both sides of the text, which leaves room for the cursor at its end.
SIDE_POINTS = 2
# The letters of the system font are lower in a line than the ones of Chinese.
BASELINE_OFFSET_POINTS = 1.5 * BAR_SCALE


class InputView(AppKit.NSTextView):
    changed: Callable[[], None] | None = None

    def didChangeText(self) -> None:
        objc.super(InputView, self).didChangeText()
        self.changed()

    def setMarkedText_selectedRange_replacementRange_(
        self,
        text: str | AppKit.NSAttributedString,
        selected: AppKit.NSRange,
        replaced: AppKit.NSRange,
    ) -> None:
        objc.super(InputView, self).setMarkedText_selectedRange_replacementRange_(
            text, selected, replaced
        )
        # Note (Jiaxin Deng): what an input method is still composing takes room too.
        self.changed()


class TextInput:
    def __init__(
        self,
        font: AppKit.NSFont,
        color: AppKit.NSColor,
        delegate: AppKit.NSObject,
        changed: Callable[[], None],
    ) -> None:
        paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
        paragraph.setMinimumLineHeight_(LINE_POINTS)
        paragraph.setMaximumLineHeight_(LINE_POINTS)
        self.attributes = {
            AppKit.NSFontAttributeName: font,
            AppKit.NSForegroundColorAttributeName: color,
            AppKit.NSParagraphStyleAttributeName: paragraph,
            AppKit.NSBaselineOffsetAttributeName: BASELINE_OFFSET_POINTS,
        }
        self.changed = changed
        self.placeholder = AppKit.NSTextField.labelWithString_("")
        self.placeholder.setFont_(font)
        self.placeholder.setTextColor_(color.colorWithAlphaComponent_(0.6))
        self.placeholder.setHidden_(True)
        self.scroll_view = AppKit.NSScrollView.alloc().initWithFrame_(
            ((0, 0), (1, LINE_POINTS))
        )
        self.scroll_view.setBorderType_(AppKit.NSNoBorder)
        self.scroll_view.setDrawsBackground_(False)
        self.scroll_view.setHidden_(True)
        self.view = InputView.alloc().initWithFrame_(((0, 0), (1, LINE_POINTS)))
        self.view.changed = self.note_change
        self.view.setDelegate_(delegate)
        self.view.setRichText_(False)
        self.view.setAllowsUndo_(True)
        # The text is sent as it was typed.
        self.view.setAutomaticQuoteSubstitutionEnabled_(False)
        self.view.setAutomaticDashSubstitutionEnabled_(False)
        self.view.setAutomaticTextReplacementEnabled_(False)
        self.view.setAutomaticSpellingCorrectionEnabled_(False)
        self.view.setDrawsBackground_(False)
        self.view.setFont_(font)
        self.view.setTextColor_(color)
        self.view.setInsertionPointColor_(color)
        self.view.setDefaultParagraphStyle_(paragraph)
        self.view.setTypingAttributes_(self.attributes)
        self.view.setTextContainerInset_((0, 0))
        self.view.setVerticallyResizable_(True)
        self.view.setHorizontallyResizable_(False)
        self.view.setMaxSize_((sys.float_info.max, sys.float_info.max))
        self.view.textContainer().setLineFragmentPadding_(SIDE_POINTS)
        self.view.textContainer().setWidthTracksTextView_(True)
        self.scroll_view.setDocumentView_(self.view)
        self.fitted: tuple[str, float, int] | None = None

    def text(self) -> str:
        return str(self.view.string())

    def note_change(self) -> None:
        if not self.text():
            # Note (Jiaxin Deng): an emptied field goes on in the font of its last letter, which for Chinese is a substitute.
            self.view.setTypingAttributes_(self.attributes)
        else:
            pass
        self.show_placeholder()
        self.changed()

    def show_placeholder(self) -> None:
        self.placeholder.setHidden_(self.scroll_view.isHidden() or bool(self.text()))

    def open(self, placeholder: str) -> None:
        self.placeholder.setStringValue_(placeholder)
        self.view.setAccessibilityLabel_(placeholder)
        self.scroll_view.setHidden_(False)
        self.show_placeholder()
        self.view.scrollRangeToVisible_(self.view.selectedRange())

    def close(self) -> None:
        self.scroll_view.setHidden_(True)
        self.show_placeholder()

    def clear(self) -> None:
        self.view.setString_("")
        self.view.setTypingAttributes_(self.attributes)
        manager = self.view.undoManager()
        if manager is not None:
            # A sent text does not come back.
            manager.removeAllActions()
        else:
            pass

    def wanted_width(self) -> float:
        """The width that shows every line of the text without breaking it."""
        text = AppKit.NSString.stringWithString_(self.text())
        return math.ceil(text.sizeWithAttributes_(self.attributes).width) + (
            2 * SIDE_POINTS + 1
        )

    def count_lines(self) -> int:
        manager, container = self.view.layoutManager(), self.view.textContainer()
        manager.ensureLayoutForTextContainer_(container)
        used = manager.usedRectForTextContainer_(container)
        # The empty line after a line break at the end.
        extra = manager.extraLineFragmentRect()
        bottom = max(
            used.origin.y + used.size.height, extra.origin.y + extra.size.height
        )
        return max(1, round(bottom / LINE_POINTS))

    def fit(self, width: float, most_lines: int) -> float:
        """Shows as many lines as this width needs, up to the most, and returns their height."""
        wanted = self.text(), width, most_lines
        if wanted == self.fitted:
            return self.scroll_view.frame().size.height
        else:
            self.fitted = wanted
        self.scroll_view.setHasVerticalScroller_(False)
        self.view.setFrameSize_((width, LINE_POINTS))
        line_count = self.count_lines()
        if line_count > most_lines:
            line_count = most_lines
            self.scroll_view.setHasVerticalScroller_(True)
            # Note (Jiaxin Deng): this kind stays in sight, so the user sees that there is more and can drag it.
            self.scroll_view.setScrollerStyle_(AppKit.NSScrollerStyleLegacy)
            self.scroll_view.verticalScroller().setControlSize_(
                AppKit.NSControlSizeSmall
            )
        else:
            pass
        height = line_count * LINE_POINTS
        self.scroll_view.setFrameSize_((width, height))
        self.scroll_view.tile()
        self.view.setMinSize_((0, height))
        self.view.setFrameSize_((self.scroll_view.contentSize().width, height))
        self.view.setFrameSize_(
            (
                self.scroll_view.contentSize().width,
                max(height, self.count_lines() * LINE_POINTS),
            )
        )
        self.view.scrollRangeToVisible_(self.view.selectedRange())
        return height

    def move(self, left: float, bottom: float) -> None:
        width, height = self.scroll_view.frame().size
        self.scroll_view.setFrameOrigin_((left, bottom))
        self.placeholder.setFrame_(((left, bottom), (width, height)))
