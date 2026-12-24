"""A pinned reply hint and a complete, scrollable native confirmation action."""

import math
import sys

import AppKit

PADDING_POINTS = 14
GUIDANCE_HEIGHT_POINTS = 17
GUIDANCE_GAP_POINTS = 6


class ConfirmationContent:
    def __init__(
        self,
        view: AppKit.NSView,
        font: AppKit.NSFont,
        foreground: AppKit.NSColor,
        secondary: AppKit.NSColor,
    ) -> None:
        self.view = view
        self.guidance = AppKit.NSTextField.labelWithString_("请说“确认”或“取消”")
        self.guidance.setFont_(AppKit.NSFont.systemFontOfSize_(12))
        self.guidance.setTextColor_(secondary)
        self.scroll_view = AppKit.NSScrollView.alloc().initWithFrame_(((0, 0), (1, 1)))
        self.scroll_view.setBorderType_(AppKit.NSNoBorder)
        self.scroll_view.setDrawsBackground_(False)
        self.scroll_view.setHasHorizontalScroller_(False)
        self.scroll_view.setAutohidesScrollers_(True)
        self.scroll_view.setScrollerStyle_(AppKit.NSScrollerStyleOverlay)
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
        self.action_view.setDefaultParagraphStyle_(paragraph)
        self.action_view.textContainer().setLineFragmentPadding_(0)
        self.action_view.textContainer().setWidthTracksTextView_(True)
        self.scroll_view.setDocumentView_(self.action_view)
        self.view.addSubview_(self.guidance)
        self.view.addSubview_(self.scroll_view)
        self.content: tuple[str, float, float, str] | None = None
        self.height_points = 0.0

    def layout(
        self,
        action: str,
        width_points: float,
        maximum_height_points: float,
        *,
        guidance: str = "请说“确认”或“取消”",
    ) -> float:
        content = action, width_points, maximum_height_points, guidance
        if content == self.content:
            return self.height_points
        self.content = content
        self.guidance.setStringValue_(guidance)
        self.guidance.setHidden_(not guidance)
        text_width_points = max(1, width_points - 2 * PADDING_POINTS)
        self.action_view.setString_(action)
        self.action_view.setAccessibilityLabel_(action)
        self.action_view.setFrameSize_((text_width_points, 1))
        container = self.action_view.textContainer()
        container.setContainerSize_((text_width_points, sys.float_info.max))
        manager = self.action_view.layoutManager()
        manager.ensureLayoutForTextContainer_(container)
        text_height_points = max(
            1, math.ceil(manager.usedRectForTextContainer_(container).size.height)
        )
        inset_height_points = 2 * PADDING_POINTS + (
            GUIDANCE_HEIGHT_POINTS + GUIDANCE_GAP_POINTS if guidance else 0
        )
        self.height_points = min(
            maximum_height_points, text_height_points + inset_height_points
        )
        viewport_height_points = max(1, self.height_points - inset_height_points)
        self.view.setFrameSize_((width_points, self.height_points))
        self.guidance.setFrame_(
            (
                (
                    PADDING_POINTS,
                    self.height_points - PADDING_POINTS - GUIDANCE_HEIGHT_POINTS,
                ),
                (text_width_points, GUIDANCE_HEIGHT_POINTS),
            )
        )
        self.scroll_view.setHasVerticalScroller_(
            text_height_points > viewport_height_points
        )
        self.scroll_view.setFrame_(
            (
                (PADDING_POINTS, PADDING_POINTS),
                (text_width_points, viewport_height_points),
            )
        )
        self.action_view.setFrameSize_(
            (text_width_points, max(text_height_points, viewport_height_points))
        )
        self.scroll_view.contentView().scrollToPoint_((0, 0))
        self.scroll_view.reflectScrolledClipView_(self.scroll_view.contentView())
        return self.height_points
