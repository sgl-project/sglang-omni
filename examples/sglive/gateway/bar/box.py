"""The macOS window over the capsule: the lines of the task and the last reply, scrollable."""

from __future__ import annotations

import AppKit
from gateway.bar.confirmation import PADDING_POINTS, ConfirmationContent
from gateway.bar.state import BOX_HEIGHT, GAP, BoxContent

BOX_WIDTH = 340
Rectangle = tuple[float, float, float, float]


def box_origin(
    size: tuple[float, float], capsule: Rectangle, screen: Rectangle
) -> tuple[float, float]:
    """Over the capsule, or under it when there is no room, and inside the screen."""
    x = capsule[0] + (capsule[2] - size[0]) / 2
    y = capsule[1] + capsule[3] + GAP
    if y + size[1] > screen[1] + screen[3]:
        y = max(screen[1], capsule[1] - GAP - size[1])
    else:
        pass
    return max(screen[0], min(x, screen[0] + screen[2] - size[0])), y


class BoxPanel(AppKit.NSPanel):
    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False

    def performWindowDragWithEvent_(self, event: AppKit.NSEvent) -> None:
        # The box stays with the capsule.
        pass


class TaskBox:
    def __init__(
        self,
        collection_behavior: int,
        background: AppKit.NSView,
        close_button: AppKit.NSButton,
        content: ConfirmationContent,
    ) -> None:
        self.panel = BoxPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (BOX_WIDTH, BOX_HEIGHT)),
            AppKit.NSWindowStyleMaskBorderless
            | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        # Like the capsule, it is a window the pointer lock has to take away at once.
        self.panel.setTitle_("SGLive Task Box")
        self.panel.setAnimationBehavior_(AppKit.NSWindowAnimationBehaviorNone)
        self.panel.setLevel_(AppKit.NSStatusWindowLevel)
        self.panel.setCollectionBehavior_(collection_behavior)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        self.panel.setHasShadow_(False)
        self.panel.setAppearance_(
            AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantDark)
        )
        self.background = background
        self.close_button = close_button
        self.content = content
        self.panel.contentView().addSubview_(background)
        self.panel.contentView().addSubview_(close_button)
        self.is_shown = False
        self.revision = -1
        self.placed: tuple[tuple[float, float], tuple[float, float]] | None = None

    def show(
        self,
        content: BoxContent,
        revision: int,
        can_close: bool,
        capsule: Rectangle,
        screen: Rectangle,
    ) -> None:
        height = self.content.layout(
            content.text,
            BOX_WIDTH,
            min(BOX_HEIGHT, screen[3]),
            content.title,
            footer=content.needs,
            # A new reply starts at its first line; more lines of the task leave the reader where they are.
            first_character=(
                content.reply_start if revision != self.revision else None
            ),
        )
        self.revision = revision
        room = self.close_button.frame().size.width
        title = self.content.guidance.frame().size
        # The name of the task ends before the cross.
        self.content.guidance.setFrameSize_(
            (BOX_WIDTH - 2 * PADDING_POINTS - room, title.height)
        )
        size = BOX_WIDTH, height
        frame = box_origin(size, capsule, screen), size
        if frame != self.placed:
            self.placed = frame
            self.panel.setFrame_display_(frame, True)
            button = self.close_button.frame().size
            self.close_button.setFrameOrigin_(
                (BOX_WIDTH - button.width - 8, height - button.height - 8)
            )
        else:
            pass
        self.close_button.setHidden_(not can_close)
        if not self.is_shown:
            self.is_shown = True
            self.panel.orderFrontRegardless()
        else:
            pass

    def hide(self) -> None:
        if self.is_shown:
            self.is_shown = False
            self.panel.orderOut_(None)
        else:
            pass
