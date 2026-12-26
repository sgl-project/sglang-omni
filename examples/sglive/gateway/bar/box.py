"""The macOS window over the capsule: the lines of the task and the last reply, scrollable."""

from __future__ import annotations

import math

import AppKit
import objc
from gateway.bar.confirmation import PADDING_POINTS, ConfirmationContent
from gateway.bar.state import BOX_HEIGHT, GAP, BoxContent, BoxDrag, box_edges

BOX_WIDTH = 340
Rectangle = tuple[float, float, float, float]
# NSCursorFrameResizePosition and NSCursorFrameResizeDirections of AppKit.
RESIZE_TOP, RESIZE_LEFT, RESIZE_BOTTOM, RESIZE_RIGHT = 1, 2, 4, 8
RESIZE_BOTH_WAYS = 3


def box_origin(
    size: tuple[float, float],
    capsule: Rectangle,
    screen: Rectangle,
    was_under: bool = False,
) -> tuple[float, float]:
    """Over the capsule, or under it when there is no room, and inside the screen. Once under it, the box stays there while it fits."""
    x = capsule[0] + (capsule[2] - size[0]) / 2
    y = capsule[1] + capsule[3] + GAP
    under = capsule[1] - GAP - size[1]
    if y + size[1] > screen[1] + screen[3] or (was_under and under >= screen[1]):
        y = max(screen[1], under)
    else:
        pass
    return max(screen[0], min(x, screen[0] + screen[2] - size[0])), y


def edge_cursor(edges: tuple[int, int]) -> AppKit.NSCursor:
    side, far = edges
    # Note (Jiaxin Deng): only macOS 15 and later has a slanted cursor for a corner.
    if (
        side
        and far
        and hasattr(AppKit.NSCursor, "frameResizeCursorFromPosition_inDirections_")
    ):
        position = (RESIZE_RIGHT if side > 0 else RESIZE_LEFT) | (
            RESIZE_TOP if far > 0 else RESIZE_BOTTOM
        )
        return AppKit.NSCursor.frameResizeCursorFromPosition_inDirections_(
            position, RESIZE_BOTH_WAYS
        )
    elif side:
        return AppKit.NSCursor.resizeLeftRightCursor()
    else:
        return AppKit.NSCursor.resizeUpDownCursor()


class BoxPanel(AppKit.NSPanel):
    box: TaskBox

    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False

    def performWindowDragWithEvent_(self, event: AppKit.NSEvent) -> None:
        # The box stays with the capsule.
        pass

    def sendEvent_(self, event: AppKit.NSEvent) -> None:
        # Note (Jiaxin Deng): no loop of its own waits for the mouse here, as that would hold up the timer of the pointer lock.
        if not self.box.resize(event):
            objc.super(BoxPanel, self).sendEvent_(event)
        else:
            pass

    def mouseMoved_(self, event: AppKit.NSEvent) -> None:
        self.box.show_cursor()

    def mouseExited_(self, event: AppKit.NSEvent) -> None:
        self.box.show_cursor()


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
        self.size: tuple[float, float] = BOX_WIDTH, BOX_HEIGHT
        self.is_under = False
        self.capsule: Rectangle = 0, 0, 0, 0
        self.screen: Rectangle = 0, 0, 0, 0
        self.drag: BoxDrag | None = None
        # Note (Jiaxin Deng): a reader keeps the text they were at while its lines change.
        self.kept_character: int | None = None
        self.has_edge_cursor = False
        self.panel.box = self
        background.addTrackingArea_(
            AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                ((0, 0), (0, 0)),
                AppKit.NSTrackingMouseMoved
                | AppKit.NSTrackingMouseEnteredAndExited
                | AppKit.NSTrackingActiveAlways
                | AppKit.NSTrackingInVisibleRect,
                self.panel,
                None,
            )
        )

    def edges(self) -> tuple[int, int] | None:
        """The edges under the pointer."""
        if not self.is_shown:
            return None
        else:
            (left, bottom), size = self.placed
            pointer = AppKit.NSEvent.mouseLocation()
            point = pointer.x - left, pointer.y - bottom
        if not self.close_button.isHidden() and AppKit.NSPointInRect(
            point, self.close_button.frame()
        ):
            return None
        else:
            return box_edges(point, size, -1 if self.is_under else 1)

    def show_cursor(self) -> None:
        edges = self.edges()
        if edges is not None:
            edge_cursor(edges).set()
        elif self.has_edge_cursor:
            AppKit.NSCursor.arrowCursor().set()
        else:
            pass
        self.has_edge_cursor = edges is not None

    def resize(self, event: AppKit.NSEvent) -> bool:
        """Whether the event belongs to a drag of an edge. The next refresh shows the new size."""
        kind = event.type()
        pointer = AppKit.NSEvent.mouseLocation()
        if kind == AppKit.NSEventTypeLeftMouseDown:
            edges = self.edges()
            if edges is None:
                return False
            else:
                pass
            origin, size = self.placed
            self.kept_character = self.content.first_shown_character()
            self.drag = BoxDrag(
                size=self.size,
                frame=(*origin, *size),
                edges=edges,
                pointer=(pointer.x, pointer.y),
                center=self.capsule[0] + self.capsule[2] / 2,
                screen=self.screen,
                minimum_width=BOX_WIDTH,
            )
            return True
        elif self.drag is None:
            return False
        elif kind == AppKit.NSEventTypeLeftMouseDragged:
            self.size = self.drag.size_at((pointer.x, pointer.y))
            return True
        elif kind == AppKit.NSEventTypeLeftMouseUp:
            self.drag = None
            return True
        else:
            return False

    def show(
        self,
        content: BoxContent,
        revision: int,
        can_close: bool,
        capsule: Rectangle,
        screen: Rectangle,
    ) -> None:
        self.capsule, self.screen = capsule, screen
        over = screen[1] + screen[3] - capsule[1] - capsule[3] - GAP
        under = capsule[1] - GAP - screen[1]
        if self.drag is None:
            room = max(over, under)
        else:
            # Note (Jiaxin Deng): the box must not change sides under the pointer.
            room = under if self.is_under else over
        width = min(self.size[0], screen[2])
        if revision != self.revision:
            self.kept_character = None
        else:
            pass
        height = self.content.layout(
            content.text,
            width,
            min(self.size[1], math.floor(room), screen[3]),
            content.title,
            footer=content.needs,
            # A new reply starts at its first line; more lines of the task leave the reader where they are.
            first_character=(
                content.reply_start
                if revision != self.revision
                else self.kept_character
            ),
        )
        if self.drag is None:
            self.kept_character = None
        else:
            pass
        self.revision = revision
        button_width = self.close_button.frame().size.width
        title = self.content.guidance.frame().size
        # The name of the task ends before the cross.
        self.content.guidance.setFrameSize_(
            (width - 2 * PADDING_POINTS - button_width, title.height)
        )
        size = width, height
        frame = box_origin(size, capsule, screen, self.is_under), size
        self.is_under = frame[0][1] < capsule[1]
        if frame != self.placed:
            self.placed = frame
            self.panel.setFrame_display_(frame, True)
            button = self.close_button.frame().size
            self.close_button.setFrameOrigin_(
                (width - button.width - 8, height - button.height - 8)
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
            self.is_shown = self.is_under = False
            self.drag = None
            self.panel.orderOut_(None)
            self.show_cursor()
        else:
            pass
