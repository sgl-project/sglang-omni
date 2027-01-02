"""The macOS windows with a scrollable text: over and under the capsule, and beside the pointer of the agent."""

from __future__ import annotations

import math

import AppKit
import objc
import Quartz
from gateway.bar.colors import COLORS, components
from gateway.bar.confirmation import CAPTION_LINE_HEIGHT, ConfirmationContent
from gateway.bar.state import (
    BOX_HEIGHT,
    BOX_MIN_WIDTH,
    BOX_WIDTH,
    CAPTION_GAP,
    CROSS_ROOM,
    GAP,
    PADDING,
    REQUEST_LINES,
    SCREEN_MARGIN,
    BoxContent,
    BoxDrag,
    Rectangle,
    beside_pointer,
    box_edges,
    box_height_limit,
    caption_area,
    clear_height,
    clear_of,
    grown_box,
    height_for_next_reply,
    inside_screen,
    is_at_caption,
    room_to_grow,
)

APPEARANCE = (
    AppKit.NSAppearanceNameVibrantDark
    if COLORS.is_dark
    else AppKit.NSAppearanceNameVibrantLight
)
# NSCursorFrameResizePosition and NSCursorFrameResizeDirections of AppKit.
RESIZE_TOP, RESIZE_LEFT, RESIZE_BOTTOM, RESIZE_RIGHT = 1, 2, 4, 8
RESIZE_BOTH_WAYS = 3
COPY_FONT_POINTS = 11
COPY_HEIGHT = 19
# From the copy button to the right edge of the box and to the close button over it.
COPY_MARGIN, COPY_GAP = 7, 3
COPIED_SECONDS = 2
# From the close button to the edges of the box, which puts it in the middle of the first line.
CLOSE_MARGIN = 19


def is_draggable(
    content: AppKit.NSView, event: AppKit.NSEvent, inside: AppKit.NSView | None = None
) -> bool:
    """Whether the pointer is at an empty place or a text, and not at a button or at what moves a scroller."""
    point = event.locationInWindow()
    hit = content.hitTest_(point)
    if hit is None or (inside is not None and not hit.isDescendantOf_(inside)):
        return False
    elif isinstance(hit, AppKit.NSScroller):
        return hit.testPart_(point) != AppKit.NSScrollerKnob
    else:
        return not isinstance(hit, AppKit.NSButton)


def box_origin(
    size: tuple[float, float], capsule: Rectangle, screen: Rectangle
) -> tuple[float, float]:
    """Over the capsule. Under the capsule is the request."""
    x = capsule[0] + (capsule[2] - size[0]) / 2
    y = capsule[1] + capsule[3] + GAP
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
    box: TaskBox | RequestBox

    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False

    def performWindowDragWithEvent_(self, event: AppKit.NSEvent) -> None:
        # The box and the capsule are moved in resize.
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


def box_panel(
    collection_behavior: int, background: AppKit.NSView, title: str
) -> BoxPanel:
    panel = BoxPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (BOX_WIDTH, BOX_HEIGHT)),
        AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    # Like the capsule, it is a window the pointer lock has to take away at once.
    panel.setTitle_(title)
    panel.setAnimationBehavior_(AppKit.NSWindowAnimationBehaviorNone)
    panel.setLevel_(AppKit.NSStatusWindowLevel)
    panel.setCollectionBehavior_(collection_behavior)
    panel.setHidesOnDeactivate_(False)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(False)
    panel.setAppearance_(AppKit.NSAppearance.appearanceNamed_(APPEARANCE))
    panel.contentView().addSubview_(background)
    return panel


class CopyButton(AppKit.NSButton):
    """Shows beside selected text and says that it was copied."""

    box: TaskBox

    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True

    def copyText_(self, sender: AppKit.NSButton) -> None:
        self.box.copy()


class BarGrip:
    """A press on a box at the bar. The box goes where the bar goes, so the press moves the bar."""

    def __init__(self, bar: AppKit.NSPanel) -> None:
        self.bar = bar
        # From the origin of the bar to the pointer that drags it.
        self.offset: tuple[float, float] | None = None

    def take(self) -> None:
        pointer, origin = AppKit.NSEvent.mouseLocation(), self.bar.frame().origin
        self.offset = pointer.x - origin.x, pointer.y - origin.y

    def follow(self, kind: int) -> bool:
        """Whether an event with this type belongs to the drag."""
        if self.offset is None:
            return False
        elif kind == AppKit.NSEventTypeLeftMouseDragged:
            pointer = AppKit.NSEvent.mouseLocation()
            self.bar.setFrameOrigin_(
                self.bar.nearest_place(
                    (pointer.x - self.offset[0], pointer.y - self.offset[1])
                )
            )
            return True
        elif kind == AppKit.NSEventTypeLeftMouseUp:
            self.offset = None
            return True
        else:
            return False


class RequestBox:
    """The last request that SGLive took, under the capsule and as wide. A long one shows its end, and the user scrolls to the rest."""

    def __init__(
        self,
        collection_behavior: int,
        background: AppKit.NSView,
        content: ConfirmationContent,
        bar: AppKit.NSPanel,
    ) -> None:
        self.panel = box_panel(collection_behavior, background, "SGLive Request")
        self.panel.box = self
        self.content = content
        self.grip = BarGrip(bar)
        self.is_shown = False
        self.request = ""
        self.placed: tuple[tuple[float, float], tuple[float, float]] | None = None

    def show_cursor(self) -> None:
        # Its edges are not for dragging.
        pass

    def resize(self, event: AppKit.NSEvent) -> bool:
        """Whether the event belongs to a drag of the bar."""
        if event.type() == AppKit.NSEventTypeLeftMouseDown and is_draggable(
            self.panel.contentView(), event
        ):
            self.grip.take()
            return True
        else:
            return self.grip.follow(event.type())

    def is_in_hand(self) -> bool:
        return self.is_shown and self.grip.offset is not None

    def lay_out(self, request: str, width: float, room: float) -> float:
        """Shows the request in at most this height, and returns the height it takes."""
        is_new = request != self.request
        self.request = request
        return self.content.layout(
            request,
            width,
            min(room, 2 * PADDING + REQUEST_LINES * CAPTION_LINE_HEIGHT),
            "",
            first_character=len(request) - 1 if is_new else None,
            corner_points=CROSS_ROOM,
        )

    def show(self, capsule: Rectangle) -> None:
        left, bottom, width, _ = capsule
        height = self.content.height_points
        frame = (left, bottom - GAP - height), (width, height)
        if frame != self.placed:
            self.placed = frame
            self.panel.setFrame_display_(frame, True)
        else:
            pass
        if not self.is_shown:
            self.is_shown = True
            self.panel.orderFrontRegardless()
            self.content.scroll_view.flashScrollers()
        else:
            pass

    def hide(self) -> None:
        if self.is_shown:
            self.is_shown = False
            self.grip.offset = None
            self.panel.orderOut_(None)
        else:
            pass


class TaskBox:
    def __init__(
        self,
        collection_behavior: int,
        background: AppKit.NSView,
        close_button: AppKit.NSButton,
        content: ConfirmationContent,
        bar: AppKit.NSPanel | None = None,
    ) -> None:
        self.panel = box_panel(collection_behavior, background, "SGLive Task Box")
        self.background = background
        self.close_button = close_button
        self.content = content
        # Note (Jiaxin Deng): a box over the capsule goes where the bar goes, so a drag of it moves the bar.
        self.grip = BarGrip(bar) if bar is not None else None
        # A free box is beside the pointer of the agent until the user moves it, and has four free sides.
        self.is_free = bar is None
        self.box_id = -1
        self.point: tuple[float, float] | None = None
        self.is_held = False
        self.panel.contentView().addSubview_(close_button)
        self.copy_button = CopyButton.alloc().initWithFrame_(((0, 0), (1, 1)))
        self.copy_button.box = self
        self.copy_button.setTarget_(self.copy_button)
        self.copy_button.setAction_("copyText:")
        self.copy_button.setBordered_(False)
        self.copy_button.setWantsLayer_(True)
        self.copy_button.layer().setCornerRadius_(COPY_HEIGHT / 2)
        self.copy_button.setHidden_(True)
        self.panel.contentView().addSubview_(self.copy_button)
        self.chinese = True
        # Where the selection starts while the user drags over the text.
        self.selected_from: int | None = None
        self.is_copied = False
        self.copied_at: float | None = None
        self.is_shown = False
        self.revision = -1
        self.placed: tuple[tuple[float, float], tuple[float, float]] | None = None
        # The height is infinite until the user chooses one.
        self.size: tuple[float, float] = BOX_WIDTH, math.inf
        # The height before a drag of the text that shows now.
        self.height_before = 0.0
        self.room: tuple[float, float] = BOX_WIDTH, BOX_HEIGHT
        self.capsule: Rectangle = 0, 0, 0, 0
        self.screen: Rectangle = 0, 0, 0, 0
        self.drag: BoxDrag | None = None
        # The last drag of a free box and where its pointer was, which tell where the box is now.
        self.moved: tuple[BoxDrag, tuple[float, float]] | None = None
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
            pass
        far = 0 if self.is_free else 1
        return box_edges(point, size, far)

    def display_mark(self) -> Rectangle:
        """What tells the display an open free box belongs on: the pointer that moves it, or else its frame."""
        if self.moved is not None and self.moved[0].edges == (0, 0):
            x, y = self.moved[1]
            return x - 0.5, y - 0.5, 1, 1
        else:
            frame = self.panel.frame()
            return frame.origin.x, frame.origin.y, frame.size.width, frame.size.height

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
        """Whether the event belongs to a drag of an edge or of the whole box. The next refresh shows the result."""
        kind = event.type()
        pointer = AppKit.NSEvent.mouseLocation()
        if kind == AppKit.NSEventTypeLeftMouseDown:
            edges = self.edges()
            if edges is not None:
                self.height_before = max(self.height_before, self.size[1])
                limit = box_height_limit(self.size[1], self.screen[3])
                self.size = self.size[0], limit
            else:
                pass
            if edges is not None and self.is_free:
                # What the capsule left no room for ends with the first drag of an edge.
                self.size = (
                    min(self.size[0], self.room[0]),
                    min(self.size[1], self.room[1]),
                )
                self.room = self.screen[2:]
            elif edges is None and (
                not self.is_shown or not is_draggable(self.panel.contentView(), event)
            ):
                return False
            elif edges is None and self.content.is_at_text(
                self.panel.contentView(), event.locationInWindow()
            ):
                self.selected_from = self.selected_unit(event)
                self.content.select(self.selected_from, self.selected_from)
                self.copy_button.setHidden_(True)
                return True
            elif edges is None and self.is_free:
                edges = 0, 0
            elif edges is None:
                self.grip.take()
                return True
            else:
                pass
            origin, size = self.placed
            self.kept_character = (
                None
                if self.content.is_at_end()
                else self.content.first_shown_character()
            )
            self.drag = BoxDrag(
                size=self.size,
                frame=(*origin, *size),
                edges=edges,
                pointer=(pointer.x, pointer.y),
                center=(
                    None if self.is_free else self.capsule[0] + self.capsule[2] / 2
                ),
                screen=self.screen,
                minimum_width=BOX_MIN_WIDTH,
            )
            return True
        elif self.grip is not None and self.grip.follow(kind):
            return True
        elif self.selected_from is not None:
            return self.select(event)
        elif self.drag is None:
            return False
        elif kind == AppKit.NSEventTypeLeftMouseDragged:
            self.size = self.drag.size_at((pointer.x, pointer.y))
            self.is_held = True
            self.moved = self.drag, (pointer.x, pointer.y)
            return True
        elif kind == AppKit.NSEventTypeLeftMouseUp:
            self.drag = None
            return True
        else:
            return False

    def selected_unit(self, event: AppKit.NSEvent) -> int:
        return self.content.unit_at(self.panel.contentView(), event.locationInWindow())

    def select(self, event: AppKit.NSEvent) -> bool:
        """Whether the event belongs to the drag over the text."""
        if event.type() == AppKit.NSEventTypeLeftMouseDragged:
            unit = self.selected_unit(event)
            self.content.select(self.selected_from, unit)
            self.content.action_view.scrollRangeToVisible_((unit, 0))
            return True
        elif event.type() == AppKit.NSEventTypeLeftMouseUp:
            self.selected_from = None
            self.is_copied, self.copied_at = False, None
            self.show_copy_button()
            return True
        else:
            return False

    def selected_text(self) -> str:
        return self.content.selected_text()

    def show_copy_button(self) -> None:
        """Under the cross, beside the text."""
        if self.is_copied:
            name = "已复制" if self.chinese else "Copied"
        else:
            name = "复制" if self.chinese else "Copy"
        font = AppKit.NSFont.systemFontOfSize_(COPY_FONT_POINTS)
        # As Voxt draws its copy buttons: its quieter ink on a faint fill.
        color = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(
            *components(COLORS.secondary), 1
        )
        self.copy_button.setAttributedTitle_(
            AppKit.NSAttributedString.alloc().initWithString_attributes_(
                name,
                {
                    AppKit.NSFontAttributeName: font,
                    AppKit.NSForegroundColorAttributeName: color,
                },
            )
        )
        self.copy_button.layer().setBackgroundColor_(
            Quartz.CGColorCreateSRGB(*components(COLORS.control), 1)
        )
        width = math.ceil(self.copy_button.attributedTitle().size().width) + 10
        box_width, box_height = self.placed[1]
        cross = self.close_button.frame().size
        top = box_height - CLOSE_MARGIN - cross.height - COPY_GAP
        self.copy_button.setFrame_(
            (
                (box_width - COPY_MARGIN - width, top - COPY_HEIGHT),
                (width, COPY_HEIGHT),
            )
        )
        self.copy_button.setHidden_(not self.selected_text())

    def copy(self) -> None:
        board = AppKit.NSPasteboard.generalPasteboard()
        board.clearContents()
        board.setString_forType_(self.selected_text(), AppKit.NSPasteboardTypeString)
        self.is_copied, self.copied_at = True, None
        self.show_copy_button()

    def refresh_copy_button(self, now_seconds: float) -> None:
        if self.copy_button.isHidden():
            pass
        elif not self.is_copied:
            pass
        elif self.copied_at is None:
            self.copied_at = now_seconds
        elif now_seconds - self.copied_at >= COPIED_SECONDS:
            self.copy_button.setHidden_(True)
        else:
            pass

    def is_in_hand(self) -> bool:
        return self.is_shown and (
            self.drag is not None
            or self.selected_from is not None
            or self.is_bar_in_hand()
        )

    def is_bar_in_hand(self) -> bool:
        return self.grip is not None and self.grip.offset is not None

    def follows(self, box_id: int, point: tuple[float, float]) -> bool:
        """Whether a free box goes to this point, which it does not while the user has it or is at it."""
        if self.drag is not None or self.selected_from is not None:
            return False
        elif box_id != self.box_id:
            return True
        elif self.is_held:
            return False
        else:
            pointer = AppKit.NSEvent.mouseLocation()
            return not is_at_caption(
                (pointer.x, pointer.y), (*self.placed[0], *self.placed[1]), point
            )

    def show(
        self,
        content: BoxContent,
        revision: int,
        can_close: bool,
        capsule: Rectangle,
        screen: Rectangle,
        point: tuple[float, float] | None = None,
        others: tuple[Rectangle, ...] = (),
        box_id: int = 0,
    ) -> None:
        """A free box goes to the point. Without one it stays where it is."""
        if box_id != self.box_id and self.drag is not None:
            # Another task takes nothing out of the hand of the user.
            self.box_id, self.is_held = box_id, True
        elif box_id != self.box_id:
            self.box_id, self.is_held = box_id, False
            self.moved = self.point = None
        else:
            pass
        is_new = revision != self.revision
        goes = point is not None and (is_new or point != self.point)
        if self.is_free and not goes and self.drag is None:
            shown = *self.placed[0], *self.placed[1]
            area = room_to_grow(shown, screen, capsule, self.capsule)
        else:
            area = screen
        if point is not None and self.drag is None:
            area = caption_area(point, screen, capsule) or area
        else:
            pass
        self.capsule, self.screen = capsule, screen
        if self.is_free and goes:
            self.room = (
                screen[2] - 2 * SCREEN_MARGIN,
                math.floor(clear_height(area, capsule)),
            )
        elif self.is_free:
            self.room = min(self.room[0], screen[2]), min(self.room[1], screen[3])
        else:
            # The capsule stays where it is, and a long text scrolls in what is left over it.
            room = screen[1] + screen[3] - capsule[1] - capsule[3] - GAP
            self.room = screen[2], math.floor(room)
        width = min(self.size[0], self.room[0])
        if is_new and self.drag is None:
            self.kept_character = None
            height = height_for_next_reply(self.size[1], self.height_before, screen[3])
            self.size = self.size[0], height
            self.height_before = 0.0
        else:
            pass
        button = self.close_button.frame().size
        height = self.content.layout(
            content.text,
            width,
            min(box_height_limit(self.size[1], screen[3]), self.room[1], area[3]),
            content.title,
            footer=content.needs,
            # A new reply shows its end; more lines of the task leave the reader where they are.
            first_character=len(content.text) - 1 if is_new else self.kept_character,
            corner_points=CROSS_ROOM,
        )
        if self.drag is None:
            self.kept_character = None
        else:
            pass
        self.revision = revision
        title = self.content.guidance.frame().size
        # The name of the task ends before the cross.
        self.content.guidance.setFrameSize_(
            (width - PADDING - CROSS_ROOM, title.height)
        )
        size = width, height
        if not self.is_free:
            frame = box_origin(size, capsule, screen), size
        elif goes:
            self.point = point
            frame = (
                beside_pointer(point, size, area, capsule, others, gap=CAPTION_GAP),
                size,
            )
        elif point is not None and size != self.placed[1]:
            frame = grown_box(shown, size, point, area), size
        elif self.moved is not None:
            drag, pointer = self.moved
            frame = inside_screen(drag.origin_at(pointer, size), size, area), size
            self.moved = self.moved if self.drag is not None else None
        else:
            # Note (Jiaxin Deng): macOS moves the window itself when its display goes away.
            window = self.panel.frame()
            # More text goes on below, so that the lines the user reads do not move.
            bottom = window.origin.y + window.size.height - size[1]
            frame = inside_screen((window.origin.x, bottom), size, area), size
        if self.is_free and self.drag is None:
            frame = clear_of((*frame[0], *size), screen, capsule), size
        else:
            pass
        if frame != self.placed:
            self.place(frame)
            self.close_button.setFrameOrigin_(
                (
                    width - button.width - CLOSE_MARGIN,
                    height - button.height - CLOSE_MARGIN,
                )
            )
        else:
            pass
        if not self.copy_button.isHidden():
            self.show_copy_button()
        else:
            pass
        self.close_button.setHidden_(not can_close)
        if not self.is_shown:
            self.is_shown = True
            self.panel.orderFrontRegardless()
        else:
            pass
        if is_new:
            # Note (Jiaxin Deng): only whole lines show, so a long reply looks complete without its scroller.
            self.content.scroll_view.flashScrollers()
        else:
            pass

    def place(self, frame: tuple[tuple[float, float], tuple[float, float]]) -> None:
        self.placed = frame
        self.panel.setFrame_display_(frame, True)

    def hide(self) -> None:
        if self.is_shown:
            self.is_shown = False
            self.drag = self.selected_from = None
            self.content.select(0, 0)
            self.copy_button.setHidden_(True)
            if self.grip is not None:
                self.grip.offset = None
            else:
                pass
            self.panel.orderOut_(None)
            self.show_cursor()
        else:
            pass
