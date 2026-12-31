"""The native agent pointer, drawn in a separate click-through macOS panel."""

from __future__ import annotations

import io
import json
import os
import time

import AppKit
import Quartz
from gateway.bar.annotate import draw_annotations
from gateway.bar.colors import COLORS, components
from gateway.bar.fonts import bar_font
from gateway.bar.state import (
    GLASS_OPACITY,
    STEP_HEIGHT,
    STEP_WIDTH,
    TEXT_SIZE,
    BarView,
    CursorMotion,
    Rectangle,
    appkit_display_point,
    beside_pointer,
    cursor_panel_geometry,
)
from PIL import Image, ImageFont

POLL_SECONDS = 1 / 60
CURSOR_SIZE = 44
STEP_PADDING = 14
PRESS_SECONDS = 0.12
DOUBLE_PRESS_GAP_SECONDS = 0.035


class PointerPanel(AppKit.NSPanel):
    def canBecomeKeyWindow(self) -> bool:
        return False

    def canBecomeMainWindow(self) -> bool:
        return False

    def isAccessibilityElement(self) -> bool:
        return False

    def accessibilityIsIgnored(self) -> bool:
        return True


class AgentPointerView(AppKit.NSView):
    tip: tuple[float, float]
    pressed: bool

    def isAccessibilityElement(self) -> bool:
        return False

    def accessibilityIsIgnored(self) -> bool:
        return True

    def drawRect_(self, dirty_rect: AppKit.NSRect) -> None:
        tip_x, tip_y = self.tip
        AppKit.NSColor.clearColor().setFill()
        AppKit.NSRectFillUsingOperation(
            self.bounds(), AppKit.NSCompositingOperationCopy
        )
        # The arrow's first vertex is the actual target. Turn the shape inward near a screen edge.
        horizontal = -1 if tip_x + 16 > CURSOR_SIZE else 1
        vertical = 1 if tip_y < 21 else -1
        scale = 0.83 if self.pressed else 1.0
        vertices = [(0, 0), (0, 17), (5, 13), (8, 20), (11, 19), (8, 12), (15, 12)]
        path = AppKit.NSBezierPath.bezierPath()
        path.moveToPoint_((tip_x, tip_y))
        for x, y in vertices[1:]:
            path.lineToPoint_(
                (tip_x + horizontal * x * scale, tip_y + vertical * y * scale)
            )
        path.closePath()
        AppKit.NSColor.whiteColor().setFill()
        path.fill()
        AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(
            32 / 255, 33 / 255, 36 / 255, 1.0
        ).setStroke()
        path.setLineWidth_(1.4)
        path.stroke()


def click_through_panel(
    size: tuple[float, float], collection_behavior: int
) -> PointerPanel:
    # Both windows belong to the bar's process, so the desktop capture excludes them together.
    panel = PointerPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), size),
        AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    # By this name the pointer lock and the input monitor know that clicks go through.
    panel.setTitle_("SGLive Agent Pointer")
    panel.setLevel_(AppKit.NSStatusWindowLevel + 1)
    panel.setCollectionBehavior_(collection_behavior)
    panel.setIgnoresMouseEvents_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(False)
    panel.contentView().setAccessibilityElement_(False)
    return panel


def marker_location(
    point: tuple[float, float], is_usable: bool = False
) -> tuple[tuple[float, float], Rectangle] | None:
    """The point as AppKit has it, and the display it is on, or only the usable part of that."""
    for screen in AppKit.NSScreen.screens():
        display = Quartz.CGDisplayBounds(
            int(screen.deviceDescription()["NSScreenNumber"])
        )
        frame = screen.frame()
        display_frame = (
            frame.origin.x,
            frame.origin.y,
            frame.size.width,
            frame.size.height,
        )
        center = appkit_display_point(
            point,
            (
                display.origin.x,
                display.origin.y,
                display.size.width,
                display.size.height,
            ),
            display_frame,
        )
        if center is not None and is_usable:
            usable = screen.visibleFrame()
            return center, (
                usable.origin.x,
                usable.origin.y,
                usable.size.width,
                usable.size.height,
            )
        elif center is not None:
            return center, display_frame
        else:
            pass
    return None


class StepLine:
    """The current step in one line beside the pointer."""

    def __init__(self, collection_behavior: int) -> None:
        self.panel = click_through_panel((STEP_WIDTH, STEP_HEIGHT), collection_behavior)
        background = self.panel.contentView()
        background.setWantsLayer_(True)
        background.layer().setCornerRadius_(STEP_HEIGHT / 2)
        background.layer().setBackgroundColor_(
            Quartz.CGColorCreateSRGB(*components(COLORS.face), GLASS_OPACITY)
        )
        self.label = AppKit.NSTextField.labelWithString_("")
        self.label.setAccessibilityElement_(False)
        self.label.setFont_(bar_font(TEXT_SIZE))
        self.label.setTextColor_(
            AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(
                *components(COLORS.text), 1
            )
        )
        self.label.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        background.addSubview_(self.label)
        self.text = ""
        self.size: tuple[float, float] = STEP_WIDTH, STEP_HEIGHT
        self.placed: tuple[tuple[float, float], tuple[float, float]] | None = None

    def show(
        self,
        text: str,
        point: tuple[float, float] | None,
        capsule: Rectangle,
        others: tuple[Rectangle, ...],
    ) -> None:
        """Without a text or a place for it the line is hidden."""
        location = marker_location(point, True) if text and point is not None else None
        if location is None:
            if self.placed is not None:
                self.placed = None
                self.panel.orderOut_(None)
            else:
                pass
            return
        else:
            pass
        if text != self.text:
            self.text = text
            self.label.setStringValue_(text)
            self.label.sizeToFit()
            label = self.label.frame().size
            width = min(label.width, STEP_WIDTH - 2 * STEP_PADDING)
            self.label.setFrame_(
                (
                    (STEP_PADDING, (STEP_HEIGHT - label.height) / 2),
                    (width, label.height),
                )
            )
            self.size = width + 2 * STEP_PADDING, STEP_HEIGHT
        else:
            pass
        origin = beside_pointer(location[0], self.size, location[1], capsule, others)
        frame = origin, self.size
        if frame != self.placed:
            was_shown = self.placed is not None
            self.placed = frame
            self.panel.setFrame_display_(frame, True)
            if not was_shown:
                self.panel.orderFrontRegardless()
            else:
                pass
        else:
            pass


def user_pointer() -> tuple[float, float]:
    """Where the user has the pointer now, as Quartz counts it."""
    point = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return point.x, point.y


class AgentPointerOverlay:
    """Show an independent cursor that never blocks an executor action."""

    def __init__(self, collection_behavior: int) -> None:
        self.panel = click_through_panel(
            (CURSOR_SIZE, CURSOR_SIZE), collection_behavior
        )
        self.cursor = AgentPointerView.alloc().initWithFrame_(
            ((0, 0), (CURSOR_SIZE, CURSOR_SIZE))
        )
        self.cursor.tip = CURSOR_SIZE / 2, CURSOR_SIZE / 2
        self.cursor.pressed = False
        self.panel.contentView().addSubview_(self.cursor)
        self.shown_cursor_point: tuple[float, float] | None = None
        self.last_view_cursor_point: tuple[float, float] | None = None
        self.shown_geometry: tuple[tuple[float, float], tuple[float, float]] | None = (
            None
        )
        self.motion: CursorMotion | None = None
        self.pending_press_count = 0
        self.press_started: float | None = None
        self.press_count = 0

    def place_cursor(self, point: tuple[float, float] | None) -> None:
        self.shown_cursor_point = point
        location = marker_location(point) if point is not None else None
        geometry = (
            cursor_panel_geometry(location[0], location[1], CURSOR_SIZE)
            if location
            else None
        )
        if geometry == self.shown_geometry:
            return
        self.shown_geometry = geometry
        if geometry is None:
            self.panel.orderOut_(None)
            return
        origin, self.cursor.tip = geometry
        self.panel.setFrameOrigin_(origin)
        self.cursor.setNeedsDisplay_(True)
        self.panel.orderFrontRegardless()

    def refresh_display(self) -> None:
        # The same Quartz point can move to another display, or disappear, when monitors are reconfigured.
        if self.shown_cursor_point is not None:
            self.place_cursor(self.shown_cursor_point)

    def set_pressed(self, pressed: bool) -> None:
        if self.cursor.pressed != pressed:
            self.cursor.pressed = pressed
            self.cursor.setNeedsDisplay_(True)

    def approach(self, target: tuple[float, float] | None) -> None:
        start = self.shown_cursor_point
        start_location = marker_location(start) if start is not None else None
        target_location = marker_location(target) if target is not None else None
        self.press_started = None
        self.set_pressed(False)
        if (
            target is not None
            and start is not None
            and start != target
            and start_location is not None
            and target_location is not None
            and start_location[1] == target_location[1]
        ):
            self.motion = CursorMotion(
                start_point=start,
                target_point=target,
                started_at_seconds=time.monotonic(),
            )
            return
        self.motion = None
        if target is not None:
            self.place_cursor(target)

    def apply(self, view: BarView) -> None:
        cursor_point = view.cursor_point if view.connected else None
        point_changed = cursor_point != self.last_view_cursor_point
        self.last_view_cursor_point = cursor_point
        if cursor_point is None:
            self.motion = None
            self.pending_press_count = 0
            self.press_started = None
            self.set_pressed(False)
            self.place_cursor(None)
            return
        if view.is_drawing:
            # Note (Jiaxin Deng): the pen comes in small steps, and an animation for each would trail far behind it.
            self.motion = None
            self.place_cursor(cursor_point)
        elif point_changed or view.pointer_press_count:
            self.pending_press_count = view.pointer_press_count
            self.approach(cursor_point)

    def refresh(self) -> None:
        # Playback follows completed actions; neither animation nor a hung overlay gates dispatch.
        if self.motion is not None:
            position, arrived = self.motion.sample(time.monotonic())
            self.place_cursor(position)
            if arrived:
                self.motion = None
        if self.motion is None and self.pending_press_count:
            self.press_started = time.monotonic()
            self.press_count = self.pending_press_count
            self.pending_press_count = 0
            self.set_pressed(True)

        if self.press_started is not None:
            elapsed = time.monotonic() - self.press_started
            gap = PRESS_SECONDS + DOUBLE_PRESS_GAP_SECONDS
            total = PRESS_SECONDS if self.press_count == 1 else gap + PRESS_SECONDS
            if elapsed >= total:
                self.press_started = None
                self.set_pressed(False)
            else:
                self.set_pressed(
                    elapsed < PRESS_SECONDS
                    or (self.press_count == 2 and elapsed >= gap)
                )


MACOS_ANNOTATION_FONTS = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)


def load_annotation_font(
    size_px: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in MACOS_ANNOTATION_FONTS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, max(10, size_px))
            except OSError:
                continue
        else:
            pass
    return ImageFont.load_default()


def select_annotation_screen(
    display_id: int | None,
    fallback: AppKit.NSScreen | None,
    screens: tuple[AppKit.NSScreen, ...] | list[AppKit.NSScreen] | None = None,
) -> AppKit.NSScreen | None:
    if display_id is not None:
        candidates = AppKit.NSScreen.screens() if screens is None else screens
        for screen in candidates:
            if int(screen.deviceDescription()["NSScreenNumber"]) == display_id:
                return screen
            else:
                pass
    else:
        pass
    return fallback or AppKit.NSScreen.mainScreen()


def pil_to_nsimage(
    picture: Image.Image, point_size: tuple[float, float]
) -> AppKit.NSImage:
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    raw = buffer.getvalue()
    data = AppKit.NSData.dataWithBytes_length_(raw, len(raw))
    image = AppKit.NSImage.alloc().initWithData_(data)
    image.setSize_(point_size)
    return image


class AnnotationOverlay:
    """Click-through full-display overlay rendering desktop annotations via bar/annotate.py."""

    def __init__(self, collection_behavior: int) -> None:
        self.collection_behavior = collection_behavior
        self.panel: PointerPanel | None = None
        self.image_view: AppKit.NSImageView | None = None
        self.revision = 0
        self.is_shown = False

    def hide(self) -> None:
        if self.panel is not None and self.is_shown:
            self.panel.orderOut_(None)
            self.is_shown = False
        else:
            pass

    def update(
        self,
        view: BarView,
        fallback_screen: AppKit.NSScreen | None,
        now: float,
    ) -> None:
        if not view.connected:
            self.revision = 0
            self.hide()
            return
        elif not view.annotations_json or (
            view.annotate_deadline is not None and now >= view.annotate_deadline
        ):
            self.revision = view.annotate_revision
            self.hide()
            return
        elif view.annotate_revision == self.revision:
            return
        else:
            pass
        self.revision = view.annotate_revision
        try:
            items = json.loads(view.annotations_json)
        except ValueError:
            items = []
        if not isinstance(items, list) or not items:
            self.hide()
            return
        else:
            pass
        screen = select_annotation_screen(view.annotate_display_id, fallback_screen)
        if screen is None:
            self.hide()
            return
        else:
            pass
        frame = screen.frame()
        point_w, point_h = float(frame.size.width), float(frame.size.height)
        scale = float(screen.backingScaleFactor() or 1.0)
        pixel_size = (max(1, round(point_w * scale)), max(1, round(point_h * scale)))
        font = load_annotation_font(round(TEXT_SIZE * scale))
        picture = draw_annotations(items, pixel_size, scale, font)
        ns_image = pil_to_nsimage(picture, (point_w, point_h))
        if self.panel is None or self.image_view is None:
            self.panel = click_through_panel(
                (point_w, point_h), self.collection_behavior
            )
            self.image_view = AppKit.NSImageView.alloc().initWithFrame_(
                ((0, 0), (point_w, point_h))
            )
            self.image_view.setImageScaling_(AppKit.NSImageScaleAxesIndependently)
            self.image_view.setAccessibilityElement_(False)
            self.panel.setContentView_(self.image_view)
        else:
            pass
        self.panel.setFrame_display_(frame, False)
        self.image_view.setFrame_(((0, 0), (point_w, point_h)))
        self.image_view.setImage_(ns_image)
        self.panel.orderFrontRegardless()
        self.is_shown = True
