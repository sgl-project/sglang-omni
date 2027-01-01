"""Pure Pillow agent pointer renderer and overlay controller for Windows."""

from __future__ import annotations

import time
from typing import Protocol

from gateway.bar.image import OVERSAMPLING, scaled_down
from gateway.bar.state import BarView, CursorMotion
from PIL import Image, ImageDraw

POINTER_POLL_MILLISECONDS = 16
CURSOR_SIZE = 44
PRESS_SECONDS = 0.12
DOUBLE_PRESS_GAP_SECONDS = 0.035
PRESS_SCALE = 0.83
POINTER_CACHE_LIMIT = 64
POINTER_FILL = (255, 255, 255, 255)
POINTER_STROKE = (32, 33, 36, 255)
POINTER_STROKE_WIDTH = 1.4
ARROW_VERTICES = (
    (0.0, 0.0),
    (0.0, 17.0),
    (5.0, 13.0),
    (8.0, 20.0),
    (11.0, 19.0),
    (8.0, 12.0),
    (15.0, 12.0),
)


class PointerSurface(Protocol):
    """Click-through layered surface that displays one RGBA image at screen coordinates."""

    def show(self, picture: Image.Image, left: int, top: int) -> None: ...

    def set_visible(self, is_shown: bool) -> None: ...

    def close(self) -> None: ...


def pointer_flip(tip_x: float, tip_y: float) -> tuple[int, int]:
    """Choose arrow directions in y-down panel points so the pointer stays inside its panel near screen edges."""
    horizontal = -1 if tip_x + 16 > CURSOR_SIZE else 1
    vertical = -1 if tip_y > CURSOR_SIZE / 2 + 1 else 1
    return horizontal, vertical


def point_in_bounds(
    point: tuple[float, float],
    bounds: tuple[int, int, int, int],
) -> bool:
    """Whether a physical pixel coordinate lies inside the target display bounds."""
    bounds_left, bounds_top, bounds_width, bounds_height = bounds
    return (
        bounds_left <= point[0] < bounds_left + bounds_width
        and bounds_top <= point[1] < bounds_top + bounds_height
    )


def pointer_geometry(
    point: tuple[float, float],
    bounds: tuple[int, int, int, int],
    panel_size_pixels: int,
) -> tuple[int, int, int, int]:
    """Keep the pointer panel inside bounds in physical pixels while preserving the target as the local tip."""
    bounds_left, bounds_top, bounds_width, bounds_height = bounds
    bounds_right = bounds_left + bounds_width
    bounds_bottom = bounds_top + bounds_height
    target_x = round(point[0])
    target_y = round(point[1])
    origin_left = max(
        bounds_left,
        min(target_x - panel_size_pixels // 2, bounds_right - panel_size_pixels),
    )
    origin_top = max(
        bounds_top,
        min(target_y - panel_size_pixels // 2, bounds_bottom - panel_size_pixels),
    )
    return origin_left, origin_top, target_x - origin_left, target_y - origin_top


def draw_pointer(
    panel_size_pixels: int,
    tip_x_pixels: int,
    tip_y_pixels: int,
    horizontal: int = 1,
    vertical: int = 1,
    pressed: bool = False,
) -> Image.Image:
    """Render the standard agent arrow at panel_size_pixels with 4x supersampling."""
    size = max(1, panel_size_pixels)
    large_size = size * OVERSAMPLING
    unit = large_size / CURSOR_SIZE
    press_scale = PRESS_SCALE if pressed else 1.0
    vertices = [
        (
            tip_x_pixels * OVERSAMPLING + horizontal * x * press_scale * unit,
            tip_y_pixels * OVERSAMPLING + vertical * y * press_scale * unit,
        )
        for x, y in ARROW_VERTICES
    ]
    large = Image.new("RGBA", (large_size, large_size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(large, "RGBA")
    stroke_width = max(1, round(POINTER_STROKE_WIDTH * unit))
    pen.polygon(vertices, fill=POINTER_FILL)
    pen.line(
        [*vertices, vertices[0]],
        fill=POINTER_STROKE,
        width=stroke_width,
        joint="curve",
    )
    return scaled_down(large)


class WindowsAgentPointer:
    """Show an independent click-through cursor on Windows without blocking executor dispatch."""

    def __init__(
        self,
        panel: PointerSurface,
        scale: float,
        bounds: tuple[int, int, int, int],
    ) -> None:
        self.panel = panel
        self.scale = scale if scale > 0 else 1.0
        self.bounds = bounds
        self.panel_size_pixels = max(1, round(CURSOR_SIZE * self.scale))
        self.shown_cursor_point: tuple[float, float] | None = None
        self.last_view_cursor_point: tuple[float, float] | None = None
        self.shown_geometry: tuple[int, int, int, int, bool] | None = None
        self.motion: CursorMotion | None = None
        self.motion_target_pixels: tuple[float, float] | None = None
        self.pending_press_count = 0
        self.press_started: float | None = None
        self.press_count = 0
        self.pressed = False
        self.picture_cache: dict[tuple[int, int, int, int, bool], Image.Image] = {}

    @property
    def is_animating(self) -> bool:
        if (
            self.motion is not None
            or self.pending_press_count
            or self.press_started is not None
        ):
            return True
        else:
            return False

    def to_points(self, pixel: tuple[float, float]) -> tuple[float, float]:
        return pixel[0] / self.scale, pixel[1] / self.scale

    def to_pixels(self, point: tuple[float, float]) -> tuple[float, float]:
        return point[0] * self.scale, point[1] * self.scale

    def picture_for(
        self,
        tip_x_pixels: int,
        tip_y_pixels: int,
        pressed: bool,
    ) -> Image.Image:
        tip_x = tip_x_pixels / self.scale
        tip_y = tip_y_pixels / self.scale
        horizontal, vertical = pointer_flip(tip_x, tip_y)
        key = (tip_x_pixels, tip_y_pixels, horizontal, vertical, pressed)
        cached = self.picture_cache.get(key)
        if cached is not None:
            return cached
        else:
            if len(self.picture_cache) >= POINTER_CACHE_LIMIT:
                self.picture_cache.clear()
            else:
                pass
            picture = draw_pointer(
                self.panel_size_pixels,
                tip_x_pixels,
                tip_y_pixels,
                horizontal=horizontal,
                vertical=vertical,
                pressed=pressed,
            )
            self.picture_cache[key] = picture
            return picture

    def place_cursor(self, point: tuple[float, float] | None) -> None:
        if point is None or not point_in_bounds(point, self.bounds):
            self.shown_cursor_point = None
            if self.shown_geometry is not None:
                self.shown_geometry = None
                self.panel.set_visible(False)
            else:
                pass
            return
        else:
            self.shown_cursor_point = point
        origin_left, origin_top, tip_x_pixels, tip_y_pixels = pointer_geometry(
            point, self.bounds, self.panel_size_pixels
        )
        geometry = (origin_left, origin_top, tip_x_pixels, tip_y_pixels, self.pressed)
        if geometry == self.shown_geometry:
            return
        else:
            pass
        self.shown_geometry = geometry
        picture = self.picture_for(tip_x_pixels, tip_y_pixels, self.pressed)
        self.panel.show(picture, origin_left, origin_top)
        self.panel.set_visible(True)

    def set_pressed(self, pressed: bool) -> None:
        if self.pressed != pressed:
            self.pressed = pressed
            if self.shown_cursor_point is not None and self.shown_geometry is not None:
                self.place_cursor(self.shown_cursor_point)
            else:
                pass
        else:
            pass

    def approach(self, target: tuple[float, float] | None, now: float) -> None:
        start = self.shown_cursor_point
        self.press_started = None
        if target is not None and not point_in_bounds(target, self.bounds):
            self.motion = None
            self.motion_target_pixels = None
            self.pending_press_count = 0
            self.pressed = False
            self.place_cursor(None)
            return
        else:
            pass
        self.set_pressed(False)
        if target is not None and start is not None and start != target:
            self.motion = CursorMotion(
                start_point=self.to_points(start),
                target_point=self.to_points(target),
                started_at_seconds=now,
            )
            self.motion_target_pixels = target
            return
        else:
            pass
        self.motion = None
        self.motion_target_pixels = None
        if target is not None:
            self.place_cursor(target)
        else:
            pass

    def apply(self, view: BarView, now: float | None = None) -> None:
        cursor_point = view.cursor_point if view.connected else None
        point_changed = cursor_point != self.last_view_cursor_point
        self.last_view_cursor_point = cursor_point
        if cursor_point is None:
            self.motion = None
            self.motion_target_pixels = None
            self.pending_press_count = 0
            self.press_started = None
            self.set_pressed(False)
            self.place_cursor(None)
            return
        else:
            pass
        if view.is_drawing:
            # Pen steps arrive closely together; animating each one would trail behind the stroke.
            self.motion = None
            self.motion_target_pixels = None
            self.pending_press_count = 0
            self.press_started = None
            self.set_pressed(False)
            self.place_cursor(cursor_point)
            return
        else:
            pass
        if point_changed or view.pointer_press_count:
            self.pending_press_count = view.pointer_press_count
            self.approach(cursor_point, time.monotonic() if now is None else now)
        else:
            pass

    def refresh(self, now: float | None = None) -> None:
        current_seconds = time.monotonic() if now is None else now
        if self.motion is not None:
            position, arrived = self.motion.sample(current_seconds)
            if arrived and self.motion_target_pixels is not None:
                self.place_cursor(self.motion_target_pixels)
            else:
                self.place_cursor(self.to_pixels(position))
            if arrived:
                self.motion = None
                self.motion_target_pixels = None
            else:
                pass
        else:
            pass
        if self.motion is None:
            if self.pending_press_count and self.shown_cursor_point is not None:
                self.press_started = current_seconds
                self.press_count = self.pending_press_count
                self.pending_press_count = 0
                self.set_pressed(True)
            else:
                self.pending_press_count = 0
        else:
            pass
        if self.press_started is not None:
            elapsed = current_seconds - self.press_started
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
        else:
            pass

    def close(self) -> None:
        self.panel.close()
