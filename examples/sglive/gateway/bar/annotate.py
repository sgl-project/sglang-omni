"""Pure Pillow renderer for on-screen highlights, circles, arrows and plain labels."""

from __future__ import annotations

import math
from collections.abc import Sequence

from gateway.bar.colors import COLORS
from gateway.bar.image import drawable
from gateway.bar.state import LINE_HEIGHT
from PIL import Image, ImageDraw, ImageFont

CLEAR = (0, 0, 0, 0)
DEFAULT_COLOR = {
    "highlight": COLORS.warning,
    "circle": COLORS.danger,
    "arrow": COLORS.accent,
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def hex_rgba(hex_color: str, opacity: float = 1.0) -> tuple[int, int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        round(clamp(opacity, 0.0, 1.0) * 255),
    )


def grid_to_px(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    return (
        clamp(x, 0.0, 1000.0) / 1000.0 * width,
        clamp(y, 0.0, 1000.0) / 1000.0 * height,
    )


def draw_label(
    pen: ImageDraw.ImageDraw,
    text: str,
    left: float,
    top: float,
    width: int,
    height: int,
    tint: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale: float,
) -> tuple[float, float, float, float] | None:
    cleaned = drawable(text.strip())
    if not cleaned:
        return None
    else:
        pass
    pad_x, pad_y = round(10 * scale), round(5 * scale)
    text_w = font.getlength(cleaned)
    box_w = text_w + pad_x * 2
    box_h = max(round(26 * scale), round(LINE_HEIGHT * scale) + pad_y * 2)
    margin = round(10 * scale)
    x = clamp(left, margin, max(margin, width - box_w - margin))
    y = clamp(top, margin, max(margin, height - box_h - margin))
    radius = round(6 * scale)
    pen.rounded_rectangle(
        (x, y, x + box_w, y + box_h),
        radius=radius,
        fill=hex_rgba(COLORS.face, 0.90),
        outline=hex_rgba(tint, 0.85),
        width=max(1, round(1.2 * scale)),
    )
    pen.text(
        (x + pad_x, y + box_h / 2),
        cleaned,
        font=font,
        fill=COLORS.text,
        anchor="lm",
    )
    return (x, y, x + box_w, y + box_h)


def draw_arrow(
    pen: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tint: str,
    scale: float,
) -> None:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 3:
        return
    else:
        pass
    ux, uy = dx / length, dy / length
    head_len = min(15.0 * scale, length * 0.4)
    head_w = 6.5 * scale
    stroke = hex_rgba(tint, 0.95)
    line_w = max(3, round(3.0 * scale))
    sx2, sy2 = x2 - ux * head_len * 0.7, y2 - uy * head_len * 0.7
    pen.line((x1, y1, sx2, sy2), fill=stroke, width=line_w)
    bx, by = x2 - ux * head_len, y2 - uy * head_len
    px, py = -uy * head_w, ux * head_w
    pen.polygon([(x2, y2), (bx + px, by + py), (bx - px, by - py)], fill=stroke)
    dot_r = max(3, round(4.5 * scale))
    pen.ellipse((x2 - dot_r, y2 - dot_r, x2 + dot_r, y2 + dot_r), fill=stroke)


def draw_annotations(
    items: Sequence[dict],
    size: tuple[int, int],
    scale: float,
    body_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    """Render normalized 0-1000 screen annotations onto a transparent RGBA overlay image."""
    width, height = size
    canvas = Image.new("RGBA", (width, height), CLEAR)
    pen = ImageDraw.Draw(canvas, "RGBA")
    gap = round(6 * scale)
    stroke_w = max(2, round(2.5 * scale))

    for item in items:
        kind = str(item.get("kind") or "highlight").strip().lower()
        tint = DEFAULT_COLOR.get(kind, COLORS.accent)
        label = str(item.get("label") or item.get("note") or "")

        if kind in ("highlight", "circle") and isinstance(item.get("bbox"), Sequence):
            raw = item["bbox"]
            if len(raw) != 4:
                continue
            else:
                pass
            x1, y1 = grid_to_px(float(raw[0]), float(raw[1]), width, height)
            x2, y2 = grid_to_px(float(raw[2]), float(raw[3]), width, height)
            left, top, right, bottom = (
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2),
            )
            if kind == "highlight":
                # Pillow sizes the corners before rounding the edges, which can invert a short outline.
                pen.rounded_rectangle(
                    (round(left), round(top), round(right), round(bottom)),
                    radius=round(6 * scale),
                    fill=hex_rgba(tint, 0.24),
                    outline=hex_rgba(tint, 0.80),
                    width=max(1, round(1.4 * scale)),
                )
            else:
                pen.ellipse(
                    (left, top, right, bottom),
                    fill=hex_rgba(tint, 0.10),
                    outline=hex_rgba(tint, 0.94),
                    width=stroke_w,
                )
            label_h = max(
                round(26 * scale), round(LINE_HEIGHT * scale) + round(10 * scale)
            )
            draw_label(
                pen,
                label,
                left,
                top - label_h - gap if top >= label_h + gap else bottom + gap,
                width,
                height,
                tint,
                body_font,
                scale,
            )

        elif kind == "arrow":
            start, end = item.get("from"), item.get("to")
            if not (isinstance(end, Sequence) and len(end) == 2):
                continue
            else:
                pass
            x2, y2 = grid_to_px(float(end[0]), float(end[1]), width, height)
            if isinstance(start, Sequence) and len(start) == 2:
                x1, y1 = grid_to_px(float(start[0]), float(start[1]), width, height)
                draw_arrow(pen, x1, y1, x2, y2, tint, scale)
                label_h = max(
                    round(26 * scale), round(LINE_HEIGHT * scale) + round(10 * scale)
                )
                draw_label(
                    pen,
                    label,
                    x1,
                    y1 - label_h - gap if y1 >= label_h + gap else y1 + gap,
                    width,
                    height,
                    tint,
                    body_font,
                    scale,
                )
            else:
                offset_x, offset_y = round(48 * scale), round(38 * scale)
                box = draw_label(
                    pen,
                    label,
                    (
                        x2 + offset_x
                        if x2 < width * 0.65
                        else x2 - offset_x - round(160 * scale)
                    ),
                    (
                        y2 - offset_y
                        if y2 > offset_y + round(36 * scale)
                        else y2 + offset_y
                    ),
                    width,
                    height,
                    tint,
                    body_font,
                    scale,
                )
                if box is not None:
                    lx = clamp(
                        x2, box[0] + round(10 * scale), box[2] - round(10 * scale)
                    )
                    ly = clamp(
                        y2, box[1] + round(10 * scale), box[3] - round(10 * scale)
                    )
                    draw_arrow(pen, lx, ly, x2, y2, tint, scale)
                else:
                    draw_arrow(
                        pen,
                        clamp(x2 + offset_x, 0, width),
                        clamp(y2 - offset_y, 0, height),
                        x2,
                        y2,
                        tint,
                        scale,
                    )
        else:
            pass

    return canvas
