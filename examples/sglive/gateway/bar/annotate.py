"""Pure Pillow renderer for platform-neutral on-screen highlights, circles, rings and arrows."""

from __future__ import annotations

import math
from collections.abc import Sequence

from gateway.bar.colors import COLORS, mix
from gateway.bar.image import OVERSAMPLING, drawable
from gateway.bar.state import GLASS_OPACITY, LINE_HEIGHT
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLEAR = (0, 0, 0, 0)
Rect = tuple[float, float, float, float]
REGION_KINDS = ("highlight", "circle", "ring")
DEFAULT_COLOR = {
    "highlight": "amber",
    "circle": "red",
    "ring": "purple",
    "arrow": "accent",
}


def item_kind(item: dict) -> str:
    raw = str(item.get("kind") or item.get("type") or "ring").strip().lower()
    return "ring" if raw == "box" else raw


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def overlap_area(a: Rect, b: Rect, pad: float = 0.0) -> float:
    ox = min(a[2] + pad, b[2]) - max(a[0] - pad, b[0])
    oy = min(a[3] + pad, b[3]) - max(a[1] - pad, b[1])
    return max(0.0, ox) * max(0.0, oy)


def place_without_overlap(
    preferred_left: float,
    preferred_top: float,
    box_w: float,
    box_h: float,
    screen_w: int,
    screen_h: int,
    placed: list[Rect],
    shapes: list[Rect],
    scale: float,
    extra_candidates: Sequence[tuple[float, float]] = (),
) -> tuple[float, float]:
    """Choose a screen-clamped position that avoids overlapping placed bubbles and highlighted shapes."""
    margin = round(12 * scale)
    gap = round(10 * scale)
    max_l = max(margin, screen_w - box_w - margin)
    max_t = max(margin, screen_h - box_h - margin)

    def clamped(left: float, top: float) -> tuple[float, float]:
        return clamp(left, margin, max_l), clamp(top, margin, max_t)

    pref = clamped(preferred_left, preferred_top)
    candidates: list[tuple[float, float]] = [pref]
    for cx, cy in extra_candidates:
        candidates.append(clamped(cx, cy))

    # Add smart shifts right next to any colliding already-placed card.
    for other in placed:
        candidates.extend(
            [
                clamped(pref[0], other[3] + gap),
                clamped(pref[0], other[1] - box_h - gap),
                clamped(other[2] + gap, pref[1]),
                clamped(other[0] - box_w - gap, pref[1]),
                clamped(other[2] + gap, other[1]),
                clamped(other[0] - box_w - gap, other[1]),
            ]
        )

    # Radial grid fallback around preferred position.
    step_y = box_h + gap
    step_x = min(box_w + gap, round(180 * scale))
    for ring in (1, 2, 3):
        for dx, dy in (
            (0, ring * step_y),
            (0, -ring * step_y),
            (ring * step_x, 0),
            (-ring * step_x, 0),
            (ring * step_x, ring * step_y),
            (-ring * step_x, ring * step_y),
            (ring * step_x, -ring * step_y),
            (-ring * step_x, -ring * step_y),
        ):
            candidates.append(clamped(pref[0] + dx, pref[1] + dy))

    best = pref
    best_score = float("inf")
    seen: set[tuple[int, int]] = set()
    for left, top in candidates:
        key = (round(left), round(top))
        if key in seen:
            continue
        else:
            seen.add(key)
        rect = (left, top, left + box_w, top + box_h)
        card_hit = sum(overlap_area(rect, other, pad=gap) for other in placed)
        shape_hit = sum(overlap_area(rect, shape, pad=gap / 2) for shape in shapes)
        dist = math.hypot(left - pref[0], top - pref[1])
        score = card_hit * 1000.0 + shape_hit * 10.0 + dist * 0.05
        if score < best_score:
            best_score = score
            best = (left, top)
            if card_hit == 0.0 and shape_hit == 0.0 and dist == 0.0:
                break
            else:
                pass
        else:
            pass
    return best


def hex_rgba(hex_color: str, opacity: float = 1.0) -> tuple[int, int, int, int]:
    cleaned = hex_color.lstrip("#")
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (r, g, b, round(clamp(opacity, 0.0, 1.0) * 255))


def accent_hex(item: dict) -> str:
    name = str(item.get("color") or "").strip().lower()
    if not name:
        name = DEFAULT_COLOR.get(item_kind(item), "accent")
    else:
        pass
    mapping = {
        "red": COLORS.danger,
        "danger": COLORS.danger,
        "amber": COLORS.warning,
        "yellow": COLORS.warning,
        "orange": COLORS.warning,
        "warning": COLORS.warning,
        "green": COLORS.accent,
        "teal": COLORS.accent,
        "mint": COLORS.accent,
        "accent": COLORS.accent,
        "blue": COLORS.accent,
        "purple": COLORS.dictation,
        "violet": COLORS.dictation,
        "lavender": COLORS.dictation,
    }
    return mapping.get(name, COLORS.accent)


def grid_to_px(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    return (
        clamp(x, 0.0, 1000.0) / 1000.0 * width,
        clamp(y, 0.0, 1000.0) / 1000.0 * height,
    )


def wrap_lines(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> list[str]:
    lines: list[str] = []
    for paragraph in drawable(text).splitlines() or [""]:
        if not paragraph:
            lines.append("")
            continue
        else:
            pass
        current = ""
        for char in paragraph:
            candidate = current + char
            if current and font.getlength(candidate) > max_width:
                lines.append(current)
                current = char.lstrip() if char == " " else char
            else:
                current = candidate
        if current:
            lines.append(current)
        else:
            pass
    return lines or [""]


def paste_oversampled(
    canvas: Image.Image,
    left: int,
    top: int,
    patch_w: int,
    patch_h: int,
    painter,
    *,
    blur_radius: float = 0.0,
) -> None:
    """Draw vector shapes on a local 4x oversampled RGBA patch and composite cleanly onto canvas."""
    if patch_w <= 0 or patch_h <= 0:
        return
    else:
        pass
    large = Image.new("RGBA", (patch_w * OVERSAMPLING, patch_h * OVERSAMPLING), CLEAR)
    painter(ImageDraw.Draw(large, "RGBA"), OVERSAMPLING)
    patch = large.resize((patch_w, patch_h), Image.Resampling.LANCZOS)
    if blur_radius > 0:
        patch = patch.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    else:
        pass
    src_l = max(0, -left)
    src_t = max(0, -top)
    dst_l = max(0, left)
    dst_t = max(0, top)
    src_r = min(patch_w, canvas.width - left)
    src_b = min(patch_h, canvas.height - top)
    if src_r <= src_l or src_b <= src_t:
        return
    else:
        pass
    cropped = patch.crop((src_l, src_t, src_r, src_b))
    canvas.alpha_composite(cropped, (dst_l, dst_t))


def draw_glass_card(
    canvas: Image.Image,
    left: float,
    top: float,
    box_w: float,
    box_h: float,
    tint: str,
    scale: float,
    *,
    pill: bool = False,
) -> None:
    """Draw a Voxt/SGLive frosted-glass card with soft drop shadow and 4x smooth tinted hairline border."""
    w, h = max(2, math.ceil(box_w)), max(2, math.ceil(box_h))
    pad = max(6, round(10 * scale))
    ox, oy = math.floor(left) - pad, math.floor(top) - pad
    radius = (h / 2) if pill else (12.0 * scale)

    shadow_alpha = 0.32 if COLORS.is_dark else 0.18
    shadow_shift = round(2.5 * scale)
    paste_oversampled(
        canvas,
        ox,
        oy + shadow_shift,
        w + pad * 2,
        h + pad * 2,
        lambda pen, s: pen.rounded_rectangle(
            (pad * s, pad * s, (pad + w) * s - 1, (pad + h) * s - 1),
            radius=radius * s,
            fill=(0, 0, 0, round(255 * shadow_alpha)),
        ),
        blur_radius=max(1.5, 4.0 * scale),
    )

    glass_fill = hex_rgba(COLORS.face, max(GLASS_OPACITY, 0.94))
    border_color = hex_rgba(tint, 0.68)
    border_w = max(1, round(1.1 * scale * OVERSAMPLING))
    paste_oversampled(
        canvas,
        math.floor(left) - 2,
        math.floor(top) - 2,
        w + 4,
        h + 4,
        lambda pen, s: pen.rounded_rectangle(
            (2 * s, 2 * s, (2 + w) * s - 1, (2 + h) * s - 1),
            radius=radius * s,
            fill=glass_fill,
            outline=border_color,
            width=border_w,
        ),
    )


def draw_badge_inline(
    canvas: Image.Image,
    cx: float,
    cy: float,
    number: int | None,
    tint: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale: float,
) -> None:
    """Draw either a soft tinted status dot (single item) or a capsule-style numbered circle (multi-item)."""
    if number is None:
        r = max(3, round(3.8 * scale))
        side = r * 2 + 4
        paste_oversampled(
            canvas,
            round(cx) - side // 2,
            round(cy) - side // 2,
            side,
            side,
            lambda pen, s: pen.ellipse(
                (2 * s, 2 * s, (side - 2) * s - 1, (side - 2) * s - 1),
                fill=hex_rgba(tint, 0.95),
            ),
        )
        return
    else:
        pass
    r = max(8, round(9.5 * scale))
    side = r * 2 + 4
    bg = hex_rgba(mix(tint, COLORS.face, 0.28), 1.0)
    ring = hex_rgba(tint, 0.72)
    paste_oversampled(
        canvas,
        round(cx) - side // 2,
        round(cy) - side // 2,
        side,
        side,
        lambda pen, s: pen.ellipse(
            (2 * s, 2 * s, (side - 2) * s - 1, (side - 2) * s - 1),
            fill=bg,
            outline=ring,
            width=max(1, round(1.0 * scale * s)),
        ),
    )
    ImageDraw.Draw(canvas, "RGBA").text(
        (cx, cy),
        str(number),
        font=font,
        fill=tint,
        anchor="mm",
    )


def measure_card(
    text: str,
    body_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale: float,
    badge_num: int | None,
    *,
    max_width: float,
    pad_x: int,
    pad_y: int,
    min_h: int,
) -> tuple[list[str], float, float, int]:
    cleaned = text.strip()
    lead_w = round((22 if badge_num is not None else 12) * scale)
    lines = wrap_lines(cleaned, body_font, max_width) if cleaned else []
    line_h = round(LINE_HEIGHT * scale)
    text_w = max((body_font.getlength(line) for line in lines), default=0.0)
    box_w = pad_x * 2 + lead_w + (round(6 * scale) if lines else 0) + text_w
    box_h = max(min_h, len(lines) * line_h + pad_y * 2)
    return lines, box_w, box_h, lead_w


def render_card_contents(
    canvas: Image.Image,
    left: float,
    top: float,
    box_w: float,
    box_h: float,
    lines: list[str],
    lead_w: int,
    pad_x: int,
    pad_y: int,
    tint: str,
    body_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    badge_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale: float,
    badge_num: int | None,
) -> None:
    is_single = len(lines) <= 1
    line_h = round(LINE_HEIGHT * scale)
    draw_glass_card(canvas, left, top, box_w, box_h, tint, scale, pill=is_single)
    badge_cx = left + pad_x + lead_w / 2
    badge_cy = top + (box_h / 2 if is_single else pad_y + line_h / 2)
    draw_badge_inline(canvas, badge_cx, badge_cy, badge_num, tint, badge_font, scale)
    if lines:
        pen = ImageDraw.Draw(canvas, "RGBA")
        tx = left + pad_x + lead_w + round(6 * scale)
        for idx, line in enumerate(lines):
            cy = top + (box_h / 2 if is_single else pad_y + idx * line_h + line_h / 2)
            pen.text((tx, cy), line, font=body_font, fill=COLORS.text, anchor="lm")
    else:
        pass


def draw_smooth_arrow(
    canvas: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tint: str,
    scale: float,
    *,
    with_target_dot: bool = True,
) -> None:
    """Draw a 4x oversampled smooth leader arrow with subtle contrast halo and ringed target dot."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 3:
        return
    else:
        pass
    pad = max(14, round(20 * scale))
    ox = math.floor(min(x1, x2)) - pad
    oy = math.floor(min(y1, y2)) - pad
    pw = math.ceil(abs(dx)) + pad * 2
    ph = math.ceil(abs(dy)) + pad * 2
    lx1, ly1 = x1 - ox, y1 - oy
    lx2, ly2 = x2 - ox, y2 - oy
    ux, uy = dx / length, dy / length
    head_len = min(10.5 * scale, length * 0.38)
    head_w = 4.4 * scale
    halo_color = hex_rgba(COLORS.face, 0.72)
    stroke = hex_rgba(tint, 0.94)
    ring_fill = hex_rgba(tint, 0.24)

    def paint(pen: ImageDraw.ImageDraw, s: int) -> None:
        line_w = max(1, round(1.6 * scale * s))
        halo_w = line_w + round(1.8 * scale * s)
        sx2 = lx2 - ux * head_len * 0.72
        sy2 = ly2 - uy * head_len * 0.72
        if with_target_dot:
            outer_r = 7.5 * scale * s
            inner_r = 3.0 * scale * s
            pen.ellipse(
                (
                    lx2 * s - outer_r,
                    ly2 * s - outer_r,
                    lx2 * s + outer_r,
                    ly2 * s + outer_r,
                ),
                fill=ring_fill,
            )
            pen.ellipse(
                (
                    lx2 * s - inner_r,
                    ly2 * s - inner_r,
                    lx2 * s + inner_r,
                    ly2 * s + inner_r,
                ),
                fill=stroke,
            )
        else:
            pass
        pen.line((lx1 * s, ly1 * s, sx2 * s, sy2 * s), fill=halo_color, width=halo_w)
        pen.line((lx1 * s, ly1 * s, sx2 * s, sy2 * s), fill=stroke, width=line_w)
        bx = lx2 - ux * head_len
        by = ly2 - uy * head_len
        px, py = -uy * head_w, ux * head_w
        tip = (
            (lx2 - ux * 3.0 * scale) * s,
            (ly2 - uy * 3.0 * scale) * s,
        )
        tri = [
            tip,
            ((bx + px) * s, (by + py) * s),
            ((bx - px) * s, (by - py) * s),
        ]
        pen.polygon(tri, fill=stroke)

    paste_oversampled(canvas, ox, oy, pw, ph, paint)


def draw_shape_highlight(
    canvas: Image.Image,
    kind: str,
    left: float,
    top: float,
    right: float,
    bottom: float,
    tint: str,
    scale: float,
) -> None:
    """Draw a 4x oversampled highlight wash, rounded ring enclosure, or ellipse with contrast halo."""
    w = max(8, math.ceil(right - left))
    h = max(8, math.ceil(bottom - top))
    pad = max(8, round(10 * scale))
    ox = math.floor(left) - pad
    oy = math.floor(top) - pad
    radius = min((8.0 if kind == "highlight" else 10.0) * scale, w / 3, h / 3)
    halo_fill = hex_rgba(COLORS.face, 0.55)
    inner_fill = hex_rgba(tint, 0.24 if kind == "highlight" else 0.10)
    stroke = hex_rgba(tint, 0.78 if kind == "highlight" else 0.92)

    def paint(pen: ImageDraw.ImageDraw, s: int) -> None:
        bw = max(1, round((1.2 if kind == "highlight" else 1.6) * scale * s))
        hw = bw + round(1.8 * scale * s)
        rect = (pad * s, pad * s, (pad + w) * s - 1, (pad + h) * s - 1)
        if kind == "circle":
            pen.ellipse(rect, outline=halo_fill, width=hw)
            pen.ellipse(rect, fill=inner_fill, outline=stroke, width=bw)
        elif kind == "highlight":
            pen.rounded_rectangle(
                rect, radius=radius * s, fill=inner_fill, outline=stroke, width=bw
            )
        else:
            pen.rounded_rectangle(rect, radius=radius * s, outline=halo_fill, width=hw)
            pen.rounded_rectangle(
                rect, radius=radius * s, fill=inner_fill, outline=stroke, width=bw
            )

    paste_oversampled(canvas, ox, oy, w + pad * 2, h + pad * 2, paint)


def layout_annotations(
    items: Sequence[dict],
    size: tuple[int, int],
    scale: float,
    body_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[list[tuple], list[tuple], list[dict]]:
    """Compute collision-free layout for highlights, circles, rings, arrows, and glass labels."""
    width, height = size
    show_numbers = len(items) > 1
    shapes_draw: list[tuple] = []
    shape_rects: list[Rect] = []
    arrows_draw: list[tuple] = []
    cards: list[dict] = []
    placed_cards: list[Rect] = []
    gap = round(8 * scale)

    # Pass 1: collect all region geometry so label cards avoid sitting on top of highlights or circles.
    parsed_items: list[tuple[int, str, str, dict, Rect | None]] = []
    for index, item in enumerate(items, start=1):
        kind = item_kind(item)
        tint = accent_hex(item)
        rect: Rect | None = None
        if kind in REGION_KINDS and isinstance(item.get("bbox"), Sequence):
            raw = item["bbox"]
            if len(raw) == 4:
                x1, y1 = grid_to_px(float(raw[0]), float(raw[1]), width, height)
                x2, y2 = grid_to_px(float(raw[2]), float(raw[3]), width, height)
                rect = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
                shapes_draw.append((kind, *rect, tint))
                shape_rects.append(rect)
            else:
                pass
        else:
            pass
        parsed_items.append((index, kind, tint, item, rect))

    # Pass 2: lay out arrows and collision-free label pills / callout cards.
    for index, kind, tint, item, rect in parsed_items:
        badge = index if show_numbers else None
        label = str(item.get("label") or item.get("note") or "")

        if kind in REGION_KINDS and rect is not None:
            left_s, top_s, right_s, bottom_s = rect
            if label.strip() or badge is not None:
                pad_x, pad_y = round(12 * scale), round(6 * scale)
                lines, box_w, box_h, lead_w = measure_card(
                    label,
                    body_font,
                    scale,
                    badge,
                    max_width=round(300 * scale),
                    pad_x=pad_x,
                    pad_y=pad_y,
                    min_h=round(30 * scale),
                )
                extra = [
                    (left_s, bottom_s + gap),
                    (right_s + gap, top_s),
                    (left_s - box_w - gap, top_s),
                    (right_s - box_w, top_s - box_h - gap),
                    (right_s - box_w, bottom_s + gap),
                ]
                cx, cy = place_without_overlap(
                    left_s,
                    top_s - box_h - gap,
                    box_w,
                    box_h,
                    width,
                    height,
                    placed_cards,
                    shape_rects,
                    scale,
                    extra,
                )
                placed_cards.append((cx, cy, cx + box_w, cy + box_h))
                cards.append(
                    {
                        "left": cx,
                        "top": cy,
                        "w": box_w,
                        "h": box_h,
                        "lines": lines,
                        "lead_w": lead_w,
                        "pad_x": pad_x,
                        "pad_y": pad_y,
                        "tint": tint,
                        "badge": badge,
                    }
                )
            else:
                pass

        elif kind == "arrow":
            start, end = item.get("from"), item.get("to")
            if not (isinstance(end, Sequence) and len(end) == 2):
                continue
            else:
                pass
            x2, y2 = grid_to_px(float(end[0]), float(end[1]), width, height)
            if isinstance(start, Sequence) and len(start) == 2:
                x1, y1 = grid_to_px(float(start[0]), float(start[1]), width, height)
                arrows_draw.append((x1, y1, x2, y2, tint))
                if label.strip() or badge is not None:
                    pad_x, pad_y = round(12 * scale), round(6 * scale)
                    lines, box_w, box_h, lead_w = measure_card(
                        label,
                        body_font,
                        scale,
                        badge,
                        max_width=round(300 * scale),
                        pad_x=pad_x,
                        pad_y=pad_y,
                        min_h=round(30 * scale),
                    )
                    extra = [
                        (x1, y1 + gap),
                        (x1 - box_w, y1 - box_h - gap),
                        (x1 - box_w, y1 + gap),
                    ]
                    cx, cy = place_without_overlap(
                        x1,
                        y1 - box_h - gap,
                        box_w,
                        box_h,
                        width,
                        height,
                        placed_cards,
                        shape_rects,
                        scale,
                        extra,
                    )
                    placed_cards.append((cx, cy, cx + box_w, cy + box_h))
                    cards.append(
                        {
                            "left": cx,
                            "top": cy,
                            "w": box_w,
                            "h": box_h,
                            "lines": lines,
                            "lead_w": lead_w,
                            "pad_x": pad_x,
                            "pad_y": pad_y,
                            "tint": tint,
                            "badge": badge,
                        }
                    )
                else:
                    pass
            else:
                # Single-point arrow: auto-place the callout card cleanly beside the target and connect a leader arrow.
                offset_x = round(56 * scale)
                offset_y = round(44 * scale)
                if label.strip() or badge is not None:
                    pad_x, pad_y = round(14 * scale), round(8 * scale)
                    lines, box_w, box_h, lead_w = measure_card(
                        label,
                        body_font,
                        scale,
                        badge,
                        max_width=round(320 * scale),
                        pad_x=pad_x,
                        pad_y=pad_y,
                        min_h=round(32 * scale),
                    )
                    extra = [
                        (x2 - box_w - offset_x, y2 - box_h - offset_y),
                        (x2 + offset_x, y2 + offset_y),
                        (x2 - box_w - offset_x, y2 + offset_y),
                    ]
                    cx, cy = place_without_overlap(
                        x2 + offset_x,
                        y2 - box_h - offset_y,
                        box_w,
                        box_h,
                        width,
                        height,
                        placed_cards,
                        shape_rects,
                        scale,
                        extra,
                    )
                    placed_cards.append((cx, cy, cx + box_w, cy + box_h))
                    lx = clamp(
                        x2, cx + round(14 * scale), cx + box_w - round(14 * scale)
                    )
                    ly = clamp(
                        y2, cy + round(14 * scale), cy + box_h - round(14 * scale)
                    )
                    arrows_draw.append((lx, ly, x2, y2, tint))
                    cards.append(
                        {
                            "left": cx,
                            "top": cy,
                            "w": box_w,
                            "h": box_h,
                            "lines": lines,
                            "lead_w": lead_w,
                            "pad_x": pad_x,
                            "pad_y": pad_y,
                            "tint": tint,
                            "badge": badge,
                        }
                    )
                else:
                    arrows_draw.append(
                        (
                            clamp(x2 + offset_x, 0, width),
                            clamp(y2 - offset_y, 0, height),
                            x2,
                            y2,
                            tint,
                        )
                    )
        else:
            pass

    return shapes_draw, arrows_draw, cards


def draw_annotations(
    items: Sequence[dict],
    size: tuple[int, int],
    scale: float,
    body_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    badge_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    """Render normalized 0-1000 screen annotations onto a transparent RGBA overlay image."""
    width, height = size
    canvas = Image.new("RGBA", (width, height), CLEAR)
    shapes_draw, arrows_draw, cards = layout_annotations(items, size, scale, body_font)

    # Layer 1: box/circle highlights underneath.
    for kind, left, top, right, bottom, tint in shapes_draw:
        draw_shape_highlight(canvas, kind, left, top, right, bottom, tint, scale)
    # Layer 2: leader arrows and ringed target dots.
    for x1, y1, x2, y2, tint in arrows_draw:
        draw_smooth_arrow(canvas, x1, y1, x2, y2, tint, scale, with_target_dot=True)
    # Layer 3: collision-free frosted glass labels and text bubbles on top.
    for card in cards:
        render_card_contents(
            canvas,
            card["left"],
            card["top"],
            card["w"],
            card["h"],
            card["lines"],
            card["lead_w"],
            card["pad_x"],
            card["pad_y"],
            card["tint"],
            body_font,
            badge_font,
            scale,
            card["badge"],
        )
    return canvas
