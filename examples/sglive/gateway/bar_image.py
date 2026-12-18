"""The status bar as a picture with soft edges, for a window that shows pictures and cannot draw smooth shapes."""

from __future__ import annotations

from dataclasses import dataclass

from gateway.bar import (
    BAR_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    GAP,
    GLASS,
    MUTED,
    PHASE_COLORS,
    PILL_HEIGHT,
    PILL_WIDTH,
    TEXT,
    VOICE_COLOR,
    VOICE_TITLE,
    WAVE_BAR_GAP,
    WAVE_BAR_WIDTH,
    WAVE_WEIGHTS,
    WIDTH,
    BarView,
    Phase,
    wave_heights,
)
from PIL import Image, ImageDraw, ImageFont

# Shapes are drawn this many times too large and scaled down, which is what smooths their edges.
OVERSAMPLING = 4
CLEAR = (0, 0, 0, 0)
BAR_TOP = CARD_HEIGHT + GAP
PILL_TOP = BAR_TOP + (BAR_HEIGHT - PILL_HEIGHT) / 2
CIRCLE_LEFT, CIRCLE_TOP = 10, PILL_TOP + 3
STATUS_LEFT = PILL_WIDTH + 19


@dataclass(kw_only=True, frozen=True)
class BarFonts:
    label: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont


def blend(hex_color: str, alpha: float) -> str:
    """The color over the glass at this opacity, as one opaque color."""
    mixed = (
        round(
            int(hex_color[i : i + 2], 16) * alpha
            + int(GLASS[i : i + 2], 16) * (1 - alpha)
        )
        for i in (1, 3, 5)
    )
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def drawable(text: str) -> str:
    # Note (Yanchuan Tang): a picture gets no fallback font, and the font of the Windows bar has no check mark. Its square root sign reads as one.
    return text.replace("✓", "√")


def fit(text: str, font: ImageFont.FreeTypeFont, width: float) -> str:
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(f"{text}…") > width:
        text = text[:-1]
    return f"{text}…"


def scaled_down(large: Image.Image) -> Image.Image:
    # Note (Yanchuan Tang): colors are weighted by their opacity while scaling, or the see-through pixels would darken every edge.
    size = large.width // OVERSAMPLING, large.height // OVERSAMPLING
    # A plain average of each block is exact here, and leaves no faint halo around a shape as sharper filters do.
    return large.convert("RGBa").resize(size, Image.BOX).convert("RGBA")


def draw_base(view: BarView, scale: float, fonts: BarFonts) -> Image.Image:
    """Everything but the wave, which moves. The picture is see-through around the card and the capsule."""
    unit = scale * OVERSAMPLING
    tint = PHASE_COLORS[view.phase]
    large = Image.new(
        "RGBA",
        (
            round(WIDTH * scale) * OVERSAMPLING,
            round((BAR_TOP + BAR_HEIGHT) * scale) * OVERSAMPLING,
        ),
        CLEAR,
    )
    pen = ImageDraw.Draw(large)

    def rounded(
        left: float,
        top: float,
        right: float,
        bottom: float,
        radius: float,
        fill: str,
        edge: str,
    ) -> None:
        pen.rounded_rectangle(
            (left * unit, top * unit, right * unit - 1, bottom * unit - 1),
            radius * unit,
            fill=fill,
            outline=edge,
            width=round(1.4 * unit),
        )

    if view.voice:
        rounded(0, 0, WIDTH, CARD_HEIGHT, 16, GLASS, blend(VOICE_COLOR, 0.72))
        pen.ellipse((14 * unit, 15 * unit, 20 * unit, 21 * unit), fill=VOICE_COLOR)
    rounded(
        0,
        BAR_TOP,
        WIDTH,
        BAR_TOP + BAR_HEIGHT,
        BAR_HEIGHT / 2,
        GLASS,
        blend(tint, 0.72),
    )
    rounded(
        7,
        PILL_TOP,
        7 + PILL_WIDTH,
        PILL_TOP + PILL_HEIGHT,
        PILL_HEIGHT / 2,
        blend(tint, 0.15),
        blend(tint, 0.72),
    )
    base = scaled_down(large)
    # Text is drawn at its final size: scaled down, it would blur.
    pen = ImageDraw.Draw(base)
    middle = (BAR_TOP + BAR_HEIGHT / 2) * scale
    if view.voice:
        pen.text(
            (26 * scale, 18 * scale),
            VOICE_TITLE,
            font=fonts.label,
            fill=VOICE_COLOR,
            anchor="lm",
        )
        pen.text(
            (14 * scale, (CARD_HEIGHT - 18) * scale),
            fit(drawable(view.voice), fonts.body, (WIDTH - 28) * scale),
            font=fonts.body,
            fill=MUTED,
            anchor="lm",
        )
    pen.text(
        ((CIRCLE + 17) * scale, middle),
        view.phase.value,
        font=fonts.label,
        fill=tint,
        anchor="lm",
    )
    pen.text(
        (STATUS_LEFT * scale, middle),
        fit(drawable(view.status), fonts.body, (WIDTH - STATUS_LEFT - 18) * scale),
        font=fonts.body,
        fill=TEXT,
        anchor="lm",
    )
    return base


def draw_wave(
    base: Image.Image, phase: Phase, seconds: float, scale: float
) -> Image.Image:
    """The base with the circle and its four bars as they stand at this moment."""
    unit = scale * OVERSAMPLING
    tint = PHASE_COLORS[phase]
    side = round(CIRCLE * scale) * OVERSAMPLING
    large = Image.new("RGBA", (side, side), CLEAR)
    pen = ImageDraw.Draw(large)
    pen.ellipse((0, 0, side - 1, side - 1), fill=blend(tint, 0.3))
    left = (
        CIRCLE
        - len(WAVE_WEIGHTS) * WAVE_BAR_WIDTH
        - (len(WAVE_WEIGHTS) - 1) * WAVE_BAR_GAP
    ) / 2
    for index, height in enumerate(wave_heights(phase, seconds)):
        bar_left = left + index * (WAVE_BAR_WIDTH + WAVE_BAR_GAP)
        pen.rounded_rectangle(
            (
                bar_left * unit,
                (CIRCLE - height) / 2 * unit,
                (bar_left + WAVE_BAR_WIDTH) * unit - 1,
                (CIRCLE + height) / 2 * unit - 1,
            ),
            WAVE_BAR_WIDTH / 2 * unit,
            fill=tint,
        )
    frame = base.copy()
    frame.alpha_composite(
        scaled_down(large), (round(CIRCLE_LEFT * scale), round(CIRCLE_TOP * scale))
    )
    return frame
