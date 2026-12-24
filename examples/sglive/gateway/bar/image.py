"""The status bar as a picture with soft edges, for a window that shows pictures and cannot draw smooth shapes."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

from gateway.bar.state import (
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


def wrapped_lines(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Wrap measured Unicode text, including CJK and words without spaces."""
    lines = []
    for paragraph in text.split("\n"):
        clusters: list[str] = []
        for character in paragraph:
            if clusters and (
                unicodedata.category(character) in ("Mn", "Mc", "Me")
                or character in "\u200d\ufe0e\ufe0f"
                or clusters[-1].endswith("\u200d")
            ):
                clusters[-1] += character
            else:
                clusters.append(character)
        line = ""
        for cluster in clusters:
            if line and font.getlength(line + cluster) > width:
                boundary = max(line.rfind(" "), line.rfind("\t")) + 1
                if 0 < boundary < len(line):
                    lines.append(line[:boundary])
                    line = line[boundary:]
                    if font.getlength(line + cluster) > width:
                        lines.append(line)
                        line = ""
                else:
                    lines.append(line)
                    line = ""
            line += cluster
        lines.append(line)
    return lines


def draw_base(
    view: BarView,
    scale: float,
    fonts: BarFonts,
    *,
    max_height: int | None = None,
) -> Image.Image:
    """Everything but the wave, which moves. The picture is see-through around the card and the capsule."""
    unit = scale * OVERSAMPLING
    tint = PHASE_COLORS[view.phase]
    question = (
        view.assistant_text
        if view.assistant_kind == "question" and not view.confirming
        else ""
    )
    lines: list[str] = []
    card_height = CARD_HEIGHT * scale
    padding = 14 * scale
    hint = "Reply in the browser text box, or speak if the microphone is on."
    line_height = hint_height = 0
    if question:
        lines = wrapped_lines(question, fonts.body, (WIDTH - 28) * scale)
        line_height = max(
            sum(fonts.body.getmetrics()),
            max(fonts.body.getbbox(line or " ", anchor="lt")[3] for line in lines),
        ) + math.ceil(3 * scale)
        hint_height = sum(fonts.label.getmetrics())
        card_height = 2 * padding + len(lines) * line_height + 8 * scale + hint_height
        if max_height is not None:
            card_height = min(
                card_height, max(0, max_height - (GAP + BAR_HEIGHT) * scale)
            )
        visible_lines = max(
            0,
            math.floor(
                (card_height - 2 * padding - 8 * scale - hint_height) / line_height
            ),
        )
        if len(lines) > visible_lines:
            lines = lines[:visible_lines]
            if lines:
                lines[-1] = fit(lines[-1] + "…", fonts.body, (WIDTH - 28) * scale)
            hint = "Full question and reply: use the browser text box / active mic."
    bar_top = card_height / scale + GAP
    pill_top = bar_top + (BAR_HEIGHT - PILL_HEIGHT) / 2
    large = Image.new(
        "RGBA",
        (
            round(WIDTH * scale) * OVERSAMPLING,
            round((bar_top + BAR_HEIGHT) * scale) * OVERSAMPLING,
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

    if question or view.voice:
        rounded(0, 0, WIDTH, card_height / scale, 16, GLASS, blend(VOICE_COLOR, 0.72))
        if not question:
            pen.ellipse((14 * unit, 15 * unit, 20 * unit, 21 * unit), fill=VOICE_COLOR)
    rounded(
        0,
        bar_top,
        WIDTH,
        bar_top + BAR_HEIGHT,
        BAR_HEIGHT / 2,
        GLASS,
        blend(tint, 0.72),
    )
    rounded(
        7,
        pill_top,
        7 + PILL_WIDTH,
        pill_top + PILL_HEIGHT,
        PILL_HEIGHT / 2,
        blend(tint, 0.15),
        blend(tint, 0.72),
    )
    base = scaled_down(large)
    # Text is drawn at its final size: scaled down, it would blur.
    pen = ImageDraw.Draw(base)
    middle = (bar_top + BAR_HEIGHT / 2) * scale
    if question:
        for index, line in enumerate(lines):
            pen.text(
                (padding, padding + index * line_height),
                line,
                font=fonts.body,
                fill=TEXT,
                anchor="lt",
            )
        pen.text(
            (padding, max(0, card_height - padding - hint_height)),
            fit(hint, fonts.label, (WIDTH - 28) * scale),
            font=fonts.label,
            fill=MUTED,
            anchor="lt",
        )
    elif view.voice:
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
        scaled_down(large),
        (
            round(CIRCLE_LEFT * scale),
            round(CIRCLE_TOP * scale)
            + base.height
            - round((BAR_TOP + BAR_HEIGHT) * scale),
        ),
    )
    return frame
