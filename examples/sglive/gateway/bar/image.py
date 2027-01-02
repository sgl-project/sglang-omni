"""The status bar as a picture with soft edges, for a window that shows pictures and cannot draw smooth shapes."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from enum import Enum
from functools import cached_property

from gateway.bar.colors import COLORS, legible, mix
from gateway.bar.state import (
    BAR_HEIGHT,
    BOX_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    CROSS_ROOM,
    GAP,
    GLASS_OPACITY,
    HINT_GAP,
    LINE_HEIGHT,
    PADDING,
    PHASE_COLORS,
    PILL_HEIGHT,
    PILL_WIDTH,
    PREVIEW_LINES,
    REQUEST_LINES,
    STEP_HEIGHT,
    STEP_WIDTH,
    TEXT_SIZE,
    TITLE_GAP,
    TITLE_SIZE,
    VOICE_TITLE,
    WAVE_BAR_GAP,
    WAVE_BAR_WIDTH,
    WAVE_WEIGHTS,
    WIDTH,
    BarView,
    Phase,
    box_content,
    button_command,
    wave_heights,
)
from PIL import Image, ImageDraw, ImageFont

# Shapes are drawn this many times too large and scaled down, which is what smooths their edges.
OVERSAMPLING = 4
# The button that copies the selected text, as on a Mac: its height, and the gaps to the right edge of the box and to the cross over it.
COPY_TEXT_SIZE, COPY_HEIGHT = 11, 19
COPY_MARGIN, COPY_GAP = 7, 3
COPY_COLOR = "#007aff"
CLEAR = (0, 0, 0, 0)
BAR_TOP = CARD_HEIGHT + GAP
PILL_TOP = BAR_TOP + (BAR_HEIGHT - PILL_HEIGHT) / 2
CIRCLE_LEFT, CIRCLE_TOP = 10, PILL_TOP + 3
STATUS_LEFT = PILL_WIDTH + 19
# The controls of the capsule, from its right end: one round button closes the session and one works the microphone or stops.
CLOSE_LEFT = WIDTH - CIRCLE - 10
BUTTON_LEFT = CLOSE_LEFT - CIRCLE - 6
NOT_AT_LINE_START = "，。、；：？！…—）》〉」』】〕”’％,.;:?!)]}%"
# The cross of the box: the side of what a click reaches, and its middle from the top and the right.
DISMISS_SIZE, DISMISS_MIDDLE = 32, 28
# The state above the words of the user: its middle under the top of the capsule, and where the words start.
BRIEF_MIDDLE, COMMAND_TOP = 13, 22


class Control(Enum):
    """What a click on the capsule reaches."""

    COMPOSE = "compose"
    BUTTON = "button"
    CLOSE = "close"
    DISMISS = "dismiss"


def can_dismiss(view: BarView) -> bool:
    """A question stays until it is answered or the task is stopped."""
    return box_content(view) is not None and view.question_id is None


def control_at(
    x: float,
    y: float,
    height: float,
    view: BarView | None = None,
    *,
    width: float = WIDTH,
    capsule_left: float = 0,
    capsule_height: float = BAR_HEIGHT,
    capsule_width: float = WIDTH,
) -> Control | None:
    """The control at a point of a picture of this size, in points from its top left corner. The buttons are at the lower end of a high capsule."""
    if (
        view is not None
        and abs(width - DISMISS_MIDDLE - x) <= DISMISS_SIZE / 2
        and abs(DISMISS_MIDDLE - y) <= DISMISS_SIZE / 2
        and can_dismiss(view)
    ):
        return Control.DISMISS
    else:
        x -= capsule_left
    if not (0 <= x < capsule_width and height - capsule_height <= y < height):
        return None
    else:
        # The buttons stay at the right end.
        x -= capsule_width - WIDTH
    if y < height - BAR_HEIGHT:
        return Control.COMPOSE
    elif x >= CLOSE_LEFT:
        return Control.CLOSE
    elif x >= BUTTON_LEFT:
        return Control.BUTTON
    else:
        return Control.COMPOSE


def draw_controls(
    pen: ImageDraw.ImageDraw,
    view: BarView,
    capsule_left: float,
    top: float,
    unit: float,
) -> None:
    """Draws the two round buttons, one with a microphone, a stop square or the signs for pause and play, and a cross."""
    middle = top + BAR_HEIGHT / 2
    command = button_command(view)
    listening = view.mic_active and command == "toggle_mic"
    glyph = COLORS.text if command is not None else COLORS.secondary

    def box(left: float, up: float, right: float, down: float) -> tuple[float, ...]:
        left, right = capsule_left + left, capsule_left + right
        return left * unit, up * unit, right * unit, down * unit

    for left in (BUTTON_LEFT, CLOSE_LEFT):
        pen.ellipse(
            box(left, middle - CIRCLE / 2, left + CIRCLE, middle + CIRCLE / 2),
            fill=blend(COLORS.text, 0.12),
        )
    center = BUTTON_LEFT + CIRCLE / 2
    if command == "pause":
        for left in (center - 4, center + 1):
            pen.rounded_rectangle(
                box(left, middle - 4.5, left + 3, middle + 4.5), unit, fill=glyph
            )
    elif command == "resume":
        pen.polygon(
            [
                box(center - 3, middle - 5, 0, 0)[:2],
                box(center - 3, middle + 5, 0, 0)[:2],
                box(center + 5, middle, 0, 0)[:2],
            ],
            fill=glyph,
        )
    elif command == "stop" or listening:
        pen.rounded_rectangle(
            box(center - 4.5, middle - 4.5, center + 4.5, middle + 4.5),
            1.5 * unit,
            fill=glyph,
        )
    else:
        line = round(1.4 * unit)
        pen.rounded_rectangle(
            box(center - 2.6, middle - 8, center + 2.6, middle + 1.5),
            2.6 * unit,
            fill=glyph,
        )
        pen.arc(
            box(center - 5, middle - 5, center + 5, middle + 5),
            0,
            180,
            fill=glyph,
            width=line,
        )
        pen.line(box(center, middle + 5, center, middle + 8), fill=glyph, width=line)
    cross(pen, capsule_left + CLOSE_LEFT + CIRCLE / 2, middle, unit)


def cross(pen: ImageDraw.ImageDraw, x: float, y: float, unit: float) -> None:
    for slope in (-4, 4):
        pen.line(
            [value * unit for value in (x - 4, y - slope, x + 4, y + slope)],
            fill=COLORS.secondary,
            width=round(1.6 * unit),
        )


@dataclass(kw_only=True, frozen=True)
class BarFonts:
    label: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont

    @cached_property
    def small(self) -> ImageFont.FreeTypeFont:
        return self.body.font_variant(
            size=round(self.body.size * TITLE_SIZE / TEXT_SIZE)
        )

    @cached_property
    def button(self) -> ImageFont.FreeTypeFont:
        return self.body.font_variant(
            size=round(self.body.size * COPY_TEXT_SIZE / TEXT_SIZE)
        )


def blend(hex_color: str, alpha: float) -> str:
    """The color over the glass at this opacity, as one opaque color."""
    return mix(hex_color, COLORS.face, alpha)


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


def line_end(line: str, following: str) -> int:
    """Where a full line ends, so that the next one does not start with punctuation. 0 if there is no such place."""
    if following not in NOT_AT_LINE_START:
        return len(line)
    else:
        cut = len(line) - 1
    while cut > 0 and (
        line[cut] in NOT_AT_LINE_START or unicodedata.category(line[cut])[0] != "L"
    ):
        cut -= 1
    return cut


def whole_characters(text: str) -> list[str]:
    """What a reader sees as one character each, such as an emoji of several."""
    clusters: list[str] = []
    for character in text:
        if clusters and (
            unicodedata.category(character) in ("Mn", "Mc", "Me")
            or character in "\u200d\ufe0e\ufe0f"
            or clusters[-1].endswith("\u200d")
        ):
            clusters[-1] += character
        else:
            clusters.append(character)
    return clusters


def wrapped_lines(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Wrap measured Unicode text, including CJK and words without spaces."""
    lines = []
    # Note (Jiaxin Deng): measuring at every character took a second for a long reply. None is wider than this.
    widest = 4 * font.size
    for paragraph in text.split("\n"):
        line = ""
        room = 0.0
        for cluster in whole_characters(paragraph):
            room -= widest * len(cluster)
            if room < 0:
                room = width - font.getlength(line + cluster)
            else:
                pass
            if line and room < 0:
                boundary = max(line.rfind(" "), line.rfind("\t")) + 1
                # Chinese has no spaces, so a line of it ends anywhere.
                if 0 < boundary < len(line) and max(line[boundary:]) < "\u2e80":
                    lines.append(line[:boundary])
                    line = line[boundary:]
                    if font.getlength(line + cluster) > width:
                        lines.append(line)
                        line = ""
                elif (cut := line_end(line, cluster)) > 0:
                    lines.append(line[:cut])
                    line = line[cut:]
                else:
                    lines.append(line)
                    line = ""
                room = 0.0
            else:
                pass
            line += cluster
        lines.append(line)
    return lines


def command_line_height(scale: float, fonts: BarFonts) -> int:
    return sum(fonts.body.getmetrics()) + math.ceil(scale)


def command_lines(view: BarView, scale: float, fonts: BarFonts) -> list[str]:
    """All that the user is saying, of which the capsule shows some lines."""
    if not view.preview:
        return []
    else:
        width = (BUTTON_LEFT - 8 - STATUS_LEFT) * scale
        return wrapped_lines(view.preview, fonts.body, width)


def capsule_height(lines: list[str], scale: float, fonts: BarFonts) -> float:
    """In points. The first line of the words fits in the usual height."""
    more_lines = max(0, len(lines) - 1)
    return BAR_HEIGHT + more_lines * command_line_height(scale, fonts) / scale


@dataclass(kw_only=True, frozen=True)
class BoxLayout:
    """The box in pixels. It shows as many lines as fit, and the user scrolls to the others."""

    text: str
    lines: list[str]
    width: int
    line_height: int
    header_height: int
    needs_height: int
    height: float
    visible_lines: int

    @property
    def last_first_line(self) -> int:
        return max(0, len(self.lines) - self.visible_lines)

    def line_starts(self) -> list[int]:
        """Where each line starts in the text."""
        starts = []
        position = 0
        for line in self.lines:
            starts.append(position)
            position += len(line)
            # A wrapped line goes on with the next character, and a whole one ends before this.
            position += self.text[position : position + 1] == "\n"
        return starts


@dataclass(kw_only=True, frozen=True)
class Selection:
    """The characters that the user selected, and what the button beside them says, if it shows."""

    start: int
    end: int
    label: str = ""
    is_copied: bool = False


def box_layout(
    view: BarView,
    scale: float,
    fonts: BarFonts,
    max_height: int | None = None,
    box_size: tuple[float, float] = (WIDTH, BOX_HEIGHT),
) -> BoxLayout | None:
    content = box_content(view)
    if content is None:
        return None
    else:
        # The lines stay as they are when the title comes back over them.
        right = PADDING if content.needs else CROSS_ROOM
        width = (box_size[0] - PADDING - right) * scale
    before, latest = (
        content.text[: content.reply_start],
        content.text[content.reply_start :],
    )
    # An empty line ends the text before the reply.
    before_lines = (
        wrapped_lines(before.removesuffix("\n"), fonts.body, width) if before else []
    )
    lines = before_lines + (wrapped_lines(latest, fonts.body, width) if latest else [])
    line_height = round(LINE_HEIGHT * scale)
    header_height = round((LINE_HEIGHT + TITLE_GAP) * scale) if content.title else 0
    needs_height = round((LINE_HEIGHT + HINT_GAP) * scale) if content.needs else 0
    around = 2 * PADDING * scale + header_height + needs_height
    limit = box_size[1] * scale
    if max_height is not None:
        limit = min(limit, max_height - (GAP + BAR_HEIGHT) * scale)
    else:
        pass
    visible_lines = max(1, min(len(lines), int((limit - around) / line_height)))
    return BoxLayout(
        text=content.text,
        lines=lines,
        width=round(box_size[0] * scale),
        line_height=line_height,
        header_height=header_height,
        needs_height=needs_height,
        height=(
            limit
            if visible_lines < len(lines)
            else around + visible_lines * line_height
        ),
        visible_lines=visible_lines,
    )


def request_layout(
    request: str, width: int, scale: float, fonts: BarFonts, max_height: float
) -> BoxLayout:
    """The last request that SGLive took, in a box as wide as the capsule, in pixels."""
    lines = wrapped_lines(request, fonts.body, width - (PADDING + CROSS_ROOM) * scale)
    line_height = round(LINE_HEIGHT * scale)
    around = 2 * PADDING * scale
    room = max(1, int((max_height - around) / line_height))
    visible_lines = min(len(lines), REQUEST_LINES, room)
    return BoxLayout(
        text=request,
        lines=lines,
        width=width,
        line_height=line_height,
        header_height=0,
        needs_height=0,
        height=round(around + visible_lines * line_height),
        visible_lines=visible_lines,
    )


def line_at(layout: BoxLayout, first_line: int, y: float, scale: float) -> int:
    """The shown line at this height, or the nearest one."""
    index = math.floor(
        (y - PADDING * scale - layout.header_height) / layout.line_height
    )
    return first_line + max(0, min(index, layout.visible_lines - 1))


def is_over_text(
    layout: BoxLayout,
    first_line: int,
    point: tuple[float, float],
    scale: float,
    fonts: BarFonts,
) -> bool:
    x, y = point[0] - PADDING * scale, point[1] - PADDING * scale - layout.header_height
    if not 0 <= y < layout.visible_lines * layout.line_height:
        return False
    else:
        line = layout.lines[line_at(layout, first_line, point[1], scale)]
        return 0 <= x < fonts.body.getlength(drawable(line))


def character_at(
    layout: BoxLayout,
    first_line: int,
    point: tuple[float, float],
    scale: float,
    fonts: BarFonts,
) -> int:
    """The place between two characters of the text that is nearest to this point."""
    index = line_at(layout, first_line, point[1], scale)
    line = layout.lines[index]
    places = [0]
    for cluster in whole_characters(line):
        places.append(places[-1] + len(cluster))
    x = point[0] - PADDING * scale
    return layout.line_starts()[index] + min(
        places,
        key=lambda place: abs(fonts.body.getlength(drawable(line[:place])) - x),
    )


def copy_button_frame(
    layout: BoxLayout, label: str, scale: float, fonts: BarFonts
) -> tuple[float, float, float, float]:
    """The left, top, right and bottom of the button under the cross, or beside it in a box of one line."""
    right = layout.width - COPY_MARGIN * scale
    width = math.ceil(fonts.button.getlength(label)) + 10 * scale
    top = min(
        (DISMISS_MIDDLE + DISMISS_SIZE / 4 + COPY_GAP) * scale,
        layout.height - (COPY_HEIGHT + COPY_GAP) * scale,
    )
    return right - width, top, right, top + COPY_HEIGHT * scale


def draw_copy_button(
    base: Image.Image,
    layout: BoxLayout,
    selection: Selection,
    scale: float,
    fonts: BarFonts,
) -> None:
    frame = copy_button_frame(layout, selection.label, scale, fonts)
    left, top, right, bottom = map(round, frame)
    large = Image.new(
        "RGBA", ((right - left) * OVERSAMPLING, (bottom - top) * OVERSAMPLING), CLEAR
    )
    ImageDraw.Draw(large).rounded_rectangle(
        (0, 0, large.width - 1, large.height - 1),
        large.height / 2,
        fill=blend(COPY_COLOR, 0.15) if selection.is_copied else COPY_COLOR,
    )
    base.alpha_composite(scaled_down(large), (left, top))
    ImageDraw.Draw(base).text(
        ((left + right) / 2, (top + bottom) / 2),
        selection.label,
        font=fonts.button,
        fill=COLORS.text if selection.is_copied else "#ffffff",
        anchor="mm",
    )


def draw_request(
    layout: BoxLayout, first_line: int, scale: float, fonts: BarFonts
) -> Image.Image:
    size = layout.width * OVERSAMPLING, int(layout.height) * OVERSAMPLING
    large = Image.new("RGBA", size, CLEAR)
    ImageDraw.Draw(large).rounded_rectangle(
        (0, 0, large.width - 1, large.height - 1),
        16 * scale * OVERSAMPLING,
        fill=COLORS.face + f"{round(255 * GLASS_OPACITY):02x}",
        outline=COLORS.edge,
        width=round(1.4 * scale * OVERSAMPLING),
    )
    picture = scaled_down(large)
    draw_lines(ImageDraw.Draw(picture), layout, first_line, scale, fonts)
    return picture


def draw_lines(
    pen: ImageDraw.ImageDraw,
    layout: BoxLayout,
    first_line: int,
    scale: float,
    fonts: BarFonts,
    selection: Selection | None = None,
) -> None:
    """The lines that fit, and where they are among all of them."""
    padding = PADDING * scale
    top = padding + layout.header_height
    shown = layout.lines[first_line : first_line + layout.visible_lines]
    starts = layout.line_starts()[first_line:] if selection is not None else []
    for start, (index, line) in zip(starts, enumerate(shown)):
        left, right = (
            padding
            + fonts.body.getlength(
                drawable(line[: max(0, min(place - start, len(line)))])
            )
            for place in (selection.start, selection.end)
        )
        if right > left:
            line_top = top + index * layout.line_height
            pen.rectangle(
                (left, line_top, right - 1, line_top + layout.line_height - 1),
                fill=blend(COPY_COLOR, 0.35),
            )
        else:
            pass
    for index, line in enumerate(shown):
        pen.text(
            (padding, top + index * layout.line_height + LINE_HEIGHT * scale / 2),
            drawable(line),
            font=fonts.body,
            fill=COLORS.text,
            anchor="lm",
        )
    if layout.last_first_line:
        track = layout.visible_lines * layout.line_height / len(layout.lines)
        right = layout.width - 5 * scale
        pen.rounded_rectangle(
            (
                right - 3 * scale,
                top + first_line * track,
                right,
                top + (first_line + layout.visible_lines) * track,
            ),
            1.5 * scale,
            fill=COLORS.secondary,
        )
    else:
        pass


def draw_box(
    pen: ImageDraw.ImageDraw,
    view: BarView,
    layout: BoxLayout,
    first_line: int,
    scale: float,
    fonts: BarFonts,
    selection: Selection | None,
) -> None:
    content = box_content(view)
    padding = PADDING * scale
    width = layout.width - 2 * padding
    half_line = LINE_HEIGHT * scale / 2
    pen.text(
        (padding, padding + half_line),
        fit(content.title, fonts.small, width - (CROSS_ROOM - PADDING) * scale),
        font=fonts.small,
        fill=COLORS.secondary,
        anchor="lm",
    )
    draw_lines(pen, layout, first_line, scale, fonts, selection)
    if content.needs:
        pen.text(
            (padding, layout.height - padding - half_line),
            fit(content.needs, fonts.small, width),
            font=fonts.small,
            fill=PHASE_COLORS[Phase.CONFIRMING],
            anchor="lm",
        )
    else:
        pass


def draw_base(
    view: BarView,
    scale: float,
    fonts: BarFonts,
    *,
    max_height: int | None = None,
    controls: bool = False,
    first_line: int = 0,
    box: BoxLayout | None = None,
    capsule_left: float = 0,
    capsule_size: tuple[float, float] = (WIDTH, BAR_HEIGHT),
    selection: Selection | None = None,
    words: list[str] | None = None,
) -> Image.Image:
    """Everything but the wave, which moves. The picture is see-through around the card and the capsule, which long words make higher than this size. Without the lines of the live words it shows the newest."""
    if not controls:
        words = []
    elif words is None:
        words = command_lines(view, scale, fonts)[-PREVIEW_LINES:]
    else:
        pass
    capsule_width = capsule_size[0]
    bar_height = max(capsule_size[1], capsule_height(words, scale, fonts))
    if max_height is not None:
        # What the words add to the capsule is taken from the box or the card.
        max_height -= round((bar_height - BAR_HEIGHT) * scale)
    else:
        pass
    if box is None and controls:
        box = box_layout(view, scale, fonts, max_height)
    else:
        pass
    width = box.width / scale if box is not None else capsule_width
    unit = scale * OVERSAMPLING
    tint = PHASE_COLORS[view.phase]
    question = (
        view.assistant_text
        if not controls and view.assistant_kind == "question" and not view.confirming
        else ""
    )
    lines: list[str] = []
    card_height = box.height if box is not None else CARD_HEIGHT * scale
    padding = 14 * scale
    if controls and view.confirming:
        # The status line has room for the start of a long action only.
        question = view.confirmation_action
        hint = (
            "请说“确认”或“取消”，也可点击输入条回复"
            if view.chinese
            else 'Say "confirm" or "cancel", or click the bar to type it'
        )
    else:
        hint = "Reply in the browser text box, or speak if the microphone is on."
    line_height = hint_height = 0
    if question:
        lines = wrapped_lines(question, fonts.body, (WIDTH - 28) * scale)
        line_height = max(
            sum(fonts.body.getmetrics()),
            max(fonts.body.getbbox(line or " ", anchor="lt")[3] for line in lines),
        ) + math.ceil(3 * scale)
        # The label font of Windows has no Chinese.
        hint_font = fonts.body if controls else fonts.label
        hint_height = sum(hint_font.getmetrics())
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
            hint = (
                hint
                if controls
                else "Full question and reply: use the browser text box / active mic."
            )
    # Note (Jiaxin Deng): the middle of a high box is the same row again and again, so it is added after the costly scaling.
    repeated = max(0, math.floor(card_height - 3 * DISMISS_SIZE * scale))
    full_height = round((card_height / scale + GAP + bar_height) * scale)
    drawn_height = (card_height - repeated) / scale
    bar_top = drawn_height + GAP
    controls_top = bar_top + bar_height - BAR_HEIGHT
    pill_top = controls_top + (BAR_HEIGHT - PILL_HEIGHT) / 2
    large = Image.new(
        "RGBA",
        (
            round(width * scale) * OVERSAMPLING,
            (full_height - repeated) * OVERSAMPLING,
        ),
        CLEAR,
    )
    pen = ImageDraw.Draw(large)

    glass = (
        COLORS.face + f"{round(255 * GLASS_OPACITY):02x}" if controls else COLORS.face
    )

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

    # With controls the request has a box of its own, under the capsule.
    voice = "" if controls else view.voice
    if question or voice or box is not None:
        edge = COLORS.edge if box is not None else blend(COLORS.accent, 0.72)
        rounded(0, 0, width, drawn_height, 16, glass, edge)
        if box is not None:
            if can_dismiss(view):
                cross(pen, width - DISMISS_MIDDLE, DISMISS_MIDDLE, unit)
            else:
                pass
        elif not question:
            pen.ellipse(
                (14 * unit, 15 * unit, 20 * unit, 21 * unit), fill=COLORS.accent
            )
    rounded(
        capsule_left,
        bar_top,
        capsule_left + capsule_width,
        bar_top + bar_height,
        BAR_HEIGHT / 2,
        glass,
        blend(tint, 0.72),
    )
    pill_color = blend(tint, 0.15)
    rounded(
        capsule_left + 7,
        pill_top,
        capsule_left + 7 + PILL_WIDTH,
        pill_top + PILL_HEIGHT,
        PILL_HEIGHT / 2,
        pill_color,
        blend(tint, 0.72),
    )
    if controls:
        draw_controls(
            pen, view, capsule_left + capsule_width - WIDTH, controls_top, unit
        )
        status_right = BUTTON_LEFT - 8
    else:
        status_right = WIDTH - 18
    base = scaled_down(large)
    if repeated:
        cut = round(1.5 * DISMISS_SIZE * scale)
        rows = base.crop((0, cut, base.width, cut + 1))
        short, base = base, Image.new("RGBA", (base.width, full_height))
        base.paste(short, (0, 0))
        base.paste(rows.resize((base.width, repeated), Image.NEAREST), (0, cut))
        base.paste(short.crop((0, cut, base.width, short.height)), (0, cut + repeated))
    else:
        pass
    # Text is drawn at its final size: scaled down, it would blur.
    pen = ImageDraw.Draw(base)
    middle = (controls_top + BAR_HEIGHT / 2) * scale + repeated
    if box is not None:
        draw_box(pen, view, box, first_line, scale, fonts, selection)
        if selection is not None and selection.label:
            draw_copy_button(base, box, selection, scale, fonts)
        else:
            pass
    elif question:
        for index, line in enumerate(lines):
            pen.text(
                (padding, padding + index * line_height),
                line,
                font=fonts.body,
                fill=COLORS.text,
                anchor="lt",
            )
        pen.text(
            (padding, max(0, card_height - padding - hint_height)),
            fit(hint, hint_font, (WIDTH - 28) * scale),
            font=hint_font,
            fill=COLORS.secondary,
            anchor="lt",
        )
    elif voice:
        pen.text(
            (26 * scale, 18 * scale),
            VOICE_TITLE,
            font=fonts.label,
            fill=COLORS.accent,
            anchor="lm",
        )
        pen.text(
            (14 * scale, (CARD_HEIGHT - 18) * scale),
            fit(drawable(voice), fonts.body, (WIDTH - 28) * scale),
            font=fonts.body,
            fill=COLORS.secondary,
            anchor="lm",
        )
    pen.text(
        ((capsule_left + CIRCLE + 17) * scale, middle),
        view.phase.value,
        font=fonts.label,
        fill=legible(tint, pill_color, COLORS.ink),
        anchor="lm",
    )
    status_width = (status_right - STATUS_LEFT) * scale
    text_left = (capsule_left + STATUS_LEFT) * scale
    text_top = bar_top * scale + repeated
    if words:
        pen.text(
            (text_left, text_top + BRIEF_MIDDLE * scale),
            fit(drawable(view.brief), fonts.small, status_width),
            font=fonts.small,
            fill=COLORS.secondary,
            anchor="lm",
        )
        for index, line in enumerate(words):
            line_top = COMMAND_TOP * scale + index * command_line_height(scale, fonts)
            pen.text(
                (text_left, text_top + line_top),
                drawable(line),
                font=fonts.body,
                fill=COLORS.text,
                anchor="la",
            )
    else:
        pen.text(
            (text_left, middle),
            fit(
                drawable(view.brief if controls else view.status),
                fonts.body,
                status_width,
            ),
            font=fonts.body,
            fill=COLORS.text,
            anchor="lm",
        )
    return base


def draw_step(text: str, scale: float, fonts: BarFonts) -> Image.Image:
    """The line beside the pointer: the current step, cut to one short line."""
    padding = PADDING * scale
    text = fit(drawable(text), fonts.body, STEP_WIDTH * scale - 2 * padding)
    width = math.ceil(fonts.body.getlength(text) + 2 * padding)
    height = round(STEP_HEIGHT * scale)
    large = Image.new("RGBA", (width * OVERSAMPLING, height * OVERSAMPLING), CLEAR)
    ImageDraw.Draw(large).rounded_rectangle(
        (0, 0, large.width - 1, large.height - 1),
        large.height / 2,
        fill=COLORS.face + f"{round(255 * GLASS_OPACITY):02x}",
        outline=blend(PHASE_COLORS[Phase.WORKING], 0.72),
        width=round(1.4 * scale * OVERSAMPLING),
    )
    picture = scaled_down(large)
    ImageDraw.Draw(picture).text(
        (padding, height / 2), text, font=fonts.body, fill=COLORS.text, anchor="lm"
    )
    return picture


def draw_wave(
    base: Image.Image,
    phase: Phase,
    seconds: float,
    scale: float,
    capsule_left: float = 0,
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
            round((capsule_left + CIRCLE_LEFT) * scale),
            round(CIRCLE_TOP * scale)
            + base.height
            - round((BAR_TOP + BAR_HEIGHT) * scale),
        ),
    )
    return frame
