"""Compares screenshots and words what the model is told about them."""

from __future__ import annotations

import io
import json
import re
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cached_property
from math import ceil, floor

from gateway.executor.options import DESKTOP, STYLE
from gateway.executor.prompts import UNSEEN_DONE
from PIL import Image, ImageChops, ImageFilter, ImageStat

REPEATED_BATCHES = 3
MOUSE_HOLD_LINE = re.compile(r"^(\d+)[\s,]+(\d+)\s+(\d+)(?:\s*ms\b)?(?:\s+(.*))?$")
PACING_THUMBNAIL_SIZE = (128, 80)
STRONG_RGB_CHANGE = 0.5
MIN_ACTION_CHANGE = 2.0
ACTION_TO_BACKGROUND_RATIO = 2.0
NormalizedRegion = tuple[float, float, float, float]


class VisualChange(Enum):
    UNCHANGED = auto()
    WEAK = auto()
    STRONG = auto()


@dataclass
class ScreenSample:
    """Keep the comparison image only while this screenshot is in use."""

    data: bytes
    _comparison_active: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    _source_image: Image.Image | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @contextmanager
    def _comparison_scope(self) -> Iterator[None]:
        owner = not self._comparison_active
        if owner:
            self._comparison_active = True
        try:
            yield
        finally:
            if owner:
                if self._source_image is not None:
                    self._source_image.close()
                    self._source_image = None
                self._comparison_active = False

    def _original_image(self) -> Image.Image:
        if not self._comparison_active:
            return Image.open(io.BytesIO(self.data))
        if self._source_image is None:
            self._source_image = Image.open(io.BytesIO(self.data))
            self._source_image.load()
        return self._source_image

    def same_image(self, other: ScreenSample) -> bool:
        return self.data == other.data

    @cached_property
    def reduced_observation(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int], Image.Image, Image.Image] | None:
        try:
            with Image.open(io.BytesIO(self.data)) as image:
                original_size = image.size
                if image.format != "JPEG" or image.mode != "RGB":
                    return None
                target = (
                    max(128, (image.width + 7) // 8),
                    max(80, (image.height + 7) // 8),
                )
                image.draft("RGB", target)
                if image.mode != "RGB" or image.size == original_size:
                    return None
                image.load()
                return (
                    original_size,
                    image.size,
                    image.convert("L").resize((128, 80)),
                    image.resize((128, 80)),
                )
        except (OSError, ValueError):
            return None

    @cached_property
    def gray_image(self) -> Image.Image:
        return self._original_image().convert("L")

    @property
    def comparison_image(self) -> Image.Image:
        return self._original_image().convert("RGB")

    def to_keep(self) -> ScreenSample:
        """The same screen for later comparisons."""
        return self

    def next_sample(self, data: bytes) -> ScreenSample:
        return self if self.data == data else ScreenSample(data)

    def inherit_features_from(self, source: ScreenSample | None) -> ScreenSample:
        """Reuse computed features from a byte-identical screenshot."""
        if source is not None and source is not self and source.data == self.data:
            for name in ("thumbnail", "pacing_thumbnail"):
                if name in vars(source) and name not in vars(self):
                    vars(self)[name] = vars(source)[name]
        return self

    @cached_property
    def thumbnail(self) -> Image.Image:
        return self._original_image().convert("L").resize((128, 80))

    @cached_property
    def pacing_thumbnail(self) -> Image.Image:
        return self._original_image().convert("RGB").resize(PACING_THUMBNAIL_SIZE)


# On real 1280 px screenshots a counter's digit changed 22 pixels or more by this much, a fading menu bar dot at most 18.
CHANGED_LEVELS = 20
CHANGED_PIXELS = 20
MOVING_BLOCK_PX = 16
# A clock or a spinner also makes a small change after a click that does nothing, but a counter may need many clicks.
SMALL_CHANGE_REPEATS = 10
# Steps in a row that only repeat earlier ones: when the model is told, and when the task ends.
GOING_ROUND_TOLD = (3, 6, 12)
GOING_ROUND_LIMIT = 20
# A fast model that looks for a reply in two windows, without a wait, used up its steps in seconds.
GOING_ROUND_PAUSE_S = 3.0
GOING_ROUND_NOTE = "GOING ROUND IN CIRCLES, you already did these on the same screens"
# Note (Jiaxin Deng): a page often writes "Sent" right under the button, so only the button's own height is left out.
BUTTON_REACH = (120, 24)
SEND_REACTION_PIXELS = 150
# Kimi K3.1 scrolls by 1 to let time pass, such as until the next guest knocks at a call, which was 3 to 4 s away.
SCROLL_WAIT_S = 10


def comparable_previous(
    previous: ScreenSample | None,
    current: ScreenSample,
    previous_controls,
    current_controls,
    same_target: bool,
) -> tuple[ScreenSample | None, bool]:
    """Keep a changed accessibility listing comparable only for a small screen change."""
    if previous_controls == current_controls:
        return previous, False
    if (
        previous is not None
        and same_target
        and current.data != previous.data
        and small_change(current, previous)
    ):
        return previous, True
    return None, False


def screen_change(a: ScreenSample, b: ScreenSample) -> float:
    difference = ImageChops.difference(a.thumbnail, b.thumbnail)
    return ImageStat.Stat(difference).mean[0]


def looks_same(a: ScreenSample, b: ScreenSample, limit: float = 0.5) -> bool:
    # Note (Jiaxin Deng): games animate their background, so equal bytes never happen; a still game screen
    # differs from the last one by under 0.25 grey levels on average, a real change by 5 or more.
    return screen_change(a, b) < limit


def straight_runs(changed: Image.Image, across: bool) -> Image.Image:
    """The pixels that lie in an unbroken straight run of 32 across or 16 down."""
    spans = (1, 2, 4, 8, 16) if across else (1, 2, 4, 8)
    run = changed
    for combine, sign in ((ImageChops.darker, -1), (ImageChops.lighter, 1)):
        for span in spans:
            shift = (sign * span, 0) if across else (0, sign * span)
            run = combine(run, ImageChops.offset(run, *shift))
    return run


def reacted_to_send(
    before: ScreenSample, after: ScreenSample, button: tuple[float, float] | None
) -> bool:
    """Whether the page changed after a press on Send, other than the button itself.

    The mean of the screen cannot tell: a line that says "Sent" moves it by 0.4, a focus ring that goes away by up to 0.8.
    """
    if button is None:
        return not looks_same(before, after)
    first, second = (
        Image.open(io.BytesIO(sample.data)).convert("L") for sample in (before, after)
    )
    if first.size != second.size:
        return True
    changed = ImageChops.difference(first, second).point(
        lambda level: 255 if level >= CHANGED_LEVELS else 0
    )
    (x, y), (reach_x, reach_y) = map(round, button), BUTTON_REACH
    changed.paste(0, (x - reach_x, y - reach_y, x + reach_x, y + reach_y))
    # Note (Jiaxin Deng): a caret or a focus ring that goes away is a thin straight line, which text never has.
    solid = changed.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    lines = ImageChops.lighter(
        straight_runs(changed, across=True), straight_runs(changed, across=False)
    )
    marks = ImageChops.lighter(solid, ImageChops.subtract(changed, lines))
    return marks.histogram()[255] >= SEND_REACTION_PIXELS


def changed_bounds(difference: Image.Image) -> tuple[int, int, int, int] | None:
    changed = difference.point(lambda level: 255 if level >= CHANGED_LEVELS else 0)
    if changed.histogram()[255] < CHANGED_PIXELS:
        return None
    return changed.getbbox()


def changed_blocks(before: ScreenSample, after: ScreenSample) -> set[tuple[int, int]]:
    """The column and row of every block of the screen that differs between two looks."""
    first, second = before.comparison_image, after.comparison_image
    if first.size != second.size or before.same_image(after):
        return set()
    else:
        red, green, blue = ImageChops.difference(first, second).split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        blocks = strongest.point(
            lambda level: 255 if level >= CHANGED_LEVELS else 0
        ).reduce(MOVING_BLOCK_PX)
        return {
            (place % blocks.width, place // blocks.width)
            for place, level in enumerate(blocks.getdata())
            if level
        }


def small_change(
    a: ScreenSample,
    b: ScreenSample,
    *,
    pixels: bool = False,
    grayscale_only: bool = False,
) -> str:
    """Where a few pixels changed, in the model's coordinate space. A counter's digit moves the thumbnails' mean by only 0.003."""
    with a._comparison_scope(), b._comparison_scope():
        first, second = a.gray_image, b.gray_image
        if first.size != second.size:
            return ""
        bounds = changed_bounds(ImageChops.difference(first, second))
        if bounds is None and not grayscale_only and not a.same_image(b):
            red, green, blue = ImageChops.difference(
                a.comparison_image, b.comparison_image
            ).split()
            bounds = changed_bounds(
                ImageChops.lighter(ImageChops.lighter(red, green), blue)
            )
        if bounds is None:
            return ""
        left, top, right, bottom = bounds
        if pixels:
            return f"{left} {top} to {right} {bottom}"
        width, height = first.size
        return (
            f"{left * 1000 // width} {top * 1000 // height} to "
            f"{right * 1000 // width} {bottom * 1000 // height}"
        )


def rgb_mean_difference(difference: Image.Image) -> float:
    return sum(ImageStat.Stat(difference).mean) / 3


def strong_rgb_change(before: ScreenSample, after: ScreenSample) -> bool:
    difference = ImageChops.difference(before.pacing_thumbnail, after.pacing_thumbnail)
    return rgb_mean_difference(difference) >= STRONG_RGB_CHANGE


def classify_wait_observation(
    before: ScreenSample, after: ScreenSample
) -> VisualChange:
    """Screen clearly unchanged eligible observations before exact classification."""
    if type(before) is not ScreenSample or type(after) is not ScreenSample:
        return classify_wait_change(before, after, strong_only=True)
    if before.same_image(after):
        return VisualChange.UNCHANGED
    first, second = before.reduced_observation, after.reduced_observation
    if first is not None and second is not None and first[:2] == second[:2]:
        gray = ImageStat.Stat(ImageChops.difference(first[2], second[2])).mean[0]
        rgb = rgb_mean_difference(ImageChops.difference(first[3], second[3]))
        if max(gray, rgb) < 0.45:
            return VisualChange.UNCHANGED
    return classify_wait_change(before, after, strong_only=True)


def classify_wait_change(
    before: ScreenSample, after: ScreenSample, *, strong_only: bool = False
) -> VisualChange:
    with before._comparison_scope(), after._comparison_scope():
        if before.same_image(after):
            return VisualChange.UNCHANGED
        elif not looks_same(before, after) or strong_rgb_change(before, after):
            return VisualChange.STRONG
        elif not strong_only and small_change(before, after, grayscale_only=True):
            return VisualChange.WEAK
        else:
            return VisualChange.UNCHANGED


def action_visual_effect(
    before: ScreenSample,
    after: ScreenSample,
    region: NormalizedRegion | None,
) -> bool:
    if region is None or before.same_image(after):
        return False
    else:
        difference = ImageChops.difference(
            before.pacing_thumbnail, after.pacing_thumbnail
        )
        minimum = max(
            MIN_ACTION_CHANGE,
            ACTION_TO_BACKGROUND_RATIO * rgb_mean_difference(difference),
        )
        left, top, right, bottom = region
        width, height = difference.size
        local = difference.crop(
            (
                floor(left * width),
                floor(top * height),
                ceil(right * width),
                ceil(bottom * height),
            )
        )
        return rgb_mean_difference(local) >= minimum


def localized_visual_change(before: ScreenSample, after: ScreenSample) -> bool:
    if before.same_image(after):
        return False
    else:
        pass

    difference = ImageChops.difference(before.pacing_thumbnail, after.pacing_thumbnail)
    bounds = difference.getbbox()
    if bounds is None:
        return False
    else:
        pass

    mean = rgb_mean_difference(difference)
    return rgb_mean_difference(difference.crop(bounds)) >= max(
        MIN_ACTION_CHANGE, ACTION_TO_BACKGROUND_RATIO * mean
    )


class KeptSample(ScreenSample):
    """Only what a comparison reads. With its decoded images a native screenshot takes 8 MB."""

    def __init__(self, sample: ScreenSample) -> None:
        self.thumbnail = sample.thumbnail
        self.pacing_thumbnail = sample.pacing_thumbnail
        self.gray_image = sample.gray_image

    def same_image(self, other: ScreenSample) -> bool:
        return self is other


class RepeatedPath:
    """Count the steps in a row that only repeat what was done before on the same screens."""

    def __init__(self) -> None:
        # Only a loop over this many screens is found, so a long task keeps few of them.
        self.screens: deque[tuple[int, ScreenSample, object]] = deque(maxlen=6)
        self.seen = 0
        self.here: int | None = None
        self.taken: set[tuple[int, tuple[str, ...]]] = set()
        self.steps: list[tuple[str, ...]] = []

    def copy(self) -> RepeatedPath:
        """This count, for a step that may be taken back."""
        path = copy(self)
        path.screens, path.taken = self.screens.copy(), self.taken.copy()
        path.steps = self.steps.copy()
        return path

    def find(self, sample: ScreenSample, lines: object) -> int:
        for number, known, known_lines in reversed(self.screens):
            # A small change counts as another screen: one more row in a list is progress.
            if (
                lines == known_lines
                and classify_wait_change(known, sample) is VisualChange.UNCHANGED
            ):
                return number
        self.seen += 1
        self.screens.append((self.seen, sample.to_keep(), lines))
        return self.seen

    def arrive(
        self, sample: ScreenSample, lines: object, actions: tuple[str, ...]
    ) -> int:
        """Record where these actions led, and return how many steps in a row brought nothing new."""
        before, known = self.here, self.seen
        self.here = self.find(sample, lines)
        # A step that changes nothing has its own rule (NO EFFECT).
        if before is None or before == self.here or not actions:
            return 0
        if (before, actions) in self.taken and self.here <= known:
            self.steps.append(actions)
        else:
            self.taken.add((before, actions))
            self.steps = []
        return len(self.steps)

    def note(self) -> str:
        """What the repeated steps were, for the model."""
        lines = dict.fromkeys(line for actions in self.steps for line in actions)
        return (
            f"{GOING_ROUND_NOTE}: {'; '.join(lines)}. A target may be somewhere else than where you click. Look at the "
            "screen again and take another way, such as another control, a key or a search. If there is none, write done "
            "and say what you could not do. Only if you look for something that still has to come, write wait before you "
            "look again."
        )


def structural_residual(before: ScreenSample, after: ScreenSample) -> Image.Image:
    x, y = before.thumbnail, after.thumbnail
    signed = ImageChops.subtract(y, x, scale=2.0, offset=128)
    local_median = signed.filter(ImageFilter.MedianFilter(size=3))
    residual = ImageChops.difference(signed, local_median)
    residual = residual.point(lambda level: min(255, 2 * level))
    return ImageChops.darker(residual, ImageChops.difference(x, y))


def structural_change(residual: Image.Image) -> bool:
    mean = ImageStat.Stat(residual).mean[0]
    if mean >= MIN_ACTION_CHANGE:
        return True
    else:
        pass
    bounds = residual.getbbox()
    return bounds is not None and ImageStat.Stat(residual.crop(bounds)).mean[0] >= max(
        MIN_ACTION_CHANGE, ACTION_TO_BACKGROUND_RATIO * mean
    )


def ordinary_settle_ready(
    before: ScreenSample, after: ScreenSample, region: NormalizedRegion | None
) -> bool:
    with before._comparison_scope(), after._comparison_scope():
        if (
            classify_wait_change(before, after, strong_only=True)
            is not VisualChange.STRONG
        ):
            return False
        else:
            pass
        residual = structural_residual(before, after)
        if structural_change(residual):
            return True
        elif region is not None:
            left, top, right, bottom = region
            width, height = residual.size
            bounds = (
                floor(left * width),
                floor(top * height),
                ceil(right * width),
                ceil(bottom * height),
            )
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                return False
            elif ImageStat.Stat(residual.crop(bounds)).mean[0] >= MIN_ACTION_CHANGE:
                return True
            else:
                difference = ImageChops.difference(
                    before.pacing_thumbnail, after.pacing_thumbnail
                )
                return rgb_mean_difference(
                    difference.crop(bounds)
                ) < MIN_ACTION_CHANGE and localized_visual_change(before, after)
        else:
            return False


def spatial_visual_change(before: ScreenSample, after: ScreenSample) -> bool:
    """Detect localized structural or chromatic visual progress."""
    with before._comparison_scope(), after._comparison_scope():
        if before.same_image(after):
            return False
        elif localized_visual_change(before, after):
            return True
        else:
            pass

        residual = structural_residual(before, after)
        if structural_change(residual):
            return True
        else:
            pass

        # A meaningful local color transition may be obscured by unrelated luminance changes.
        a = before.pacing_thumbnail.convert("YCbCr")
        b = after.pacing_thumbnail.convert("YCbCr")
        difference = ImageChops.lighter(
            ImageChops.difference(a.getchannel("Cb"), b.getchannel("Cb")),
            ImageChops.difference(a.getchannel("Cr"), b.getchannel("Cr")),
        )
        mean = ImageStat.Stat(difference).mean[0]
        bounds = difference.getbbox()
        return (
            mean >= STRONG_RGB_CHANGE
            and bounds is not None
            and ImageStat.Stat(difference.crop(bounds)).mean[0]
            >= max(MIN_ACTION_CHANGE, ACTION_TO_BACKGROUND_RATIO * mean)
        )


def sequence_feedback(
    previous: ScreenSample | None,
    current: ScreenSample,
    batch: Sequence[tuple[int, int]],
    repetitions: int,
) -> str:
    """Report observed repetitions without deciding whether the user requested them."""
    finish = "the answer tool" if STYLE == "tools" else "done"
    if current is previous:
        return (
            f"REPEATED CLICKS. BATCH COUNT: {repetitions} rounds of {len(batch)} clicks already executed. "
            "The screen is identical. Only repeat for an explicit input count that has not been reached. "
            "A target value is not an input count. If the requested state is still missing, "
            f"use {finish} now, without more clicks, to report the actual state and the blocker."
        )
    # A counter or page number can advance far from the clicks.
    return f"BATCH COUNT: {repetitions} consecutive rounds of {len(batch)} clicks already executed."


WAITED_NOTE = (
    "NOTHING HAPPENED yet. What you did before this wait still counts: do not do it again while the screen "
    "says that it is running. Wait again, or make a different move"
)


def history_parts(line: str) -> tuple[str, str]:
    """Separate feedback from an action without treating spaces inside JSON text as feedback."""
    kind, _, payload = line.partition(" ")
    if kind in ("type_json", "append_json"):
        try:
            _, end = json.JSONDecoder().raw_decode(payload)
        except ValueError:
            pass
        else:
            return f"{kind} {payload[:end]}", payload[end:].removeprefix("   ")
    else:
        pass
    action, _, feedback = line.partition("   ")
    return action, feedback


def left_line(before: bytes, after: bytes, strokes: list) -> bool:
    """Whether the screen changed where the pen went, and not mostly elsewhere, as when a selection tool drags a shape."""
    old, new = (Image.open(io.BytesIO(data)).convert("RGB") for data in (before, after))
    if old.size != new.size:
        return True
    else:
        # A red line on a green board is as bright as the board.
        red, green, blue = ImageChops.difference(old, new).split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        changed = strongest.filter(ImageFilter.MaxFilter(5))
        right, bottom = new.width - 1, new.height - 1
        levels = [
            changed.getpixel((min(int(x), right), min(int(y), bottom)))
            for stroke in strokes
            for x, y in stroke
        ]
        # Note (Jiaxin Deng): on Excalidraw and tldraw a pen changed 65% of the points or more. A dragged outline changed up
        # to 21%; a dragged filled shape can change more and is then taken for a line.
        return sum(level >= 10 for level in levels) >= len(levels) / 4


def no_effect(
    sample: ScreenSample,
    previous: ScreenSample | None,
    history: list[str],
    *,
    pixels: bool = False,
) -> str:
    """The note the last action gets when the screen did not change after it, or an empty string."""
    if history and history[-1] == UNSEEN_DONE:
        is_same = (
            previous is not None
            and previous.data
            and looks_same(sample, previous)
            and (
                sample is previous or not small_change(sample, previous, pixels=pixels)
            )
        )
        return SAME_SCREEN_NOTE if is_same else ""
    if not (
        previous is not None
        and previous.data
        and history
        and not history_parts(history[-1])[1]
        and not history[-1].startswith("SKIPPED")
        and not (DESKTOP and history[-1].startswith("annotate "))
        and looks_same(sample, previous)
    ):
        return ""
    elif history[-1] == "wait":
        # A line of text or a clock moves the thumbnails too little to count, and "your move" after it had Start clicked again.
        moved = sample is not previous and small_change(sample, previous)
        return "" if moved else WAITED_NOTE
    elif sample is not previous and (
        area := small_change(sample, previous, pixels=pixels)
    ):
        if strong_rgb_change(previous, sample):
            return ""
        elif MOUSE_HOLD_LINE.match(history[-1].removeprefix("hold ")):
            # Note (Jiaxin Deng): told that it may have had no effect, DeepSeek held a button again that had already worked.
            return (
                f"SMALL CHANGE: the button was held for the full time and released, and the area from {area} changed. "
                "That area shows the result: if it is what was asked, write done. "
                "Hold again only if it says that the hold was too short"
            )
        # Worded for the DeepSeek vision model: told only to look there, it clicked a counter button up to 15 times.
        # Told that the change may not be from its action, it clicked 9 to 23 times.
        return (
            f"SMALL CHANGE: this changed only the area from {area}. "
            "Look there: if the request is finished, write done. "
            "If that area has nothing to do with your action, the action had no effect"
        )
    else:
        return NO_EFFECT_NOTE


# Note (Jiaxin Deng): Qwen kept clicking a search box that already held the query and never submitted it (c_change_wiki
# 0/5 in text mode); "screen did not change" alone did not tell it why.
FIELD_NOTE = (
    "; that is the focused text field: to submit it, write enter or click its button"
)
EDITOR_NOTE = "EDITOR FOCUSED: the text cursor is at the clicked position."
NO_EFFECT_NOTE = "NO EFFECT: the screen did not change"
# Note (Jiaxin Deng): for a done in the same reply as its action. Without it Qwen repeated "I opened it" of a dead link.
# Told to look for the change itself, or with an "unless", Qwen3.8-27B still said so half of the time.
SAME_SCREEN_NOTE = (
    "THE VISIBLE PART LOOKS THE SAME as before the actions of that reply, and neither the tab list nor the history shows "
    "a change: what should have opened did not, so do not say that it did. An action that shows nothing when it works, "
    "such as a copy, needs no repeat for this alone"
)
CONTROL_NOTES = {
    "field": FIELD_NOTE,
    "slider": "; that is a slider, now at {}",
}

OPENING_NOTE = ": a new tab is still opening. Do not open it again: write wait"
STOPPED_NOTE = (
    "LOADING STOPPED: the site took too long to answer, so its page did not open. It may have received the request: "
    "do not submit again before you have checked"
)

# With notes on, the model repeated a click that missed an icon in the Dock until the request ended as stuck.
OPEN_NOTE = (
    "; to switch to another application, write open NAME instead of clicking its icon"
)
