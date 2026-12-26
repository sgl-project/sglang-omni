"""Compares screenshots and words what the model is told about them."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property
from math import ceil, floor

from gateway.executor.options import STYLE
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

    def next_sample(self, data: bytes) -> ScreenSample:
        return self if self.data == data else ScreenSample(data)

    @cached_property
    def thumbnail(self) -> Image.Image:
        return Image.open(io.BytesIO(self.data)).convert("L").resize((128, 80))

    @cached_property
    def pacing_thumbnail(self) -> Image.Image:
        return (
            Image.open(io.BytesIO(self.data))
            .convert("RGB")
            .resize(PACING_THUMBNAIL_SIZE)
        )


# On real 1280 px screenshots a counter's digit changed 22 pixels or more by this much, a fading menu bar dot at most 18.
CHANGED_LEVELS = 20
CHANGED_PIXELS = 20
# A clock or a spinner also makes a small change after a click that does nothing, but a counter may need many clicks.
SMALL_CHANGE_REPEATS = 10


def screen_change(a: ScreenSample, b: ScreenSample) -> float:
    difference = ImageChops.difference(a.thumbnail, b.thumbnail)
    return ImageStat.Stat(difference).mean[0]


def looks_same(a: ScreenSample, b: ScreenSample, limit: float = 0.5) -> bool:
    # Note (Jiaxin Deng): games animate their background, so equal bytes never happen; a still game screen
    # differs from the last one by under 0.25 grey levels on average, a real change by 5 or more.
    return screen_change(a, b) < limit


def small_change(a: ScreenSample, b: ScreenSample, *, pixels: bool = False) -> str:
    """Where a few pixels changed, in the model's coordinate space. A counter's digit moves the thumbnails' mean by only 0.003."""
    first, second = (
        Image.open(io.BytesIO(sample.data)).convert("L") for sample in (a, b)
    )
    if first.size != second.size:
        return ""
    changed = ImageChops.difference(first, second).point(
        lambda level: 255 if level >= CHANGED_LEVELS else 0
    )
    if changed.histogram()[255] < CHANGED_PIXELS:
        return ""
    left, top, right, bottom = changed.getbbox()
    if pixels:
        return f"{left} {top} to {right} {bottom}"
    width, height = changed.size
    return (
        f"{left * 1000 // width} {top * 1000 // height} to "
        f"{right * 1000 // width} {bottom * 1000 // height}"
    )


def rgb_mean_difference(difference: Image.Image) -> float:
    return sum(ImageStat.Stat(difference).mean) / 3


def classify_wait_change(
    before: ScreenSample, after: ScreenSample, *, strong_only: bool = False
) -> VisualChange:
    if before.data == after.data:
        return VisualChange.UNCHANGED
    elif (
        not looks_same(before, after)
        or rgb_mean_difference(
            ImageChops.difference(before.pacing_thumbnail, after.pacing_thumbnail)
        )
        >= STRONG_RGB_CHANGE
    ):
        return VisualChange.STRONG
    elif not strong_only and small_change(before, after):
        return VisualChange.WEAK
    else:
        return VisualChange.UNCHANGED


def action_visual_effect(
    before: ScreenSample,
    after: ScreenSample,
    region: NormalizedRegion | None,
) -> bool:
    if before.data == after.data or region is None:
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
    if before.data == after.data:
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


def spatial_visual_change(before: ScreenSample, after: ScreenSample) -> bool:
    """Detect structural change beyond locally coherent luminance shifts."""
    if before.data == after.data:
        return False
    elif localized_visual_change(before, after):
        return True
    else:
        pass

    x = before.thumbnail
    y = after.thumbnail
    signed = ImageChops.subtract(y, x, scale=2.0, offset=128)
    local_median = signed.filter(ImageFilter.MedianFilter(size=3))
    residual = ImageChops.difference(signed, local_median)
    residual = residual.point(lambda level: min(255, 2 * level))
    residual = ImageChops.darker(residual, ImageChops.difference(x, y))
    mean = ImageStat.Stat(residual).mean[0]
    if mean >= MIN_ACTION_CHANGE:
        return True
    else:
        pass

    bounds = residual.getbbox()
    return bounds is not None and ImageStat.Stat(residual.crop(bounds)).mean[0] >= max(
        MIN_ACTION_CHANGE, ACTION_TO_BACKGROUND_RATIO * mean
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


CLICK_SENT = "Click sent once to this target."
CLICK_COUNT_HINT = (
    "If the user wanted a visible result, the task is complete only when that result is visible. "
    "If no visible change was expected, count this click toward the requested total. Do not submit twice"
)
UNCHANGED_CLICK = (
    "No visible change. If the user wanted a visible result and it is missing, retry once if safe. "
    "If asked only for clicks, count this click toward the total. Do not submit twice"
)
RETRIED_CLICK = (
    "NO VISIBLE CHANGE after retrying. Do not retry again for the same missing result. "
    "If the expected result is still missing, write done and report what did not happen"
)
UNCHANGED_NOTES = ("NO EFFECT:", UNCHANGED_CLICK, RETRIED_CLICK)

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


def repeat_key(line: str) -> str:
    """Keep the same stuck limit when the second click gets a different hint."""
    action, note = history_parts(line)
    if note.startswith(RETRIED_CLICK):
        return action + "   " + note.replace(RETRIED_CLICK, UNCHANGED_CLICK, 1)
    return line


def no_effect(
    sample: ScreenSample,
    previous: ScreenSample | None,
    history: list[str],
    *,
    pixels: bool = False,
    named_click: bool = False,
) -> str:
    """Describe the screen comparison and count a verified click even without visible feedback."""
    if not (
        previous is not None
        and previous.data
        and history
        and not history_parts(history[-1])[1]
        and not history[-1].startswith("SKIPPED")
    ):
        return ""
    elif not looks_same(sample, previous):
        return ""
    elif history[-1] == "wait":
        # A line of text or a clock moves the thumbnails too little to count, and "your move" after it had Start clicked again.
        moved = sample is not previous and small_change(sample, previous)
        return "" if moved else WAITED_NOTE
    elif sample is not previous and (
        area := small_change(sample, previous, pixels=pixels)
    ):
        if MOUSE_HOLD_LINE.match(history[-1].removeprefix("hold ")):
            # Note (Jiaxin Deng): told that it may have had no effect, DeepSeek held a button again that had already worked.
            return (
                f"SMALL CHANGE: the button was held for the full time and released, and the area from {area} changed. "
                "That area shows the result: if it is what was asked, write done. "
                "Hold again only if it says that the hold was too short"
            )
        if named_click:
            return f"SMALL CHANGE: look at the area from {area}. {CLICK_SENT} {CLICK_COUNT_HINT}"
        # Worded for the DeepSeek vision model: told only to look there, it clicked a counter button up to 15 times.
        # Told that the change may not be from its action, it clicked 9 to 23 times.
        return (
            f"SMALL CHANGE: this changed only the area from {area}. "
            "Look there: if the request is finished, write done. "
            "If that area has nothing to do with your action, the action had no effect"
        )
    elif named_click:
        # A failed command such as a missing control did not use or reset the retry.
        # An uncertain action may have reached the app, so stop at it.
        for index in range(len(history) - 2, -1, -1):
            action, note = history_parts(history[index])
            if note.startswith("FAILED:"):
                continue
            if action == history[-1] and note.startswith(
                (UNCHANGED_CLICK, RETRIED_CLICK)
            ):
                return RETRIED_CLICK
            break
        return UNCHANGED_CLICK
    else:
        return "NO EFFECT: the screen did not change"


# Note (Jiaxin Deng): Qwen kept clicking a search box that already held the query and never submitted it (c_change_wiki
# 0/5 in text mode); "screen did not change" alone did not tell it why.
FIELD_NOTE = (
    "; that is the focused text field: to submit it, write enter or click its button"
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
