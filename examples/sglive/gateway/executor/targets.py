"""Finds the control that a click names, and tells whether it is still the same one."""

from __future__ import annotations

import io
import re

from gateway.executor.options import VIEWPORT
from PIL import Image, ImageChops

# Words a model uses for a control's kind rather than its label, and tags that contain every label on a page.
GENERIC = set(
    "the field input box button link text area textarea checkbox radio dropdown menu first result and".split()
)
# Note (Jiaxin Deng): a role word in a name says which kind of control is meant. Dropped as filler, "Call mom checkbox"
# left "call mom", and a click on the box, which has no text of its own, was moved onto the link "Call mom" beside it.
BOXES = "input[type=checkbox],input[type=radio],[role=checkbox],[role=radio]"
KINDS = {
    "checkbox": "input[type=checkbox],[role=checkbox]",
    "radio": "input[type=radio],[role=radio]",
    "link": "a,[role=link]",
    "button": "button,[role=button],input[type=submit],input[type=button]",
    "dropdown": "select,[role=combobox],[role=listbox]",
}
# Browser mode reads those with a kind above, and desktop mode reads all of them.
CHINESE_ROLES = {
    "按钮": "button",
    "按鈕": "button",
    "链接": "link",
    "連結": "link",
    "复选框": "checkbox",
    "核取方塊": "checkbox",
    "单选框": "radio",
    "单选按钮": "radio",
    "單選按鈕": "radio",
    "下拉框": "dropdown",
    "下拉菜单": "dropdown",
    "下拉選單": "dropdown",
    "输入框": "field",
    "文本框": "field",
    "菜单": "menu",
    "标签页": "tab",
}
CONTAINERS = set("html body main form div ul ol li section nav table tbody tr".split())
NAME_WORD = re.compile(r"[a-z0-9]{3,}|[\u4e00-\u9fff]+")


def name_words(name: str) -> list[str]:
    return [word for word in NAME_WORD.findall(name.lower()) if word not in GENERIC]


def name_kind(name: str) -> str:
    """The selector of the kind of control a name asks for, from its last role word; empty when it names none."""
    words = NAME_WORD.findall(name.lower().replace("radio button", "radio"))
    kinds = [KINDS[word] for word in words if word in KINDS]
    return kinds[-1] if kinds else ""


def hits_named(words: list[str], target: dict | None) -> bool:
    if not words or target is None or not target["text"].strip():
        # Nothing to compare: a canvas, an image or an unnamed click.
        return True
    text = target["text"].lower()
    # Note (Jiaxin Deng): a click on a list or the page body "contains" every label on it; only a control or a short
    # piece of text counts as hitting the named target.
    if not target["control"] and (len(text) > 40 or target["tag"] in CONTAINERS):
        return False
    else:
        return all(has_word(text, word) for word in words)


def has_word(text: str, word: str) -> bool:
    # Note (Jiaxin Deng): whole words, or "save" would match the id delete-unsaved-draft. Chinese has no spaces to split on.
    return word in re.findall(r"[a-z0-9]+", text) if word.isascii() else word in text


def changed_under(
    before: bytes, after: bytes, point: tuple[float, float], box_px: float = 96
) -> bool:
    """Whether 1% of a box around point differs: in 96 px, a relabelled button in small type changes 4%, a caret 0.4%."""
    old, new = (Image.open(io.BytesIO(shot)).convert("L") for shot in (before, after))
    if old.size != new.size:
        return True
    scale = old.width / VIEWPORT["width"]
    x, y = point[0] * scale, point[1] * scale
    half = box_px / 2
    box = tuple(round(v) for v in (x - half, y - half, x + half, y + half))
    diff = ImageChops.difference(old.crop(box), new.crop(box)).tobytes()
    return sum(value > 24 for value in diff) >= 0.01 * len(diff)


def same_target(a: dict, b: dict) -> bool:
    """Whether two actions press the same control: the same name, or clicks within 30 of each other on the 0-1000 grid."""
    names = [
        str(x.get("target") or x.get("element") or "").strip().lower() for x in (a, b)
    ]
    if all(names):
        return names[0] == names[1]
    elif "x" in a and "x" in b:
        return abs(a["x"] - b["x"]) <= 30 and abs(a["y"] - b["y"]) <= 30
    else:
        return not any(names) and (a["action"], a.get("key")) == (
            b["action"],
            b.get("key"),
        )


def control_key(entry: dict) -> tuple:
    """A table index or a live label can change after every press."""
    handle = entry.get("element")
    return entry["role"], handle, entry["rect"] if handle is None else None


def changed_elsewhere(
    region: tuple[float, float, float, float],
    point: tuple[float, float],
    margin: tuple[float, float],
    controls: list[dict],
    target: str,
) -> bool:
    """Compare in display points. A caret can appear far from the click in a wide field."""
    left, top, right, bottom = region
    x, y = point
    dx, dy = margin
    if left - dx <= x <= right + dx and top - dy <= y <= bottom + dy:
        return False
    for control in controls:
        rect = control.get("rect")
        if not rect:
            continue
        x1, y1, x2, y2 = rect
        if control.get("name") != target and not (x1 <= x <= x2 and y1 <= y <= y2):
            continue
        if left <= x2 and right >= x1 and top <= y2 and bottom >= y1:
            return False
    return True


def click_control_state(
    controls: list[dict[str, object]],
    target: str,
    point: tuple[float, float],
) -> tuple[tuple, str] | None:
    """Read only the state of a named checkbox or radio at the click position."""
    match = None
    if not target:
        return None
    for control in controls:
        role, name, rectangle = (
            control.get("role"),
            control.get("name"),
            control.get("rect"),
        )
        if not isinstance(role, str) or not isinstance(name, str):
            continue
        if not isinstance(rectangle, (list, tuple)) or len(rectangle) != 4:
            continue
        left, top, right, bottom = rectangle
        if not all(isinstance(edge, (int, float)) for edge in rectangle):
            continue
        state = control.get("state", "")
        if (
            role in ("checkbox", "radio")
            and name == target
            and left <= point[0] <= right
            and top <= point[1] <= bottom
            and isinstance(state, str)
        ):
            state = state.strip()
            if state in ("[checked]", "[unchecked]"):
                state = state[1:-1]
            if match is not None or state not in ("checked", "unchecked"):
                return None
            identity = (control_key(control), name, (left, top, right, bottom))
            match = (identity, state)
    return match
