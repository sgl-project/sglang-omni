"""macOS accessibility controls and text insertion for the active application."""

from __future__ import annotations

import asyncio
import ctypes
import time
from collections import deque
from typing import TypedDict

import AppKit
import ApplicationServices as AX
import objc
from ApplicationServices import AXUIElementRef
from playwright.async_api import Error as PlaywrightError

ROLES = {
    "AXButton": "button",
    "AXMenuItem": "menu",
    "AXMenuBarItem": "menu",
    "AXTextField": "field",
    "AXTextArea": "text",
    "AXCheckBox": "checkbox",
    "AXComboBox": "dropdown",
    "AXPopUpButton": "dropdown",
    "AXLink": "link",
    "AXRadioButton": "radio",
    "AXTabGroup": "tabs",
    "AXRow": "row",
}
MAX_CONTROLS = 60
MAX_VISITS = 400
TREE_BUDGET_SECONDS = 0.25
secure_input = ctypes.CDLL(
    "/System/Library/Frameworks/Carbon.framework/Carbon"
).IsSecureEventInputEnabled
secure_input.restype = ctypes.c_bool

Rectangle = tuple[float, float, float, float]


class Control(TypedDict):
    role: str
    name: str
    rect: Rectangle
    element: AXUIElementRef
    state: str


def attribute(
    element: AXUIElementRef, name: str
) -> str | int | AX.AXValueRef | AXUIElementRef | list[AXUIElementRef] | None:
    error, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if error == AX.kAXErrorSuccess else None


def label(element: AXUIElementRef) -> str:
    for name in ("AXTitle", "AXDescription", "AXPlaceholderValue"):
        text = attribute(element, name)
        if text:
            return " ".join(str(text).split())[:100]
    subrole = attribute(element, "AXSubrole")
    return {
        "AXCloseButton": "Close window",
        "AXFullScreenButton": "Full screen",
        "AXMinimizeButton": "Minimize window",
    }.get(subrole, "Text area" if attribute(element, "AXRole") == "AXTextArea" else "")


def bounds(element: AXUIElementRef) -> Rectangle | None:
    position = attribute(element, "AXPosition")
    size = attribute(element, "AXSize")
    if position is None or size is None:
        return None
    valid_point, point = AX.AXValueGetValue(position, AX.kAXValueCGPointType, None)
    valid_size, extent = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    if not valid_point or not valid_size or extent.width <= 0 or extent.height <= 0:
        return None
    return point.x, point.y, point.x + extent.width, point.y + extent.height


def controls(pid: int, display: Rectangle) -> list[Control]:
    with objc.autorelease_pool():
        app = AX.AXUIElementCreateApplication(pid)
        window = attribute(app, "AXFocusedWindow")
        if window is None:
            return []
        left, top, right, bottom = display
        queue = deque([window])
        found = []
        deadline = time.monotonic() + TREE_BUDGET_SECONDS
        for _ in range(MAX_VISITS):
            if not queue or len(found) == MAX_CONTROLS or time.monotonic() >= deadline:
                break
            element = queue.popleft()
            if attribute(element, "AXHidden"):
                continue
            children = attribute(element, "AXVisibleChildren")
            if children is None:
                children = attribute(element, "AXChildren")
            if children:
                queue.extend(children[: MAX_VISITS - len(queue)])
            role = ROLES.get(attribute(element, "AXRole"))
            if (
                not role
                or not attribute(element, "AXEnabled")
                or attribute(element, "AXSubrole") == "AXSecureTextField"
            ):
                continue
            name = label(element)
            rect = bounds(element) if name else None
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            if left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom:
                state = ""
                if role in {"checkbox", "radio"}:
                    state = {1: " [checked]", 0: " [unchecked]"}.get(
                        attribute(element, "AXValue"), ""
                    )
                found.append(
                    Control(
                        role=role,
                        name=name,
                        element=element,
                        state=state,
                        rect=(x1 - left, y1 - top, x2 - left, y2 - top),
                    )
                )
        return found


def hit(x: float, y: float) -> AXUIElementRef | None:
    error, element = AX.AXUIElementCopyElementAtPosition(
        AX.AXUIElementCreateSystemWide(), x, y, None
    )
    return element if error == AX.kAXErrorSuccess else None


def in_place(control: Control, x: float, y: float) -> bool:
    """Whether a listed control is still the one at a point; if it is gone, the next row may have taken its place."""
    rect = bounds(control["element"])
    if rect is None:
        return False
    left, top, right, bottom = rect
    return (
        left <= x < right
        and top <= y < bottom
        and label(control["element"]) == control["name"]
    )


def press_control(control: Control, x: float, y: float, double: bool) -> bool:
    """Only post a mouse click when the control does not provide a press action."""
    element = control["element"]
    actual = hit(x, y)
    for _ in range(5):
        if actual is None or actual == element:
            break
        actual = attribute(actual, "AXParent")
    if (
        actual != element
        or label(element) != control["name"]
        or not attribute(element, "AXEnabled")
    ):
        raise PlaywrightError("Control changed or is covered; look again")
    error, actions = AX.AXUIElementCopyActionNames(element, None)
    if (
        double
        or error == AX.kAXErrorNotImplemented
        or (not error and "AXPress" not in (actions or ()))
    ):
        return False
    if error or AX.AXUIElementPerformAction(element, "AXPress") != AX.kAXErrorSuccess:
        raise PlaywrightError("Could not verify AXPress; look again before acting")
    return True


def focus(pid: int) -> AXUIElementRef | None:
    return attribute(AX.AXUIElementCreateApplication(pid), "AXFocusedUIElement")


def check_input(element: AXUIElementRef | None) -> None:
    if secure_input() or (
        element is not None and attribute(element, "AXSubrole") == "AXSecureTextField"
    ):
        raise PlaywrightError("Secure input is active; take over manually")


def insert(element: AXUIElementRef, text: str) -> bool:
    error, writable = AX.AXUIElementIsAttributeSettable(element, "AXSelectedText", None)
    if error or not writable:
        return False
    error = AX.AXUIElementSetAttributeValue(element, "AXSelectedText", text)
    if error == AX.kAXErrorSuccess:
        return True
    if error in (AX.kAXErrorAttributeUnsupported, AX.kAXErrorNotImplemented):
        return False
    raise PlaywrightError(f"Text insertion failed ({error}); not repeating it")


def selection(element: AXUIElementRef) -> tuple[int, int] | None:
    value = attribute(element, "AXSelectedTextRange")
    if value is None:
        return None
    valid, span = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
    return (span[0], span[1]) if valid else None


class Paste:
    """Keep the original pasteboard until the receiver has consumed the paste."""

    def __init__(self, text: str) -> None:
        self.board = AppKit.NSPasteboard.generalPasteboard()
        self.text = text
        self.previous: list[AppKit.NSPasteboardItem] = []

    def __enter__(self) -> None:
        count = self.board.changeCount()
        items = self.board.pasteboardItems()
        if not items and self.board.types():
            raise PlaywrightError("Cannot read the current clipboard")
        for item in items or ():
            saved = AppKit.NSPasteboardItem.new()
            for kind in item.types():
                data = item.dataForType_(kind)
                if data is None or not saved.setData_forType_(data, kind):
                    raise PlaywrightError("Cannot safely preserve the clipboard")
            self.previous.append(saved)
        if self.board.changeCount() != count:
            raise PlaywrightError("Clipboard changed before paste")
        self.board.clearContents()
        success = self.board.setString_forType_(
            self.text, AppKit.NSPasteboardTypeString
        )
        self.owned = self.board.changeCount()
        if not success:
            self.restore()
            raise PlaywrightError("Could not write pasteboard")

    def restore(self) -> None:
        if self.board.changeCount() == self.owned:
            self.board.clearContents()
            if self.previous and not self.board.writeObjects_(self.previous):
                raise PlaywrightError("Could not restore pasteboard")

    def __exit__(self, *exc) -> None:
        self.restore()


async def wait_for_paste(
    element: AXUIElementRef, before: tuple[int, int] | None
) -> None:
    for _ in range(20):
        await asyncio.sleep(0.025)
        if before is not None and selection(element) not in (None, before):
            return
