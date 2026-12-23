"""macOS accessibility controls and text insertion for the active application."""

from __future__ import annotations

import asyncio
import ctypes
import time
from collections import deque
from collections.abc import Iterator
from typing import TypedDict

import AppKit
import ApplicationServices as AX
import objc
from ApplicationServices import AXUIElementRef
from gateway.executor import Unanswered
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
UNNAMED = {
    "AXTextArea": "Text area",
    "AXTextField": "Text field",
    "AXComboBox": "Dropdown",
    "AXPopUpButton": "Dropdown",
}
# What is around every control of a page.
PAGE_ROLES = ("AXWebArea", "AXScrollArea", "AXWindow")
# A press on anything inside one of these presses it.
PRESSED_ROLES = (
    "AXButton",
    "AXLink",
    "AXMenuItem",
    "AXMenuBarItem",
    "AXMenuButton",
    "AXPopUpButton",
)
MAX_CONTROLS = 60
CONTAINERS = {
    "AXWebArea",
    "AXWindow",
    "AXScrollArea",
    "AXApplication",
    "AXList",
    "AXTable",
}
MAX_VISITS = 400
MAX_DEPTH = 40
TREE_BUDGET_SECONDS = 0.25
secure_input = ctypes.CDLL(
    "/System/Library/Frameworks/Carbon.framework/Carbon"
).IsSecureEventInputEnabled
secure_input.restype = ctypes.c_bool

Rectangle = tuple[float, float, float, float]


class ControlMoved(PlaywrightError):
    """The control is not at its listed place any more; nothing was pressed."""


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
    }.get(subrole) or UNNAMED.get(attribute(element, "AXRole"), "")


def pressed_labels(element: AXUIElementRef) -> list[str]:
    """The labels of an element and of the control around it. A page can answer a hit test with the text or the icon in a
    button, which has no label of its own."""
    labels = [label(element)]
    for _ in range(MAX_DEPTH):
        role = attribute(element, "AXRole")
        if role in PRESSED_ROLES:
            labels.append(label(element))
            break
        element = attribute(element, "AXParent")
        if element is None or role in PAGE_ROLES:
            break
    return [text for text in labels if text]


def pressed_button(element: AXUIElementRef) -> AXUIElementRef | None:
    """The button that a press on an element presses; None for any other control."""
    for _ in range(MAX_VISITS):
        role = attribute(element, "AXRole")
        if role == "AXButton":
            return element
        element = attribute(element, "AXParent")
        if element is None or role in ROLES or role in PAGE_ROLES:
            break
    return None


def page_urls(element: AXUIElementRef) -> Iterator[str]:
    """The addresses of the page an element is in and of the pages around it; none for the browser's own controls."""
    for _ in range(MAX_VISITS):
        if attribute(element, "AXRole") == "AXWebArea":
            url = attribute(element, "AXURL")
            if url is not None:
                yield str(url)
        element = attribute(element, "AXParent")
        if element is None:
            break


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


def ask_for_page(pid: int) -> None:
    """Chromium lists a page, and its focused field, only for a client that sets this. It answers -25208 and does it anyway."""
    AX.AXUIElementSetAttributeValue(
        AX.AXUIElementCreateApplication(pid), "AXEnhancedUserInterface", True
    )


def has_page(pid: int) -> bool:
    queue = deque([attribute(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")])
    for _ in range(MAX_VISITS):
        if not queue:
            break
        element = queue.popleft()
        children = attribute(element, "AXChildren") if element is not None else None
        if children and attribute(element, "AXRole") == "AXWebArea":
            return True
        queue.extend(children or ())
    return False


def controls(pid: int, display: Rectangle) -> list[Control]:
    with objc.autorelease_pool():
        app = AX.AXUIElementCreateApplication(pid)
        # Note (Jiaxin Deng): Electron builds the tree of a web page only for a client that asks for it; without this the
        # list held the toolbar, extensions and tabs, and a click on a page option had to guess its position.
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
        window = attribute(app, "AXFocusedWindow")
        if window is None:
            return []
        left, top, right, bottom = display
        # The page is what a request is about, so its controls are visited before the browser's own.
        # Note (Jiaxin Deng): the browser's controls fill a list of their own, so a toolbar met before the page cannot use up
        # the page's places.
        page: deque = deque()
        queue = deque([window])
        found: list[Control] = []
        outside: list[Control] = []
        seen = set()
        deadline = time.monotonic() + TREE_BUDGET_SECONDS
        for _ in range(MAX_VISITS):
            if (
                not (page or queue)
                or len(found) == MAX_CONTROLS
                or time.monotonic() >= deadline
            ):
                break
            in_page = bool(page)
            element = (page or queue).popleft()
            if attribute(element, "AXHidden"):
                continue
            children = attribute(element, "AXVisibleChildren")
            if children is None:
                children = attribute(element, "AXChildren")
            raw_role = attribute(element, "AXRole")
            if children:
                target = page if in_page or raw_role == "AXWebArea" else queue
                target.extend(children[: MAX_VISITS - len(target)])
            role = ROLES.get(raw_role)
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
            # Chromium exposes some controls twice, once in the page and once in its own tree.
            key = (role, name, round(x1), round(y1), round(x2), round(y2))
            if key in seen:
                continue
            if left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom:
                seen.add(key)
                state = ""
                if role in {"checkbox", "radio"}:
                    state = {1: " [checked]", 0: " [unchecked]"}.get(
                        attribute(element, "AXValue"), ""
                    )
                (found if in_page or raw_role == "AXWebArea" else outside).append(
                    Control(
                        role=role,
                        name=name,
                        element=element,
                        state=state,
                        rect=(x1 - left, y1 - top, x2 - left, y2 - top),
                    )
                )
        outside = outside[: MAX_CONTROLS - len(found)]
        # The prompt shows only #N, role and name; controls that share a name keep the screen's top-to-bottom order.
        # The page and the browser are ordered apart, so a page's Back stays before the toolbar's.
        for group in (found, outside):
            slots: dict[str, list[int]] = {}
            for index, control in enumerate(group):
                slots.setdefault(control["name"], []).append(index)
            for indices in slots.values():
                ordered = sorted(
                    (group[i] for i in indices),
                    key=lambda c: (c["rect"][1], c["rect"][0]),
                )
                for i, control in zip(indices, ordered):
                    group[i] = control
        return found + outside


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


def contains(ancestor: AXUIElementRef, element: AXUIElementRef) -> bool:
    for _ in range(MAX_DEPTH):
        element = attribute(element, "AXParent")
        if element is None or element == ancestor:
            return element is not None
    return False


def is_empty_layer(element: AXUIElementRef, control: AXUIElementRef) -> bool:
    """Chrome answers a hit on any of its tabs with an empty group that spans the tab strip. In a web page the same group
    can be the backdrop of a dialog, which does cover, and so does one in a sheet or in another window.
    """
    error, actions = AX.AXUIElementCopyActionNames(element, None)
    if (
        error
        or actions
        or attribute(element, "AXRole") != "AXGroup"
        or attribute(element, "AXChildren")
        or label(element)
    ):
        return False
    for _ in range(MAX_DEPTH):
        element = attribute(element, "AXParent")
        if element is None:
            return False
        role = attribute(element, "AXRole")
        if role in ("AXWebArea", "AXSheet"):
            return False
        if role == "AXWindow":
            return contains(element, control)
    return False


def press_control(control: Control, x: float, y: float, double: bool) -> bool:
    """Only post a mouse click when the control does not provide a press action."""
    element = control["element"]
    chain = []
    actual = hit(x, y)
    for _ in range(6):
        if actual is None or actual == element:
            break
        chain.append(actual)
        actual = attribute(actual, "AXParent")
    direct = actual is not None and actual == element
    # Note (Jiaxin Deng): a styled web radio or checkbox hides its input behind the label it draws, so the point hits that
    # label. It counts only when the hit, below the control's own small parent, carries the control's name.
    parent = attribute(element, "AXParent")
    labelled = (
        not direct
        and control["role"] in ("radio", "checkbox")
        and parent is not None
        and parent in chain
        and attribute(parent, "AXRole") not in CONTAINERS
        and any(label(item) == control["name"] for item in chain[: chain.index(parent)])
    )
    if label(element) != control["name"] or not attribute(element, "AXEnabled"):
        raise ControlMoved("Control changed; look again")
    # Note (Jiaxin Deng): an app can answer a hit test with the group or toolbar around the control instead of the control.
    # That container does not cover it; a popup or another control at the point is not an ancestor.
    # The page or window itself at the point means that the control has moved away.
    around = (
        bool(chain)
        and attribute(chain[0], "AXRole") not in CONTAINERS
        and contains(chain[0], element)
    )
    if not (
        direct or labelled or around or (chain and is_empty_layer(chain[0], element))
    ):
        cover = (
            f"{attribute(chain[0], 'AXRole')} {label(chain[0])!r}"
            if chain
            else "nothing readable"
        )
        raise ControlMoved(f"Control is covered by {cover}; look again")
    error, actions = AX.AXUIElementCopyActionNames(element, None)
    if labelled and (double or error or "AXPress" not in (actions or ())):
        # A mouse click at the point would land on the label's element, not on the control that was checked.
        raise PlaywrightError(
            "Control is covered by its label and has no press action; look again"
        )
    if (
        double
        or error == AX.kAXErrorNotImplemented
        or (not error and "AXPress" not in (actions or ()))
    ):
        return False
    if not error:
        error = AX.AXUIElementPerformAction(element, "AXPress")
        if error == AX.kAXErrorCannotComplete:
            raise Unanswered("The app did not answer AXPress; look again before acting")
    if error:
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
    if error == AX.kAXErrorCannotComplete:
        raise Unanswered("The app did not answer the text insertion; not repeating it")
    raise PlaywrightError(f"Text insertion failed ({error}); not repeating it")


def selection(element: AXUIElementRef) -> tuple[int, int] | None:
    value = attribute(element, "AXSelectedTextRange")
    if value is None:
        return None
    valid, span = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
    return (span[0], span[1]) if valid else None


async def wait_for_insert(
    element: AXUIElementRef, before: tuple[int | None, tuple[int, int] | None]
) -> None:
    """An app can answer that it inserted the text and drop it."""
    if before == (None, None):
        return
    for _ in range(40):
        if text_state(element) != before:
            return
        await asyncio.sleep(0.025)
    # A slow app may still enter it.
    raise Unanswered("The app accepted the text but did not enter it within 1 s")


def text_state(
    element: AXUIElementRef,
) -> tuple[int | None, tuple[int, int] | None]:
    return attribute(element, "AXNumberOfCharacters"), selection(element)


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
