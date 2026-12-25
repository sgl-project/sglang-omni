"""The foreground window's controls, read through Windows UI Automation: what Skydive and Freefall do with the AX tree."""

from __future__ import annotations

import ctypes
import re
from concurrent.futures import ThreadPoolExecutor

import comtypes
import comtypes.client

comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

MAX_ELEMENTS = 60
MAX_NAME = 40
TASKBAR_STATUS = re.compile(
    r"(?:\s*[-–]\s*\d+\s*(?:个\s*运行窗口|running windows?)"
    r"|\s*[，,(]?\s*(?:已固定|pinned)\)?)+\s*$",
    re.IGNORECASE,
)
ROLES = {
    UIA.UIA_ButtonControlTypeId: "button",
    UIA.UIA_MenuItemControlTypeId: "menu",
    UIA.UIA_EditControlTypeId: "field",
    UIA.UIA_DocumentControlTypeId: "text",
    UIA.UIA_TabItemControlTypeId: "tab",
    UIA.UIA_CheckBoxControlTypeId: "checkbox",
    UIA.UIA_ComboBoxControlTypeId: "dropdown",
    UIA.UIA_HyperlinkControlTypeId: "link",
    UIA.UIA_ListItemControlTypeId: "item",
    UIA.UIA_RadioButtonControlTypeId: "radio",
    UIA.UIA_SplitButtonControlTypeId: "button",
    UIA.UIA_TreeItemControlTypeId: "item",
}
TOGGLE_STATES = {
    UIA.ToggleState_Off: " [unchecked]",
    UIA.ToggleState_On: " [checked]",
    UIA.ToggleState_Indeterminate: " [mixed]",
}
# Controls that never accept typed text. Image (HTML <canvas>) and Text (Windows Calculator display) are excluded.
NON_EDITABLE_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_ButtonControlTypeId,
        UIA.UIA_SplitButtonControlTypeId,
        UIA.UIA_CheckBoxControlTypeId,
        UIA.UIA_RadioButtonControlTypeId,
        UIA.UIA_HyperlinkControlTypeId,
        UIA.UIA_MenuItemControlTypeId,
        UIA.UIA_MenuBarControlTypeId,
        UIA.UIA_MenuControlTypeId,
        UIA.UIA_TabItemControlTypeId,
        UIA.UIA_TabControlTypeId,
        UIA.UIA_ListControlTypeId,
        UIA.UIA_ListItemControlTypeId,
        UIA.UIA_TreeControlTypeId,
        UIA.UIA_TreeItemControlTypeId,
        UIA.UIA_ScrollBarControlTypeId,
        UIA.UIA_ToolBarControlTypeId,
        UIA.UIA_TitleBarControlTypeId,
        UIA.UIA_HeaderControlTypeId,
        UIA.UIA_HeaderItemControlTypeId,
        UIA.UIA_SliderControlTypeId,
    }
)
TEXT_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_EditControlTypeId,
        UIA.UIA_DocumentControlTypeId,
        UIA.UIA_ComboBoxControlTypeId,
    }
)
# COM objects stay on the thread that made them, so every read happens on this one thread.
THREAD = ThreadPoolExecutor(max_workers=1, initializer=comtypes.CoInitialize)
STATE: dict = {}


def setup() -> None:
    automation = comtypes.client.CreateObject(
        UIA.CUIAutomation, interface=UIA.IUIAutomation
    )
    request = automation.CreateCacheRequest()
    for prop in (
        UIA.UIA_NamePropertyId,
        UIA.UIA_ControlTypePropertyId,
        UIA.UIA_BoundingRectanglePropertyId,
        UIA.UIA_ToggleToggleStatePropertyId,
        UIA.UIA_SelectionItemIsSelectedPropertyId,
    ):
        request.AddProperty(prop)
    focus_request = automation.CreateCacheRequest()
    for prop in (
        UIA.UIA_ControlTypePropertyId,
        UIA.UIA_IsEnabledPropertyId,
        UIA.UIA_IsPasswordPropertyId,
        UIA.UIA_IsValuePatternAvailablePropertyId,
        UIA.UIA_ValueIsReadOnlyPropertyId,
        UIA.UIA_IsTextEditPatternAvailablePropertyId,
    ):
        focus_request.AddProperty(prop)
    condition = None
    for role in ROLES:
        one = automation.CreatePropertyCondition(UIA.UIA_ControlTypePropertyId, role)
        condition = (
            one if condition is None else automation.CreateOrCondition(condition, one)
        )
    for prop, value in (
        (UIA.UIA_IsOffscreenPropertyId, False),
        (UIA.UIA_IsEnabledPropertyId, True),
    ):
        condition = automation.CreateAndCondition(
            condition, automation.CreatePropertyCondition(prop, value)
        )
    STATE.update(
        automation=automation,
        request=request,
        focus_request=focus_request,
        condition=condition,
    )


def _cached_bool(element, prop_id: int) -> bool | None:
    # Unsupported UIA properties return a truthy NotSupported sentinel when ignoreDefaultValue is True.
    value = element.GetCachedPropertyValueEx(prop_id, True)
    return value if isinstance(value, bool) else None


def focused() -> str:
    """The name of the control that has keyboard focus. Runs on THREAD."""
    if not STATE:
        setup()
    element = STATE["automation"].GetFocusedElement()
    return " ".join((element.CurrentName or "").split()) if element else ""


def focused_target() -> dict | None:
    """Editability and identity metadata for the focused control. Runs on THREAD."""
    if not STATE:
        setup()
    try:
        element = STATE["automation"].GetFocusedElementBuildCache(
            STATE["focus_request"]
        )
    except Exception:
        element = STATE["automation"].GetFocusedElementBuildCache(
            STATE["focus_request"]
        )
    if not element:
        return None
    try:
        runtime_id = tuple(element.GetRuntimeId() or ())
    except Exception:
        runtime_id = ()
    return {
        "control_type": element.CachedControlType,
        "enabled": _cached_bool(element, UIA.UIA_IsEnabledPropertyId),
        "password": _cached_bool(element, UIA.UIA_IsPasswordPropertyId) is True,
        "has_value": (
            _cached_bool(element, UIA.UIA_IsValuePatternAvailablePropertyId) is True
        ),
        "read_only": _cached_bool(element, UIA.UIA_ValueIsReadOnlyPropertyId),
        "has_text_edit": (
            _cached_bool(element, UIA.UIA_IsTextEditPatternAvailablePropertyId) is True
        ),
        "runtime_id": runtime_id,
    }


def accepts_text(target: dict | None) -> bool:
    """Whether the focused UIA control accepts typed text."""
    if target is None or target.get("password") or target.get("enabled") is False:
        return False
    control_type = target.get("control_type")
    if control_type in NON_EDITABLE_CONTROL_TYPES:
        return False
    if control_type in TEXT_CONTROL_TYPES:
        # Chromium reports IsTextEditPatternAvailable=True even on readonly inputs and web Document bodies,
        # so ValuePattern.IsReadOnly=True is authoritative.
        return target.get("read_only") is not True
    return True


def read(window: int) -> list[dict]:
    """Named, enabled, on-screen controls with their state and screen rectangle. Runs on THREAD."""
    if not STATE:
        setup()
    root = STATE["automation"].ElementFromHandle(window)
    found = root.FindAllBuildCache(
        UIA.TreeScope_Descendants, STATE["condition"], STATE["request"]
    )
    elements = []
    for index in range(found.Length):
        element = found.GetElement(index)
        name = " ".join((element.CachedName or "").split())[:MAX_NAME]
        rect = element.CachedBoundingRectangle
        if name and rect.right > rect.left and rect.bottom > rect.top:
            role = ROLES[element.CachedControlType]
            # Note (Damon1934): UIA's default for an unsupported toggle would mark plain buttons as unchecked.
            selected = element.GetCachedPropertyValueEx(
                UIA.UIA_SelectionItemIsSelectedPropertyId, True
            )
            if role == "radio" and isinstance(selected, bool):
                state = " [checked]" if selected else " [unchecked]"
            else:
                toggle = element.GetCachedPropertyValueEx(
                    UIA.UIA_ToggleToggleStatePropertyId, True
                )
                state = TOGGLE_STATES.get(toggle, "") if isinstance(toggle, int) else ""
                state += " [selected]" if selected is True else ""
            elements.append(
                {
                    "role": role,
                    "name": name,
                    "state": state,
                    "rect": (rect.left, rect.top, rect.right, rect.bottom),
                }
            )
        if len(elements) == MAX_ELEMENTS:
            break
    return elements


def taskbar_point(window: int, names: set[str]) -> tuple[int, int] | None:
    """Return the point of the single named app button that is actually under it."""
    if not STATE:
        setup()
    else:
        pass
    automation = STATE["automation"]
    request = automation.CreateCacheRequest()
    for prop in (
        UIA.UIA_NamePropertyId,
        UIA.UIA_AutomationIdPropertyId,
        UIA.UIA_BoundingRectanglePropertyId,
    ):
        request.AddProperty(prop)
    condition = automation.CreateAndCondition(
        automation.CreateOrCondition(
            automation.CreatePropertyCondition(
                UIA.UIA_ControlTypePropertyId, UIA.UIA_ButtonControlTypeId
            ),
            automation.CreatePropertyCondition(
                UIA.UIA_ControlTypePropertyId, UIA.UIA_SplitButtonControlTypeId
            ),
        ),
        automation.CreateAndCondition(
            automation.CreatePropertyCondition(UIA.UIA_IsOffscreenPropertyId, False),
            automation.CreatePropertyCondition(UIA.UIA_IsEnabledPropertyId, True),
        ),
    )
    root = automation.ElementFromHandle(window)
    elements = root.FindAllBuildCache(UIA.TreeScope_Descendants, condition, request)
    matches = []
    for index in range(elements.Length):
        element = elements.GetElement(index)
        name = " ".join(
            (element.CachedName or "").replace("\u200b", "").casefold().split()
        )
        name = TASKBAR_STATUS.sub("", name)
        if (element.CachedAutomationId or "").startswith("Appid:") and name in names:
            matches.append(element)
        else:
            pass
    if len(matches) != 1:
        return None
    else:
        (button,) = matches
    rect = button.CachedBoundingRectangle
    if rect.left >= rect.right or rect.top >= rect.bottom:
        return None
    else:
        point = UIA.tagPOINT(
            (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
        )
    hit = automation.ElementFromPoint(point)
    while hit:
        if automation.CompareElements(hit, button):
            return point.x, point.y
        elif automation.CompareElements(hit, root):
            break
        else:
            hit = automation.RawViewWalker.GetParentElement(hit)
    return None


if __name__ == "__main__":
    import time

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    window = ctypes.windll.user32.GetForegroundWindow()
    for _ in range(3):
        started = time.perf_counter()
        elements = THREAD.submit(read, window).result()
        print(
            f"{(time.perf_counter() - started) * 1000:.0f} ms, {len(elements)} elements"
        )
    for number, element in enumerate(elements[:25], 1):
        print(f"#{number} {element['role']} {element['name']} {element['rect']}")
