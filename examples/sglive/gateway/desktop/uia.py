"""The foreground window's controls, read through Windows UI Automation: what Skydive and Freefall do with the AX tree."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes

import comtypes
import comtypes.client

comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

MAX_ELEMENTS = 60
MAX_NAME = 40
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
# COM objects stay on the thread that made them, so every read happens on this one thread.
THREAD = ThreadPoolExecutor(max_workers=1, initializer=comtypes.CoInitialize)
STATE: dict = {}
find_child_window = ctypes.windll.user32.FindWindowExW
find_child_window.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
]
find_child_window.restype = wintypes.HWND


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
    taskbar_request = request.Clone()
    taskbar_request.AddProperty(UIA.UIA_AutomationIdPropertyId)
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
        taskbar_request=taskbar_request,
        condition=condition,
    )


def focused() -> str:
    """The name of the control that has keyboard focus. Runs on THREAD."""
    if not STATE:
        setup()
    element = STATE["automation"].GetFocusedElement()
    return " ".join((element.CurrentName or "").split()) if element else ""


def read(
    window: int, taskbar: bool = False, *, taskbar_target: tuple[str, str] | None = None
) -> list[dict]:
    """Read named, enabled, on-screen controls and their states on the UI Automation thread."""
    if not STATE:
        setup()
    root = STATE["automation"].ElementFromHandle(window)
    request = STATE["taskbar_request"] if taskbar else STATE["request"]
    found = root.FindAllBuildCache(
        UIA.TreeScope_Descendants, STATE["condition"], request
    )
    elements = []
    legacy_taskbar = taskbar and find_child_window(window, None, "ReBarWindow32", None)
    for index in range(found.Length):
        element = found.GetElement(index)
        name = " ".join((element.CachedName or "").split())
        rect = element.CachedBoundingRectangle
        if name and rect.right > rect.left and rect.bottom > rect.top:
            taskbar_fields = {}
            if taskbar:
                automation_id = element.CachedAutomationId or ""
                if not automation_id.startswith("Appid:"):
                    if not legacy_taskbar:
                        continue
                    parent = STATE["automation"].RawViewWalker.GetParentElement(element)
                    if not parent or parent.CurrentClassName != "MSTaskListWClass":
                        continue
                taskbar_fields.update(taskbar_id=automation_id, taskbar_name=name)
                if taskbar_target is not None:
                    expected_id, expected_name = taskbar_target
                    if (
                        automation_id != expected_id
                        if expected_id
                        else name != expected_name
                    ):
                        continue
                    taskbar_fields["taskbar_runtime_id"] = element.GetRuntimeId()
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
                    "name": f"Taskbar: {name}" if taskbar else name[:MAX_NAME],
                    "state": state,
                    "rect": (rect.left, rect.top, rect.right, rect.bottom),
                    **taskbar_fields,
                }
            )
        if len(elements) == MAX_ELEMENTS:
            break
    return elements


def taskbar_point(window: int, automation_id: str, name: str) -> tuple[int, int] | None:
    """Resolve the current button and confirm the pixel still hits that button."""
    matches = read(window, taskbar=True, taskbar_target=(automation_id, name))
    if len(matches) != 1:
        return None
    (button,) = matches
    runtime_id = button["taskbar_runtime_id"]
    if not runtime_id:
        return None
    left, top, right, bottom = button["rect"]
    point = UIA.tagPOINT((left + right) // 2, (top + bottom) // 2)
    hit = STATE["automation"].ElementFromPoint(point)
    while hit:
        if hit.GetRuntimeId() == runtime_id:
            return point.x, point.y
        hit = STATE["automation"].RawViewWalker.GetParentElement(hit)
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
