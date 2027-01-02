"""The foreground window's controls, read through Windows UI Automation: what Skydive and Freefall do with the AX tree."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import comtypes
import comtypes.client
from gateway.desktop.windows_background import (
    UiaActionResult,
    classify_com_hresult,
    focused_child_hwnd,
    read_window_bounds,
    root_window_handle,
)

comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

MAX_ELEMENTS = 60
MAX_NAME = 40
MAX_HIT_DEPTH = 12
MAX_HIT_NAME = 100
MAX_WINDOW_CANDIDATES = 250
PAGE_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_WindowControlTypeId,
        UIA.UIA_DocumentControlTypeId,
        UIA.UIA_PaneControlTypeId,
    }
)
PRESSED_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_ButtonControlTypeId,
        UIA.UIA_SplitButtonControlTypeId,
        UIA.UIA_HyperlinkControlTypeId,
        UIA.UIA_MenuItemControlTypeId,
    }
)
TOGGLE_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_CheckBoxControlTypeId,
        UIA.UIA_RadioButtonControlTypeId,
    }
)
# Custom containers that frameworks turn into buttons via InvokePattern (or Tab-focused custom controls).
CUSTOM_INVOKABLE_TYPES = frozenset(
    {
        UIA.UIA_CustomControlTypeId,
        UIA.UIA_GroupControlTypeId,
    }
)
# Child text or icon nodes whose own label can name an enclosing button or toggle.
BUTTON_CONTENT_TYPES = frozenset(
    {
        UIA.UIA_TextControlTypeId,
        UIA.UIA_ImageControlTypeId,
    }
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
    taskbar_request = automation.CreateCacheRequest()
    for prop in (
        UIA.UIA_NamePropertyId,
        UIA.UIA_ControlTypePropertyId,
        UIA.UIA_AutomationIdPropertyId,
        UIA.UIA_BoundingRectanglePropertyId,
    ):
        taskbar_request.AddProperty(prop)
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
        taskbar_request=taskbar_request,
        focus_request=focus_request,
        condition=condition,
        window_condition=automation.CreateAndCondition(
            automation.CreatePropertyCondition(UIA.UIA_IsOffscreenPropertyId, False),
            automation.CreatePropertyCondition(UIA.UIA_IsEnabledPropertyId, True),
        ),
    )


def _cached_bool(element, prop_id: int) -> bool | None:
    # Unsupported UIA properties return a truthy NotSupported sentinel when ignoreDefaultValue is True.
    value = element.GetCachedPropertyValueEx(prop_id, True)
    return value if isinstance(value, bool) else None


def _normalized_name(element) -> str:
    return " ".join((element.CurrentName or "").split())[:MAX_HIT_NAME]


def _element_runtime_id(element) -> tuple[int, ...]:
    try:
        return tuple(element.GetRuntimeId() or ())
    except Exception:
        return ()


def _is_disabled(element) -> bool:
    try:
        return element.CurrentIsEnabled is False or element.CurrentIsEnabled == 0
    except Exception:
        return False


def _supports_invoke(element) -> bool:
    try:
        return (
            element.GetCurrentPropertyValueEx(
                UIA.UIA_IsInvokePatternAvailablePropertyId, True
            )
            is True
        )
    except Exception:
        return False


def describe_hit(element, walker, *, for_focus: bool = False) -> dict | None:
    """Summarize a UIA hit element and its enclosing clickable control for confirmation checks."""
    if not element:
        return None
    leaf_type = element.CurrentControlType
    leaf_id = _element_runtime_id(element)
    if leaf_type in PAGE_CONTROL_TYPES:
        return {
            "runtime_id": leaf_id,
            "chain": (leaf_id,) if leaf_id else (),
            "labels": (),
            "disabled": False,
            "is_page": True,
        }
    leaf_content = (
        _normalized_name(element) if leaf_type in BUTTON_CONTENT_TYPES else ""
    )
    leaf_disabled = _is_disabled(element)
    chain: list[tuple[int, ...]] = []
    pressed: tuple[tuple[int, ...], str, bool] | None = None
    fallback: tuple[tuple[int, ...], str, bool] | None = None
    current = element
    for _ in range(MAX_HIT_DEPTH):
        if not current:
            break
        control_type = current.CurrentControlType
        if control_type in PAGE_CONTROL_TYPES:
            break
        current_id = _element_runtime_id(current)
        if current_id:
            chain.append(current_id)
        if control_type in PRESSED_CONTROL_TYPES:
            pressed = (current_id, _normalized_name(current), _is_disabled(current))
            break
        if fallback is None and control_type in TOGGLE_CONTROL_TYPES:
            fallback = (current_id, _normalized_name(current), _is_disabled(current))
        elif (
            fallback is None
            and control_type in CUSTOM_INVOKABLE_TYPES
            and _supports_invoke(current)
        ):
            # Unnamed wrapper groups in Chromium/Electron expose InvokePattern for delegated clicks;
            # only treat a custom invokable element as a clickable control when it carries its own name.
            invokable_name = _normalized_name(current)
            if invokable_name:
                fallback = (current_id, invokable_name, _is_disabled(current))
        current = walker.GetParentElement(current)
    if pressed is not None:
        control_id, control_name, control_disabled = pressed
        labels = tuple(
            dict.fromkeys(text for text in (leaf_content, control_name) if text)
        )
        return {
            "runtime_id": control_id or leaf_id,
            "chain": tuple(dict.fromkeys(chain)),
            "labels": labels,
            "disabled": control_disabled or leaf_disabled,
            "is_page": False,
        }
    if fallback is not None:
        control_id, control_name, control_disabled = fallback
        labels = tuple(
            dict.fromkeys(text for text in (leaf_content, control_name) if text)
        )
        return {
            "runtime_id": control_id or leaf_id,
            "chain": tuple(dict.fromkeys(chain)),
            "labels": labels,
            "disabled": control_disabled or leaf_disabled,
            "is_page": False,
        }
    if for_focus and leaf_type in CUSTOM_INVOKABLE_TYPES:
        focus_name = _normalized_name(element)
        if focus_name:
            return {
                "runtime_id": leaf_id,
                "chain": tuple(dict.fromkeys(chain)),
                "labels": (focus_name,),
                "disabled": leaf_disabled,
                "is_page": False,
            }
    return {
        "runtime_id": leaf_id,
        "chain": tuple(dict.fromkeys(chain)),
        "labels": (),
        "disabled": False,
        "is_page": False,
    }


def hit_point(x: int, y: int) -> dict | None:
    """Read the control at a screen pixel and its enclosing clickable ancestor. Runs on THREAD."""
    if not STATE:
        setup()
    automation = STATE["automation"]
    element = automation.ElementFromPoint(UIA.tagPOINT(int(x), int(y)))
    return describe_hit(element, automation.RawViewWalker)


def hit_focused() -> dict | None:
    """Read the focused control for keyboard activation checks. Runs on THREAD."""
    if not STATE:
        setup()
    automation = STATE["automation"]
    element = automation.GetFocusedElement()
    return describe_hit(element, automation.RawViewWalker, for_focus=True)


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
            control: dict[str, str | bool | tuple[int, int, int, int]] = {
                "role": role,
                "name": name,
                "state": state,
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
            }
            if role == "tab" and selected is False:
                control["inactive_tab"] = True
            else:
                pass
            elements.append(control)
        if len(elements) == MAX_ELEMENTS:
            break
    return elements


def taskbar_controls(window: int) -> list[dict]:
    """List app buttons exposed by the taskbar UI Automation provider."""
    if not STATE:
        setup()
    else:
        pass
    root = STATE["automation"].ElementFromHandle(window)
    found = root.FindAllBuildCache(
        UIA.TreeScope_Descendants, STATE["condition"], STATE["taskbar_request"]
    )
    controls = []
    for index in range(found.Length):
        button = found.GetElement(index)
        automation_id = button.CachedAutomationId or ""
        if (
            not automation_id.startswith("Appid:")
            or ROLES[button.CachedControlType] != "button"
        ):
            continue
        else:
            pass
        name = " ".join((button.CachedName or "").split())
        rect = button.CachedBoundingRectangle
        runtime_id = tuple(button.GetRuntimeId() or ())
        if name and runtime_id and rect.left < rect.right and rect.top < rect.bottom:
            controls.append(
                {
                    "role": "button",
                    "name": f"Taskbar: {name}",
                    "rect": (rect.left, rect.top, rect.right, rect.bottom),
                    "taskbar_id": automation_id,
                    "taskbar_runtime_id": runtime_id,
                }
            )
        else:
            pass
    return controls


def taskbar_button_matches(
    point: tuple[int, int], automation_id: str, runtime_id: tuple[int, ...]
) -> bool:
    """Check the current UI Automation element at a listed button's center."""
    automation = STATE["automation"]
    hit = automation.ElementFromPoint(UIA.tagPOINT(*point))
    while hit:
        if tuple(hit.GetRuntimeId() or ()) == runtime_id:
            return (
                hit.CurrentAutomationId == automation_id
                and hit.CurrentIsEnabled
                and not hit.CurrentIsOffscreen
            )
        else:
            hit = automation.RawViewWalker.GetParentElement(hit)
    return False


def classify_com_error(
    error: comtypes.COMError, *, after_invoke: bool = False
) -> Literal["unsupported", "disabled", "unavailable", "unanswered"]:
    """Classify UIA COM errors accurately per UIAutomationCoreApi.h."""
    return classify_com_hresult(error.hresult, after_invoke=after_invoke)


def window_at_point(
    window_handles: tuple[int, ...], screen_x: int, screen_y: int
) -> int | None:
    """Return the frontmost window in window_handles whose bounds contain (screen_x, screen_y)."""
    for handle in window_handles:
        bounds = read_window_bounds(handle)
        if (
            bounds is not None
            and bounds[0] <= screen_x <= bounds[2]
            and bounds[1] <= screen_y <= bounds[3]
        ):
            return handle
        else:
            pass
    return None


def read_windows(window_handles: tuple[int, ...]) -> list[dict]:
    """Read controls across a front-to-back pinned window group, hiding controls covered by higher dialogs or menus."""
    if not STATE:
        setup()
    else:
        pass
    higher_bounds: list[tuple[int, int, int, int]] = []
    controls: list[dict] = []
    for handle in window_handles:
        try:
            window_controls = read(handle)
        except (comtypes.COMError, OSError):
            window_controls = []
        for control in window_controls:
            left, top, right, bottom = control["rect"]
            center_x = (left + right) // 2
            center_y = (top + bottom) // 2
            covered = any(
                box[0] <= center_x <= box[2] and box[1] <= center_y <= box[3]
                for box in higher_bounds
            )
            if not covered:
                controls.append(control)
                if len(controls) >= MAX_ELEMENTS:
                    return controls
                else:
                    pass
            else:
                pass
        bounds = read_window_bounds(handle)
        if bounds is not None:
            higher_bounds.append(bounds)
        else:
            pass
    return controls


def element_root_handle(element: UIA.IUIAutomationElement) -> int:
    """Walk up UIA ancestors to find the native top-level HWND owning element."""
    walker = STATE["automation"].RawViewWalker
    current = element
    for _ in range(MAX_HIT_DEPTH * 2):
        if not current:
            return 0
        else:
            pass
        try:
            handle = int(current.CurrentNativeWindowHandle or 0)
        except comtypes.COMError:
            return 0
        if handle:
            return root_window_handle(handle)
        else:
            try:
                current = walker.GetParentElement(current)
            except comtypes.COMError:
                return 0
    return 0


def find_window_element_at(
    window_handle: int,
    screen_x: int,
    screen_y: int,
    *,
    expected_name: str = "",
    control_types: frozenset[int] | None = None,
) -> UIA.IUIAutomationElement | None:
    """Locate the tightest enabled control inside window_handle containing (screen_x, screen_y)."""
    if not STATE:
        setup()
    else:
        pass
    try:
        root = STATE["automation"].ElementFromHandle(window_handle)
        if not root:
            return None
        else:
            condition = (
                STATE["window_condition"]
                if control_types is not None
                else STATE["condition"]
            )
            found = root.FindAllBuildCache(
                UIA.TreeScope_Descendants, condition, STATE["request"]
            )
    except comtypes.COMError:
        return None
    normalized_expected = " ".join(expected_name.split()).casefold()
    best_element = None
    best_rank: tuple[int, int] | None = None
    limit = min(found.Length, MAX_WINDOW_CANDIDATES)
    for index in range(limit):
        candidate = found.GetElement(index)
        if (
            control_types is not None
            and candidate.CachedControlType not in control_types
        ):
            continue
        else:
            pass
        rect = candidate.CachedBoundingRectangle
        if not (
            rect.left <= screen_x <= rect.right and rect.top <= screen_y <= rect.bottom
        ):
            continue
        else:
            area = max(1, (rect.right - rect.left) * (rect.bottom - rect.top))
            label = " ".join((candidate.CachedName or "").split()).casefold()
            name_mismatch = (
                0 if normalized_expected and label == normalized_expected else 1
            )
            rank = (name_mismatch, area)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_element = candidate
        else:
            pass
    return best_element


def find_element_in_windows(
    window_handles: tuple[int, ...],
    screen_x: int,
    screen_y: int,
    *,
    expected_name: str = "",
    control_types: frozenset[int] | None = None,
) -> UIA.IUIAutomationElement | None:
    """Resolve the target element inside the frontmost window of window_handles covering (screen_x, screen_y)."""
    top_handle = window_at_point(window_handles, screen_x, screen_y)
    if top_handle is None:
        return None
    else:
        return find_window_element_at(
            top_handle,
            screen_x,
            screen_y,
            expected_name=expected_name,
            control_types=control_types,
        )


def hit_windows_point(
    window_handles: tuple[int, ...], x: int, y: int
) -> dict[str, object] | None:
    """Read the control at (x, y) in the frontmost window of a pinned group. Runs on THREAD."""
    element = find_element_in_windows(window_handles, x, y)
    if element is None:
        return None
    else:
        return describe_hit(element, STATE["automation"].RawViewWalker)


def focused_element_in_windows(
    window_handles: tuple[int, ...], *, is_behind: bool
) -> UIA.IUIAutomationElement | None:
    """Find the focused control without reading focus from another app when behind."""
    if not STATE:
        setup()
    else:
        pass
    automation = STATE["automation"]
    if not is_behind:
        try:
            return automation.GetFocusedElement()
        except comtypes.COMError:
            return None
    else:
        pass
    if not window_handles:
        return None
    else:
        handle_set = set(window_handles)
    try:
        global_focus = automation.GetFocusedElement()
    except comtypes.COMError:
        global_focus = None
    if global_focus and element_root_handle(global_focus) in handle_set:
        return global_focus
    else:
        pass
    focus_condition = automation.CreatePropertyCondition(
        UIA.UIA_HasKeyboardFocusPropertyId, True
    )
    for handle in window_handles:
        child = focused_child_hwnd(handle)
        if child is not None:
            try:
                child_element = automation.ElementFromHandle(child)
            except comtypes.COMError:
                child_element = None
            if child_element:
                return child_element
            else:
                pass
        else:
            pass
        try:
            root = automation.ElementFromHandle(handle)
            focused_child = (
                root.FindFirst(UIA.TreeScope_Descendants, focus_condition)
                if root
                else None
            )
        except comtypes.COMError:
            focused_child = None
        if focused_child:
            return focused_child
        else:
            pass
    return None


def focused_label_in_windows(window_handles: tuple[int, ...]) -> str:
    """Read the focused control label strictly inside window_handles. Runs on THREAD."""
    element = focused_element_in_windows(window_handles, is_behind=True)
    if not element:
        return ""
    else:
        try:
            return " ".join((element.CurrentName or "").split())
        except comtypes.COMError:
            return ""


def hit_focused_in_windows(
    window_handles: tuple[int, ...],
) -> dict[str, object] | None:
    """Describe the focused control strictly inside window_handles for safety checks. Runs on THREAD."""
    element = focused_element_in_windows(window_handles, is_behind=True)
    if not element:
        return None
    else:
        return describe_hit(element, STATE["automation"].RawViewWalker, for_focus=True)


def element_center(element: UIA.IUIAutomationElement) -> tuple[int, int] | None:
    try:
        rect = element.CurrentBoundingRectangle
    except comtypes.COMError:
        return None
    if rect.right > rect.left and rect.bottom > rect.top:
        return (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
    else:
        return None


def resolve_clickable_element(
    element: UIA.IUIAutomationElement, walker
) -> UIA.IUIAutomationElement:
    """Walk up from a child text or icon node to the nearest clickable UIA control."""
    current = element
    for _ in range(MAX_HIT_DEPTH):
        if not current:
            break
        else:
            pass
        try:
            control_type = current.CurrentControlType
        except comtypes.COMError:
            break
        if control_type in PAGE_CONTROL_TYPES:
            break
        elif control_type in ROLES or _supports_invoke(current):
            return current
        else:
            try:
                current = walker.GetParentElement(current)
            except comtypes.COMError:
                break
    return element


def read_element_target_metadata(
    element: UIA.IUIAutomationElement,
) -> dict[str, object]:
    """Read editability and password metadata for a live UIA element."""

    def read_bool(prop_id: int) -> bool | None:
        value = element.GetCurrentPropertyValueEx(prop_id, True)
        return value if isinstance(value, bool) else None

    return {
        "control_type": element.CurrentControlType,
        "enabled": read_bool(UIA.UIA_IsEnabledPropertyId),
        "password": read_bool(UIA.UIA_IsPasswordPropertyId) is True,
        "has_value": read_bool(UIA.UIA_IsValuePatternAvailablePropertyId) is True,
        "read_only": read_bool(UIA.UIA_ValueIsReadOnlyPropertyId),
        "has_text_edit": read_bool(UIA.UIA_IsTextEditPatternAvailablePropertyId)
        is True,
    }


def execute_click_at(
    window_handles: tuple[int, ...],
    screen_x: int,
    screen_y: int,
    *,
    expected_name: str = "",
    is_behind: bool = True,
) -> UiaActionResult:
    """Execute a UIA click pattern without re-pressing after a successful invocation."""
    if not STATE:
        setup()
    else:
        pass
    automation = STATE["automation"]
    if is_behind:
        element = find_element_in_windows(
            window_handles, screen_x, screen_y, expected_name=expected_name
        )
    else:
        try:
            hit = automation.ElementFromPoint(UIA.tagPOINT(int(screen_x), int(screen_y)))
        except comtypes.COMError:
            hit = None
        element = (
            resolve_clickable_element(hit, automation.RawViewWalker) if hit else None
        )
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="No clickable UIA control at target point",
        )
    else:
        point = element_center(element) or (screen_x, screen_y)
    if _is_disabled(element):
        return UiaActionResult(
            status="disabled",
            pattern="",
            detail="Target UIA control is disabled",
            desktop_point=point,
        )
    else:
        pass
    try:
        control_type = element.CurrentControlType
    except comtypes.COMError as error:
        status = classify_com_error(error, after_invoke=False)
        return UiaActionResult(
            status=status,
            pattern="",
            detail=f"Target UIA control could not be read (COM error {error.hresult})",
            desktop_point=point,
        )
    pattern_name = ""
    try:
        if control_type == UIA.UIA_CheckBoxControlTypeId:
            raw = element.GetCurrentPattern(UIA.UIA_TogglePatternId)
            if raw:
                pattern_name = "toggle"
                raw.QueryInterface(UIA.IUIAutomationTogglePattern).Toggle()
            else:
                pass
        elif control_type in (
            UIA.UIA_RadioButtonControlTypeId,
            UIA.UIA_TabItemControlTypeId,
            UIA.UIA_ListItemControlTypeId,
            UIA.UIA_TreeItemControlTypeId,
        ):
            raw = element.GetCurrentPattern(UIA.UIA_SelectionItemPatternId)
            if raw:
                pattern_name = "selection_item"
                raw.QueryInterface(UIA.IUIAutomationSelectionItemPattern).Select()
            else:
                pass
        elif control_type == UIA.UIA_ComboBoxControlTypeId:
            raw = element.GetCurrentPattern(UIA.UIA_ExpandCollapsePatternId)
            if raw:
                pattern_name = "expand_collapse"
                expand_pattern = raw.QueryInterface(
                    UIA.IUIAutomationExpandCollapsePattern
                )
                if (
                    expand_pattern.CurrentExpandCollapseState
                    == UIA.ExpandCollapseState_Expanded
                ):
                    expand_pattern.Collapse()
                else:
                    expand_pattern.Expand()
            else:
                pass
        else:
            pass
        if not pattern_name:
            raw = element.GetCurrentPattern(UIA.UIA_InvokePatternId)
            if raw:
                pattern_name = "invoke"
                raw.QueryInterface(UIA.IUIAutomationInvokePattern).Invoke()
            else:
                return UiaActionResult(
                    status="unsupported",
                    pattern="",
                    detail="Control exposes no supported UIA click pattern",
                    desktop_point=point,
                )
        else:
            pass
    except comtypes.COMError as error:
        status = classify_com_error(error, after_invoke=bool(pattern_name))
        return UiaActionResult(
            status=status,
            pattern=pattern_name,
            detail=f"UIA {pattern_name or 'click'} failed with COM error {error.hresult}",
            desktop_point=point,
        )
    return UiaActionResult(
        status="confirmed",
        pattern=pattern_name,
        detail=f"UIA {pattern_name} succeeded",
        desktop_point=point,
    )


def execute_type_in_windows(
    window_handles: tuple[int, ...],
    text: str,
    *,
    append: bool = False,
    is_behind: bool = True,
) -> UiaActionResult:
    """Set or append text on the focused editable UIA control without falling back to unrelated fields."""
    element = focused_element_in_windows(window_handles, is_behind=is_behind)
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="No focused editable UIA field found in the task window",
        )
    else:
        point = element_center(element)
    try:
        metadata = read_element_target_metadata(element)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error, after_invoke=False),
            pattern="value",
            detail=f"Could not inspect focused UIA field (COM error {error.hresult})",
            desktop_point=point,
        )
    if metadata["password"]:
        return UiaActionResult(
            status="password",
            pattern="value",
            detail="Secure input is active; take over manually",
            desktop_point=point,
        )
    elif metadata["enabled"] is False:
        return UiaActionResult(
            status="disabled",
            pattern="value",
            detail="Focused UIA field is disabled",
            desktop_point=point,
        )
    elif not accepts_text(metadata):
        return UiaActionResult(
            status="unsupported",
            pattern="value",
            detail="Focused UIA control is not an editable text field",
            desktop_point=point,
        )
    else:
        pass
    try:
        raw = element.GetCurrentPattern(UIA.UIA_ValuePatternId)
        if not raw:
            return UiaActionResult(
                status="unsupported",
                pattern="",
                detail="Focused UIA field does not expose ValuePattern",
                desktop_point=point,
            )
        else:
            value_pattern = raw.QueryInterface(UIA.IUIAutomationValuePattern)
            new_value = (
                f"{value_pattern.CurrentValue or ''}{text}" if append else text
            )
            value_pattern.SetValue(new_value)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error, after_invoke=True),
            pattern="value",
            detail=f"UIA ValuePattern.SetValue failed with COM error {error.hresult}",
            desktop_point=point,
        )
    return UiaActionResult(
        status="confirmed",
        pattern="value",
        detail="UIA ValuePattern.SetValue succeeded",
        desktop_point=point,
    )


def execute_scroll_at(
    window_handles: tuple[int, ...],
    screen_x: int,
    screen_y: int,
    delta_pixels: float,
    *,
    is_behind: bool = True,
) -> UiaActionResult:
    """Execute UIA ScrollPattern on the nearest scrollable control containing (screen_x, screen_y)."""
    if not STATE:
        setup()
    else:
        pass
    scrollable_types = frozenset(
        {
            UIA.UIA_ListControlTypeId,
            UIA.UIA_TreeControlTypeId,
            UIA.UIA_DocumentControlTypeId,
            UIA.UIA_PaneControlTypeId,
            UIA.UIA_EditControlTypeId,
            UIA.UIA_DataGridControlTypeId,
        }
    )
    if is_behind:
        element = find_element_in_windows(
            window_handles,
            screen_x,
            screen_y,
            control_types=scrollable_types,
        )
    else:
        try:
            element = STATE["automation"].ElementFromPoint(
                UIA.tagPOINT(int(screen_x), int(screen_y))
            )
        except comtypes.COMError:
            element = None
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="No scrollable UIA control at target point",
        )
    else:
        point = (screen_x, screen_y)
    walker = STATE["automation"].ControlViewWalker
    scroll_pattern = None
    current = element
    for _ in range(MAX_HIT_DEPTH):
        try:
            raw = current.GetCurrentPattern(UIA.UIA_ScrollPatternId)
            if raw:
                scroll_pattern = raw.QueryInterface(UIA.IUIAutomationScrollPattern)
                break
            else:
                pass
            current = walker.GetParentElement(current)
            if not current:
                break
            else:
                pass
        except comtypes.COMError:
            break
    if scroll_pattern is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="Control does not expose ScrollPattern",
            desktop_point=point,
        )
    else:
        pass
    try:
        scrollable = getattr(scroll_pattern, "CurrentVerticallyScrollable", True)
        if scrollable is False:
            return UiaActionResult(
                status="unsupported",
                pattern="scroll",
                detail="Control is not vertically scrollable via UIA",
                desktop_point=point,
            )
        else:
            direction = (
                UIA.ScrollAmount_LargeIncrement
                if delta_pixels >= 0
                else UIA.ScrollAmount_LargeDecrement
            )
            scroll_pattern.Scroll(UIA.ScrollAmount_NoAmount, direction)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error, after_invoke=True),
            pattern="scroll",
            detail=f"UIA ScrollPattern failed with COM error {error.hresult}",
            desktop_point=point,
        )
    return UiaActionResult(
        status="confirmed",
        pattern="scroll",
        detail="UIA ScrollPattern succeeded",
        desktop_point=point,
    )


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
