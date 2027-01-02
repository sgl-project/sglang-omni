"""The foreground window's controls, read through Windows UI Automation: what Skydive and Freefall do with the AX tree."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Literal

import comtypes
import comtypes.client
from gateway.desktop.windows_background import (
    UIA_DISAPPEARED_HRESULTS,
    UiaActionResult,
    classify_com_hresult,
)

comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

MAX_ELEMENTS = 60
MAX_NAME = 40
MAX_HIT_DEPTH = 12
MAX_HIT_NAME = 100
READBACK_SETTLE_SECONDS = 0.05
MAX_SIBLING_TEXTS = 3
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


@dataclass(frozen=True, kw_only=True)
class ControlSnapshot:
    name: str
    value: str | None
    toggle_state: int | None
    is_selected: bool | None
    expand_state: int | None
    is_offscreen: bool | None
    sibling_texts: tuple[str, ...]


def classify_com_error(error: comtypes.COMError) -> Literal["unsupported", "unanswered"]:
    """Separate explicit unsupported COM errors from ambiguous timeout or disconnect failures."""
    return classify_com_hresult(error.hresult)


def read_sibling_texts(element: UIA.IUIAutomationElement) -> tuple[str, ...]:
    """Read up to MAX_SIBLING_TEXTS adjacent static text labels for readback verification."""
    walker = STATE["automation"].ControlViewWalker
    texts: list[str] = []
    for direction in ("next", "previous"):
        sibling = element
        while len(texts) < MAX_SIBLING_TEXTS:
            try:
                sibling = (
                    walker.GetNextSiblingElement(sibling)
                    if direction == "next"
                    else walker.GetPreviousSiblingElement(sibling)
                )
            except comtypes.COMError:
                break
            if not sibling:
                break
            else:
                pass
            try:
                if sibling.CurrentControlType == UIA.UIA_TextControlTypeId:
                    label = " ".join((sibling.CurrentName or "").split())[:MAX_HIT_NAME]
                    if label:
                        texts.append(label)
                    else:
                        pass
                else:
                    pass
            except comtypes.COMError:
                break
    return tuple(texts)


def read_control_text(element: UIA.IUIAutomationElement) -> str | None:
    """Read current text from ValuePattern or TextPattern when available."""
    try:
        raw_pattern = element.GetCurrentPattern(UIA.UIA_ValuePatternId)
        if raw_pattern:
            value_pattern = raw_pattern.QueryInterface(UIA.IUIAutomationValuePattern)
            return str(value_pattern.CurrentValue or "")
        else:
            pass
    except comtypes.COMError:
        pass
    try:
        raw_text = element.GetCurrentPattern(UIA.UIA_TextPatternId)
        if raw_text:
            text_pattern = raw_text.QueryInterface(UIA.IUIAutomationTextPattern)
            return str(text_pattern.DocumentRange.GetText(-1) or "")
        else:
            pass
    except comtypes.COMError:
        pass
    return None


def snapshot_control(element: UIA.IUIAutomationElement) -> ControlSnapshot | None:
    """Capture a lightweight property and neighbor snapshot before or after a UIA action."""
    try:
        name = " ".join((element.CurrentName or "").split())[:MAX_HIT_NAME]
        is_offscreen_raw = element.GetCurrentPropertyValueEx(
            UIA.UIA_IsOffscreenPropertyId, True
        )
        is_offscreen = is_offscreen_raw if isinstance(is_offscreen_raw, bool) else None
        toggle_raw = element.GetCurrentPropertyValueEx(
            UIA.UIA_ToggleToggleStatePropertyId, True
        )
        toggle_state = toggle_raw if isinstance(toggle_raw, int) else None
        selected_raw = element.GetCurrentPropertyValueEx(
            UIA.UIA_SelectionItemIsSelectedPropertyId, True
        )
        is_selected = selected_raw if isinstance(selected_raw, bool) else None
        expand_raw = element.GetCurrentPropertyValueEx(
            UIA.UIA_ExpandCollapseExpandCollapseStatePropertyId, True
        )
        expand_state = expand_raw if isinstance(expand_raw, int) else None
    except comtypes.COMError as error:
        if error.hresult in UIA_DISAPPEARED_HRESULTS:
            return None
        else:
            raise
    return ControlSnapshot(
        name=name,
        value=read_control_text(element),
        toggle_state=toggle_state,
        is_selected=is_selected,
        expand_state=expand_state,
        is_offscreen=is_offscreen,
        sibling_texts=read_sibling_texts(element),
    )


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
        if not (rect.left <= screen_x <= rect.right and rect.top <= screen_y <= rect.bottom):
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


def hit_window_point(window_handle: int, x: int, y: int) -> dict[str, object] | None:
    """Read the control at (x, y) inside a possibly occluded window. Runs on THREAD."""
    element = find_window_element_at(window_handle, x, y)
    if element is None:
        return None
    else:
        return describe_hit(element, STATE["automation"].RawViewWalker)


def element_center(element: UIA.IUIAutomationElement) -> tuple[int, int] | None:
    try:
        rect = element.CurrentBoundingRectangle
    except comtypes.COMError:
        return None
    if rect.right > rect.left and rect.bottom > rect.top:
        return (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
    else:
        return None


def execute_click_at(
    window_handle: int,
    screen_x: int,
    screen_y: int,
    *,
    expected_name: str = "",
) -> UiaActionResult:
    """Execute a Layer 1 UIA click pattern inside window_handle with post-action readback."""
    element = find_window_element_at(
        window_handle, screen_x, screen_y, expected_name=expected_name
    )
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="no UIA control at target point",
        )
    else:
        point = element_center(element) or (screen_x, screen_y)
    try:
        before = snapshot_control(element)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error),
            pattern="",
            detail=f"UIA readback failed before action: {error}",
            desktop_point=point,
        )
    if before is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="target UIA control is no longer available",
            desktop_point=point,
        )
    else:
        pass
    control_type = element.CurrentControlType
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
                if expand_pattern.CurrentExpandCollapseState == UIA.ExpandCollapseState_Expanded:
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
                    detail="control exposes no supported UIA click pattern",
                    desktop_point=point,
                )
        else:
            pass
    except comtypes.COMError as error:
        status = classify_com_error(error)
        return UiaActionResult(
            status=status,
            pattern=pattern_name,
            detail=f"UIA {pattern_name or 'action'} raised COM error {error.hresult}",
            desktop_point=point,
        )
    time.sleep(READBACK_SETTLE_SECONDS)
    try:
        after = snapshot_control(element)
    except comtypes.COMError:
        return UiaActionResult(
            status="unanswered",
            pattern=pattern_name,
            detail=f"UIA {pattern_name} ran but readback could not confirm state; inspect the next screenshot",
            desktop_point=point,
        )
    if after is None or after != before:
        return UiaActionResult(
            status="confirmed",
            pattern=pattern_name,
            detail=f"UIA {pattern_name} confirmed by control state change",
            desktop_point=point,
        )
    else:
        return UiaActionResult(
            status="unchanged",
            pattern=pattern_name,
            detail=f"UIA {pattern_name} returned without local control change; inspect the screenshot before retrying",
            desktop_point=point,
        )


def execute_set_value_at(
    window_handle: int,
    screen_x: int | None,
    screen_y: int | None,
    text: str,
) -> UiaActionResult:
    """Execute Layer 1 UIA ValuePattern.SetValue on an editable control inside window_handle."""
    if not STATE:
        setup()
    else:
        pass
    element = None
    if screen_x is not None and screen_y is not None:
        element = find_window_element_at(
            window_handle,
            screen_x,
            screen_y,
            control_types=TEXT_CONTROL_TYPES,
        )
    else:
        root = STATE["automation"].ElementFromHandle(window_handle)
        if root:
            for control_type in (
                UIA.UIA_EditControlTypeId,
                UIA.UIA_DocumentControlTypeId,
            ):
                condition = STATE["automation"].CreatePropertyCondition(
                    UIA.UIA_ControlTypePropertyId, control_type
                )
                element = root.FindFirst(UIA.TreeScope_Descendants, condition)
                if element:
                    break
                else:
                    pass
        else:
            pass
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="no editable UIA control found",
        )
    else:
        point = element_center(element)
    try:
        if element.GetCurrentPropertyValueEx(UIA.UIA_IsPasswordPropertyId, True) is True:
            return UiaActionResult(
                status="unanswered",
                pattern="value",
                detail="Secure input is active; take over manually",
                desktop_point=point,
            )
        elif (
            element.GetCurrentPropertyValueEx(UIA.UIA_ValueIsReadOnlyPropertyId, True)
            is True
        ):
            return UiaActionResult(
                status="unsupported",
                pattern="value",
                detail="control value is read-only",
                desktop_point=point,
            )
        else:
            raw = element.GetCurrentPattern(UIA.UIA_ValuePatternId)
            if not raw:
                return UiaActionResult(
                    status="unsupported",
                    pattern="",
                    detail="control does not expose ValuePattern",
                    desktop_point=point,
                )
            else:
                value_pattern = raw.QueryInterface(UIA.IUIAutomationValuePattern)
                value_pattern.SetValue(text)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error),
            pattern="value",
            detail=f"UIA ValuePattern.SetValue failed with COM error {error.hresult}",
            desktop_point=point,
        )
    time.sleep(READBACK_SETTLE_SECONDS)
    after_text = read_control_text(element)
    if after_text is not None and text in after_text:
        return UiaActionResult(
            status="confirmed",
            pattern="value",
            detail="UIA ValuePattern.SetValue confirmed by readback",
            desktop_point=point,
        )
    else:
        return UiaActionResult(
            status="unchanged",
            pattern="value",
            detail="UIA ValuePattern.SetValue returned without matching readback; inspect the screenshot",
            desktop_point=point,
        )


def execute_scroll_at(
    window_handle: int,
    screen_x: int,
    screen_y: int,
    delta_pixels: float,
) -> UiaActionResult:
    """Execute Layer 1 UIA ScrollPattern on the nearest scrollable control containing (screen_x, screen_y)."""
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
    element = find_window_element_at(
        window_handle,
        screen_x,
        screen_y,
        control_types=scrollable_types,
    )
    if element is None:
        return UiaActionResult(
            status="unsupported",
            pattern="",
            detail="no scrollable UIA control at target point",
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
            detail="control does not expose ScrollPattern",
            desktop_point=point,
        )
    else:
        pass
    try:
        before_percent = scroll_pattern.CurrentVerticalScrollPercent
        direction = (
            UIA.ScrollAmount_LargeIncrement
            if delta_pixels >= 0
            else UIA.ScrollAmount_LargeDecrement
        )
        scroll_pattern.Scroll(UIA.ScrollAmount_NoAmount, direction)
    except comtypes.COMError as error:
        return UiaActionResult(
            status=classify_com_error(error),
            pattern="scroll",
            detail=f"UIA ScrollPattern failed with COM error {error.hresult}",
            desktop_point=point,
        )
    time.sleep(READBACK_SETTLE_SECONDS)
    try:
        after_percent = scroll_pattern.CurrentVerticalScrollPercent
    except comtypes.COMError:
        return UiaActionResult(
            status="unanswered",
            pattern="scroll",
            detail="UIA scroll ran but position readback failed; inspect the screenshot",
            desktop_point=point,
        )
    if after_percent != before_percent:
        return UiaActionResult(
            status="confirmed",
            pattern="scroll",
            detail=f"UIA scroll moved {before_percent}->{after_percent}",
            desktop_point=point,
        )
    else:
        return UiaActionResult(
            status="unchanged",
            pattern="scroll",
            detail="UIA scroll returned without scroll position change; inspect the screenshot",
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
