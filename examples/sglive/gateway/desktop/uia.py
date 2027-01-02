"""The foreground window's controls, read through Windows UI Automation: what Skydive and Freefall do with the AX tree."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor

import comtypes
import comtypes.client
from gateway.executor.actions import (
    DELETE,
    LEAVES,
    PLAN,
    contextual_risk,
    is_checkout,
    one_word,
)

comtypes.client.GetModule("UIAutomationCore.dll")
from comtypes.gen import UIAutomationClient as UIA  # noqa: E402

MAX_ELEMENTS = 60
MAX_NAME = 40
MAX_HIT_DEPTH = 12
MAX_HIT_NAME = 100
MAX_URL_DEPTH = 32
MAX_NEARBY_SIBLINGS = 24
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
CHECKOUT_BUTTON_TYPES = frozenset(
    {
        UIA.UIA_ButtonControlTypeId,
        UIA.UIA_SplitButtonControlTypeId,
    }
)
LINE_CONTROL_TYPES = frozenset(
    {
        UIA.UIA_EditControlTypeId,
        UIA.UIA_ComboBoxControlTypeId,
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


def _is_password(element) -> bool:
    try:
        return (
            element.GetCurrentPropertyValueEx(UIA.UIA_IsPasswordPropertyId, True)
            is True
        )
    except Exception:
        return False


def _is_offscreen(element) -> bool:
    try:
        return (
            element.GetCurrentPropertyValueEx(UIA.UIA_IsOffscreenPropertyId, True)
            is True
        )
    except Exception:
        return False


def _element_value(element) -> str:
    try:
        value = element.GetCurrentPropertyValueEx(UIA.UIA_ValueValuePropertyId, True)
        return value if isinstance(value, str) else ""
    except Exception:
        return ""


def _page_urls(element, walker) -> tuple[str, ...]:
    """Read URLs from enclosing browser Document elements (including nested frames)."""
    urls: list[str] = []
    current = element
    for _ in range(MAX_URL_DEPTH):
        if not current:
            break
        try:
            control_type = current.CurrentControlType
        except Exception:
            break
        if control_type == UIA.UIA_DocumentControlTypeId:
            url = _element_value(current).strip()
            if url:
                urls.append(url)
            else:
                pass
        elif control_type == UIA.UIA_WindowControlTypeId:
            break
        else:
            pass
        try:
            current = walker.GetParentElement(current)
        except Exception:
            break
    return tuple(urls)


def _enclosing_window_name(element, walker) -> str:
    current = element
    for _ in range(MAX_URL_DEPTH):
        if not current:
            break
        try:
            if current.CurrentControlType == UIA.UIA_WindowControlTypeId:
                return _normalized_name(current)
            current = walker.GetParentElement(current)
        except Exception:
            break
    return ""


def _nearby_text(control, walker) -> str:
    """Visible sibling text and window title around a button for contextual risk checks."""
    texts: list[str] = []
    get_first = getattr(walker, "GetFirstChildElement", None)
    get_next = getattr(walker, "GetNextSiblingElement", None)
    if get_first is not None and get_next is not None:
        try:
            parent = walker.GetParentElement(control)
            child = get_first(parent) if parent else None
        except Exception:
            child = None
        seen = 0
        while child and seen < MAX_NEARBY_SIBLINGS:
            seen += 1
            try:
                if not _is_offscreen(child) and not _is_password(child):
                    text = _normalized_name(child)
                    child_type = child.CurrentControlType
                    if not text and child_type == UIA.UIA_TextControlTypeId:
                        text = " ".join(_element_value(child).split())[:MAX_HIT_NAME]
                    if text:
                        texts.append(text)
                    elif child_type == UIA.UIA_GroupControlTypeId:
                        # Browsers wrap paragraph text (<p>) in an unnamed Group containing Text nodes.
                        nested = get_first(child)
                        nested_seen = 0
                        while nested and nested_seen < 4:
                            nested_seen += 1
                            if (
                                nested.CurrentControlType == UIA.UIA_TextControlTypeId
                                and not _is_offscreen(nested)
                                and not _is_password(nested)
                            ):
                                nested_text = _normalized_name(nested) or (
                                    " ".join(_element_value(nested).split())[
                                        :MAX_HIT_NAME
                                    ]
                                )
                                if nested_text:
                                    texts.append(nested_text)
                                else:
                                    pass
                            else:
                                pass
                            nested = get_next(nested)
                    else:
                        pass
                else:
                    pass
                child = get_next(child)
            except Exception:
                break
    else:
        pass
    window_name = _enclosing_window_name(control, walker)
    if window_name:
        texts.append(window_name)
    else:
        pass
    return "\n".join(texts)


def _is_checkout_url(url: str) -> bool:
    try:
        return is_checkout(url)
    except ValueError:
        return False


def _control_risk(control, labels: tuple[str, ...], walker) -> tuple[bool, bool]:
    """Return (checkout, has_contextual_risk) for a Windows UIA button control."""
    has_contextual_risk = False
    nearby: str | None = None
    for text in labels:
        word = one_word(text)
        if PLAN.match(word) or DELETE.match(word):
            if nearby is None:
                nearby = _nearby_text(control, walker)
            else:
                pass
            if contextual_risk(word, nearby):
                has_contextual_risk = True
                break
            else:
                pass
        else:
            pass
    checkout = not any(LEAVES.search(text) for text in labels) and any(
        _is_checkout_url(url) for url in _page_urls(control, walker)
    )
    return checkout, has_contextual_risk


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
    pressed: tuple[tuple[int, ...], str, bool, object, int] | None = None
    fallback: tuple[tuple[int, ...], str, bool, object, bool] | None = None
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
            pressed = (
                current_id,
                _normalized_name(current),
                _is_disabled(current),
                current,
                control_type,
            )
            break
        if fallback is None and control_type in TOGGLE_CONTROL_TYPES:
            fallback = (
                current_id,
                _normalized_name(current),
                _is_disabled(current),
                current,
                False,
            )
        elif (
            fallback is None
            and control_type in CUSTOM_INVOKABLE_TYPES
            and _supports_invoke(current)
        ):
            # Unnamed wrapper groups in Chromium/Electron expose InvokePattern for delegated clicks;
            # only treat a custom invokable element as a clickable control when it carries its own name.
            invokable_name = _normalized_name(current)
            if invokable_name:
                fallback = (
                    current_id,
                    invokable_name,
                    _is_disabled(current),
                    current,
                    True,
                )
        current = walker.GetParentElement(current)
    if pressed is not None:
        (
            control_id,
            control_name,
            control_disabled,
            control_element,
            control_type,
        ) = pressed
        labels = tuple(
            dict.fromkeys(text for text in (leaf_content, control_name) if text)
        )
        result: dict[str, object] = {
            "runtime_id": control_id or leaf_id,
            "chain": tuple(dict.fromkeys(chain)),
            "labels": labels,
            "disabled": control_disabled or leaf_disabled,
            "is_page": False,
        }
        if control_type in CHECKOUT_BUTTON_TYPES:
            checkout, has_contextual_risk = _control_risk(
                control_element, labels, walker
            )
            if checkout:
                result["checkout"] = True
            if has_contextual_risk:
                result["contextual_risk"] = True
        else:
            pass
        return result
    if fallback is not None:
        (
            control_id,
            control_name,
            control_disabled,
            control_element,
            is_button,
        ) = fallback
        labels = tuple(
            dict.fromkeys(text for text in (leaf_content, control_name) if text)
        )
        result = {
            "runtime_id": control_id or leaf_id,
            "chain": tuple(dict.fromkeys(chain)),
            "labels": labels,
            "disabled": control_disabled or leaf_disabled,
            "is_page": False,
        }
        if is_button:
            checkout, has_contextual_risk = _control_risk(
                control_element, labels, walker
            )
            if checkout:
                result["checkout"] = True
            if has_contextual_risk:
                result["contextual_risk"] = True
        else:
            pass
        return result
    if for_focus and leaf_type in CUSTOM_INVOKABLE_TYPES:
        focus_name = _normalized_name(element)
        if focus_name:
            result = {
                "runtime_id": leaf_id,
                "chain": tuple(dict.fromkeys(chain)),
                "labels": (focus_name,),
                "disabled": leaf_disabled,
                "is_page": False,
            }
            checkout, has_contextual_risk = _control_risk(
                element, (focus_name,), walker
            )
            if checkout:
                result["checkout"] = True
            if has_contextual_risk:
                result["contextual_risk"] = True
            return result
    result = {
        "runtime_id": leaf_id,
        "chain": tuple(dict.fromkeys(chain)),
        "labels": (),
        "disabled": False,
        "is_page": False,
    }
    if (
        for_focus
        and leaf_type in LINE_CONTROL_TYPES
        and any(_is_checkout_url(url) for url in _page_urls(element, walker))
    ):
        result["checkout_enter"] = True
    else:
        pass
    return result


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
