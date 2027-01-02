"""Tests for opt-in Windows pinned-window capture and UIA-only background mode."""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import io
import sys
from ctypes import wintypes
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.desktop import windows_background as bg
from gateway.executor.checks import Unanswered
from PIL import Image
from playwright.async_api import Error as PlaywrightError

WINDOWS_DESKTOP_PATH = (
    Path(__file__).resolve().parents[1] / "gateway" / "desktop" / "windows.py"
)
UIA_PATH = Path(__file__).resolve().parents[1] / "gateway" / "desktop" / "uia.py"


class FakeComError(Exception):
    def __init__(self, hresult: int, text: str = "COM error") -> None:
        super().__init__(text)
        self.hresult = hresult


class FakeWindowsHandle:
    """Stand-in for Win32 user32/kernel32/gdi32 calls so tests also run on Linux CI."""

    def __init__(self) -> None:
        self.front = 100
        self.windows: dict[int, dict[str, object]] = {
            100: {
                "pid": 1000,
                "thread": 10,
                "owner": 0,
                "style": 0x00CF0000,
                "class_name": "Notepad",
                "title": "Notes",
                "rect": (100, 100, 700, 500),
                "visible": True,
                "iconic": False,
                "cloaked": False,
            },
            200: {
                "pid": 2000,
                "thread": 20,
                "owner": 0,
                "style": 0x00CF0000,
                "class_name": "Chrome_WidgetWin_1",
                "title": "User Browser",
                "rect": (0, 0, 1280, 720),
                "visible": True,
                "iconic": False,
                "cloaked": False,
            },
        }
        self.z_order: list[int] = [200, 100]
        self.focus_by_thread: dict[int, int] = {}
        self.child_roots: dict[int, int] = {}
        self.point_owner: dict[tuple[int, int], int] = {}

    def GetForegroundWindow(self) -> int:
        return self.front

    def IsWindow(self, handle: int) -> int:
        return 1 if handle in self.windows else 0

    def IsWindowVisible(self, handle: int) -> int:
        entry = self.windows.get(handle)
        return 1 if entry and entry.get("visible", True) else 0

    def IsIconic(self, handle: int) -> int:
        entry = self.windows.get(handle)
        return 1 if entry and entry.get("iconic", False) else 0

    def GetWindow(self, handle: int, cmd: int) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            return int(entry.get("owner", 0))

    def GetWindowLongW(self, handle: int, index: int) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            return int(entry.get("style", 0))

    def GetClassNameW(self, handle: int, buffer: ctypes.Array, size: int) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            name = str(entry.get("class_name", ""))[: max(0, size - 1)]
            buffer.value = name
            return len(name)

    def GetWindowTextLengthW(self, handle: int) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            return len(str(entry.get("title", "")))

    def GetWindowTextW(self, handle: int, buffer: ctypes.Array, size: int) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            title = str(entry.get("title", ""))[: max(0, size - 1)]
            buffer.value = title
            return len(title)

    def GetWindowRect(self, handle: int, rect_ptr) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            return 0
        else:
            left, top, right, bottom = entry["rect"]
            rect = rect_ptr._obj
            rect.left = left
            rect.top = top
            rect.right = right
            rect.bottom = bottom
            return 1

    def GetWindowThreadProcessId(self, handle: int, pid_ptr) -> int:
        entry = self.windows.get(handle)
        if entry is None:
            pid_ptr._obj.value = 0
            return 0
        else:
            pid_ptr._obj.value = int(entry["pid"])
            return int(entry.get("thread", 0))

    def GetAncestor(self, handle: int, flags: int) -> int:
        return self.child_roots.get(handle, handle)

    def EnumWindows(self, callback, lparam: int) -> int:
        for handle in self.z_order:
            if not callback(handle, lparam):
                break
            else:
                pass
        return 1

    def GetGUIThreadInfo(self, thread_id: int, info_ptr) -> int:
        focused = self.focus_by_thread.get(thread_id)
        if not focused:
            return 0
        else:
            info_ptr._obj.hwndFocus = focused
            return 1

    def WindowFromPoint(self, point: wintypes.POINT) -> int:
        return self.point_owner.get((point.x, point.y), self.front)

    def FindWindowW(self, class_name: str, window_name: str | None) -> int:
        return 999 if class_name == "Shell_TrayWnd" else 0

    def GetAsyncKeyState(self, key: int) -> int:
        return 0


def load_windows_desktop_module(monkeypatch: pytest.MonkeyPatch, name: str):
    """Load gateway.desktop.windows on Windows or Linux with lightweight Win32/COM stand-ins."""
    if sys.platform == "win32":
        from gateway.desktop import windows as desktop

        return desktop
    else:
        pass

    class FakeGuid(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_char * 16)]

        def __init__(self, _value: str = "") -> None:
            super().__init__()

    class FakeIUnknown(ctypes.Structure):
        _fields_ = []

    class FakeComtypes(ModuleType):
        COMError = FakeComError
        GUID = FakeGuid
        IUnknown = FakeIUnknown
        HRESULT = ctypes.c_long

        @staticmethod
        def COMMETHOD(*args: object, **kwargs: object) -> tuple[object, ...]:
            return args

    class FakeListener:
        WM_LBUTTONDOWN = 0x0201
        WM_RBUTTONDOWN = 0x0204
        WM_MBUTTONDOWN = 0x0207
        WM_XBUTTONDOWN = 0x020B
        WM_MOUSEWHEEL = 0x020A
        WM_MOUSEHWHEEL = 0x020E
        WM_MOUSEMOVE = 0x0200

        def __init__(self, *, win32_event_filter=None) -> None:
            self.win32_event_filter = win32_event_filter
            self.started = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.started = False

    class FakeKeyboard(ModuleType):
        Listener = FakeListener
        Key = SimpleNamespace(
            ctrl="ctrl",
            shift="shift",
            alt="alt",
            cmd="cmd",
            space="space",
            enter="enter",
            tab="tab",
            esc="esc",
            backspace="backspace",
            delete="delete",
            up="up",
            down="down",
            left="left",
            right="right",
            home="home",
            end="end",
            page_up="page_up",
            page_down="page_down",
            insert="insert",
            menu="menu",
            print_screen="print_screen",
            caps_lock="caps_lock",
            num_lock="num_lock",
            scroll_lock="scroll_lock",
            pause="pause",
            **{f"f{n}": f"f{n}" for n in range(1, 25)},
        )
        KeyCode = SimpleNamespace(from_vk=lambda vk: f"vk:{vk}")
        Controller = Mock

    class FakeMouse(ModuleType):
        Listener = FakeListener
        Button = SimpleNamespace(left="left", right="right")
        Controller = Mock

    fake_pynput = ModuleType("pynput")
    fake_pynput.keyboard = FakeKeyboard("pynput.keyboard")
    fake_pynput.mouse = FakeMouse("pynput.mouse")
    fake_volume = ModuleType("gateway.desktop.windows_volume")
    fake_volume.set_muted = Mock(return_value=False)
    fake_volume.set_volume = Mock(return_value=50)
    monkeypatch.setitem(sys.modules, "comtypes", FakeComtypes("comtypes"))
    monkeypatch.setitem(sys.modules, "pynput", fake_pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", fake_pynput.keyboard)
    monkeypatch.setitem(sys.modules, "pynput.mouse", fake_pynput.mouse)
    monkeypatch.setitem(sys.modules, "gateway.desktop.windows_volume", fake_volume)

    class StubLibrary:
        def __getattr__(self, _attr: str):
            return SimpleNamespace(argtypes=None, restype=None)

    fake_windll = SimpleNamespace(
        user32=StubLibrary(),
        kernel32=StubLibrary(),
        shell32=StubLibrary(),
        ole32=StubLibrary(),
        version=StubLibrary(),
        shcore=SimpleNamespace(SetProcessDpiAwareness=Mock()),
        dwmapi=StubLibrary(),
    )
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    spec = importlib.util.spec_from_file_location(name, WINDOWS_DESKTOP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def load_uia_module(monkeypatch: pytest.MonkeyPatch, name: str):
    """Load gateway.desktop.uia with a lightweight UIAutomationClient stand-in (Windows and Linux CI)."""
    fake_uia_client = SimpleNamespace(
        CUIAutomation="CUIAutomation",
        IUIAutomation="IUIAutomation",
        IUIAutomationElement=object,
        IUIAutomationTogglePattern="Toggle",
        IUIAutomationSelectionItemPattern="SelectionItem",
        IUIAutomationExpandCollapsePattern="ExpandCollapse",
        IUIAutomationInvokePattern="Invoke",
        IUIAutomationValuePattern="Value",
        IUIAutomationScrollPattern="Scroll",
        TreeScope_Descendants=4,
        UIA_WindowControlTypeId=50032,
        UIA_DocumentControlTypeId=50030,
        UIA_PaneControlTypeId=50033,
        UIA_ButtonControlTypeId=50000,
        UIA_SplitButtonControlTypeId=50031,
        UIA_HyperlinkControlTypeId=50005,
        UIA_MenuItemControlTypeId=50011,
        UIA_MenuBarControlTypeId=50010,
        UIA_MenuControlTypeId=50009,
        UIA_CheckBoxControlTypeId=50002,
        UIA_RadioButtonControlTypeId=50013,
        UIA_CustomControlTypeId=50025,
        UIA_GroupControlTypeId=50026,
        UIA_TextControlTypeId=50020,
        UIA_ImageControlTypeId=50006,
        UIA_EditControlTypeId=50004,
        UIA_TabItemControlTypeId=50019,
        UIA_TabControlTypeId=50018,
        UIA_ComboBoxControlTypeId=50003,
        UIA_ListItemControlTypeId=50007,
        UIA_ListControlTypeId=50008,
        UIA_TreeItemControlTypeId=50024,
        UIA_TreeControlTypeId=50023,
        UIA_ScrollBarControlTypeId=50014,
        UIA_ToolBarControlTypeId=50021,
        UIA_TitleBarControlTypeId=50037,
        UIA_HeaderControlTypeId=50034,
        UIA_HeaderItemControlTypeId=50035,
        UIA_SliderControlTypeId=50015,
        UIA_DataGridControlTypeId=50028,
        UIA_NamePropertyId=30005,
        UIA_ControlTypePropertyId=30003,
        UIA_BoundingRectanglePropertyId=30001,
        UIA_ToggleToggleStatePropertyId=30086,
        UIA_SelectionItemIsSelectedPropertyId=30079,
        UIA_AutomationIdPropertyId=30011,
        UIA_IsEnabledPropertyId=30010,
        UIA_IsPasswordPropertyId=30019,
        UIA_IsValuePatternAvailablePropertyId=30043,
        UIA_ValueIsReadOnlyPropertyId=30046,
        UIA_IsTextEditPatternAvailablePropertyId=30149,
        UIA_IsOffscreenPropertyId=30022,
        UIA_IsInvokePatternAvailablePropertyId=30031,
        UIA_HasKeyboardFocusPropertyId=30008,
        UIA_TogglePatternId=10015,
        UIA_SelectionItemPatternId=10010,
        UIA_ExpandCollapsePatternId=10005,
        UIA_InvokePatternId=10000,
        UIA_ValuePatternId=10002,
        UIA_ScrollPatternId=10004,
        ToggleState_Off=0,
        ToggleState_On=1,
        ToggleState_Indeterminate=2,
        ExpandCollapseState_Collapsed=0,
        ExpandCollapseState_Expanded=1,
        ScrollAmount_LargeDecrement=0,
        ScrollAmount_LargeIncrement=3,
        ScrollAmount_NoAmount=2,
        tagPOINT=lambda x, y: (x, y),
    )
    fake_comtypes = ModuleType("comtypes")
    fake_comtypes.COMError = FakeComError
    fake_comtypes.CoInitialize = lambda: None
    fake_comtypes_client = ModuleType("comtypes.client")
    fake_comtypes_client.GetModule = lambda _dll: None
    fake_comtypes_client.CreateObject = Mock()
    fake_comtypes_gen = ModuleType("comtypes.gen")
    fake_comtypes_gen.UIAutomationClient = fake_uia_client
    fake_comtypes.client = fake_comtypes_client
    fake_comtypes.gen = fake_comtypes_gen
    monkeypatch.setitem(sys.modules, "comtypes", fake_comtypes)
    monkeypatch.setitem(sys.modules, "comtypes.client", fake_comtypes_client)
    monkeypatch.setitem(sys.modules, "comtypes.gen", fake_comtypes_gen)
    spec = importlib.util.spec_from_file_location(name, UIA_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def make_uia_element(
    *,
    name: str,
    control_type: int,
    rect: tuple[int, int, int, int],
    runtime_id: tuple[int, ...] = (1, 2),
    native_hwnd: int = 0,
    enabled: bool = True,
    password: bool = False,
    read_only: bool = False,
    patterns: dict[int, object] | None = None,
    parent: object = None,
    has_focus: bool = False,
):
    rect_obj = SimpleNamespace(left=rect[0], top=rect[1], right=rect[2], bottom=rect[3])
    pattern_map = patterns or {}

    class FakeElement:
        CurrentName = name
        CachedName = name
        CurrentControlType = control_type
        CachedControlType = control_type
        CurrentBoundingRectangle = rect_obj
        CachedBoundingRectangle = rect_obj
        CurrentIsEnabled = enabled
        CurrentNativeWindowHandle = native_hwnd
        _parent = parent
        _has_focus = has_focus

        def GetRuntimeId(self):
            return runtime_id

        def GetCurrentPattern(self, pattern_id: int):
            target = pattern_map.get(pattern_id)
            if target is None:
                return None
            else:
                return SimpleNamespace(QueryInterface=lambda _iface: target)

        def GetCurrentPropertyValueEx(self, prop_id: int, _ignore_default: bool):
            if prop_id == 30010:
                return enabled
            elif prop_id == 30019:
                return password
            elif prop_id == 30043:
                return 10002 in pattern_map
            elif prop_id == 30046:
                return read_only
            elif prop_id == 30149:
                return False
            elif prop_id == 30031:
                return 10000 in pattern_map
            else:
                return None

        def GetCachedPropertyValueEx(self, prop_id: int, _ignore_default: bool):
            return self.GetCurrentPropertyValueEx(prop_id, _ignore_default)

    return FakeElement()


def make_page(desktop, monkeypatch: pytest.MonkeyPatch, fake_user32: FakeWindowsHandle):
    monkeypatch.setattr(desktop, "user32", fake_user32)
    monkeypatch.setattr(bg, "user32", fake_user32)
    monkeypatch.setattr(bg, "dwmapi", None)
    monkeypatch.setattr(desktop, "is_secure_desktop", lambda: False)
    monkeypatch.setattr(desktop, "on_screen_windows", lambda: [])
    monkeypatch.setattr(desktop, "windows_system_asks", lambda *a, **k: False)
    page = object.__new__(desktop.DesktopPage)
    page.background_window = True
    page.task_window = None
    page.task_process_id = None
    page.task_window_closed = False
    page.front_window_handle = None
    page.acting_since = 0.0
    page.target = None
    page.monitor = SimpleNamespace(acted_at=0.0, generation=0, task_process_id=None)
    page.mouse = SimpleNamespace(size=(1000, 1000), bar=None, aim=None)
    page.keyboard = Mock()
    page.no_controls = set()
    page.has_task = lambda: True
    return page


# --- 1. COM HRESULT classification (exact UIAutomationCoreApi.h constants) ---


def test_com_hresult_constants_match_ui_automation_header() -> None:
    assert bg.UIA_E_ELEMENTNOTENABLED == -2147220992
    assert bg.UIA_E_ELEMENTNOTAVAILABLE == -2147220991
    assert bg.UIA_E_NOTSUPPORTED == -2147220988
    assert bg.classify_com_hresult(bg.UIA_E_ELEMENTNOTENABLED) == "disabled"
    assert (
        bg.classify_com_hresult(bg.UIA_E_ELEMENTNOTAVAILABLE, after_invoke=False)
        == "unavailable"
    )
    assert (
        bg.classify_com_hresult(bg.UIA_E_ELEMENTNOTAVAILABLE, after_invoke=True)
        == "unanswered"
    )
    assert bg.classify_com_hresult(bg.UIA_E_NOTSUPPORTED) == "unsupported"
    assert bg.classify_com_hresult(bg.E_NOTIMPL) == "unsupported"
    assert bg.classify_com_hresult(bg.E_NOINTERFACE) == "unsupported"
    assert bg.classify_com_hresult(bg.COR_E_INVALIDOPERATION) == "unsupported"
    assert bg.classify_com_hresult(bg.UIA_E_TIMEOUT) == "unanswered"


# --- 2. Pinned window group discovery & Z-order compositing ---


def test_collect_pinned_windows_includes_owned_dialogs_and_popup_menus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeWindowsHandle()
    # Add an owned dialog (101), a popup menu on the same thread (102), and an unrelated sibling main window (103).
    fake.windows[101] = {
        "pid": 1000,
        "thread": 10,
        "owner": 100,
        "style": 0x94C800C4,
        "class_name": "#32770",
        "title": "Save As",
        "rect": (200, 180, 520, 420),
        "visible": True,
        "iconic": False,
    }
    fake.windows[102] = {
        "pid": 1000,
        "thread": 10,
        "owner": 0,
        "style": bg.WS_POPUP,
        "class_name": "#32768",
        "title": "",
        "rect": (240, 220, 380, 340),
        "visible": True,
        "iconic": False,
    }
    fake.windows[103] = {
        "pid": 1000,
        "thread": 11,
        "owner": 0,
        "style": bg.WS_CAPTION,
        "class_name": "Notepad",
        "title": "Other Window",
        "rect": (720, 100, 1200, 500),
        "visible": True,
        "iconic": False,
    }
    # Front-to-back Z-order: user app 200 on top, then popup menu 102, dialog 101, sibling 103, task window 100.
    fake.z_order = [200, 102, 101, 103, 100]
    monkeypatch.setattr(bg, "user32", fake)
    monkeypatch.setattr(bg, "dwmapi", None)

    assert bg.collect_pinned_windows(100) == (102, 101, 100)


def test_capture_window_group_composites_dialogs_and_menus_over_main_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures = {
        100: bg.CapturedWindow(
            image=Image.new("RGB", (200, 200), (20, 40, 200)),
            window_bounds=(50, 50, 250, 250),
        ),
        101: bg.CapturedWindow(
            image=Image.new("RGB", (80, 80), (220, 30, 30)),
            window_bounds=(100, 100, 180, 180),
        ),
        102: bg.CapturedWindow(
            image=Image.new("RGB", (40, 40), (30, 220, 40)),
            window_bounds=(120, 120, 160, 160),
        ),
    }
    monkeypatch.setattr(bg, "capture_window_surface", lambda hwnd: captures.get(hwnd))

    # Front-to-back order: menu 102, dialog 101, main window 100.
    canvas = bg.capture_window_group((102, 101, 100), (400, 300))
    assert canvas is not None
    assert canvas.size == (400, 300)
    assert canvas.getpixel((10, 10)) == (0, 0, 0)
    assert canvas.getpixel((60, 60)) == (20, 40, 200)
    assert canvas.getpixel((110, 110)) == (220, 30, 30)
    assert canvas.getpixel((130, 130)) == (30, 220, 40)


def test_composite_window_captures_clips_negative_and_overflow_bounds() -> None:
    captured = bg.CapturedWindow(
        image=Image.new("RGB", (100, 100), (200, 100, 50)),
        window_bounds=(-20, -10, 80, 90),
    )
    canvas = bg.composite_window_captures([captured], (60, 60))
    assert canvas.getpixel((0, 0)) == (200, 100, 50)
    assert canvas.getpixel((59, 59)) == (200, 100, 50)


# --- 3. Pinned window lifecycle (never pins user's window when task window closes) ---


def test_closed_task_window_never_pins_users_foreground_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_closed_no_hijack")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)

    # Task starts on window 100.
    assert page.followed_window(100) == 100
    assert page.task_window == 100
    assert page.task_process_id == 1000
    assert not page.is_behind

    # User switches to window 200.
    assert page.followed_window(200) == 100
    assert page.is_behind

    # Task window 100 closes while user is still working in window 200.
    del fake.windows[100]
    fake.z_order = [200]
    assert page.followed_window(200) == 0
    assert page.task_window is None
    assert page.task_window_closed is True

    with pytest.raises(PlaywrightError, match="task window closed"):
        asyncio.run(page.screenshot())

    # Once the task finishes, state resets cleanly for the next task.
    page.has_task = lambda: False
    assert page.followed_window(200) == 200
    assert page.task_window_closed is False


def test_closed_task_window_adopts_replacement_window_of_same_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_closed_same_pid")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)

    assert page.followed_window(100) == 100
    # Same app opens window 105 and closes splash window 100 while user is in 200.
    fake.windows[105] = {
        "pid": 1000,
        "thread": 10,
        "owner": 0,
        "style": bg.WS_CAPTION,
        "class_name": "Notepad",
        "title": "Main",
        "rect": (100, 100, 700, 500),
        "visible": True,
        "iconic": False,
    }
    del fake.windows[100]
    fake.z_order = [200, 105]

    assert page.followed_window(200) == 105
    assert page.task_window == 105
    assert page.task_window_closed is False
    assert page.is_behind is True


def test_owned_dialog_in_front_does_not_count_as_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_dialog_front")
    fake = FakeWindowsHandle()
    fake.windows[101] = {
        "pid": 1000,
        "thread": 10,
        "owner": 100,
        "style": 0x94C800C4,
        "class_name": "#32770",
        "title": "Confirm",
        "rect": (200, 200, 450, 350),
        "visible": True,
        "iconic": False,
    }
    fake.z_order = [101, 100, 200]
    page = make_page(desktop, monkeypatch, fake)

    assert page.followed_window(100) == 100
    assert page.followed_window(101) == 100
    assert page.is_behind is False


def test_minimized_background_window_reports_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_minimized")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)

    assert page.followed_window(100) == 100
    fake.front = 200
    fake.windows[100]["iconic"] = True
    with pytest.raises(PlaywrightError, match="minimized"):
        asyncio.run(page.screenshot())


# --- 4. Safety: background focus checks & taskbar guard & input isolation ---


def test_background_focused_checks_read_pinned_window_not_users_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_bg_focus")
    fake = FakeWindowsHandle()
    fake.front = 200
    monkeypatch.setattr(bg, "user32", fake)
    monkeypatch.setattr(bg, "dwmapi", None)

    user_editor = make_uia_element(
        name="User Chat Box",
        control_type=uia.UIA.UIA_EditControlTypeId,
        rect=(10, 10, 300, 40),
        native_hwnd=200,
    )
    pay_button = make_uia_element(
        name="Pay",
        control_type=uia.UIA.UIA_ButtonControlTypeId,
        rect=(200, 200, 300, 240),
        native_hwnd=100,
        has_focus=True,
    )
    task_root = SimpleNamespace(
        FindFirst=lambda _scope, _cond: pay_button,
    )
    fake_automation = SimpleNamespace(
        GetFocusedElement=lambda: user_editor,
        CreatePropertyCondition=lambda prop, val: (prop, val),
        ElementFromHandle=lambda hwnd: task_root if hwnd == 100 else None,
        RawViewWalker=SimpleNamespace(GetParentElement=lambda _el: None),
    )
    uia.STATE.clear()
    uia.STATE["automation"] = fake_automation

    # Must see "Pay" in task window 100, NEVER "User Chat Box" in user window 200.
    assert uia.focused_label_in_windows((100,)) == "Pay"
    hit = uia.hit_focused_in_windows((100,))
    assert hit is not None
    assert hit["labels"] == ("Pay",)


def test_click_taskbar_button_refuses_cleanly_when_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_taskbar_behind")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)

    assert page.followed_window(100) == 100
    assert page.followed_window(200) == 100
    assert page.is_behind is True

    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(
            page.click_taskbar_button(
                {"name": "Taskbar: Notes", "rect": (10, 960, 50, 995)},
                desktop.Window(100, 0),
                lambda: True,
            )
        )


def test_on_physical_input_ignores_user_in_other_app_but_keeps_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_input_iso")
    fake = FakeWindowsHandle()
    fake.front = 200
    fake.point_owner[(50, 50)] = 200
    monkeypatch.setattr(desktop, "user32", fake)

    class StubListener:
        def __init__(self, *, win32_event_filter=None) -> None:
            self.win32_event_filter = win32_event_filter

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(desktop.keyboard, "Listener", StubListener)
    monkeypatch.setattr(desktop.mouse, "Listener", StubListener)
    monkeypatch.setattr(
        desktop,
        "MOUSE_INTERRUPTS",
        (0x0201, 0x0204, 0x0207, 0x020B, 0x020A, 0x020E),
    )
    monkeypatch.setattr(desktop, "MOUSE_WHEELS", (0x020A, 0x020E))
    events: list[tuple[object, ...]] = []
    listeners = desktop.on_physical_input(lambda *args: events.append(args))
    listeners.task_process_id = 1000
    key_filter = listeners[0].win32_event_filter
    mouse_filter = listeners[1].win32_event_filter
    key_filter(desktop.WM_KEYDOWN, SimpleNamespace(flags=0, vkCode=0x41))
    assert listeners.generation == 0
    assert events[-1] == (False, True)
    mouse_filter(
        0x0201,
        SimpleNamespace(flags=0, dwExtraInfo=0, pt=SimpleNamespace(x=50, y=50)),
    )
    assert listeners.generation == 0
    assert events[-1] == (False, True)
    key_filter(desktop.WM_KEYDOWN, SimpleNamespace(flags=0, vkCode=0x1B))
    assert events[-1] == (True,)


# --- 5. UIA-only click, type, append, scroll & review regression fixes ---


def test_uia_invoke_returns_confirmed_immediately_without_repress_or_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_invoke_once")
    fake = FakeWindowsHandle()
    monkeypatch.setattr(bg, "user32", fake)

    invoke_calls: list[str] = []
    invoke_pattern = SimpleNamespace(Invoke=lambda: invoke_calls.append("invoked"))
    send_button = make_uia_element(
        name="Send",
        control_type=uia.UIA.UIA_ButtonControlTypeId,
        rect=(300, 300, 380, 340),
        patterns={uia.UIA.UIA_InvokePatternId: invoke_pattern},
    )
    fake_collection = SimpleNamespace(Length=1, GetElement=lambda _i: send_button)
    fake_root = SimpleNamespace(FindAllBuildCache=lambda *_a: fake_collection)
    uia.STATE.clear()
    uia.STATE.update(
        automation=SimpleNamespace(ElementFromHandle=lambda _h: fake_root),
        condition="cond",
        window_condition="wcond",
        request="req",
    )

    result = uia.execute_click_at((100,), 340, 320, expected_name="Send", is_behind=True)
    assert result.status == "confirmed"
    assert result.pattern == "invoke"
    assert invoke_calls == ["invoked"]


def test_uia_invoke_disappeared_button_is_unanswered_not_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_disappeared")
    fake = FakeWindowsHandle()
    monkeypatch.setattr(bg, "user32", fake)

    def disappear() -> None:
        raise FakeComError(bg.UIA_E_ELEMENTNOTAVAILABLE, "dialog closed on press")

    close_button = make_uia_element(
        name="OK",
        control_type=uia.UIA.UIA_ButtonControlTypeId,
        rect=(300, 300, 380, 340),
        patterns={uia.UIA.UIA_InvokePatternId: SimpleNamespace(Invoke=disappear)},
    )
    fake_collection = SimpleNamespace(Length=1, GetElement=lambda _i: close_button)
    fake_root = SimpleNamespace(FindAllBuildCache=lambda *_a: fake_collection)
    uia.STATE.clear()
    uia.STATE.update(
        automation=SimpleNamespace(ElementFromHandle=lambda _h: fake_root),
        condition="cond",
        window_condition="wcond",
        request="req",
    )

    result = uia.execute_click_at((100,), 340, 320, expected_name="OK", is_behind=True)
    assert result.status == "unanswered"
    assert result.pattern == "invoke"


def test_uia_click_in_front_hits_top_menu_not_pinned_window_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_front_menu")
    menu_invoked: list[str] = []
    menu_item = make_uia_element(
        name="Export PDF",
        control_type=uia.UIA.UIA_MenuItemControlTypeId,
        rect=(220, 220, 360, 250),
        patterns={
            uia.UIA.UIA_InvokePatternId: SimpleNamespace(
                Invoke=lambda: menu_invoked.append("menu")
            )
        },
    )
    menu_label = make_uia_element(
        name="Export PDF",
        control_type=uia.UIA.UIA_TextControlTypeId,
        rect=(225, 225, 320, 245),
        parent=menu_item,
    )
    uia.STATE.clear()
    uia.STATE.update(
        automation=SimpleNamespace(
            ElementFromPoint=lambda _pt: menu_label,
            RawViewWalker=SimpleNamespace(GetParentElement=lambda el: el._parent),
            ElementFromHandle=lambda _h: pytest.fail("must not pierce to pinned window"),
        ),
        condition="cond",
        window_condition="wcond",
        request="req",
    )

    result = uia.execute_click_at((100,), 250, 235, is_behind=False)
    assert result.status == "confirmed"
    assert menu_invoked == ["menu"]


def test_uia_click_behind_hits_owned_dialog_not_main_window_below(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_behind_dialog")
    fake = FakeWindowsHandle()
    fake.windows[101] = {
        "pid": 1000,
        "thread": 10,
        "owner": 100,
        "style": 0x94C800C4,
        "class_name": "#32770",
        "title": "Confirm",
        "rect": (200, 200, 450, 350),
        "visible": True,
        "iconic": False,
    }
    monkeypatch.setattr(bg, "user32", fake)

    clicked: list[str] = []
    dialog_btn = make_uia_element(
        name="Cancel",
        control_type=uia.UIA.UIA_ButtonControlTypeId,
        rect=(260, 260, 340, 300),
        patterns={
            uia.UIA.UIA_InvokePatternId: SimpleNamespace(
                Invoke=lambda: clicked.append("dialog")
            )
        },
    )
    main_btn = make_uia_element(
        name="Delete",
        control_type=uia.UIA.UIA_ButtonControlTypeId,
        rect=(260, 260, 340, 300),
        patterns={
            uia.UIA.UIA_InvokePatternId: SimpleNamespace(
                Invoke=lambda: clicked.append("main")
            )
        },
    )

    def root_for(hwnd: int):
        element = dialog_btn if hwnd == 101 else main_btn
        return SimpleNamespace(
            FindAllBuildCache=lambda *_a: SimpleNamespace(
                Length=1, GetElement=lambda _i: element
            )
        )

    uia.STATE.clear()
    uia.STATE.update(
        automation=SimpleNamespace(ElementFromHandle=root_for),
        condition="cond",
        window_condition="wcond",
        request="req",
    )

    result = uia.execute_click_at((101, 100), 300, 280, is_behind=True)
    assert result.status == "confirmed"
    assert clicked == ["dialog"]


def test_uia_type_uses_focused_field_never_overwrites_earlier_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_type_focus")
    fake = FakeWindowsHandle()
    monkeypatch.setattr(bg, "user32", fake)

    values = {"first": "Alice", "second": ""}
    second_pattern = SimpleNamespace(
        CurrentValue="",
        SetValue=lambda text: values.__setitem__("second", text),
    )
    second_field = make_uia_element(
        name="Email",
        control_type=uia.UIA.UIA_EditControlTypeId,
        rect=(120, 200, 400, 230),
        patterns={uia.UIA.UIA_ValuePatternId: second_pattern},
        has_focus=True,
    )
    uia.STATE.clear()
    uia.STATE["automation"] = SimpleNamespace(
        GetFocusedElement=lambda: second_field,
        CreatePropertyCondition=lambda prop, val: (prop, val),
        ElementFromHandle=lambda _h: SimpleNamespace(
            FindFirst=lambda _scope, _cond: second_field
        ),
        RawViewWalker=SimpleNamespace(GetParentElement=lambda _el: None),
    )

    result = uia.execute_type_in_windows((100,), "alice@example.com", is_behind=True)
    assert result.status == "confirmed"
    assert values == {"first": "Alice", "second": "alice@example.com"}

    # When no field has focus in the background window, refuse cleanly instead of guessing.
    uia.STATE["automation"] = SimpleNamespace(
        GetFocusedElement=lambda: None,
        CreatePropertyCondition=lambda prop, val: (prop, val),
        ElementFromHandle=lambda _h: SimpleNamespace(FindFirst=lambda *_a: None),
        RawViewWalker=SimpleNamespace(GetParentElement=lambda _el: None),
    )
    missing = uia.execute_type_in_windows((100,), "orphan", is_behind=True)
    assert missing.status == "unsupported"


def test_uia_append_checks_password_field_and_appends_existing_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uia = load_uia_module(monkeypatch, "test_uia_append_password")
    fake = FakeWindowsHandle()
    monkeypatch.setattr(bg, "user32", fake)

    written: list[str] = []
    pw_pattern = SimpleNamespace(CurrentValue="", SetValue=written.append)
    password_field = make_uia_element(
        name="Password",
        control_type=uia.UIA.UIA_EditControlTypeId,
        rect=(120, 200, 400, 230),
        password=True,
        patterns={uia.UIA.UIA_ValuePatternId: pw_pattern},
    )
    uia.STATE.clear()
    uia.STATE["automation"] = SimpleNamespace(GetFocusedElement=lambda: password_field)

    pw_result = uia.execute_type_in_windows(
        (100,), "secret", append=True, is_behind=False
    )
    assert pw_result.status == "password"
    assert written == []

    normal_pattern = SimpleNamespace(CurrentValue="Hello ", SetValue=written.append)
    normal_field = make_uia_element(
        name="Note",
        control_type=uia.UIA.UIA_EditControlTypeId,
        rect=(120, 200, 400, 230),
        patterns={uia.UIA.UIA_ValuePatternId: normal_pattern},
    )
    uia.STATE["automation"] = SimpleNamespace(GetFocusedElement=lambda: normal_field)
    ok_result = uia.execute_type_in_windows(
        (100,), "world", append=True, is_behind=False
    )
    assert ok_result.status == "confirmed"
    assert written == ["Hello world"]


def test_desktop_page_act_is_uia_only_and_refuses_unsupported_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_uia_only_act")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)
    assert page.followed_window(100) == 100
    fake.front = 200
    assert page.followed_window(200) == 100

    fake_uia = SimpleNamespace(
        THREAD=None,
        execute_click_at=Mock(
            return_value=bg.UiaActionResult(
                status="confirmed",
                pattern="invoke",
                detail="UIA invoke succeeded",
                desktop_point=(320, 240),
            )
        ),
        execute_type_in_windows=Mock(
            return_value=bg.UiaActionResult(
                status="password",
                pattern="value",
                detail="Secure input is active; take over manually",
            )
        ),
        execute_scroll_at=Mock(
            return_value=bg.UiaActionResult(
                status="unsupported",
                pattern="",
                detail="Control does not expose ScrollPattern",
            )
        ),
    )
    import gateway.desktop as desktop_pkg

    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(desktop_pkg, "uia", fake_uia, raising=False)
    fence = desktop.Window(100, 0)

    # UIA click succeeds.
    result = asyncio.run(
        page.act(fence, {"action": "click", "x": 320, "y": 240}, {"name": "Send"})
    )
    assert result == {"execution_method": "uia:invoke", "desktop_point": (320, 240)}

    # Password on append raises PlaywrightError.
    with pytest.raises(PlaywrightError, match="Secure input"):
        asyncio.run(page.act(fence, {"action": "append", "text": "1234"}))

    # Unsupported UIA scroll raises PlaywrightError (no PostMessage / SendInput fallback).
    with pytest.raises(PlaywrightError, match="ScrollPattern"):
        asyncio.run(page.act(fence, {"action": "scroll", "x": 300, "y": 300, "dy": 300}))

    # Keyboard, drag, double_click, hold, open_app are refused cleanly without touching SendInput.
    for action in (
        {"action": "enter"},
        {"action": "key", "key": "tab"},
        {"action": "double_click", "x": 300, "y": 300},
        {"action": "drag", "x": 100, "y": 100, "to_x": 300, "to_y": 300},
        {"action": "hold", "key": "w", "ms": 300},
        {"action": "open_app", "name": "Notepad"},
    ):
        with pytest.raises(PlaywrightError, match="UI Automation"):
            asyncio.run(page.act(fence, action))


def test_desktop_page_act_raises_unanswered_when_uia_control_vanishes_on_invoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop = load_windows_desktop_module(monkeypatch, "test_win_uia_unanswered")
    fake = FakeWindowsHandle()
    page = make_page(desktop, monkeypatch, fake)
    assert page.followed_window(100) == 100

    fake_uia = SimpleNamespace(
        THREAD=None,
        execute_click_at=Mock(
            return_value=bg.UiaActionResult(
                status="unanswered",
                pattern="invoke",
                detail="UIA invoke failed with COM error -2147220991",
                desktop_point=(320, 240),
            )
        ),
    )
    import gateway.desktop as desktop_pkg

    monkeypatch.setitem(sys.modules, "gateway.desktop.uia", fake_uia)
    monkeypatch.setattr(desktop_pkg, "uia", fake_uia, raising=False)

    with pytest.raises(Unanswered):
        asyncio.run(
            page.act(desktop.Window(100, 0), {"action": "click", "x": 320, "y": 240})
        )


# --- 6. Executor & Tabs integration (including macOS Unanswered preservation) ---


def test_executor_preserves_unanswered_wording_and_checks_uia_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor import browser
    from gateway.executor import executor as executor_module
    from gateway.executor.executor import Executor
    from gateway.executor.options import VIEWPORT
    from gateway.executor.tabs import Tabs

    shot_buffer = io.BytesIO()
    Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), "white").save(
        shot_buffer, "JPEG"
    )
    before_shot = shot_buffer.getvalue()
    after_buffer = io.BytesIO()
    Image.new("RGB", (VIEWPORT["width"], VIEWPORT["height"]), "black").save(
        after_buffer, "JPEG"
    )
    after_shot = after_buffer.getvalue()

    monkeypatch.setattr(executor_module, "DESKTOP", True)
    monkeypatch.setattr(executor_module, "MACOS", False)
    monkeypatch.setattr(executor_module, "CLIENT", False)
    monkeypatch.setattr(executor_module, "WINDOWS", True)
    monkeypatch.setattr(executor_module, "BACKGROUND_WINDOW", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)

    shots = iter([before_shot, after_shot, after_shot])
    page = Mock(
        background_window=True,
        url="desktop://windows",
        mouse=SimpleNamespace(point=lambda x, y: (int(x), int(y))),
        foreground=Mock(return_value=100),
        screenshot=AsyncMock(side_effect=lambda *_a, **_k: next(shots, after_shot)),
        title=AsyncMock(return_value="Mail"),
        windows_on_screen=Mock(return_value=""),
        page_ready=AsyncMock(return_value=False),
        wait_for_load_state=AsyncMock(),
        evaluate=AsyncMock(return_value=[]),
        elements=AsyncMock(return_value=[]),
        wait_for_user=AsyncMock(),
        has_user_acted=Mock(return_value=False),
        act=AsyncMock(side_effect=Unanswered("disappeared on invoke")),
    )
    emit = AsyncMock()
    agent = Executor("", "test", Tabs([page]), emit, AsyncMock(return_value=True))
    agent.allowed = AsyncMock(return_value=True)
    agent.screen_note = AsyncMock(return_value="")

    actions = iter(
        [
            {"action": "click", "x": 500, "y": 500, "element": "OK"},
            {"action": "done", "answer": "checked"},
        ]
    )

    async def ask_model(*_args: object):
        action = next(actions)
        yield action, action["action"]

    monkeypatch.setattr(agent, "ask_model", ask_model)
    agent.may_act.set()
    asyncio.run(agent.run("Click OK"))
    assert any(
        "so this may have been done; check this screenshot before doing it again" in line
        for line in agent.history
    )


def test_tabs_windows_on_screen_gated_by_background_window_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor import tabs as tabs_module

    page = Mock(
        background_window=True,
        url="desktop://windows",
        title=AsyncMock(return_value="Notes"),
        windows_on_screen=Mock(return_value="\nThe user is working in another app."),
    )
    monkeypatch.setattr(tabs_module, "DESKTOP", True)
    monkeypatch.setattr(tabs_module, "MACOS", False)
    monkeypatch.setattr(tabs_module, "CLIENT", False)
    monkeypatch.setattr(tabs_module, "BACKGROUND_WINDOW", True)
    tabs = tabs_module.Tabs([page])
    state_on = asyncio.run(tabs.describe_for_executor((1280, 720)))
    assert "The user is working in another app." in state_on

    monkeypatch.setattr(tabs_module, "BACKGROUND_WINDOW", False)
    state_off = asyncio.run(tabs.describe_for_executor((1280, 720)))
    assert "The user is working in another app." not in state_off
