"""The real Windows desktop behind the subset of Playwright's Page API that the executor uses. Opt-in with --desktop."""

from __future__ import annotations

import asyncio
import ctypes
import io
import os
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import PureWindowsPath
from typing import Literal

import comtypes
from gateway.bar.state import BarProcess
from gateway.config import settings
from gateway.desktop.beside_user import wait_beside_user
from gateway.desktop.system_prompts import (
    WINDOWS_SYSTEM_PROMPT_MESSAGE,
    windows_system_asks,
)
from gateway.desktop.windows_background import (
    capture_window_surface,
    composite_window_capture,
    is_system_shortcut,
    is_window_usable,
    post_click,
    post_key,
    post_scroll,
    post_text,
)
from gateway.desktop.windows_volume import set_muted, set_volume
from gateway.executor.actions import presses_focused, risky_control, split_shortcut
from gateway.executor.browser import UserActed
from gateway.executor.checks import Unanswered
from gateway.executor.options import VIEWPORT, dump
from PIL import ImageGrab
from playwright.async_api import Error as PlaywrightError
from pynput import keyboard, mouse

# Windows animates menus and window switches; a screenshot taken sooner shows the old state and the model repeats itself.
SETTLE_S = 0.4
HOLD_CHECK_S = 0.05
# How long a cancelled paste keeps its text on the clipboard for a Control+V still in flight.
PASTE_GRACE_S = 0.5
# How long an app the user switches to may take to come to the front.
USER_SWITCH_SECONDS = 1.0
# Window after an action during which a newly focused app without user input counts as opened by SGLive.
APP_OPEN_WINDOW_SECONDS = 3.0
# Coordinate tolerance when the model retries the same location after a silent Layer 1 readback.
RETRY_ESCALATION_RADIUS_PIXELS = 24
USER_ELSEWHERE_MESSAGE = (
    "The user is working in another app, and this cannot be done behind it, so nothing was done. "
    "Do it another way, or ask the user to bring this app to the front"
)
MINIMIZED_WINDOW_MESSAGE = (
    "The task window is minimized and cannot be captured or operated in the background. "
    "Ask the user to restore it or bring it to the front"
)
VK_OEM_PLUS = 0xBB
MODIFIERS = {
    "control": keyboard.Key.ctrl,
    "ctrl": keyboard.Key.ctrl,
    "shift": keyboard.Key.shift,
    "alt": keyboard.Key.alt,
    "win": keyboard.Key.cmd,
    "windows": keyboard.Key.cmd,
    "meta": keyboard.Key.cmd,
    "super": keyboard.Key.cmd,
    "cmd": keyboard.Key.cmd,
}
KEYS = {
    **MODIFIERS,
    "enter": keyboard.Key.enter,
    "return": keyboard.Key.enter,
    "escape": keyboard.Key.esc,
    "esc": keyboard.Key.esc,
    "tab": keyboard.Key.tab,
    "backspace": keyboard.Key.backspace,
    "delete": keyboard.Key.delete,
    "space": keyboard.Key.space,
    "arrowleft": keyboard.Key.left,
    "arrowright": keyboard.Key.right,
    "arrowup": keyboard.Key.up,
    "arrowdown": keyboard.Key.down,
    "left": keyboard.Key.left,
    "right": keyboard.Key.right,
    "up": keyboard.Key.up,
    "down": keyboard.Key.down,
    "home": keyboard.Key.home,
    "end": keyboard.Key.end,
    "pageup": keyboard.Key.page_up,
    "pagedown": keyboard.Key.page_down,
    "insert": keyboard.Key.insert,
    "printscreen": keyboard.Key.print_screen,
    "capslock": keyboard.Key.caps_lock,
    "numlock": keyboard.Key.num_lock,
    "scrolllock": keyboard.Key.scroll_lock,
    "pause": keyboard.Key.pause,
    "contextmenu": keyboard.Key.menu,
    "menu": keyboard.Key.menu,
    **{f"f{n}": getattr(keyboard.Key, f"f{n}") for n in range(1, 25)},
}


kernel32, user32 = ctypes.windll.kernel32, ctypes.windll.user32
dwmapi = getattr(ctypes.windll, "dwmapi", None)
shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
version = ctypes.windll.version
version.GetFileVersionInfoSizeW.argtypes = [
    wintypes.LPCWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
version.GetFileVersionInfoSizeW.restype = wintypes.DWORD
version.GetFileVersionInfoW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.c_void_p,
]
version.GetFileVersionInfoW.restype = wintypes.BOOL
version.VerQueryValueW.argtypes = [
    ctypes.c_void_p,
    wintypes.LPCWSTR,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(wintypes.UINT),
]
version.VerQueryValueW.restype = wintypes.BOOL
kernel32.GlobalAlloc.restype, kernel32.GlobalAlloc.argtypes = wintypes.HGLOBAL, [
    wintypes.UINT,
    ctypes.c_size_t,
]
kernel32.GlobalFree.restype, kernel32.GlobalFree.argtypes = wintypes.HGLOBAL, [
    wintypes.HGLOBAL
]
kernel32.GlobalLock.restype, kernel32.GlobalLock.argtypes = ctypes.c_void_p, [
    wintypes.HGLOBAL
]
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalSize.restype = ctypes.c_size_t
kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
user32.OpenClipboard.restype = wintypes.BOOL
user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.CloseClipboard.restype = wintypes.BOOL
user32.CloseClipboard.argtypes = []
user32.EmptyClipboard.restype = wintypes.BOOL
user32.EmptyClipboard.argtypes = []
user32.EnumClipboardFormats.restype = wintypes.UINT
user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
user32.GetClipboardData.restype, user32.GetClipboardData.argtypes = wintypes.HANDLE, [
    wintypes.UINT
]
user32.SetClipboardData.restype, user32.SetClipboardData.argtypes = wintypes.HANDLE, [
    wintypes.UINT,
    wintypes.HANDLE,
]
user32.RegisterClipboardFormatW.restype = wintypes.UINT
user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
user32.GetClipboardSequenceNumber.argtypes = []
ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [ENUM_WINDOWS_PROC, wintypes.LPARAM]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetForegroundWindow.argtypes = []
user32.GetAncestor.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD),
]
user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wintypes.SHORT
user32.GetShellWindow.argtypes = []
user32.GetShellWindow.restype = wintypes.HWND
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClassNameW.restype = ctypes.c_int
user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.FindWindowExW.restype = wintypes.HWND
user32.FindWindowW.restype = wintypes.HWND
user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.FindWindowExW.argtypes = [
    wintypes.HWND,
    wintypes.HWND,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
]
user32.GetProcessWindowStation.restype = wintypes.HANDLE
user32.GetProcessWindowStation.argtypes = []
user32.OpenInputDesktop.restype = wintypes.HANDLE
user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
user32.CloseDesktop.restype = wintypes.BOOL
user32.CloseDesktop.argtypes = [wintypes.HANDLE]
user32.GetUserObjectInformationW.restype = wintypes.BOOL
user32.GetUserObjectInformationW.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
]
if dwmapi is not None:
    dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
    dwmapi.DwmGetWindowAttribute.argtypes = [
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
GA_ROOT = 2
DWMWA_CLOAKED = 14
UOI_NAME = 2
DESKTOP_READOBJECTS = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TH32CS_SNAPPROCESS = 0x00000002
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x80
WS_EX_APPWINDOW = 0x40000
SW_RESTORE = 9
VK_MENU = 0x12
CHROMIUM_BROWSERS = {"chrome", "edge"}
PACKAGED_APP_HOSTS = {"applicationframehost", "wwahost"}
APP_ALIASES = {
    "google chrome": "chrome",
    "谷歌浏览器": "chrome",
    "microsoft edge": "edge",
    "msedge": "edge",
    "file explorer": "explorer",
    "文件资源管理器": "explorer",
    "资源管理器": "explorer",
    "记事本": "notepad",
    "calculator": "calc",
    "calculatorapp": "calc",
    "计算器": "calc",
    "paint": "mspaint",
    "画图": "mspaint",
}
CF_TEXT = 1
CF_SYLK = 4
CF_DIF = 5
CF_TIFF = 6
CF_OEMTEXT = 7
CF_DIB = 8
CF_RIFF = 11
CF_WAVE = 12
UNICODE_TEXT = 13
CF_HDROP = 15
CF_LOCALE = 16
CF_DIBV5 = 17
CF_DSPTEXT = 0x0081
REGISTERED_CLIPBOARD_FORMAT_FIRST = 0xC000
REGISTERED_CLIPBOARD_FORMAT_LAST = 0xFFFF
SAFE_HGLOBAL_CLIPBOARD_FORMATS = frozenset(
    {
        CF_TEXT,
        CF_SYLK,
        CF_DIF,
        CF_TIFF,
        CF_OEMTEXT,
        CF_DIB,
        CF_RIFF,
        CF_WAVE,
        UNICODE_TEXT,
        CF_HDROP,
        CF_LOCALE,
        CF_DIBV5,
        CF_DSPTEXT,
    }
)


@dataclass(frozen=True, kw_only=True)
class ClipboardSnapshot:
    """Raw byte payloads for every backed-up Windows clipboard format."""

    formats: tuple[tuple[int, bytes], ...]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(wintypes.ULONG)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


kernel32.Process32FirstW.restype = wintypes.BOOL
kernel32.Process32FirstW.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESSENTRY32W),
]
kernel32.Process32NextW.restype = wintypes.BOOL
kernel32.Process32NextW.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESSENTRY32W),
]


def user_object_name(handle: int | None) -> str | None:
    if not handle:
        return None
    buffer = ctypes.create_unicode_buffer(256)
    needed = wintypes.DWORD(0)
    if not user32.GetUserObjectInformationW(
        handle, UOI_NAME, buffer, ctypes.sizeof(buffer), ctypes.byref(needed)
    ):
        return None
    return buffer.value


def system_is_chinese() -> bool:
    """Whether Windows shows its own texts to this user in Chinese."""
    # The low ten bits of a language identifier are the language, and the others the region.
    return kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x04


def is_secure_desktop() -> bool:
    """Whether an interactive Windows session switched away from the default desktop (such as dimmed UAC)."""
    station = user_object_name(user32.GetProcessWindowStation())
    if not station or station.lower() != "winsta0":
        return False
    desktop = user32.OpenInputDesktop(0, False, DESKTOP_READOBJECTS)
    if not desktop:
        return True
    try:
        name = user_object_name(desktop)
    finally:
        user32.CloseDesktop(desktop)
    return not name or name.lower() != "default"


def snapshot_process_names() -> dict[int, str]:
    """Read executable basenames for all processes, including elevated or SYSTEM dialogs."""
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == INVALID_HANDLE_VALUE:
        return {}
    names: dict[int, str] = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            while True:
                names[entry.th32ProcessID] = entry.szExeFile
                if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snapshot)
    return names


def process_executable(pid: int) -> str | None:
    if not pid:
        return None
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if handle:
        try:
            buffer = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(len(buffer))
            if kernel32.QueryFullProcessImageNameW(
                handle, 0, buffer, ctypes.byref(size)
            ):
                return buffer.value or None
        finally:
            kernel32.CloseHandle(handle)
    return None


def process_name(
    pid: int, snapshot_cache: list[dict[int, str] | None] | None = None
) -> str | None:
    if not pid:
        return None
    elif path := process_executable(pid):
        return os.path.basename(path) or None
    else:
        pass
    # Elevated and SYSTEM dialogs refuse OpenProcess from a normal user process; fall back to a process snapshot.
    if snapshot_cache is None:
        return snapshot_process_names().get(pid)
    if snapshot_cache[0] is None:
        snapshot_cache[0] = snapshot_process_names()
    return snapshot_cache[0].get(pid)


def is_cloaked(window: int) -> bool:
    if dwmapi is None:
        return False
    cloaked = wintypes.DWORD(0)
    result = dwmapi.DwmGetWindowAttribute(
        window, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
    )
    return result == 0 and bool(cloaked.value)


def window_class_name(window: int | None) -> str | None:
    if not window:
        return None
    buffer = ctypes.create_unicode_buffer(256)
    length = user32.GetClassNameW(window, buffer, len(buffer))
    return buffer.value if length else None


def hosted_uwp_process_id(window: int, class_name: str) -> int | None:
    """Return the child CoreWindow process id for an active ApplicationFrameWindow host."""
    if class_name != "ApplicationFrameWindow":
        return None
    core = user32.FindWindowExW(window, 0, "Windows.UI.Core.CoreWindow", None)
    if not core:
        return None
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(core, ctypes.byref(pid))
    return pid.value or None


def on_screen_windows() -> list[dict]:
    """Visible top-level windows with their owning process ids, class names and geometry."""
    windows: list[dict] = []

    def collect(window: int, _: int) -> bool:
        if not user32.IsWindowVisible(window):
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(window, ctypes.byref(rect)):
            return True
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        if width <= 1 or height <= 1:
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
        class_name = window_class_name(window) or ""
        minimized = bool(user32.IsIconic(window))
        cloaked = is_cloaked(window)
        hosted_pid = (
            hosted_uwp_process_id(window, class_name)
            if not minimized and not cloaked
            else None
        )
        windows.append(
            {
                "hwnd": window,
                "pid": pid.value,
                "hosted_pid": hosted_pid,
                "class_name": class_name,
                "visible": True,
                "minimized": minimized,
                "cloaked": cloaked,
                "width": width,
                "height": height,
            }
        )
        return True

    user32.EnumWindows(ENUM_WINDOWS_PROC(collect), 0)
    return windows


DWORD_ZERO = b"\x00\x00\x00\x00"
# Clipboard history, cloud clipboard and clipboard managers skip items marked with these formats (Microsoft Learn).
UNRECORDED_CLIPBOARD_FORMATS = (
    "ExcludeClipboardContentFromMonitorProcessing",
    "CanIncludeInClipboardHistory",
    "CanUploadToCloudClipboard",
)


class PropertyKey(ctypes.Structure):
    _fields_ = [("format_id", comtypes.GUID), ("property_id", wintypes.DWORD)]


class PropertyValue(ctypes.Structure):
    _fields_ = [
        ("variant_type", wintypes.USHORT),
        ("reserved", wintypes.USHORT * 3),
        ("value", ctypes.c_void_p * 2),
    ]


class WindowPropertyStore(comtypes.IUnknown):
    _iid_ = comtypes.GUID("{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}")
    _methods_ = [
        comtypes.COMMETHOD(
            [],
            comtypes.HRESULT,
            "GetCount",
            ([], ctypes.POINTER(wintypes.DWORD), "count"),
        ),
        comtypes.COMMETHOD(
            [],
            comtypes.HRESULT,
            "GetAt",
            ([], wintypes.DWORD, "index"),
            ([], ctypes.POINTER(PropertyKey), "key"),
        ),
        comtypes.COMMETHOD(
            [],
            comtypes.HRESULT,
            "GetValue",
            ([], ctypes.POINTER(PropertyKey), "key"),
            ([], ctypes.POINTER(PropertyValue), "value"),
        ),
    ]


APP_USER_MODEL_ID = PropertyKey(
    comtypes.GUID("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}"), 5
)
VT_LPWSTR = 31
shell32.SHGetPropertyStoreForWindow.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(comtypes.GUID),
    ctypes.POINTER(ctypes.POINTER(WindowPropertyStore)),
]
ole32.PropVariantClear.argtypes = [ctypes.POINTER(PropertyValue)]


def window_app_id(window: int) -> str:
    store = ctypes.POINTER(WindowPropertyStore)()
    status = shell32.SHGetPropertyStoreForWindow(
        window, WindowPropertyStore._iid_, ctypes.byref(store)
    )
    if status < 0:
        return ""
    else:
        value = PropertyValue()
        try:
            store.GetValue(ctypes.byref(APP_USER_MODEL_ID), ctypes.byref(value))
            if value.variant_type == VT_LPWSTR and value.value[0]:
                return ctypes.wstring_at(value.value[0])
            else:
                return ""
        except comtypes.COMError:
            return ""
        finally:
            ole32.PropVariantClear(ctypes.byref(value))


def app_name_key(name: str) -> str:
    name = " ".join(name.replace("\u200b", "").casefold().split())
    if name.endswith(".exe") or "\\" in name:
        name = PureWindowsPath(name).stem
    return APP_ALIASES.get(name, name)


def executable_description(path: str) -> str:
    """Read FileDescription from the executable's version resource."""
    size_bytes = version.GetFileVersionInfoSizeW(path, None)
    if not size_bytes:
        return ""
    else:
        data = ctypes.create_string_buffer(size_bytes)
    value = ctypes.c_void_p()
    size = wintypes.UINT()
    if not version.GetFileVersionInfoW(
        path, 0, size_bytes, data
    ) or not version.VerQueryValueW(
        data, r"\VarFileInfo\Translation", ctypes.byref(value), ctypes.byref(size)
    ):
        return ""
    else:
        translations = ctypes.cast(value, ctypes.POINTER(wintypes.WORD))
    for index in range(0, size.value // ctypes.sizeof(wintypes.WORD) - 1, 2):
        language, codepage = translations[index], translations[index + 1]
        if (
            version.VerQueryValueW(
                data,
                rf"\StringFileInfo\{language:04x}{codepage:04x}\FileDescription",
                ctypes.byref(value),
                ctypes.byref(size),
            )
            and value.value
            and size.value
        ):
            return ctypes.wstring_at(value.value)
        else:
            pass
    return ""


def window_title(window: int) -> str:
    buffer = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(window, buffer, len(buffer))
    return buffer.value


def matching_windows(name: str) -> list[int]:
    """Find user-visible top-level windows for an application."""
    wanted = app_name_key(name)
    applications: list[int] = []
    short_matches: dict[str, list[int]] = {}
    process_names: dict[int, tuple[str, str, str]] = {}
    descriptions: dict[str, str] = {}
    snapshot: dict[int, str] | None = None
    shell_window = user32.GetShellWindow()

    @ENUM_WINDOWS_PROC
    def collect(window: int, unused: int) -> bool:
        nonlocal snapshot
        style = user32.GetWindowLongW(window, GWL_EXSTYLE)
        if (
            window == shell_window
            or not user32.IsWindowVisible(window)
            or style & WS_EX_TOOLWINDOW
            or (user32.GetWindow(window, GW_OWNER) and not style & WS_EX_APPWINDOW)
        ):
            return True
        title = window_title(window)
        if not title:
            return True
        # A suspended app can retain WS_VISIBLE after the shell cloaks its window.
        if is_cloaked(window):
            return True
        process_id = window_process_id(window)
        if process_id is None:
            return True
        if process_id not in process_names:
            path = process_executable(process_id)
            if path:
                if path not in descriptions:
                    descriptions[path] = executable_description(path).strip()
                else:
                    pass
                process_names[process_id] = (
                    app_name_key(os.path.basename(path)),
                    descriptions[path],
                    path,
                )
            else:
                if snapshot is None:
                    snapshot = snapshot_process_names()
                else:
                    pass
                process_names[process_id] = (
                    app_name_key(snapshot.get(process_id, "")),
                    "",
                    "",
                )
        executable, description, path = process_names[process_id]
        matches_name = wanted in (executable, app_name_key(description))
        matches_first_word = (
            bool(description) and wanted == description.split(maxsplit=1)[0].casefold()
        )
        # Note (CruxZhou): Chromium's installed web apps share the browser process but have their own _crx_ app IDs.
        if (
            (matches_name or matches_first_word)
            and executable in CHROMIUM_BROWSERS
            and (
                title.partition(" - ")[0].casefold() == "sglive"
                or "_crx_" in window_app_id(window).casefold()
            )
        ):
            pass
        elif wanted == "steam" and executable == "steamwebhelper":
            if window_app_id(window).casefold() == "valve.steam.client":
                applications.append(window)
            else:
                pass
        elif matches_name or (
            executable in PACKAGED_APP_HOSTS and app_name_key(title) == wanted
        ):
            applications.append(window)
        elif path and matches_first_word and executable not in PACKAGED_APP_HOSTS:
            short_matches.setdefault(os.path.normcase(path), []).append(window)
        else:
            pass
        return True

    comtypes.CoInitialize()
    try:
        if not user32.EnumWindows(collect, 0):
            raise PlaywrightError("Could not enumerate open windows")
        elif applications:
            return applications
        elif len(short_matches) == 1:
            return next(iter(short_matches.values()))
        else:
            return []
    finally:
        comtypes.CoUninitialize()


def read_clipboard_snapshot() -> ClipboardSnapshot | None:
    seen_formats: set[int] = set()
    saved_formats: list[tuple[int, bytes]] = []
    current_format = 0
    while True:
        format_id = user32.EnumClipboardFormats(current_format)
        if not format_id or format_id in seen_formats:
            break
        else:
            seen_formats.add(format_id)
            current_format = format_id
        if format_id not in SAFE_HGLOBAL_CLIPBOARD_FORMATS and not (
            REGISTERED_CLIPBOARD_FORMAT_FIRST
            <= format_id
            <= REGISTERED_CLIPBOARD_FORMAT_LAST
        ):
            # Non-HGLOBAL formats such as CF_ENHMETAFILE, CF_METAFILEPICT, and CF_BITMAP cannot be copied with GlobalLock; skip them so typing still works after copying from Office apps.
            continue
        else:
            pass
        handle = user32.GetClipboardData(format_id)
        if not handle:
            continue
        else:
            pass
        byte_count = kernel32.GlobalSize(handle)
        if byte_count == 0:
            continue
        else:
            pass
        locked = kernel32.GlobalLock(handle)
        if not locked:
            continue
        else:
            try:
                saved_formats.append((format_id, ctypes.string_at(locked, byte_count)))
            finally:
                kernel32.GlobalUnlock(handle)
    if saved_formats:
        return ClipboardSnapshot(formats=tuple(saved_formats))
    else:
        return None


def write_clipboard_bytes(format_id: int, payload: bytes) -> None:
    if not payload:
        raise PlaywrightError("could not write empty clipboard payload")
    else:
        pass
    handle = kernel32.GlobalAlloc(0x0002, len(payload))
    if not handle:
        raise PlaywrightError("could not allocate clipboard memory")
    else:
        pass
    locked = kernel32.GlobalLock(handle)
    if not locked:
        kernel32.GlobalFree(handle)
        raise PlaywrightError("could not lock clipboard memory")
    else:
        try:
            ctypes.memmove(locked, payload, len(payload))
        finally:
            kernel32.GlobalUnlock(handle)
    if not user32.SetClipboardData(format_id, handle):
        kernel32.GlobalFree(handle)
        raise PlaywrightError("could not write to the clipboard")
    else:
        pass


def swap_clipboard(
    contents: str | ClipboardSnapshot | None,
    *,
    exclude_from_history: bool = False,
    expected_sequence: int | None = None,
) -> ClipboardSnapshot | None:
    """Replace the clipboard with text or a snapshot (None empties it) and return the previous snapshot."""
    entries_to_write: list[tuple[int, bytes]] = []
    if isinstance(contents, ClipboardSnapshot):
        entries_to_write.extend(contents.formats)
    elif contents is not None:
        entries_to_write.append(
            (UNICODE_TEXT, contents.encode("utf-16-le") + b"\x00\x00")
        )
        if exclude_from_history:
            for format_name in UNRECORDED_CLIPBOARD_FORMATS:
                format_id = user32.RegisterClipboardFormatW(format_name)
                if format_id:
                    entries_to_write.append((format_id, DWORD_ZERO))
                else:
                    pass
        else:
            pass
    else:
        pass
    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        else:
            time.sleep(0.01)
    else:
        raise PlaywrightError("the clipboard is busy")
    try:
        if (
            expected_sequence is not None
            and user32.GetClipboardSequenceNumber() != expected_sequence
        ):
            return None
        else:
            pass
        previous: ClipboardSnapshot | None = None
        if expected_sequence is None:
            previous = read_clipboard_snapshot()
        else:
            pass
        if not user32.EmptyClipboard():
            raise PlaywrightError("could not clear the clipboard")
        else:
            pass
        written_count = 0
        try:
            for format_id, payload in entries_to_write:
                write_clipboard_bytes(format_id, payload)
                written_count += 1
        except PlaywrightError as write_error:
            if previous is not None:
                try:
                    if not user32.EmptyClipboard():
                        raise PlaywrightError(
                            "could not clear the clipboard for recovery"
                        )
                    else:
                        pass
                    for saved_format_id, saved_payload in previous.formats:
                        write_clipboard_bytes(saved_format_id, saved_payload)
                except PlaywrightError as restore_error:
                    raise PlaywrightError(
                        "Could not write to the Windows clipboard and could not restore the original clipboard"
                    ) from restore_error
            elif written_count > 0:
                user32.EmptyClipboard()
            else:
                pass
            raise write_error
        return previous
    finally:
        user32.CloseClipboard()


HOVER_S = 0.15
HOLD_S = 0.08
# A click chained to the next one (a card, then its target) needs no settling; the executor settles before it looks.
CLICK_SETTLE_S = 0.05
DRAG_STEP_COUNT = 16
DRAG_STEP_S = 0.01
# How far the pointer may be from where an action put it.
AIM_PIXELS = 2
SCROLL_PIXELS_PER_STEP = 100


class DesktopMouse:
    def __init__(self, guard: Callable[[], None] | None = None) -> None:
        self.controller = mouse.Controller()
        self.size = ImageGrab.grab().size
        self.guard = guard
        self.is_held = False
        self.aim: tuple[int, int] | None = None
        self.bar: BarProcess | None = None

    def check_guard(self) -> None:
        if self.guard is not None:
            self.guard()
        else:
            pass

    def check_aim(self) -> None:
        """A button or the wheel acts where the pointer is, and the user may have moved it since."""
        self.check_guard()
        if self.aim is not None and any(
            abs(now - aimed) > AIM_PIXELS
            for now, aimed in zip(self.controller.position, self.aim)
        ):
            raise UserActed()
        else:
            pass

    @asynccontextmanager
    async def bar_out_of_the_way(self, crosses: bool = False) -> AsyncIterator[None]:
        """Has a status bar under the pointer, or one that a drag may cross, pass input through to the window below."""
        bar = self.bar
        if bar is None or not (
            crosses or process_at(*self.controller.position) == bar.window_process_id
        ):
            yield
        else:
            try:
                pointer_id = await bar.lock_pointer()
            except TimeoutError as exc:
                raise PlaywrightError(
                    "Desktop panel did not release pointer control"
                ) from exc
            try:
                yield
            finally:
                bar.unlock_pointer(pointer_id)

    def point(self, x: float, y: float) -> tuple[int, int]:
        """The pixel of the screen at this point of the picture that the model sees."""
        return (
            int(x / VIEWPORT["width"] * self.size[0]),
            int(y / VIEWPORT["height"] * self.size[1]),
        )

    def move(self, x: float, y: float) -> None:
        self.check_guard()
        self.controller.position = self.aim = self.point(x, y)

    def hold(self) -> None:
        self.is_held = True
        self.controller.press(mouse.Button.left)

    def let_go(self) -> None:
        self.controller.release(mouse.Button.left)
        self.is_held = False

    async def click(self, x: float, y: float) -> None:
        self.move(x, y)
        async with self.bar_out_of_the_way():
            await self.press()

    async def press(self) -> None:
        # Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one;
        # Slay the Spire left every skill card selected but unplayed. A hover and a held press make the click visible.
        await asyncio.sleep(HOVER_S)
        self.check_aim()
        self.hold()
        try:
            await asyncio.sleep(HOLD_S)
        finally:
            self.let_go()
        await asyncio.sleep(CLICK_SETTLE_S)

    async def dblclick(self, x: float, y: float) -> None:
        self.move(x, y)
        async with self.bar_out_of_the_way():
            self.check_aim()
            self.controller.click(mouse.Button.left, 2)
            await asyncio.sleep(SETTLE_S)

    async def drag(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> None:
        async with self.bar_out_of_the_way(crosses=True):
            await self.drag_between(start_x, start_y, end_x, end_y)

    async def drag_between(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> None:
        self.move(start_x, start_y)
        await asyncio.sleep(HOVER_S)
        self.check_aim()
        self.hold()
        try:
            await asyncio.sleep(HOLD_S)
            for step_index in range(1, DRAG_STEP_COUNT + 1):
                progress = step_index / DRAG_STEP_COUNT
                self.move(
                    start_x + (end_x - start_x) * progress,
                    start_y + (end_y - start_y) * progress,
                )
                await asyncio.sleep(DRAG_STEP_S)
        finally:
            self.let_go()
        await asyncio.sleep(CLICK_SETTLE_S)

    async def wheel(self, dx: float, dy: float) -> None:
        steps_x, steps_y = scroll_steps(dx), -scroll_steps(dy)
        async with self.bar_out_of_the_way():
            self.check_aim()
            if steps_x or steps_y:
                self.controller.scroll(steps_x, steps_y)
            else:
                pass
            await asyncio.sleep(SETTLE_S)


def scroll_steps(delta_pixels: float) -> int:
    """Keep the existing pixel scale and send at least one step per nonzero axis."""
    if not delta_pixels:
        return 0
    steps = max(1, int(abs(delta_pixels) / SCROLL_PIXELS_PER_STEP))
    return steps if delta_pixels > 0 else -steps


def resolve_key(name: str):
    """Resolve one key name for hold or held-click dispatch on Windows."""
    cleaned = name.strip()
    if not cleaned and name == " ":
        return keyboard.Key.space
    lowered = cleaned.lower()
    if lowered == "controlormeta":
        return keyboard.Key.ctrl
    if lowered == "option":
        return keyboard.Key.alt
    if lowered == "plus":
        return "+"
    if lowered in KEYS:
        return KEYS[lowered]
    if len(cleaned) == 1:
        return lowered
    raise PlaywrightError(f"unknown key {name!r}")


class DesktopKeyboard:
    def __init__(self, guard: Callable[[], None] | None = None) -> None:
        self.controller = keyboard.Controller()
        self.guard = guard

    def check_guard(self) -> None:
        if self.guard is not None:
            self.guard()

    async def down(self, name: str) -> None:
        self.check_guard()
        self.controller.press(resolve_key(name))

    async def up(self, name: str) -> None:
        # Release without re-checking system prompts so a held key is never left stuck down.
        self.controller.release(resolve_key(name))

    async def hold(self, keys: list[str], milliseconds: int) -> None:
        """Keep one or more keys held down for milliseconds, releasing them on stop, error, or focus change."""
        if not keys:
            raise PlaywrightError("no keys to hold")
        resolved = [resolve_key(name) for name in keys]
        self.check_guard()
        before = user32.GetForegroundWindow() or 0
        clock = asyncio.get_running_loop().time
        pressed = []
        try:
            for key in resolved:
                self.controller.press(key)
                pressed.append(key)
            deadline = clock() + milliseconds / 1000
            while (remaining_s := deadline - clock()) > 0:
                self.check_guard()
                current = user32.GetForegroundWindow() or 0
                if before and current and current != before:
                    raise PlaywrightError("Foreground window changed during hold")
                await asyncio.sleep(min(HOLD_CHECK_S, remaining_s))
        finally:
            for key in reversed(pressed):
                try:
                    self.controller.release(key)
                except Exception:
                    pass
        await asyncio.sleep(0.12)

    async def press(self, combo: str) -> None:
        self.check_guard()
        modifiers, key_name = split_shortcut(combo)
        names = [*modifiers, key_name]
        unknown = [name for name in names if name not in KEYS and len(name) != 1]
        if unknown:
            raise PlaywrightError(f"unknown key {unknown[0]!r}")
        non_modifiers = [name for name in modifiers if name not in MODIFIERS]
        if non_modifiers:
            raise PlaywrightError(f"unknown modifier {non_modifiers[0]!r}")
        if modifiers and key_name == "+":
            keys = [MODIFIERS[name] for name in modifiers]
            if keyboard.Key.shift not in keys:
                keys.append(keyboard.Key.shift)
            keys.append(keyboard.KeyCode.from_vk(VK_OEM_PLUS))
        else:
            keys = [KEYS.get(name, name) for name in names]
        pressed = []
        try:
            for key in keys:
                self.controller.press(key)
                pressed.append(key)
        finally:
            for key in reversed(pressed):
                try:
                    self.controller.release(key)
                except Exception:
                    pass
        # A lone arrow or letter key opens nothing, so a game is not held to the pace of window animations.
        await asyncio.sleep(
            0.12
            if len(keys) == 1
            and names[0]
            not in (
                "win",
                "enter",
                "return",
                "tab",
                "escape",
                "esc",
                "contextmenu",
                "menu",
                "printscreen",
            )
            else SETTLE_S
        )

    async def check_focus(self) -> tuple[int, tuple[int, ...]]:
        """Verify that an editable, non-password control has focus and return its identity."""
        from gateway.desktop import uia

        window = user32.GetForegroundWindow() or 0
        try:
            target = await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.focused_target
            )
        except Exception:
            return window, ()
        if target is None:
            raise PlaywrightError("No focused text target")
        if target.get("password"):
            raise PlaywrightError("Secure input is active; take over manually")
        if not uia.accepts_text(target):
            raise PlaywrightError(
                "No editable field has focus. Check the app and click the intended field before typing."
            )
        return window, tuple(target.get("runtime_id") or ())

    async def type(self, text: str) -> None:
        # Note (Jiaxin Deng): pasted, not keyed. Key presses pass through an active Chinese input method ("SGLang Omni"
        # came out as "SGL昂O模拟") and injected Unicode packets lost characters in Notepad ("SGLang 示示").
        self.check_guard()
        before_window, before_runtime_id = await self.check_focus()
        previous = swap_clipboard(text, exclude_from_history=True)
        # CloseClipboard synthesizes legacy text formats and bumps the sequence number, so read it after swap_clipboard.
        owned_sequence = user32.GetClipboardSequenceNumber()
        clipboard_changed = False
        paste_attempted = False
        action_error: BaseException | None = None
        try:
            self.check_guard()
            after_window, after_runtime_id = await self.check_focus()
            if (before_window and after_window != before_window) or (
                before_runtime_id
                and after_runtime_id
                and after_runtime_id != before_runtime_id
            ):
                raise PlaywrightError("Text focus changed before paste")
            elif user32.GetClipboardSequenceNumber() != owned_sequence:
                clipboard_changed = True
                raise PlaywrightError("Clipboard changed before paste")
            else:
                paste_attempted = True
                await self.press("control+v")
        except asyncio.CancelledError as error:
            action_error = error
            # The posted Control+V can still be queued in a busy app; restoring at once can paste the user's own clipboard.
            await asyncio.sleep(PASTE_GRACE_S)
            raise
        except BaseException as error:
            action_error = error
            raise
        finally:
            if not clipboard_changed:
                try:
                    swap_clipboard(previous, expected_sequence=owned_sequence)
                except PlaywrightError as restore_error:
                    if paste_attempted:
                        raise PlaywrightError(
                            "Could not restore the Windows clipboard after paste; do not retry typing because the text may already have been pasted"
                        ) from restore_error
                    elif action_error is not None:
                        raise PlaywrightError(
                            f"{action_error}; also could not restore the Windows clipboard"
                        ) from restore_error
                    else:
                        raise PlaywrightError(
                            "Could not restore the Windows clipboard"
                        ) from restore_error
            else:
                pass

    async def type_keys(self, text: str) -> None:
        self.check_guard()
        self.controller.type(text)
        await asyncio.sleep(SETTLE_S)


def control_center(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    left, top, right, bottom = rect
    return (left + right) // 2, (top + bottom) // 2


def taskbar_owns_point(taskbar: int, point: tuple[int, int]) -> bool:
    hit_window = user32.WindowFromPoint(wintypes.POINT(*point))
    return bool(hit_window and user32.GetAncestor(hit_window, GA_ROOT) == taskbar)


@dataclass(frozen=True)
class WindowsHit:
    runtime_id: tuple[int, ...]
    chain: tuple[tuple[int, ...], ...]
    disabled: bool = False
    is_page: bool = False


def on_grid(x: object, y: object) -> bool:
    return (
        isinstance(x, (int, float))
        and isinstance(y, (int, float))
        and 0 <= x <= 1000
        and 0 <= y <= 1000
    )


def hit_entry(info: dict | None) -> tuple[WindowsHit, str] | None:
    if info is None:
        return None
    labels = tuple(info.get("labels") or ())
    risky = (text for text in labels if risky_control(text))
    label = next(risky, labels[0] if labels else "")
    runtime_id = tuple(info.get("runtime_id") or ())
    chain = tuple(tuple(item) for item in (info.get("chain") or ()) if item)
    if runtime_id and runtime_id not in chain:
        chain = (runtime_id, *chain)
    return (
        WindowsHit(
            runtime_id=runtime_id,
            chain=chain,
            disabled=bool(info.get("disabled")),
            is_page=bool(info.get("is_page")),
        ),
        label,
    )


class Window(int):
    """A window in front, and how often the user had clicked, typed or scrolled by then."""

    def __new__(cls, handle: int, generation: int) -> Window:
        window = super().__new__(cls, handle)
        window.generation = generation
        return window


@dataclass(frozen=True, kw_only=True)
class UnchangedUiaAttempt:
    kind: Literal["click", "type", "scroll"]
    window_handle: int
    point: tuple[int, int] | None
    text: str = ""


class DesktopPage:
    url = "desktop://windows"
    monitor: InputListeners | None = None
    # The window that the running action was planned on.
    target: Window | None = None
    background_window: bool = False
    task_window: int | None = None
    front_window_handle: int | None = None
    acting_since: float = 0.0
    last_point: tuple[int, int] | None = None
    last_unchanged_uia: UnchangedUiaAttempt | None = None

    def __init__(self, *, background_window: bool = False) -> None:
        # Per-monitor DPI awareness, so screenshot pixels and pointer coordinates are the same pixels.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        self.background_window = background_window
        self.mouse = DesktopMouse(guard=self.check_input)
        width, height = self.mouse.size
        # The model sees the screen at its own aspect ratio, 1280 wide.
        VIEWPORT["height"] = round(VIEWPORT["width"] * height / width)
        self.keyboard = DesktopKeyboard(guard=self.check_input)
        # Note (Jiaxin Deng): reading the control tree of a game costs 250 ms a step and always finds nothing.
        self.no_controls: set[int] = set()

    @staticmethod
    def has_task() -> bool:
        """Whether a task is running. The gateway sets it."""
        return False

    @property
    def is_behind(self) -> bool:
        """Whether the user works in another window while background mode follows the task window."""
        return (
            self.background_window
            and self.task_window is not None
            and self.front_window_handle != self.task_window
        )

    def followed_window(self, front: int) -> int:
        """Return the foreground window, or the pinned task window when background mode is active."""
        if not self.background_window:
            return front
        else:
            is_new = front != self.front_window_handle
            self.front_window_handle = front
        acted_at = self.monitor.acted_at if self.monitor is not None else None
        recently_acted = (
            self.acting_since > 0.0
            and time.monotonic() - self.acting_since <= APP_OPEN_WINDOW_SECONDS
        )
        is_opened = (
            is_new
            and recently_acted
            and acted_at is not None
            and acted_at < self.acting_since - USER_SWITCH_SECONDS
        )
        previous_task = self.task_window
        if not self.has_task():
            self.task_window = None
        elif (
            self.task_window is None
            or is_opened
            or not is_window_usable(self.task_window)
        ):
            self.task_window = front or None
        else:
            pass
        if self.task_window != previous_task:
            self.last_unchanged_uia = None
        else:
            pass
        followed = front if self.task_window is None else self.task_window
        if self.monitor is not None:
            self.monitor.task_process_id = (
                window_process_id(followed) if followed and followed != front else None
            )
        else:
            pass
        return followed

    def windows_on_screen(self, size: tuple[int, int]) -> str:
        """Tell the model when the screenshot isolates a background task window."""
        if self.is_behind and size[0] > 0 and size[1] > 0:
            return "\nThe user is working in another app, so the screenshot shows only the windows of this one."
        else:
            return ""

    @property
    def pointer_bar(self) -> BarProcess | None:
        return self.mouse.bar

    @pointer_bar.setter
    def pointer_bar(self, bar: BarProcess | None) -> None:
        self.mouse.bar = bar
        if self.monitor is not None:
            self.monitor.bar = bar
        else:
            pass

    def leave_system_prompts(self) -> None:
        """UAC, SmartScreen and credential dialogs are for the user alone: no picture and no act while Windows asks."""
        if is_secure_desktop():
            raise PlaywrightError(WINDOWS_SYSTEM_PROMPT_MESSAGE)
        else:
            pass
        front_window = user32.GetForegroundWindow() or 0
        front_pid = window_process_id(front_window) or 0
        front_class = window_class_name(front_window)
        snapshot_cache: list[dict[int, str] | None] = [None]
        if windows_system_asks(
            front_pid,
            on_screen_windows(),
            lambda pid: process_name(pid, snapshot_cache),
            front_class=front_class,
        ):
            raise PlaywrightError(WINDOWS_SYSTEM_PROMPT_MESSAGE)
        else:
            pass

    def has_user_acted(self, target: Window) -> bool:
        return self.monitor is not None and target.generation != self.monitor.generation

    def is_same_window(self, target: Window) -> bool:
        return self.foreground() == target

    async def wait_for_user(self, *, shares_keys: bool) -> None:
        self.followed_window(user32.GetForegroundWindow() or 0)
        if not self.is_behind:
            await wait_beside_user(
                self.monitor, user_holds_button, shares_keys=shares_keys
            )
        else:
            pass

    @contextmanager
    def acting_on(self, target: Window, *, beside_drag: bool = False) -> Iterator[None]:
        """Cuts the action inside short once the user clicks, types or scrolls."""
        if (
            not self.is_behind and user_holds_button() and not beside_drag
        ) or self.has_user_acted(target):
            raise UserActed()
        else:
            self.target, self.mouse.aim = target, None
        try:
            yield
        finally:
            self.target = None

    def check_input(self) -> None:
        self.leave_system_prompts()
        if self.target is not None and self.has_user_acted(self.target):
            raise UserActed()
        else:
            pass

    async def screenshot(
        self, type: str = "jpeg", quality: int = 70, timeout: float = 0
    ) -> bytes:
        self.leave_system_prompts()
        self.followed_window(user32.GetForegroundWindow() or 0)
        behind_window = self.task_window if self.is_behind else None

        def grab() -> tuple[bytes, tuple[int, int]]:
            if behind_window is not None:
                if user32.IsIconic(behind_window):
                    raise PlaywrightError(MINIMIZED_WINDOW_MESSAGE)
                else:
                    captured = capture_window_surface(behind_window)
                if captured is None:
                    raise PlaywrightError(
                        "Background window capture failed; bring the task window to the front"
                    )
                else:
                    screen = composite_window_capture(captured, self.mouse.size)
            else:
                try:
                    screen = ImageGrab.grab()
                except OSError as error:
                    self.leave_system_prompts()
                    raise PlaywrightError(f"Screen capture failed: {error}") from error
            image = screen.convert("RGB").resize(
                (VIEWPORT["width"], VIEWPORT["height"])
            )
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=quality)
            return buffer.getvalue(), screen.size

        # Note (Damon1934): a cancelled capture can finish in the worker after a newer frame has arrived.
        jpeg, self.mouse.size = await asyncio.to_thread(grab)
        # One that came meanwhile can be in the picture.
        self.leave_system_prompts()
        return jpeg

    async def wait_for_load_state(self, state: str, timeout: float = 0) -> None:
        pass

    def foreground(self) -> Window:
        # Read first: input while the window is read must not pass for input before it.
        generation = self.monitor.generation if self.monitor is not None else 0
        handle = self.followed_window(user32.GetForegroundWindow() or 0)
        return Window(handle, generation)

    async def title(self) -> str:
        return window_title(self.foreground()) or "Windows desktop"

    async def elements(self) -> list[dict]:
        """Read foreground controls and visible taskbar app buttons."""
        from gateway.desktop import uia

        window = self.foreground()
        loop = asyncio.get_running_loop()
        found = []
        if window and window not in self.no_controls:
            try:
                found = await loop.run_in_executor(uia.THREAD, uia.read, window)
            except (comtypes.COMError, OSError):
                pass
            else:
                if not found:
                    self.no_controls.add(window)
                else:
                    pass
        else:
            pass
        if self.is_behind:
            return found
        else:
            pass
        taskbar = user32.FindWindowW("Shell_TrayWnd", None)
        if not taskbar:
            return found
        else:
            try:
                buttons = await loop.run_in_executor(
                    uia.THREAD, uia.taskbar_controls, taskbar
                )
            except (comtypes.COMError, OSError):
                return found
        width_pixels, height_pixels = self.mouse.size
        for button in buttons:
            point = control_center(button["rect"])
            if (
                0 <= point[0] < width_pixels
                and 0 <= point[1] < height_pixels
                and taskbar_owns_point(taskbar, point)
            ):
                found.append(button)
            else:
                pass
        return found

    async def focused_label(self) -> str:
        """The name of the focused control, for judging whether Enter or Space would send something."""
        from gateway.desktop import uia

        try:
            return await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.focused
            )
        except Exception:
            return ""

    def screen_point(self, x: float, y: float) -> tuple[int, int]:
        width, height = self.mouse.size
        px = max(0, min(width - 1, int(x / 1000 * width)))
        py = max(0, min(height - 1, int(y / 1000 * height)))
        return px, py

    async def hit_point(self, x: object, y: object) -> tuple[WindowsHit, str] | None:
        if not on_grid(x, y):
            return None
        width, height = self.mouse.size
        if width <= 0 or height <= 0:
            return None
        from gateway.desktop import uia

        px, py = self.screen_point(x, y)
        try:
            if self.is_behind and self.task_window:
                info = await asyncio.get_running_loop().run_in_executor(
                    uia.THREAD, uia.hit_window_point, self.task_window, px, py
                )
            else:
                info = await asyncio.get_running_loop().run_in_executor(
                    uia.THREAD, uia.hit_point, px, py
                )
        except (comtypes.COMError, OSError):
            return None
        return hit_entry(info)

    async def hit_focused(self) -> tuple[WindowsHit, str] | None:
        from gateway.desktop import uia

        try:
            info = await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.hit_focused
            )
        except (comtypes.COMError, OSError):
            return None
        return hit_entry(info)

    async def action_hits(
        self, target: int, action: dict
    ) -> tuple[tuple[WindowsHit, str] | None, ...]:
        """Inspect the Windows UIA controls an action will press before confirmation or dispatch."""
        kind = action["action"]
        if kind in ("click", "double_click"):
            return (await self.hit_point(action.get("x"), action.get("y")),)
        if kind == "drag":
            start = await self.hit_point(action.get("x"), action.get("y"))
            end = await self.hit_point(action.get("to_x"), action.get("to_y"))
            return (start, end)
        if presses_focused(action):
            return (await self.hit_focused(),)
        return ()

    @staticmethod
    def same_hits(target: int, before: tuple, after: tuple) -> bool:
        """Whether the Windows controls hit after confirmation still match those approved."""
        if before == after:
            return True
        if len(before) != len(after):
            return False

        def is_same(first, second) -> bool:
            if first == second:
                return True
            if not (first and second):
                return False
            first_hit, first_label = first
            second_hit, second_label = second
            if first_hit.is_page or second_hit.is_page:
                return False
            if risky_control(second_label) and not risky_control(first_label):
                return False
            first_ids = set(first_hit.chain)
            if first_hit.runtime_id:
                first_ids.add(first_hit.runtime_id)
            second_ids = set(second_hit.chain)
            if second_hit.runtime_id:
                second_ids.add(second_hit.runtime_id)
            if first_ids and second_ids and not first_ids.isdisjoint(second_ids):
                return first_label == second_label or not (
                    first_label and second_label and risky_control(second_label)
                )
            return False

        return all(is_same(a, b) for a, b in zip(before, after, strict=True))

    def set_system_volume(self, percent: int, *, relative: bool = False) -> int:
        self.leave_system_prompts()
        try:
            return set_volume(percent, relative=relative)
        except comtypes.COMError as error:
            raise PlaywrightError(
                "Could not set the default Windows output volume"
            ) from error

    def set_system_mute(self, muted: bool) -> bool:
        self.leave_system_prompts()
        try:
            actual = set_muted(muted)
        except comtypes.COMError as error:
            raise PlaywrightError("Could not set Windows system mute") from error
        if actual != muted:
            raise PlaywrightError(
                "Windows system mute did not reach the requested state"
            )
        else:
            return actual

    async def click_taskbar_button(
        self, entry: dict, foreground: Window, can_click: Callable[[], bool]
    ) -> tuple[int, int]:
        from gateway.desktop import uia

        self.leave_system_prompts()
        if self.is_behind:
            return found
        else:
            pass
        taskbar = user32.FindWindowW("Shell_TrayWnd", None)
        point = control_center(entry["rect"])
        if not taskbar or not taskbar_owns_point(taskbar, point):
            raise PlaywrightError("The taskbar button is covered or has moved")
        else:
            pass
        try:
            matches = await asyncio.get_running_loop().run_in_executor(
                uia.THREAD,
                uia.taskbar_button_matches,
                point,
                entry["taskbar_id"],
                entry["taskbar_runtime_id"],
            )
        except comtypes.COMError:
            raise PlaywrightError("Could not verify the taskbar button") from None
        self.leave_system_prompts()
        if user_holds_button() or self.has_user_acted(foreground):
            raise UserActed()
        elif (
            not matches
            or not can_click()
            or self.foreground() != foreground
            or not taskbar_owns_point(taskbar, point)
        ):
            raise PlaywrightError("The taskbar button or foreground window changed")
        else:
            self.mouse.controller.position = point
        if self.mouse.controller.position != point:
            raise PlaywrightError("The pointer did not reach the taskbar button")
        else:
            self.mouse.controller.click(mouse.Button.left)
        dump(f"  taskbar click: {entry['name']} at {point}")
        return point

    async def open_app(self, name: str) -> None:
        name = name.strip()
        if len(name) >= 2 and name[0] == name[-1] == '"':
            name = name[1:-1].strip()
        else:
            pass
        if not name:
            raise PlaywrightError("No application name was supplied")
        self.leave_system_prompts()
        before = self.foreground()
        windows = await asyncio.to_thread(matching_windows, name)
        self.leave_system_prompts()
        if self.foreground() != before:
            raise PlaywrightError("Foreground window changed during application lookup")
        if before in windows:
            dump(f"  open app: already in foreground (window {before})")
            return
        if windows:
            window = windows[0]
            if user32.IsIconic(window):
                user32.ShowWindowAsync(window, SW_RESTORE)
            else:
                pass
            for attempt in range(2):
                self.leave_system_prompts()
                if attempt == 0:
                    user32.SetForegroundWindow(window)
                elif (
                    self.foreground() == before
                    and not user32.GetAsyncKeyState(VK_MENU) & 0x8000
                ):
                    # Note (CruxZhou): Windows can reject the first call from a background process until it sends input.
                    dump("  open app: retrying window activation with Alt")
                    with self.keyboard.controller.pressed(keyboard.Key.alt):
                        user32.SetForegroundWindow(window)
                else:
                    pass
                for _ in range(8):
                    active = self.foreground()
                    if active in windows and not user32.IsIconic(active):
                        self.leave_system_prompts()
                        dump(f"  open app: activated existing window {active}")
                        return
                    elif active not in (0, before) and active not in windows:
                        self.leave_system_prompts()
                        raise PlaywrightError(
                            "Foreground window changed while switching applications"
                        )
                    else:
                        await asyncio.sleep(0.05)
            self.leave_system_prompts()
            active = self.foreground()
            if active in windows and not user32.IsIconic(active):
                dump(f"  open app: activated existing window {active}")
                return
            elif active != before:
                raise PlaywrightError(
                    "Foreground window changed while switching applications"
                )
            else:
                pass
        # Note (Jiaxin Deng): through Start search, as a person would. A direct launch from this background process is
        # not allowed to take the foreground (Windows only flashes its taskbar button), so typing would land elsewhere.
        if user_holds_button():
            raise UserActed()
        else:
            dump(f"  open app: searching Start for {name}")
        await self.keyboard.press("win")
        start = self.foreground()
        if start in (0, before):
            raise PlaywrightError("Start search did not come to the front")
        else:
            pass
        await self.keyboard.type_keys(name)
        # Search needs a moment to list the app; an Enter that arrives first opens nothing.
        await asyncio.sleep(0.3)
        await self.keyboard.press("enter")
        for tick in range(40):
            await asyncio.sleep(0.1)
            self.leave_system_prompts()
            active = self.foreground()
            if active not in (before, start, 0):
                if (windows or app_name_key(name) in CHROMIUM_BROWSERS) and (
                    active not in await asyncio.to_thread(matching_windows, name)
                    or self.foreground() != active
                ):
                    continue
                else:
                    await asyncio.sleep(SETTLE_S)
                    self.leave_system_prompts()
                    return
            # Note (Jiaxin Deng): with a Chinese input method on, the first Enter only commits the letters into
            # the search box. Search still being in front means nothing launched, so Enter is safe to repeat.
            if tick in (12, 24) and self.foreground() == start:
                await self.keyboard.press("enter")
        raise PlaywrightError(f"{name} did not come to the front")

    def viewport_point(self, action: dict[str, object]) -> tuple[float, float]:
        x_value = float(action["x"])
        y_value = float(action["y"])
        return x_value / 1000 * VIEWPORT["width"], y_value / 1000 * VIEWPORT["height"]

    def require_foreground_send_input(self, target_handle: int) -> None:
        """Guard Layer 3 SendInput so it never steals focus or types into another user app."""
        if self.is_behind:
            raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
        else:
            actual_front = user32.GetForegroundWindow() or 0
        if target_handle and actual_front and actual_front != target_handle:
            raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
        else:
            pass

    def consume_uia_retry_escalation(
        self,
        kind: Literal["click", "type", "scroll"],
        target_handle: int,
        point: tuple[int, int] | None,
        text: str = "",
    ) -> bool:
        """Consume previous unchanged Layer 1 record and return True when the model retries the same target."""
        previous = self.last_unchanged_uia
        self.last_unchanged_uia = None
        if previous is None or previous.kind != kind or previous.window_handle != target_handle:
            return False
        elif kind == "type" and previous.text != text:
            return False
        elif previous.point is not None and point is not None:
            return (
                abs(previous.point[0] - point[0]) <= RETRY_ESCALATION_RADIUS_PIXELS
                and abs(previous.point[1] - point[1]) <= RETRY_ESCALATION_RADIUS_PIXELS
            )
        elif kind == "type":
            return True
        else:
            return False

    async def act(
        self,
        fence: Window,
        action: dict[str, object],
        entry: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Run a Windows action using Layer 1 UIA, Layer 2 PostMessage, then Layer 3 SendInput."""
        from gateway.desktop import uia

        self.leave_system_prompts()
        current = self.foreground()
        if int(current) != int(fence):
            raise PlaywrightError("Foreground window changed; action cancelled")
        else:
            target_handle = int(current)
            kind = str(action["action"])
            self.acting_since = time.monotonic()
        if kind == "open_app":
            self.last_unchanged_uia = None
            if self.is_behind:
                raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
            else:
                await self.open_app(str(action["name"]))
                if self.task_window is not None:
                    self.task_window = user32.GetForegroundWindow() or self.task_window
                else:
                    pass
                return {"execution_method": "open_app"}
        elif kind in ("click", "double_click"):
            pixel_x, pixel_y = self.screen_point(action["x"], action["y"])
            modifiers = str(action.get("modifiers") or "")
            expected_name = str(entry.get("name") or "") if entry is not None else ""
            skip_uia = self.consume_uia_retry_escalation(
                "click", target_handle, (pixel_x, pixel_y)
            )
            if kind == "click" and not modifiers and not skip_uia:
                uia_result = await asyncio.get_running_loop().run_in_executor(
                    uia.THREAD,
                    lambda: uia.execute_click_at(
                        target_handle, pixel_x, pixel_y, expected_name=expected_name
                    ),
                )
                if uia_result.status == "confirmed":
                    self.last_point = uia_result.desktop_point or (pixel_x, pixel_y)
                    return {
                        "execution_method": f"uia:{uia_result.pattern}",
                        "desktop_point": self.last_point,
                    }
                elif uia_result.status == "unchanged":
                    self.last_point = uia_result.desktop_point or (pixel_x, pixel_y)
                    self.last_unchanged_uia = UnchangedUiaAttempt(
                        kind="click",
                        window_handle=target_handle,
                        point=(pixel_x, pixel_y),
                    )
                    raise Unanswered(
                        f"{uia_result.detail}; repeating this click will escalate to the next input layer"
                    )
                elif uia_result.status == "unanswered":
                    self.last_point = uia_result.desktop_point or (pixel_x, pixel_y)
                    raise Unanswered(uia_result.detail)
                else:
                    pass
            else:
                pass
            if not modifiers:
                posted, detail = await asyncio.to_thread(
                    post_click,
                    target_handle,
                    pixel_x,
                    pixel_y,
                    double_click=kind == "double_click",
                )
                if posted:
                    self.last_point = (pixel_x, pixel_y)
                    dump(f"  {detail} at {(pixel_x, pixel_y)}")
                    return {
                        "execution_method": "post_message",
                        "desktop_point": self.last_point,
                    }
                else:
                    pass
            else:
                pass
            self.require_foreground_send_input(target_handle)
            vp_x, vp_y = self.viewport_point(action)
            with self.acting_on(fence):
                if modifiers:
                    held_keys = [resolve_key(name) for name in modifiers.split("+")]
                    pressed = []
                    try:
                        for key in held_keys:
                            self.keyboard.controller.press(key)
                            pressed.append(key)
                        await self.mouse.click(vp_x, vp_y)
                    finally:
                        for key in reversed(pressed):
                            self.keyboard.controller.release(key)
                elif kind == "double_click":
                    await self.mouse.dblclick(vp_x, vp_y)
                else:
                    await self.mouse.click(vp_x, vp_y)
            self.last_point = (pixel_x, pixel_y)
            return {"execution_method": "send_input", "desktop_point": self.last_point}
        elif kind in ("type", "append"):
            text = str(action["text"])
            point_x = self.last_point[0] if self.last_point is not None else None
            point_y = self.last_point[1] if self.last_point is not None else None
            skip_uia = self.consume_uia_retry_escalation(
                "type", target_handle, self.last_point, text=text
            )
            if kind == "type" and "\n" not in text and "\r" not in text and not skip_uia:
                uia_result = await asyncio.get_running_loop().run_in_executor(
                    uia.THREAD,
                    uia.execute_set_value_at,
                    target_handle,
                    point_x,
                    point_y,
                    text,
                )
                if uia_result.status == "confirmed":
                    return {"execution_method": "uia:value"}
                elif uia_result.status == "unchanged":
                    self.last_unchanged_uia = UnchangedUiaAttempt(
                        kind="type",
                        window_handle=target_handle,
                        point=self.last_point,
                        text=text,
                    )
                    raise Unanswered(
                        f"{uia_result.detail}; repeating this type will escalate to the next input layer"
                    )
                elif uia_result.status == "unanswered":
                    raise Unanswered(uia_result.detail)
                else:
                    pass
            else:
                pass
            posted, detail = await asyncio.to_thread(
                post_text, target_handle, point_x, point_y, text
            )
            if posted:
                dump(f"  {detail}")
                return {"execution_method": "post_message"}
            else:
                pass
            self.require_foreground_send_input(target_handle)
            with self.acting_on(fence):
                await self.keyboard.type(text)
            return {"execution_method": "send_input"}
        elif kind == "scroll":
            delta_y = float(action.get("dy", 0))
            if "x" in action and "y" in action:
                pixel_x, pixel_y = self.screen_point(action["x"], action["y"])
            elif self.last_point is not None:
                pixel_x, pixel_y = self.last_point
            else:
                width, height = self.mouse.size
                pixel_x, pixel_y = width // 2, height // 2
            skip_uia = self.consume_uia_retry_escalation(
                "scroll", target_handle, (pixel_x, pixel_y)
            )
            if not skip_uia:
                uia_result = await asyncio.get_running_loop().run_in_executor(
                    uia.THREAD,
                    uia.execute_scroll_at,
                    target_handle,
                    pixel_x,
                    pixel_y,
                    delta_y,
                )
                if uia_result.status == "confirmed":
                    self.last_point = (pixel_x, pixel_y)
                    return {
                        "execution_method": "uia:scroll",
                        "desktop_point": self.last_point,
                    }
                elif uia_result.status == "unchanged":
                    self.last_point = (pixel_x, pixel_y)
                    self.last_unchanged_uia = UnchangedUiaAttempt(
                        kind="scroll",
                        window_handle=target_handle,
                        point=(pixel_x, pixel_y),
                    )
                    raise Unanswered(
                        f"{uia_result.detail}; repeating this scroll will escalate to the next input layer"
                    )
                elif uia_result.status == "unanswered":
                    self.last_point = (pixel_x, pixel_y)
                    raise Unanswered(uia_result.detail)
                else:
                    pass
            else:
                pass
            posted, detail = await asyncio.to_thread(
                post_scroll, target_handle, pixel_x, pixel_y, delta_y
            )
            if posted:
                self.last_point = (pixel_x, pixel_y)
                dump(f"  {detail} at {(pixel_x, pixel_y)}")
                return {
                    "execution_method": "post_message",
                    "desktop_point": self.last_point,
                }
            else:
                pass
            self.require_foreground_send_input(target_handle)
            with self.acting_on(fence):
                if "x" in action and "y" in action:
                    self.mouse.move(*self.viewport_point(action))
                else:
                    pass
                await self.mouse.wheel(float(action.get("dx", 0)), delta_y)
            self.last_point = (pixel_x, pixel_y)
            return {"execution_method": "send_input", "desktop_point": self.last_point}
        elif kind == "drag":
            self.last_unchanged_uia = None
            self.require_foreground_send_input(target_handle)
            start_x = float(action["x"]) / 1000 * VIEWPORT["width"]
            start_y = float(action["y"]) / 1000 * VIEWPORT["height"]
            end_x = float(action["to_x"]) / 1000 * VIEWPORT["width"]
            end_y = float(action["to_y"]) / 1000 * VIEWPORT["height"]
            with self.acting_on(fence):
                await self.mouse.drag(start_x, start_y, end_x, end_y)
            self.last_point = self.screen_point(action["to_x"], action["to_y"])
            return {"execution_method": "send_input", "desktop_point": self.last_point}
        elif kind in ("key", "press_key", "enter", "backspace", "escape", "tab"):
            self.last_unchanged_uia = None
            combo = str(action["key"]) if kind in ("key", "press_key") else kind
            if is_system_shortcut(combo) and self.is_behind:
                raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
            else:
                pass
            if self.is_behind:
                point_x = self.last_point[0] if self.last_point is not None else None
                point_y = self.last_point[1] if self.last_point is not None else None
                posted, detail = await asyncio.to_thread(
                    post_key, target_handle, point_x, point_y, combo
                )
                if posted:
                    dump(f"  {detail}")
                    return {"execution_method": "post_message"}
                else:
                    raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
            else:
                self.require_foreground_send_input(target_handle)
                with self.acting_on(fence):
                    await self.keyboard.press(combo)
                return {"execution_method": "send_input"}
        elif kind == "hold":
            self.last_unchanged_uia = None
            self.require_foreground_send_input(target_handle)
            with self.acting_on(fence):
                keys = [str(item) for item in action.get("keys", ())]
                await self.keyboard.hold(keys, int(action["ms"]))
            return {"execution_method": "send_input"}
        else:
            self.last_unchanged_uia = None
            raise PlaywrightError(f"Unsupported Windows background action: {kind}")

    async def bring_to_front(self) -> None:
        pass

    async def evaluate(self, expression: str, argument: object = None) -> str:
        return ""

    async def goto(self, url: str, **options: object) -> None:
        raise PlaywrightError(
            "there is no goto on the desktop; use the mouse and the keyboard"
        )


WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
LLKHF_INJECTED = 0x10
VK_LBUTTON, VK_RBUTTON = 0x01, 0x02
# Enter and Space.
PRESSING_KEY_CODES = (0x0D, 0x20)
# Shift, Control, Alt and both Windows keys.
MODIFIER_KEY_CODES = (0x10, 0x11, VK_MENU, 0x5B, 0x5C)
LLMHF_INJECTED = 0x01
# Windows promotes a touch or pen contact to mouse messages whose extra information carries this signature
# (MI_WP_SIGNATURE in Microsoft's "System Events and Mouse Messages"). A touch or pen contact arrives flagged
# injected, like this program's own clicks through pynput, whose extra information is 0.
MI_WP_SIGNATURE = 0xFF515700
SIGNATURE_MASK = 0xFFFFFF00
MOUSE_WHEELS = (mouse.Listener.WM_MOUSEWHEEL, mouse.Listener.WM_MOUSEHWHEEL)
MOUSE_INTERRUPTS = (
    mouse.Listener.WM_LBUTTONDOWN,
    mouse.Listener.WM_RBUTTONDOWN,
    mouse.Listener.WM_MBUTTONDOWN,
    mouse.Listener.WM_XBUTTONDOWN,
    *MOUSE_WHEELS,
)


# These draw the candidates of the input methods of Windows, outside the program that the user types into.
INPUT_METHOD_PROGRAMS = {
    "textinputhost.exe",
    "chsime.exe",
    "chtime.exe",
    "jpnime.exe",
}


def is_user_pointer(event) -> bool:
    """Whether a mouse hook event is the user's: from a device, or a touch or pen contact, not other injected input."""
    return (
        not event.flags & LLMHF_INJECTED
        or ((event.dwExtraInfo or 0) & SIGNATURE_MASK) == MI_WP_SIGNATURE
    )


def user_holds_button() -> bool:
    """Whether a mouse button is down. Ask only when no action holds one."""
    return any(
        user32.GetAsyncKeyState(key) & 0x8000 for key in (VK_LBUTTON, VK_RBUTTON)
    )


def window_process_id(window: int | None) -> int | None:
    if not window:
        return None
    # WebView2 child windows belong to msedgewebview2.exe; the host client owns the top-level window.
    root = user32.GetAncestor(window, GA_ROOT) or window
    process_id = wintypes.DWORD()
    user32.GetWindowThreadProcessId(root, ctypes.byref(process_id))
    return process_id.value or None


def process_at(x: int, y: int) -> int | None:
    """The process whose window takes a click at this point; transparent windows do not count."""
    return window_process_id(user32.WindowFromPoint(wintypes.POINT(x, y)))


class InputListeners(tuple):
    """Started Windows input listeners that exempt the status bar, and one client process during prompts."""

    client_process_id: int | None
    bar: BarProcess | None
    # How often the user clicked, typed or scrolled, and when they last did that or moved the mouse.
    generation: int
    acted_at: float
    # When they last clicked, or pressed Enter or Space.
    pressed_at: float
    # False while the user has another shortcut for stopping, as in Voxt.
    escape_stops = not settings.supervised
    # Set while the user works in another app and background mode continues in the task process.
    task_process_id: int | None

    def __new__(cls, keyboard_listener, mouse_listener):
        instance = super().__new__(cls, (keyboard_listener, mouse_listener))
        instance.client_process_id = instance.bar = None
        instance.task_process_id = None
        instance.generation = 0
        instance.acted_at = instance.pressed_at = 0.0
        return instance

    def exempt_process_ids(self) -> set[int]:
        """The processes whose windows take input that is not a takeover."""
        bar_process_id = self.bar.window_process_id if self.bar is not None else None
        return {self.client_process_id, bar_process_id} - {None}


def on_physical_input(callback) -> InputListeners:
    """Count physical key presses, mouse clicks, taps and scrolling, and call callback(is_escape[, is_client_input])."""

    def count(is_client: bool, is_press: bool, is_elsewhere: bool = False) -> None:
        if not is_client:
            if not is_elsewhere:
                listeners.generation += 1
            else:
                pass
            listeners.acted_at = time.monotonic()
            if is_press and not is_elsewhere:
                listeners.pressed_at = listeners.acted_at
            else:
                pass
        else:
            pass

    def key_filter(message: int, data) -> bool:
        if message in (WM_KEYDOWN, WM_SYSKEYDOWN) and not data.flags & LLKHF_INJECTED:
            is_escape = data.vkCode == 0x1B and listeners.escape_stops
            is_press = data.vkCode in PRESSING_KEY_CODES
            exempt = listeners.exempt_process_ids()
            front_pid = (
                window_process_id(user32.GetForegroundWindow())
                if exempt or listeners.task_process_id is not None
                else None
            )
            is_client = not is_escape and front_pid in exempt
            is_elsewhere = (
                not is_escape
                and not is_client
                and listeners.task_process_id is not None
                and front_pid not in (None, listeners.task_process_id)
            )
            count(is_client, is_press, is_elsewhere)
            if exempt or is_elsewhere:
                callback(is_escape, is_client or is_elsewhere)
            else:
                callback(is_escape)
        else:
            pass
        return True

    def mouse_filter(message: int, data) -> bool:
        if message in MOUSE_INTERRUPTS and is_user_pointer(data):
            is_press = message not in MOUSE_WHEELS
            exempt = listeners.exempt_process_ids()
            process_id = (
                process_at(data.pt.x, data.pt.y)
                if exempt or listeners.task_process_id is not None
                else None
            )
            # A click on a candidate belongs to the text that the user is typing.
            is_client = bool(exempt) and (
                process_id in exempt
                or (
                    window_process_id(user32.GetForegroundWindow()) in exempt
                    and os.path.basename(process_executable(process_id) or "").lower()
                    in INPUT_METHOD_PROGRAMS
                )
            )
            is_elsewhere = (
                not is_client
                and listeners.task_process_id is not None
                and process_id not in (None, listeners.task_process_id)
            )
            count(is_client, is_press, is_elsewhere)
            if exempt or is_elsewhere:
                callback(False, is_client or is_elsewhere)
            else:
                callback(False)
        elif message == mouse.Listener.WM_MOUSEMOVE and is_user_pointer(data):
            # Moving the mouse alone is no input, but an action must not pull the pointer away meanwhile.
            listeners.acted_at = time.monotonic()
        else:
            pass
        return True

    listeners = InputListeners(
        keyboard.Listener(win32_event_filter=key_filter),
        mouse.Listener(win32_event_filter=mouse_filter),
    )
    for listener in listeners:
        listener.start()
    return listeners
