"""The real Windows desktop behind the subset of Playwright's Page API that the executor uses. Opt-in with --desktop."""

from __future__ import annotations

import asyncio
import ctypes
import io
import logging
import os
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import PureWindowsPath

import comtypes
from gateway.bar.state import BarProcess
from gateway.desktop.system_prompts import (
    WINDOWS_SYSTEM_PROMPT_MESSAGE,
    windows_system_asks,
)
from gateway.desktop.windows_volume import set_muted, set_volume
from gateway.executor.actions import split_shortcut
from gateway.executor.options import VIEWPORT, dump
from PIL import ImageGrab
from playwright.async_api import Error as PlaywrightError
from pynput import keyboard, mouse

# Windows animates menus and window switches; a screenshot taken sooner shows the old state and the model repeats itself.
SETTLE_S = 0.4
# How long a cancelled paste keeps its text on the clipboard for a Control+V still in flight.
PASTE_GRACE_S = 0.5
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
gdi32 = ctypes.windll.gdi32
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
kernel32.GlobalUnlock.restype = wintypes.BOOL
kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
kernel32.GlobalSize.restype, kernel32.GlobalSize.argtypes = ctypes.c_size_t, [
    wintypes.HGLOBAL
]
kernel32.GetLastError.restype, kernel32.GetLastError.argtypes = wintypes.DWORD, []
kernel32.SetLastError.restype, kernel32.SetLastError.argtypes = None, [wintypes.DWORD]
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
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD,
    wintypes.LPCWSTR,
    wintypes.LPCWSTR,
    wintypes.DWORD,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.HWND,
    wintypes.HMENU,
    wintypes.HINSTANCE,
    ctypes.c_void_p,
]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.GetClipboardOwner.restype = wintypes.HWND
user32.GetClipboardOwner.argtypes = []
user32.OpenClipboard.argtypes = [wintypes.HWND]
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
user32.EnumClipboardFormats.restype = wintypes.UINT
user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
gdi32.GetEnhMetaFileBits.restype = wintypes.UINT
gdi32.GetEnhMetaFileBits.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p]
gdi32.SetEnhMetaFileBits.restype = wintypes.HANDLE
gdi32.SetEnhMetaFileBits.argtypes = [wintypes.UINT, ctypes.c_char_p]
gdi32.DeleteEnhMetaFile.restype = wintypes.BOOL
gdi32.DeleteEnhMetaFile.argtypes = [wintypes.HANDLE]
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
UNICODE_TEXT = 13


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
# Windows history and cloud sync honor these formats. Third-party managers may ignore them.
UNRECORDED_CLIPBOARD_FORMATS = (
    "ExcludeClipboardContentFromMonitorProcessing",
    "CanIncludeInClipboardHistory",
    "CanUploadToCloudClipboard",
)
ENHANCED_METAFILE = 14
# Windows draws bitmap and palette again from a device-independent bitmap, and the metafile picture from an enhanced one.
REDRAWN_FORMATS = (
    (frozenset({8, 17}), frozenset({2, 9})),
    (frozenset({ENHANCED_METAFILE}), frozenset({3})),
)
# Only self-contained formats can be replayed without the copying app or a live OLE data object.
FILE_DROP = 15
STANDARD_CLIPBOARD_FORMATS = frozenset(
    {1, 7, 8, UNICODE_TEXT, ENHANCED_METAFILE, FILE_DROP, 16, 17}
)
REGISTERED_CLIPBOARD_FORMATS = ("HTML Format", "Rich Text Format", "PNG")
COPY_OR_LINK_EFFECTS = frozenset({1, 4, 5})
CLIPBOARD_API_ERRORS = (OSError, ctypes.ArgumentError, MemoryError)
# GlobalSize can include padding. Ask Windows to zero the allocation before sharing it.
GHND = 0x0042
# A bigger clipboard is refused rather than copied out and back in around every text typed.
CLIPBOARD_COPY_LIMIT_BYTES = 256 * 1024 * 1024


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


@dataclass(frozen=True, repr=False)
class ClipboardSnapshot:
    privacy_formats: tuple[int, ...]
    formats: list[tuple[int, bytes]]


class ClipboardReleaseError(PlaywrightError):
    """Windows could not release an untransferred clipboard handle."""


def unlock_clipboard_memory(handle: int) -> None:
    # Zero is also success when our lock was the last one.
    for _ in range(2):
        kernel32.SetLastError(0)
        if kernel32.GlobalUnlock(handle) or not kernel32.GetLastError():
            return
        else:
            pass
    raise PlaywrightError("could not unlock clipboard memory")


def write_clipboard_bytes(format_id: int, payload: bytes) -> None:
    is_metafile = format_id == ENHANCED_METAFILE
    handle = (
        gdi32.SetEnhMetaFileBits(len(payload), payload)
        if is_metafile
        else kernel32.GlobalAlloc(GHND, len(payload))
    )
    if not handle:
        raise PlaywrightError(
            "could not rebuild the copied picture"
            if is_metafile
            else "could not allocate clipboard memory"
        )
    else:
        pass
    transferred = False
    try:
        if not is_metafile:
            locked = kernel32.GlobalLock(handle)
            if not locked:
                raise PlaywrightError("could not lock clipboard memory")
            else:
                try:
                    ctypes.memmove(locked, payload, len(payload))
                finally:
                    unlock_clipboard_memory(handle)
        else:
            pass
        transferred = bool(user32.SetClipboardData(format_id, handle))
        if not transferred:
            raise PlaywrightError("could not write to the clipboard")
        else:
            pass
    finally:
        if not transferred:
            # Retry only a reported failure. A native exception leaves the handle state uncertain.
            for _ in range(2):
                try:
                    released = (
                        gdi32.DeleteEnhMetaFile(handle)
                        if is_metafile
                        else not kernel32.GlobalFree(handle)
                    )
                except CLIPBOARD_API_ERRORS as error:
                    raise ClipboardReleaseError(
                        "could not release clipboard memory"
                    ) from error
                if released:
                    break
                else:
                    pass
            else:
                raise ClipboardReleaseError("could not release clipboard memory")
        else:
            pass


def write_clipboard_formats(snapshot: ClipboardSnapshot) -> list[int]:
    """Restore privacy markers first, then attempt every independent content format."""
    refused = []
    release_failed = False
    for format_id, payload in snapshot.formats:
        try:
            write_clipboard_bytes(format_id, payload)
        except (PlaywrightError, *CLIPBOARD_API_ERRORS) as error:
            if format_id in snapshot.privacy_formats:
                raise PlaywrightError(
                    "could not restore a clipboard privacy marker, so the original content was withheld"
                ) from error
            else:
                refused.append(format_id)
                release_failed |= isinstance(error, ClipboardReleaseError)
    if release_failed:
        raise PlaywrightError(
            "not everything that was copied could be put back and Windows could not release clipboard memory"
        )
    else:
        return refused


def clipboard_refusal(reason: str) -> PlaywrightError:
    return PlaywrightError(
        f"Cannot safely preserve the clipboard: {reason}. Nothing was typed and the clipboard was left as it was; tell the user."
    )


def copy_clipboard_formats(cancelled: threading.Event) -> ClipboardSnapshot:
    """Copy only formats we can restore without the original clipboard owner."""
    privacy_formats = tuple(
        user32.RegisterClipboardFormatW(name) for name in UNRECORDED_CLIPBOARD_FORMATS
    )
    if not all(privacy_formats):
        raise clipboard_refusal("Windows could not register a clipboard privacy marker")
    else:
        pass
    format_ids = []
    kernel32.SetLastError(0)
    format_id = user32.EnumClipboardFormats(0)
    while format_id:
        format_ids.append(format_id)
        format_id = user32.EnumClipboardFormats(format_id)
    if kernel32.GetLastError():
        raise clipboard_refusal("Windows could not list what is on it")
    else:
        pass
    redrawn = set().union(
        *(made for sources, made in REDRAWN_FORMATS if sources.intersection(format_ids))
    )
    copied_ids = [format_id for format_id in format_ids if format_id not in redrawn]
    supported = STANDARD_CLIPBOARD_FORMATS.union(privacy_formats)
    drop_effect = None
    if FILE_DROP in copied_ids:
        drop_effect = user32.RegisterClipboardFormatW("Preferred DropEffect")
        supported = supported.union(
            {drop_effect, user32.RegisterClipboardFormatW("Shell IDList Array")}
        )
    else:
        pass
    if not supported.issuperset(copied_ids):
        supported = supported.union(
            user32.RegisterClipboardFormatW(name)
            for name in REGISTERED_CLIPBOARD_FORMATS
        )
    else:
        pass
    if not supported.issuperset(copied_ids):
        raise clipboard_refusal("it holds data that only the app it came from can keep")
    else:
        pass
    formats = []
    copied_bytes = 0
    # A marker rejected during rollback or restore must never expose a preceding payload.
    copied_ids.sort(key=lambda format_id: format_id not in privacy_formats)
    for format_id in copied_ids:
        if cancelled.is_set():
            raise asyncio.CancelledError
        else:
            pass
        # An app that renders a format only on request renders it now, while it still owns the clipboard.
        handle = user32.GetClipboardData(format_id)
        if not handle:
            size = 0
        elif format_id == ENHANCED_METAFILE:
            size = gdi32.GetEnhMetaFileBits(handle, 0, None)
        else:
            size = kernel32.GlobalSize(handle)
        copied_bytes += size
        if not size:
            payload = None
        elif copied_bytes > CLIPBOARD_COPY_LIMIT_BYTES:
            raise clipboard_refusal(
                f"it holds more than {CLIPBOARD_COPY_LIMIT_BYTES >> 20} MiB"
            )
        elif format_id == ENHANCED_METAFILE:
            bits = ctypes.create_string_buffer(size)
            read = gdi32.GetEnhMetaFileBits(handle, size, bits)
            payload = bits.raw if read == size else None
        elif locked := kernel32.GlobalLock(handle):
            try:
                payload = ctypes.string_at(locked, size)
            finally:
                unlock_clipboard_memory(handle)
        else:
            payload = None
        if payload is None:
            raise clipboard_refusal("the app it came from did not hand over all of it")
        elif format_id == drop_effect and (
            len(payload) < 4
            or int.from_bytes(payload[:4], "little") not in COPY_OR_LINK_EFFECTS
        ):
            # A move can require notifying the original data object to finish the cut.
            raise clipboard_refusal(
                "it holds a file transfer that requires the copying app"
            )
        else:
            formats.append((format_id, payload))
    return ClipboardSnapshot(privacy_formats, formats)


# The clipboard is shared even by keyboards belonging to different tasks.
CLIPBOARD_IN_USE = threading.Lock()
HWND_MESSAGE = -3


@contextmanager
def open_clipboard(window: int | None) -> Iterator[None]:
    for _ in range(20):
        if user32.OpenClipboard(window):
            break
        else:
            time.sleep(0.01)
    else:
        raise PlaywrightError("the clipboard is busy")
    try:
        yield
    finally:
        # A failed close can leave every other application locked out.
        for _ in range(2):
            try:
                if user32.CloseClipboard():
                    break
                else:
                    pass
            except CLIPBOARD_API_ERRORS:
                continue
        else:
            raise PlaywrightError(
                "could not close the clipboard, its contents and availability are uncertain"
            )


def prepare_clipboard(
    cancelled: threading.Event,
) -> tuple[ClipboardSnapshot, int, int | None]:
    """Materialize delayed formats without giving the worker permission to write."""
    if cancelled.is_set():
        raise asyncio.CancelledError
    else:
        pass
    with open_clipboard(None):
        previous = copy_clipboard_formats(cancelled)
        sequence = user32.GetClipboardSequenceNumber()
        if not sequence:
            raise clipboard_refusal("Windows did not identify the copy")
        else:
            return previous, sequence, user32.GetClipboardOwner()


def put_back_clipboard(previous: ClipboardSnapshot) -> None:
    try:
        emptied = user32.EmptyClipboard()
    except CLIPBOARD_API_ERRORS as error:
        raise PlaywrightError(
            "what was copied could not be put back: failed to clear the clipboard"
        ) from error
    if not emptied:
        raise PlaywrightError(
            "what was copied could not be put back: the clipboard could not be emptied"
        )
    elif write_clipboard_formats(previous):
        raise PlaywrightError("not everything that was copied could be put back")
    else:
        pass


async def swap_clipboard(text: str, window: int) -> ClipboardSnapshot:
    pasted = text.encode("utf-16-le") + b"\x00\x00"
    cancelled = threading.Event()
    try:
        previous, sequence, owner = await asyncio.to_thread(
            prepare_clipboard, cancelled
        )
    finally:
        cancelled.set()
    with open_clipboard(window):
        if (
            user32.GetClipboardSequenceNumber() != sequence
            or user32.GetClipboardOwner() != owner
        ):
            raise PlaywrightError("Clipboard changed before paste")
        elif not user32.EmptyClipboard():
            raise PlaywrightError("could not clear the clipboard")
        else:
            pass
        try:
            for format_id in previous.privacy_formats:
                write_clipboard_bytes(format_id, DWORD_ZERO)
            write_clipboard_bytes(UNICODE_TEXT, pasted)
        except (PlaywrightError, *CLIPBOARD_API_ERRORS) as error:
            try:
                put_back_clipboard(previous)
            except PlaywrightError as rollback:
                raise PlaywrightError(f"Nothing was typed, and {rollback}") from error
            raise PlaywrightError(
                f"Nothing was typed. The copy was restored after a write failure: {error}"
            ) from error
    return previous


def restore_clipboard(previous: ClipboardSnapshot, window: int, sequence: int) -> None:
    """Only replace our own temporary item, under the open clipboard lock."""
    try:
        with open_clipboard(window):
            if user32.GetClipboardOwner() != window:
                return
            elif not sequence or not (current := user32.GetClipboardSequenceNumber()):
                raise PlaywrightError(
                    "clipboard ownership uncertain, original copy was not restored"
                )
            elif current != sequence:
                raise PlaywrightError(
                    "clipboard changed, original copy was not restored"
                )
            else:
                put_back_clipboard(previous)
    except CLIPBOARD_API_ERRORS as error:
        raise PlaywrightError(
            "the original copy could not be restored reliably"
        ) from error


HOVER_S = 0.15
HOLD_S = 0.08
# A click chained to the next one (a card, then its target) needs no settling; the executor settles before it looks.
CLICK_SETTLE_S = 0.05
DRAG_STEP_COUNT = 16
DRAG_STEP_S = 0.01
SCROLL_PIXELS_PER_STEP = 100


class DesktopMouse:
    def __init__(self, guard: Callable[[], None] | None = None) -> None:
        self.controller = mouse.Controller()
        self.size = ImageGrab.grab().size
        self.guard = guard
        self.is_held = False
        self.bar: BarProcess | None = None

    def check_guard(self) -> None:
        if self.guard is not None:
            self.guard()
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
        self.controller.position = self.point(x, y)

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
        self.check_guard()
        self.hold()
        try:
            await asyncio.sleep(HOLD_S)
        finally:
            self.let_go()
        await asyncio.sleep(CLICK_SETTLE_S)

    async def dblclick(self, x: float, y: float) -> None:
        self.move(x, y)
        async with self.bar_out_of_the_way():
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
        self.check_guard()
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
        self.check_guard()
        steps_x, steps_y = scroll_steps(dx), -scroll_steps(dy)
        async with self.bar_out_of_the_way():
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


@dataclass
class ClipboardPaste:
    sequence: int
    window: int
    outcome: str = ""


class DesktopKeyboard:
    def __init__(self, guard: Callable[[], None] | None = None) -> None:
        self.controller = keyboard.Controller()
        self.guard = guard
        self.active_paste: ClipboardPaste | None = None

    def check_guard(self) -> None:
        if self.guard is not None:
            self.guard()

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
        paste = self.active_paste if combo == "control+v" else None
        with ExitStack() as releases:
            for key in keys:
                # Guard checks and even Control-down can run other application code before V.
                if paste and (
                    user32.GetClipboardSequenceNumber() != paste.sequence
                    or user32.GetClipboardOwner() != paste.window
                ):
                    raise PlaywrightError("Clipboard changed before paste")
                elif paste and key == "v":
                    paste.outcome = "Paste may have been sent"
                else:
                    pass
                self.controller.press(key)
                releases.callback(self.controller.release, key)
            if paste:
                paste.outcome = "Paste shortcut sent"
            else:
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
        if not CLIPBOARD_IN_USE.acquire(blocking=False):
            raise PlaywrightError("Another paste is still in progress")
        try:
            # EmptyClipboard needs a non-null window for SetClipboardData to succeed.
            window = user32.CreateWindowExW(
                0, "STATIC", None, 0, 0, 0, 0, 0, HWND_MESSAGE, None, None, None
            )
            if not window:
                raise clipboard_refusal("could not create a clipboard owner")
            else:
                try:
                    await self.paste(text, window, before_window, before_runtime_id)
                finally:
                    try:
                        destroyed = user32.DestroyWindow(window)
                    except CLIPBOARD_API_ERRORS:
                        destroyed = False
                    if not destroyed:
                        logging.error("Could not release the clipboard owner window")
                    else:
                        pass
        except CLIPBOARD_API_ERRORS as error:
            raise PlaywrightError(
                "Windows clipboard operation failed. Check the clipboard before continuing."
            ) from error
        finally:
            CLIPBOARD_IN_USE.release()

    async def paste(
        self,
        text: str,
        window: int,
        before_window: int,
        before_runtime_id: tuple[int, ...],
    ) -> None:
        previous = await swap_clipboard(text, window)
        # Closing can synthesize legacy text formats, so sample afterwards and verify the private owner.
        paste = ClipboardPaste(0, window)
        attempted = False
        try:
            paste.sequence = user32.GetClipboardSequenceNumber()
            self.check_guard()
            after_window, after_runtime_id = await self.check_focus()
            if (before_window and after_window != before_window) or (
                before_runtime_id
                and after_runtime_id
                and after_runtime_id != before_runtime_id
            ):
                raise PlaywrightError("Text focus changed before paste")
            elif (
                not paste.sequence
                or user32.GetClipboardSequenceNumber() != paste.sequence
                or user32.GetClipboardOwner() != window
            ):
                raise PlaywrightError("Clipboard changed before paste")
            else:
                attempted = True
                self.active_paste = paste
                try:
                    await self.press("control+v")
                except (
                    PlaywrightError,
                    RuntimeError,
                    ValueError,
                    *CLIPBOARD_API_ERRORS,
                ) as error:
                    if paste.outcome:
                        await asyncio.sleep(PASTE_GRACE_S)
                        raise PlaywrightError(
                            f"{paste.outcome}. Check the field and do not retry automatically."
                        ) from error
                    elif isinstance(error, PlaywrightError):
                        raise
                    else:
                        raise PlaywrightError(
                            "The shortcut failed before V was pressed. Nothing was pasted."
                        ) from error
                finally:
                    self.active_paste = None
                paste.outcome = "Paste shortcut sent"
        except asyncio.CancelledError as cancelled:
            if attempted:
                cancelled.add_note(
                    "Paste may have been sent. Check the field before retrying."
                )
                await asyncio.sleep(PASTE_GRACE_S)
            else:
                pass
            raise
        finally:
            pending = sys.exception()
            try:
                restore_clipboard(previous, window, paste.sequence)
            except PlaywrightError as error:
                message = f"Clipboard restore failed: {error}"
                if isinstance(pending, asyncio.CancelledError):
                    pending.add_note(message)
                    logging.error(message)
                elif paste.outcome:
                    raise PlaywrightError(
                        f"{paste.outcome}. Check the field and do not retry automatically. {message}"
                    ) from error
                else:
                    raise PlaywrightError(f"Nothing was typed. {message}") from error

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


class DesktopPage:
    url = "desktop://windows"

    def __init__(self) -> None:
        # Per-monitor DPI awareness, so screenshot pixels and pointer coordinates are the same pixels.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        self.mouse = DesktopMouse(guard=self.leave_system_prompts)
        width, height = self.mouse.size
        # The model sees the screen at its own aspect ratio, 1280 wide.
        VIEWPORT["height"] = round(VIEWPORT["width"] * height / width)
        self.keyboard = DesktopKeyboard(guard=self.leave_system_prompts)
        # Note (Jiaxin Deng): reading the control tree of a game costs 250 ms a step and always finds nothing.
        self.no_controls: set[int] = set()
        self.monitor: InputListeners | None = None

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
        front_window = self.foreground()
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

    async def screenshot(
        self, type: str = "jpeg", quality: int = 70, timeout: float = 0
    ) -> bytes:
        self.leave_system_prompts()

        def grab() -> tuple[bytes, tuple[int, int]]:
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

    def foreground(self) -> int:
        return user32.GetForegroundWindow() or 0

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
        self, entry: dict, foreground: int, can_click: Callable[[], bool]
    ) -> tuple[int, int]:
        from gateway.desktop import uia

        self.leave_system_prompts()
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
        if (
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
LLMHF_INJECTED = 0x01
# Windows promotes a touch or pen contact to mouse messages whose extra information carries this signature
# (MI_WP_SIGNATURE in Microsoft's "System Events and Mouse Messages"). A touch or pen contact arrives flagged
# injected, like this program's own clicks through pynput, whose extra information is 0.
MI_WP_SIGNATURE = 0xFF515700
SIGNATURE_MASK = 0xFFFFFF00
MOUSE_INTERRUPTS = (
    mouse.Listener.WM_LBUTTONDOWN,
    mouse.Listener.WM_RBUTTONDOWN,
    mouse.Listener.WM_MBUTTONDOWN,
    mouse.Listener.WM_XBUTTONDOWN,
    mouse.Listener.WM_MOUSEWHEEL,
    mouse.Listener.WM_MOUSEHWHEEL,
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

    def __new__(cls, keyboard_listener, mouse_listener):
        instance = super().__new__(cls, (keyboard_listener, mouse_listener))
        instance.client_process_id = instance.bar = None
        return instance

    def exempt_process_ids(self) -> set[int]:
        """The processes whose windows take input that is not a takeover."""
        bar_process_id = self.bar.window_process_id if self.bar is not None else None
        return {self.client_process_id, bar_process_id} - {None}


def on_physical_input(callback) -> InputListeners:
    """Call callback(is_escape[, is_client_input]) for physical key presses, mouse clicks, taps and scrolling."""

    def key_filter(message: int, data) -> bool:
        if message in (WM_KEYDOWN, WM_SYSKEYDOWN) and not data.flags & LLKHF_INJECTED:
            is_escape = data.vkCode == 0x1B
            if exempt := listeners.exempt_process_ids():
                is_client = (
                    not is_escape
                    and window_process_id(user32.GetForegroundWindow()) in exempt
                )
                callback(is_escape, is_client)
            else:
                callback(is_escape)
        else:
            pass
        return True

    def mouse_filter(message: int, data) -> bool:
        if message in MOUSE_INTERRUPTS and is_user_pointer(data):
            if exempt := listeners.exempt_process_ids():
                process_id = process_at(data.pt.x, data.pt.y)
                # A click on a candidate belongs to the text that the user is typing.
                is_client = process_id in exempt or (
                    window_process_id(user32.GetForegroundWindow()) in exempt
                    and os.path.basename(process_executable(process_id) or "").lower()
                    in INPUT_METHOD_PROGRAMS
                )
                callback(False, is_client)
            else:
                callback(False)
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
