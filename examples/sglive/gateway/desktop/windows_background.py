"""Pinned window group capture and UIA COM error classification for Windows background mode."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import numpy as np
from PIL import Image

LPARAM = ctypes.c_ssize_t
if sys.platform == "win32":
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    try:
        dwmapi = ctypes.WinDLL("dwmapi")
    except OSError:
        dwmapi = None
    ENUM_WINDOWS_CALLBACK = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, LPARAM)
else:
    user32 = SimpleNamespace()
    gdi32 = SimpleNamespace()
    dwmapi = None
    ENUM_WINDOWS_CALLBACK = ctypes.CFUNCTYPE(wintypes.BOOL, wintypes.HWND, LPARAM)

PW_RENDERFULLCONTENT = 0x00000002
BI_RGB = 0
DIB_RGB_COLORS = 0
GW_OWNER = 4
GA_ROOT = 2
GWL_STYLE = -16
WS_POPUP = 0x80000000
WS_CAPTION = 0x00C00000
DWMWA_CLOAKED = 14
MAX_OWNER_DEPTH = 8

# Top-level popup menu and dropdown classes that may have GW_OWNER == 0 while belonging to the task thread.
POPUP_MENU_CLASSES = frozenset(
    {
        "#32768",
        "ComboLBox",
        "Xaml_WindowedPopupClass",
        "DropDown",
        "SysShadow",
    }
)


def signed_hresult(code: int) -> int:
    """Convert an unsigned 32-bit HRESULT hex constant to Python's signed COMError.hresult."""
    return code - 0x100000000 if code >= 0x80000000 else code


# Exact HRESULT values from Windows UIAutomationCoreApi.h and WinError.h.
E_NOTIMPL = signed_hresult(0x80004001)
E_NOINTERFACE = signed_hresult(0x80004002)
COR_E_INVALIDOPERATION = signed_hresult(0x80131509)
UIA_E_ELEMENTNOTENABLED = signed_hresult(0x80040200)
UIA_E_ELEMENTNOTAVAILABLE = signed_hresult(0x80040201)
UIA_E_NOCLICKABLEPOINT = signed_hresult(0x80040202)
UIA_E_PROXYASSEMBLYNOTLOADED = signed_hresult(0x80040203)
UIA_E_NOTSUPPORTED = signed_hresult(0x80040204)
UIA_E_TIMEOUT = signed_hresult(0x80131505)

UIA_UNSUPPORTED_HRESULTS = frozenset(
    {E_NOTIMPL, E_NOINTERFACE, COR_E_INVALIDOPERATION, UIA_E_NOTSUPPORTED}
)
UIA_DISABLED_HRESULTS = frozenset({UIA_E_ELEMENTNOTENABLED})
UIA_DISAPPEARED_HRESULTS = frozenset({UIA_E_ELEMENTNOTAVAILABLE})

ActionStatus = Literal[
    "confirmed",
    "unsupported",
    "disabled",
    "password",
    "unavailable",
    "unanswered",
]


@dataclass(frozen=True, kw_only=True)
class UiaActionResult:
    status: ActionStatus
    pattern: str
    detail: str
    desktop_point: tuple[int, int] | None = None


def classify_com_hresult(
    hresult: int, *, after_invoke: bool = False
) -> Literal["unsupported", "disabled", "unavailable", "unanswered"]:
    """Classify UIA COM HRESULTs accurately per UIAutomationCoreApi.h."""
    if hresult in UIA_UNSUPPORTED_HRESULTS:
        return "unsupported"
    elif hresult in UIA_DISABLED_HRESULTS:
        return "disabled"
    elif hresult in UIA_DISAPPEARED_HRESULTS:
        # A control that vanishes during Invoke/Toggle/Select likely closed because the action ran.
        return "unanswered" if after_invoke else "unavailable"
    else:
        return "unanswered"


class BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BitmapInfo(ctypes.Structure):
    _fields_ = [("bmiHeader", BitmapInfoHeader), ("bmiColors", wintypes.DWORD * 3)]


class GuiThreadInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


if sys.platform == "win32":
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetWindow.restype = wintypes.HWND
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = wintypes.LONG
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GuiThreadInfo)]
    user32.GetGUIThreadInfo.restype = wintypes.BOOL
    user32.EnumWindows.argtypes = [ENUM_WINDOWS_CALLBACK, LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(BitmapInfo),
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    if dwmapi is not None:
        dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
    else:
        pass
else:
    pass


@dataclass(frozen=True, kw_only=True)
class CapturedWindow:
    image: Image.Image
    window_bounds: tuple[int, int, int, int]


def read_window_class(window_handle: int) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    length = user32.GetClassNameW(window_handle, buffer, 256)
    if length > 0:
        return buffer.value[:length]
    else:
        return ""


def read_window_bounds(window_handle: int) -> tuple[int, int, int, int] | None:
    rectangle = wintypes.RECT()
    if user32.GetWindowRect(window_handle, ctypes.byref(rectangle)):
        return rectangle.left, rectangle.top, rectangle.right, rectangle.bottom
    else:
        return None


def read_window_thread_and_pid(window_handle: int) -> tuple[int, int]:
    pid = wintypes.DWORD(0)
    thread_id = int(user32.GetWindowThreadProcessId(window_handle, ctypes.byref(pid)))
    return thread_id, int(pid.value)


def is_window_cloaked(window_handle: int) -> bool:
    if dwmapi is None:
        return False
    else:
        cloaked = wintypes.DWORD(0)
        status = dwmapi.DwmGetWindowAttribute(
            window_handle, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        return status == 0 and bool(cloaked.value)


def is_window_usable(window_handle: int) -> bool:
    if not window_handle:
        return False
    else:
        return bool(
            user32.IsWindow(window_handle) and user32.IsWindowVisible(window_handle)
        )


def is_owned_by_window(candidate: int, root_handle: int) -> bool:
    """Return whether candidate belongs to root_handle's GW_OWNER chain."""
    current = candidate
    for _ in range(MAX_OWNER_DEPTH):
        owner = int(user32.GetWindow(current, GW_OWNER) or 0)
        if not owner or owner == current:
            return False
        elif owner == root_handle:
            return True
        else:
            current = owner
    return False


def is_window_popup_or_menu(
    candidate: int, task_thread: int, candidate_thread: int
) -> bool:
    """Return whether an unowned same-process window is a transient menu or popup for the task thread."""
    class_name = read_window_class(candidate)
    if class_name in POPUP_MENU_CLASSES:
        return True
    else:
        style = int(user32.GetWindowLongW(candidate, GWL_STYLE))
    is_captionless_popup = bool(style & WS_POPUP) and not bool(style & WS_CAPTION)
    return candidate_thread == task_thread and is_captionless_popup


def collect_pinned_windows(task_window: int) -> tuple[int, ...]:
    """Return task_window and its own visible dialogs and menus in front-to-back Z-order."""
    if not is_window_usable(task_window):
        return ()
    else:
        task_thread, task_pid = read_window_thread_and_pid(task_window)
        ordered: list[int] = []

    @ENUM_WINDOWS_CALLBACK
    def visit(candidate: int, _unused: int) -> bool:
        handle = int(candidate)
        if not is_window_usable(handle) or user32.IsIconic(handle) or is_window_cloaked(handle):
            return True
        else:
            bounds = read_window_bounds(handle)
        if bounds is None or bounds[2] - bounds[0] <= 1 or bounds[3] - bounds[1] <= 1:
            return True
        elif handle == task_window:
            ordered.append(handle)
            return True
        else:
            candidate_thread, candidate_pid = read_window_thread_and_pid(handle)
        if candidate_pid != task_pid:
            return True
        elif is_owned_by_window(handle, task_window) or is_window_popup_or_menu(
            handle, task_thread, candidate_thread
        ):
            ordered.append(handle)
        else:
            pass
        return True

    user32.EnumWindows(visit, 0)
    if not ordered and not user32.IsIconic(task_window):
        return (task_window,)
    else:
        return tuple(ordered)


def find_task_process_window(task_pid: int) -> int | None:
    """Find a visible main window still belonging to task_pid when its previous window closes."""
    if not task_pid:
        return None
    else:
        candidates: list[int] = []

    @ENUM_WINDOWS_CALLBACK
    def visit(candidate: int, _unused: int) -> bool:
        handle = int(candidate)
        if not is_window_usable(handle) or user32.IsIconic(handle) or is_window_cloaked(handle):
            return True
        else:
            _thread_id, candidate_pid = read_window_thread_and_pid(handle)
        if candidate_pid != task_pid:
            return True
        else:
            bounds = read_window_bounds(handle)
        if bounds is None or bounds[2] - bounds[0] <= 1 or bounds[3] - bounds[1] <= 1:
            return True
        else:
            owner = int(user32.GetWindow(handle, GW_OWNER) or 0)
            class_name = read_window_class(handle)
            if owner == 0 and class_name not in POPUP_MENU_CLASSES:
                candidates.append(handle)
                return False
            else:
                return True

    user32.EnumWindows(visit, 0)
    if candidates:
        return candidates[0]
    else:
        return None


def root_window_handle(window_handle: int) -> int:
    if not window_handle:
        return 0
    else:
        return int(user32.GetAncestor(window_handle, GA_ROOT) or window_handle)


def focused_child_hwnd(window_handle: int) -> int | None:
    """Read a background window's thread-local focused child HWND via GetGUIThreadInfo."""
    if not is_window_usable(window_handle):
        return None
    else:
        thread_id, _pid = read_window_thread_and_pid(window_handle)
    if not thread_id:
        return None
    else:
        info = GuiThreadInfo()
        info.cbSize = ctypes.sizeof(GuiThreadInfo)
    if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
        return None
    else:
        focused = int(info.hwndFocus or 0)
    if not focused or focused == window_handle:
        return None
    else:
        root = int(user32.GetAncestor(focused, GA_ROOT) or focused)
        return focused if root == window_handle else None


def capture_window_surface(window_handle: int) -> CapturedWindow | None:
    """Capture an occluded but non-minimized window with PrintWindow PW_RENDERFULLCONTENT."""
    if not is_window_usable(window_handle) or user32.IsIconic(window_handle):
        return None
    else:
        bounds = read_window_bounds(window_handle)
    if bounds is None:
        return None
    else:
        left, top, right, bottom = bounds
        width = right - left
        height = bottom - top
    if width <= 0 or height <= 0:
        return None
    else:
        window_dc = user32.GetDC(window_handle)
    if not window_dc:
        return None
    else:
        memory_dc = gdi32.CreateCompatibleDC(window_dc)
        bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    if not memory_dc or not bitmap:
        if bitmap:
            gdi32.DeleteObject(bitmap)
        else:
            pass
        if memory_dc:
            gdi32.DeleteDC(memory_dc)
        else:
            pass
        user32.ReleaseDC(window_handle, window_dc)
        return None
    else:
        previous = gdi32.SelectObject(memory_dc, bitmap)
    try:
        captured = bool(
            user32.PrintWindow(window_handle, memory_dc, PW_RENDERFULLCONTENT)
        )
        if not captured:
            return None
        else:
            bitmap_info = BitmapInfo()
            bitmap_info.bmiHeader.biSize = ctypes.sizeof(BitmapInfoHeader)
            bitmap_info.bmiHeader.biWidth = width
            bitmap_info.bmiHeader.biHeight = -height
            bitmap_info.bmiHeader.biPlanes = 1
            bitmap_info.bmiHeader.biBitCount = 32
            bitmap_info.bmiHeader.biCompression = BI_RGB
            pixel_buffer = (ctypes.c_ubyte * (width * height * 4))()
            rows = gdi32.GetDIBits(
                memory_dc,
                bitmap,
                0,
                height,
                pixel_buffer,
                ctypes.byref(bitmap_info),
                DIB_RGB_COLORS,
            )
            if rows <= 0:
                return None
            else:
                bgra = np.frombuffer(pixel_buffer, dtype=np.uint8).reshape(
                    (height, width, 4)
                )
                rgb = bgra[:, :, [2, 1, 0]]
                return CapturedWindow(
                    image=Image.fromarray(rgb, mode="RGB"),
                    window_bounds=bounds,
                )
    finally:
        gdi32.SelectObject(memory_dc, previous)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(window_handle, window_dc)


def composite_window_captures(
    captures: list[CapturedWindow], screen_size: tuple[int, int]
) -> Image.Image:
    """Composite captured windows back-to-front onto a display-sized canvas."""
    screen_width, screen_height = screen_size
    canvas = Image.new("RGB", (screen_width, screen_height), (0, 0, 0))
    for captured in captures:
        left, top, right, bottom = captured.window_bounds
        clip_left = max(0, left)
        clip_top = max(0, top)
        clip_right = min(screen_width, right)
        clip_bottom = min(screen_height, bottom)
        if clip_right <= clip_left or clip_bottom <= clip_top:
            continue
        else:
            crop = captured.image.crop(
                (
                    clip_left - left,
                    clip_top - top,
                    clip_right - left,
                    clip_bottom - top,
                )
            )
            canvas.paste(crop, (clip_left, clip_top))
    return canvas


def capture_window_group(
    window_handles: tuple[int, ...], screen_size: tuple[int, int]
) -> Image.Image | None:
    """Capture a front-to-back pinned window group (task window plus dialogs and menus) onto a screen canvas."""
    if not window_handles:
        return None
    else:
        captures: list[CapturedWindow] = []
    # Composite back-to-front so dialogs and menus paint over the pinned window.
    for handle in reversed(window_handles):
        captured = capture_window_surface(handle)
        if captured is not None:
            captures.append(captured)
        else:
            pass
    if not captures:
        return None
    else:
        return composite_window_captures(captures, screen_size)
