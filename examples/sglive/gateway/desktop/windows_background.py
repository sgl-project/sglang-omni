"""Background window capture and Win32 PostMessage delivery for Windows desktop mode."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
import time
from types import SimpleNamespace
from typing import Literal

from gateway.executor.actions import split_shortcut
import numpy as np
from PIL import Image

LPARAM = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
if sys.platform == "win32":
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    ENUM_CHILD_CALLBACK = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, LPARAM)
else:
    user32 = SimpleNamespace()
    gdi32 = SimpleNamespace()
    ENUM_CHILD_CALLBACK = ctypes.CFUNCTYPE(wintypes.BOOL, wintypes.HWND, LPARAM)

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_CHAR = 0x0102
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_LBUTTONDBLCLK = 0x0203
WM_MOUSEWHEEL = 0x020A

MK_LBUTTON = 0x0001
WHEEL_DELTA = 120
SCROLL_PIXELS_PER_NOTCH = 100.0
PW_RENDERFULLCONTENT = 0x00000002
CWP_SKIPINVISIBLE = 0x0001
CWP_SKIPDISABLED = 0x0002
CWP_SKIPTRANSPARENT = 0x0004
BI_RGB = 0
DIB_RGB_COLORS = 0
MAX_CHILD_DEPTH = 16
POST_CLICK_HOLD_SECONDS = 0.02
POST_DOUBLE_CLICK_GAP_SECONDS = 0.03
POST_CHAR_GAP_SECONDS = 0.005

DispatchLayer = Literal["uia", "post_message", "send_input"]
ActionVerification = Literal["confirmed", "unchanged", "unsupported", "unanswered"]
# E_NOTIMPL, E_NOINTERFACE, COR_E_INVALIDOPERATION (Win11 Notepad Scroll), UIA_E_NOTSUPPORTED.
UIA_UNSUPPORTED_HRESULTS = frozenset(
    {-2147467263, -2147467262, -2146233079, -2147220991}
)
UIA_DISAPPEARED_HRESULTS = frozenset({-2147220992})


@dataclass(frozen=True, kw_only=True)
class UiaActionResult:
    status: ActionVerification
    pattern: str
    detail: str
    desktop_point: tuple[int, int] | None = None


def classify_com_hresult(hresult: int) -> Literal["unsupported", "unanswered"]:
    """Separate explicit unsupported COM HRESULTs from ambiguous timeout or disconnect failures."""
    if hresult in UIA_UNSUPPORTED_HRESULTS:
        return "unsupported"
    else:
        return "unanswered"

# note (Yifan Zhang): Measured on Windows 11 Build 26300; UWP CoreWindow and WinUI 3 XAML bridge drop PostMessage input.
POST_MESSAGE_BLOCKED_CLASSES = frozenset(
    {
        "ApplicationFrameWindow",
        "ApplicationFrameInputSinkWindow",
        "Windows.UI.Core.CoreWindow",
        "Microsoft.UI.Content.DesktopChildSiteBridge",
        "InputSiteWindowClass",
        "Windows.UI.Input.InputSite.WindowClass",
    }
)
CHROMIUM_HOST_CLASSES = frozenset({"Chrome_WidgetWin_1", "Chrome_WidgetWin_0"})
CHROMIUM_RENDER_CLASS = "Chrome_RenderWidgetHostHWND"

SYSTEM_SHORTCUT_MODIFIERS = frozenset({"meta", "super", "win", "command", "cmd"})
ALT_SYSTEM_KEYS = frozenset({"tab", "escape", "esc", "f4", "space"})
CTRL_ALT_SYSTEM_KEYS = frozenset({"delete", "del"})
CTRL_SHIFT_SYSTEM_KEYS = frozenset({"escape", "esc"})
STANDALONE_SYSTEM_KEYS = frozenset({"win", "meta", "super", "printscreen"})

POST_KEY_CODES: dict[str, int] = {
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "escape": 0x1B,
    "esc": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "space": 0x20,
    "left": 0x25,
    "arrowleft": 0x25,
    "up": 0x26,
    "arrowup": 0x26,
    "right": 0x27,
    "arrowright": 0x27,
    "down": 0x28,
    "arrowdown": 0x28,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
}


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
    user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ScreenToClient.restype = wintypes.BOOL
    user32.ChildWindowFromPointEx.argtypes = [
        wintypes.HWND,
        wintypes.POINT,
        wintypes.UINT,
    ]
    user32.ChildWindowFromPointEx.restype = wintypes.HWND
    user32.EnumChildWindows.argtypes = [wintypes.HWND, ENUM_CHILD_CALLBACK, LPARAM]
    user32.EnumChildWindows.restype = wintypes.BOOL
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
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
else:
    pass


@dataclass(frozen=True, kw_only=True)
class CapturedWindow:
    image: Image.Image
    window_bounds: tuple[int, int, int, int]


@dataclass(frozen=True, kw_only=True)
class PostTarget:
    window_handle: int
    client_x: int
    client_y: int
    class_name: str
    is_chromium: bool


def pack_word_pair(low: int, high: int) -> int:
    return ((high & 0xFFFF) << 16) | (low & 0xFFFF)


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


def is_window_usable(window_handle: int) -> bool:
    if not window_handle:
        return False
    else:
        return bool(
            user32.IsWindow(window_handle) and user32.IsWindowVisible(window_handle)
        )


def is_system_shortcut(combo: str) -> bool:
    """Return whether a shortcut is handled by Windows globally rather than a background app."""
    modifiers, key_name = split_shortcut(combo)
    normalized_modifiers = {modifier.lower() for modifier in modifiers}
    normalized_key = key_name.lower()
    if normalized_modifiers & SYSTEM_SHORTCUT_MODIFIERS:
        return True
    elif not normalized_modifiers and normalized_key in STANDALONE_SYSTEM_KEYS:
        return True
    elif "alt" in normalized_modifiers and normalized_key in ALT_SYSTEM_KEYS:
        return True
    elif (
        {"control", "ctrl"} & normalized_modifiers
        and "alt" in normalized_modifiers
        and normalized_key in CTRL_ALT_SYSTEM_KEYS
    ):
        return True
    elif (
        {"control", "ctrl"} & normalized_modifiers
        and "shift" in normalized_modifiers
        and normalized_key in CTRL_SHIFT_SYSTEM_KEYS
    ):
        return True
    else:
        return False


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


def composite_window_capture(
    captured: CapturedWindow, screen_size: tuple[int, int]
) -> Image.Image:
    """Place a captured window onto a display-sized canvas so screen coordinates remain unchanged."""
    screen_width, screen_height = screen_size
    canvas = Image.new("RGB", (screen_width, screen_height), (0, 0, 0))
    left, top, right, bottom = captured.window_bounds
    clip_left = max(0, left)
    clip_top = max(0, top)
    clip_right = min(screen_width, right)
    clip_bottom = min(screen_height, bottom)
    if clip_right <= clip_left or clip_bottom <= clip_top:
        return canvas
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


def find_chromium_render_child(root_handle: int) -> int:
    """Locate Chrome_RenderWidgetHostHWND under a Chromium top-level window."""
    found: list[int] = []

    @ENUM_CHILD_CALLBACK
    def collect(child_handle: int, _unused: int) -> bool:
        if read_window_class(child_handle) == CHROMIUM_RENDER_CLASS:
            found.append(int(child_handle))
            return False
        else:
            return True

    user32.EnumChildWindows(root_handle, collect, 0)
    if found:
        return found[0]
    else:
        return 0


def resolve_post_target(
    root_handle: int, screen_x: int, screen_y: int
) -> PostTarget | None:
    """Resolve the deepest eligible child HWND for PostMessage delivery, or None for blocked frameworks."""
    if not is_window_usable(root_handle):
        return None
    else:
        root_class = read_window_class(root_handle)
    if root_class in POST_MESSAGE_BLOCKED_CLASSES:
        return None
    else:
        is_chromium = root_class in CHROMIUM_HOST_CLASSES
    if is_chromium:
        render_child = find_chromium_render_child(root_handle)
        target_handle = render_child if render_child else root_handle
        client_point = wintypes.POINT(screen_x, screen_y)
        if not user32.ScreenToClient(target_handle, ctypes.byref(client_point)):
            return None
        else:
            return PostTarget(
                window_handle=target_handle,
                client_x=client_point.x,
                client_y=client_point.y,
                class_name=read_window_class(target_handle),
                is_chromium=True,
            )
    else:
        current_handle = root_handle
        client_point = wintypes.POINT(screen_x, screen_y)
        for _ in range(MAX_CHILD_DEPTH):
            client_point = wintypes.POINT(screen_x, screen_y)
            if not user32.ScreenToClient(current_handle, ctypes.byref(client_point)):
                return None
            else:
                child_handle = user32.ChildWindowFromPointEx(
                    current_handle,
                    client_point,
                    CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT,
                )
            if not child_handle or child_handle == current_handle:
                break
            else:
                current_handle = int(child_handle)
        target_class = read_window_class(current_handle)
        if target_class in POST_MESSAGE_BLOCKED_CLASSES:
            return None
        else:
            return PostTarget(
                window_handle=current_handle,
                client_x=client_point.x,
                client_y=client_point.y,
                class_name=target_class,
                is_chromium=target_class == CHROMIUM_RENDER_CLASS,
            )


def post_click(
    root_handle: int,
    screen_x: int,
    screen_y: int,
    *,
    double_click: bool = False,
) -> tuple[bool, str]:
    """Post a background mouse click without activating the window or moving the physical pointer."""
    target = resolve_post_target(root_handle, screen_x, screen_y)
    if target is None:
        return False, "window class does not accept PostMessage click"
    else:
        lparam = pack_word_pair(target.client_x, target.client_y)
    # note (Yifan Zhang): Omitting WM_ACTIVATE keeps foreground unchanged and avoids dropped characters in Chromium.
    posted = bool(user32.PostMessageW(target.window_handle, WM_MOUSEMOVE, 0, lparam))
    posted = posted and bool(
        user32.PostMessageW(target.window_handle, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
    )
    time.sleep(POST_CLICK_HOLD_SECONDS)
    posted = posted and bool(
        user32.PostMessageW(target.window_handle, WM_LBUTTONUP, 0, lparam)
    )
    if double_click and posted:
        time.sleep(POST_DOUBLE_CLICK_GAP_SECONDS)
        posted = bool(
            user32.PostMessageW(
                target.window_handle, WM_LBUTTONDBLCLK, MK_LBUTTON, lparam
            )
        )
        time.sleep(POST_CLICK_HOLD_SECONDS)
        posted = posted and bool(
            user32.PostMessageW(target.window_handle, WM_LBUTTONUP, 0, lparam)
        )
    else:
        pass
    return posted, f"post_message click to {target.class_name}"


def post_scroll(
    root_handle: int,
    screen_x: int,
    screen_y: int,
    delta_pixels: float,
) -> tuple[bool, str]:
    """Post a background vertical wheel message for classic Win32 scrollable child windows."""
    target = resolve_post_target(root_handle, screen_x, screen_y)
    if target is None:
        return False, "window class does not accept PostMessage scroll"
    elif target.is_chromium:
        # note (Yifan Zhang): Measured on Windows 11 Build 26300; occluded Chromium ignores WM_MOUSEWHEEL PostMessage.
        return False, "Chromium ignores background PostMessage wheel"
    elif delta_pixels == 0:
        return True, f"zero scroll on {target.class_name}"
    else:
        notches = max(1, int(abs(delta_pixels) / SCROLL_PIXELS_PER_NOTCH))
        signed_delta = -WHEEL_DELTA * notches if delta_pixels > 0 else WHEEL_DELTA * notches
        wparam = pack_word_pair(0, signed_delta)
        lparam = pack_word_pair(screen_x, screen_y)
        posted = bool(
            user32.PostMessageW(target.window_handle, WM_MOUSEWHEEL, wparam, lparam)
        )
        return posted, f"post_message scroll to {target.class_name}"


def post_text(
    root_handle: int,
    screen_x: int | None,
    screen_y: int | None,
    text: str,
) -> tuple[bool, str]:
    """Post single-line Unicode text as UTF-16 WM_CHAR messages to an eligible child HWND."""
    if "\n" in text or "\r" in text:
        return False, "multiline text requires foreground paste or UIA"
    elif screen_x is None or screen_y is None:
        return False, "no target point for PostMessage text"
    else:
        target = resolve_post_target(root_handle, screen_x, screen_y)
    if target is None:
        return False, "window class does not accept PostMessage text"
    else:
        lparam = pack_word_pair(target.client_x, target.client_y)
    posted = bool(
        user32.PostMessageW(target.window_handle, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
    )
    posted = posted and bool(
        user32.PostMessageW(target.window_handle, WM_LBUTTONUP, 0, lparam)
    )
    if not posted:
        return False, f"failed to click {target.class_name} before text"
    else:
        time.sleep(POST_CLICK_HOLD_SECONDS)
    encoded = text.encode("utf-16-le")
    for offset in range(0, len(encoded), 2):
        code_unit = int.from_bytes(encoded[offset : offset + 2], "little")
        if not user32.PostMessageW(target.window_handle, WM_CHAR, code_unit, 1):
            return False, f"WM_CHAR failed on {target.class_name}"
        else:
            time.sleep(POST_CHAR_GAP_SECONDS)
    return True, f"post_message text to {target.class_name}"


def post_key(
    root_handle: int,
    screen_x: int | None,
    screen_y: int | None,
    combo: str,
) -> tuple[bool, str]:
    """Post a single non-modifier key via WM_KEYDOWN and WM_KEYUP to an eligible child HWND."""
    modifiers, key_name = split_shortcut(combo)
    if modifiers:
        return False, "modifier shortcuts cannot run via PostMessage"
    elif screen_x is None or screen_y is None:
        return False, "no target point for PostMessage key"
    else:
        virtual_key = POST_KEY_CODES.get(key_name.lower())
    if virtual_key is None:
        return False, f"unsupported PostMessage key {key_name}"
    else:
        target = resolve_post_target(root_handle, screen_x, screen_y)
    if target is None:
        return False, "window class does not accept PostMessage key"
    else:
        posted = bool(
            user32.PostMessageW(target.window_handle, WM_KEYDOWN, virtual_key, 1)
        )
        time.sleep(POST_CLICK_HOLD_SECONDS)
        posted = posted and bool(
            user32.PostMessageW(target.window_handle, WM_KEYUP, virtual_key, 0xC0000001)
        )
        return posted, f"post_message key {key_name} to {target.class_name}"
