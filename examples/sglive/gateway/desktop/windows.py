"""The real Windows desktop behind the subset of Playwright's Page API that the executor uses. Opt-in with --desktop."""

from __future__ import annotations

import asyncio
import ctypes
import io
import time
from ctypes import wintypes
from pathlib import PureWindowsPath

import comtypes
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
dwmapi = ctypes.windll.dwmapi
shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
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
WindowCallback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [WindowCallback, wintypes.LPARAM]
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
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = wintypes.SHORT
user32.GetShellWindow.argtypes = []
user32.GetShellWindow.restype = wintypes.HWND
dwmapi.DwmGetWindowAttribute.argtypes = [
    wintypes.HWND,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
]
dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
GA_ROOT = 2
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x80
WS_EX_APPWINDOW = 0x40000
SW_RESTORE = 9
VK_MENU = 0x12
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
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
    "visual studio code": "code",
}
UNICODE_TEXT = 13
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


def window_title(window: int) -> str:
    buffer = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(window, buffer, len(buffer))
    return buffer.value


def matching_windows(name: str) -> list[int]:
    """Find user-visible top-level windows for an application."""
    wanted = app_name_key(name)
    applications: list[int] = []
    process_names: dict[int, str] = {}
    shell_window = user32.GetShellWindow()

    @WindowCallback
    def collect(window: int, unused: int) -> bool:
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
        cloaked = wintypes.DWORD()
        status = dwmapi.DwmGetWindowAttribute(
            window, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        if status == 0 and cloaked.value:
            return True
        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(process_id))
        if process_id.value not in process_names:
            executable = ""
            process = kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, process_id.value
            )
            if process:
                try:
                    size = wintypes.DWORD(32768)
                    path = ctypes.create_unicode_buffer(size.value)
                    if kernel32.QueryFullProcessImageNameW(
                        process, 0, path, ctypes.byref(size)
                    ):
                        executable = app_name_key(path.value)
                finally:
                    kernel32.CloseHandle(process)
            process_names[process_id.value] = executable
        executable = process_names[process_id.value]
        # Note (CruxZhou): Chromium's installed web apps share the browser process but have their own _crx_ app IDs.
        if (
            executable == wanted
            and executable in CHROMIUM_BROWSERS
            and (
                title.partition(" - ")[0].casefold() == "sglive"
                or "_crx_" in window_app_id(window).casefold()
            )
        ):
            pass
        elif executable == wanted:
            applications.append(window)
        elif executable in PACKAGED_APP_HOSTS and app_name_key(title) == wanted:
            applications.append(window)
        else:
            pass
        return True

    comtypes.CoInitialize()
    try:
        if not user32.EnumWindows(collect, 0):
            raise PlaywrightError("Could not enumerate open windows")
        else:
            return applications
    finally:
        comtypes.CoUninitialize()


def write_clipboard_bytes(format_id: int, payload: bytes) -> None:
    handle = kernel32.GlobalAlloc(0x0002, len(payload))
    if not handle:
        raise PlaywrightError("could not allocate clipboard memory")
    locked = kernel32.GlobalLock(handle)
    if not locked:
        kernel32.GlobalFree(handle)
        raise PlaywrightError("could not lock clipboard memory")
    try:
        ctypes.memmove(locked, payload, len(payload))
    finally:
        kernel32.GlobalUnlock(handle)
    if not user32.SetClipboardData(format_id, handle):
        kernel32.GlobalFree(handle)
        raise PlaywrightError("could not write to the clipboard")


def swap_clipboard(
    text: str | None,
    *,
    exclude_from_history: bool = False,
    expected_sequence: int | None = None,
) -> str | None:
    """Puts text on the clipboard (None empties it) and returns the text that was there."""
    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.01)
    else:
        raise PlaywrightError("the clipboard is busy")
    try:
        if (
            expected_sequence is not None
            and user32.GetClipboardSequenceNumber() != expected_sequence
        ):
            return None
        previous = None
        if handle := user32.GetClipboardData(UNICODE_TEXT):
            locked = kernel32.GlobalLock(handle)
            if locked:
                try:
                    previous = ctypes.wstring_at(locked)
                finally:
                    kernel32.GlobalUnlock(handle)
        if not user32.EmptyClipboard():
            raise PlaywrightError("could not clear the clipboard")
        if text is not None:
            write_clipboard_bytes(UNICODE_TEXT, text.encode("utf-16-le") + b"\x00\x00")
            if exclude_from_history:
                for format_name in UNRECORDED_CLIPBOARD_FORMATS:
                    if format_id := user32.RegisterClipboardFormatW(format_name):
                        write_clipboard_bytes(format_id, DWORD_ZERO)
        return previous
    finally:
        user32.CloseClipboard()


HOVER_S = 0.15
HOLD_S = 0.08
# A click chained to the next one (a card, then its target) needs no settling; the executor settles before it looks.
CLICK_SETTLE_S = 0.05
DRAG_STEP_COUNT = 16
DRAG_STEP_S = 0.01
SCROLL_PIXELS_PER_STEP = 100


class DesktopMouse:
    def __init__(self) -> None:
        self.controller = mouse.Controller()
        self.size = ImageGrab.grab().size

    def move(self, x: float, y: float) -> None:
        self.controller.position = (
            int(x / VIEWPORT["width"] * self.size[0]),
            int(y / VIEWPORT["height"] * self.size[1]),
        )

    async def click(self, x: float, y: float) -> None:
        self.move(x, y)
        # Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one;
        # Slay the Spire left every skill card selected but unplayed. A hover and a held press make the click visible.
        await asyncio.sleep(HOVER_S)
        self.controller.press(mouse.Button.left)
        try:
            await asyncio.sleep(HOLD_S)
        finally:
            self.controller.release(mouse.Button.left)
        await asyncio.sleep(CLICK_SETTLE_S)

    async def dblclick(self, x: float, y: float) -> None:
        self.move(x, y)
        self.controller.click(mouse.Button.left, 2)
        await asyncio.sleep(SETTLE_S)

    async def drag(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> None:
        self.move(start_x, start_y)
        await asyncio.sleep(HOVER_S)
        self.controller.press(mouse.Button.left)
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
            self.controller.release(mouse.Button.left)
        await asyncio.sleep(CLICK_SETTLE_S)

    async def wheel(self, dx: float, dy: float) -> None:
        steps_x, steps_y = scroll_steps(dx), -scroll_steps(dy)
        if steps_x or steps_y:
            self.controller.scroll(steps_x, steps_y)
        await asyncio.sleep(SETTLE_S)


def scroll_steps(delta_pixels: float) -> int:
    """Keep the existing pixel scale and send at least one step per nonzero axis."""
    if not delta_pixels:
        return 0
    steps = max(1, int(abs(delta_pixels) / SCROLL_PIXELS_PER_STEP))
    return steps if delta_pixels > 0 else -steps


class DesktopKeyboard:
    def __init__(self) -> None:
        self.controller = keyboard.Controller()

    async def press(self, combo: str) -> None:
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
                self.controller.release(key)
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

    async def type(self, text: str) -> None:
        # Note (Jiaxin Deng): pasted, not keyed. Key presses pass through an active Chinese input method ("SGLang Omni"
        # came out as "SGL昂O模拟") and injected Unicode packets lost characters in Notepad ("SGLang 示示").
        previous = swap_clipboard(text, exclude_from_history=True)
        # CloseClipboard synthesizes legacy text formats and bumps the sequence number, so read it after swap_clipboard.
        owned_sequence = user32.GetClipboardSequenceNumber()
        try:
            await self.press("control+v")
        except asyncio.CancelledError:
            # The posted Control+V can still be queued in a busy app; restoring at once can paste the user's own clipboard.
            await asyncio.sleep(PASTE_GRACE_S)
            raise
        finally:
            swap_clipboard(previous, expected_sequence=owned_sequence or None)

    async def type_keys(self, text: str) -> None:
        self.controller.type(text)
        await asyncio.sleep(SETTLE_S)


class DesktopPage:
    url = "desktop://windows"

    def __init__(self) -> None:
        # Per-monitor DPI awareness, so screenshot pixels and pointer coordinates are the same pixels.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        self.mouse = DesktopMouse()
        width, height = self.mouse.size
        # The model sees the screen at its own aspect ratio, 1280 wide.
        VIEWPORT["height"] = round(VIEWPORT["width"] * height / width)
        self.keyboard = DesktopKeyboard()
        # Note (Jiaxin Deng): reading the control tree of a game costs 250 ms a step and always finds nothing.
        self.no_controls: set[int] = set()
        self.monitor: InputListeners | None = None

    async def screenshot(
        self, type: str = "jpeg", quality: int = 70, timeout: float = 0
    ) -> bytes:
        def grab() -> tuple[bytes, tuple[int, int]]:
            try:
                screen = ImageGrab.grab()
            except OSError as error:
                raise PlaywrightError(f"Screen capture failed: {error}") from error
            image = screen.convert("RGB").resize(
                (VIEWPORT["width"], VIEWPORT["height"])
            )
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=quality)
            return buffer.getvalue(), screen.size

        # Note (Damon1934): a cancelled capture can finish in the worker after a newer frame has arrived.
        jpeg, self.mouse.size = await asyncio.to_thread(grab)
        return jpeg

    async def wait_for_load_state(self, state: str, timeout: float = 0) -> None:
        pass

    def foreground(self) -> int:
        return user32.GetForegroundWindow() or 0

    async def title(self) -> str:
        return window_title(self.foreground()) or "Windows desktop"

    async def elements(self) -> list[dict]:
        """The controls of the window in front; empty for windows that expose none (custom-drawn apps, games)."""
        from gateway.desktop import uia

        window = self.foreground()
        if not window or window in self.no_controls:
            return []
        try:
            found = await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.read, window
            )
        except Exception:
            return []
        if not found:
            self.no_controls.add(window)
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

    async def open_app(self, name: str) -> None:
        before = self.foreground()
        if not name.strip():
            raise PlaywrightError("No application name was supplied")
        windows = await asyncio.to_thread(matching_windows, name)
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
                        dump(f"  open app: activated existing window {active}")
                        return
                    elif active not in (0, before) and active not in windows:
                        raise PlaywrightError(
                            "Foreground window changed while switching applications"
                        )
                    else:
                        await asyncio.sleep(0.05)
            raise PlaywrightError(
                f"Could not bring the existing {name} window to the front"
            )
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
            active = self.foreground()
            if active not in (before, start, 0):
                if app_name_key(name) in CHROMIUM_BROWSERS and (
                    active not in await asyncio.to_thread(matching_windows, name)
                    or self.foreground() != active
                ):
                    continue
                else:
                    await asyncio.sleep(SETTLE_S)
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
    """Started Windows input listeners that can exempt one client process during prompts."""

    client_process_id: int | None

    def __new__(cls, keyboard_listener, mouse_listener):
        instance = super().__new__(cls, (keyboard_listener, mouse_listener))
        instance.client_process_id = None
        return instance


def on_physical_input(callback) -> InputListeners:
    """Call callback(is_escape[, is_client_input]) for physical key presses, mouse clicks, taps and scrolling."""

    def key_filter(message: int, data) -> bool:
        if message in (WM_KEYDOWN, WM_SYSKEYDOWN) and not data.flags & LLKHF_INJECTED:
            is_escape = data.vkCode == 0x1B
            if listeners.client_process_id is not None:
                is_client = (
                    not is_escape
                    and window_process_id(user32.GetForegroundWindow())
                    == listeners.client_process_id
                )
                callback(is_escape, is_client)
            else:
                callback(is_escape)
        else:
            pass
        return True

    def mouse_filter(message: int, data) -> bool:
        if message in MOUSE_INTERRUPTS and is_user_pointer(data):
            if listeners.client_process_id is not None:
                is_client = (
                    process_at(data.pt.x, data.pt.y) == listeners.client_process_id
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
