"""The real Windows desktop behind the subset of Playwright's Page API that the executor uses. Opt-in with --desktop."""

from __future__ import annotations

import asyncio
import ctypes
import io
import re
import time
from ctypes import wintypes

from gateway.executor import VIEWPORT
from gateway.router import ENGLISH_WINDOWS_APPS, WINDOWS_APPS
from PIL import ImageGrab
from playwright.async_api import Error as PlaywrightError
from pynput import keyboard, mouse

# Windows animates menus and window switches; a screenshot taken sooner shows the old state and the model repeats itself.
SETTLE_S = 0.4
KEYS = {
    "control": keyboard.Key.ctrl,
    "ctrl": keyboard.Key.ctrl,
    "shift": keyboard.Key.shift,
    "alt": keyboard.Key.alt,
    "win": keyboard.Key.cmd,
    "windows": keyboard.Key.cmd,
    "meta": keyboard.Key.cmd,
    "super": keyboard.Key.cmd,
    "cmd": keyboard.Key.cmd,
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
    **{f"f{n}": getattr(keyboard.Key, f"f{n}") for n in range(1, 13)},
    # Note (Jiaxin Deng): the number pad's plus, as the character is sent as text, which no Control shortcut answers.
    "+": keyboard.KeyCode.from_vk(0x6B),
    "insert": keyboard.Key.insert,
    "printscreen": keyboard.Key.print_screen,
    "volumeup": keyboard.Key.media_volume_up,
    "volumedown": keyboard.Key.media_volume_down,
    "volumemute": keyboard.Key.media_volume_mute,
    "audiovolumeup": keyboard.Key.media_volume_up,
    "audiovolumedown": keyboard.Key.media_volume_down,
    "audiovolumemute": keyboard.Key.media_volume_mute,
    "mediaplaypause": keyboard.Key.media_play_pause,
    "mediastop": keyboard.Key.media_stop,
    "mediatracknext": keyboard.Key.media_next,
    "mediatrackprevious": keyboard.Key.media_previous,
}


kernel32, user32 = ctypes.windll.kernel32, ctypes.windll.user32
dwmapi = ctypes.windll.dwmapi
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
UNICODE_TEXT = 13
WINDOW_VISITOR = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
DWMWA_CLOAKED = 14
SW_RESTORE = 9
# Note (Jiaxin Deng): a title names an application as its user does ("Calculator"), a route as Start does ("calc").
APP_NAMES = {**WINDOWS_APPS, **ENGLISH_WINDOWS_APPS}


def swap_clipboard(text: str | None) -> str | None:
    """Puts text on the clipboard (None empties it) and returns the text that was there."""
    for _ in range(20):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.01)
    else:
        raise PlaywrightError("the clipboard is busy")
    try:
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
            data = ctypes.create_unicode_buffer(text)
            handle = kernel32.GlobalAlloc(0x0002, ctypes.sizeof(data))
            if not handle:
                raise PlaywrightError("could not allocate clipboard memory")
            locked = kernel32.GlobalLock(handle)
            if not locked:
                kernel32.GlobalFree(handle)
                raise PlaywrightError("could not lock clipboard memory")
            try:
                ctypes.memmove(locked, data, ctypes.sizeof(data))
            finally:
                kernel32.GlobalUnlock(handle)
            if not user32.SetClipboardData(UNICODE_TEXT, handle):
                kernel32.GlobalFree(handle)
                raise PlaywrightError("could not write to the clipboard")
        return previous
    finally:
        user32.CloseClipboard()


def window_title(window: int) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(window, buffer, 256)
    return buffer.value


def open_window(name: str) -> int | None:
    """The topmost visible window of an application, told by the last part of its title."""
    wanted = name.strip().lower()
    found = []

    @WINDOW_VISITOR
    def visit(window: int, _: int) -> bool:
        # Note (Jiaxin Deng): a suspended Store app keeps a "visible" window that only DWM knows is not shown.
        cloaked = wintypes.DWORD()
        dwmapi.DwmGetWindowAttribute(
            window, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        # Note (Jiaxin Deng): Edge writes a zero-width space into its own name.
        title = window_title(window).lower().replace("\u200b", "")
        *documents, application = re.split(r" [-\u2013\u2014] ", title)
        if (
            user32.IsWindowVisible(window)
            and not cloaked.value
            # Note (Jiaxin Deng): SGLive's own page; opening a site in that window would end the session.
            and not title.startswith("sglive")
            and (
                APP_NAMES.get(application, application) == APP_NAMES.get(wanted, wanted)
                or (documents and application.endswith(f" {wanted}"))
            )
        ):
            found.append(window)
        else:
            pass
        return not found

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


HOVER_S = 0.15
HOLD_S = 0.08
TAP_S = 0.015
# A click chained to the next one (a card, then its target) needs no settling; the executor settles before it looks.
CLICK_SETTLE_S = 0.05
DRAG_STEP_COUNT = 16
DRAG_STEP_S = 0.01
SCROLL_PIXELS_PER_STEP = 100


class DesktopMouse:
    def __init__(self) -> None:
        self.controller = mouse.Controller()
        self.size = ImageGrab.grab().size
        # Note (Jiaxin Deng): what the last look listed, in screen pixels rather than in those of the viewport.
        self.controls: list[dict] = []

    def screen_point(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(x / VIEWPORT["width"] * self.size[0]),
            int(y / VIEWPORT["height"] * self.size[1]),
        )

    def move(self, x: float, y: float) -> None:
        self.controller.position = self.screen_point(x, y)

    async def click(self, x: float, y: float) -> None:
        self.move(x, y)
        screen_x, screen_y = self.screen_point(x, y)
        # Note (Jiaxin Deng): a document does not count as a control, because a page can hold a game.
        on_control = any(
            control["role"] != "text"
            and control["rect"][0] <= screen_x < control["rect"][2]
            and control["rect"][1] <= screen_y < control["rect"][3]
            for control in self.controls
        )
        if on_control:
            hold_s = TAP_S
        else:
            # Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one;
            # Slay the Spire left every skill card selected but unplayed. A hover and a held press make the click visible.
            await asyncio.sleep(HOVER_S)
            hold_s = HOLD_S
        self.controller.press(mouse.Button.left)
        try:
            await asyncio.sleep(hold_s)
        finally:
            self.controller.release(mouse.Button.left)
        # Note (Jiaxin Deng): the next line is judged by the window and the focus that this click leaves behind.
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

    def send(self, keys: list[keyboard.Key | keyboard.KeyCode | str]) -> None:
        pressed = []
        try:
            for key in keys:
                self.controller.press(key)
                pressed.append(key)
        finally:
            for key in reversed(pressed):
                self.controller.release(key)

    async def press(self, combo: str) -> None:
        names = [name.strip().lower() for name in combo.split("+")]
        if names[-2:] == ["", ""]:
            names[-2:] = ["+"]
        else:
            pass
        unknown = [name for name in names if name not in KEYS and len(name) != 1]
        if unknown:
            raise PlaywrightError(f"unknown key {unknown[0]!r}")
        keys = [KEYS.get(name, name) for name in names]
        self.send(keys)
        # A lone arrow or letter key opens nothing, so a game is not held to the pace of window animations.
        await asyncio.sleep(
            0.12
            if len(keys) == 1
            and names[0]
            not in ("win", "enter", "return", "tab", "escape", "esc", "printscreen")
            else SETTLE_S
        )

    async def type(self, text: str) -> None:
        # Note (Jiaxin Deng): pasted, not keyed. Key presses pass through an active Chinese input method ("SGLang Omni"
        # came out as "SGL昂O模拟") and injected Unicode packets lost characters in Notepad ("SGLang 示示").
        previous = swap_clipboard(text)
        sequence_number = user32.GetClipboardSequenceNumber()
        try:
            await self.press("control+v")
        finally:
            # Note (Jiaxin Deng): another number means that the user has copied something since, which must stay.
            if user32.GetClipboardSequenceNumber() == sequence_number:
                swap_clipboard(previous)
            else:
                pass

    async def type_keys(self, text: str) -> None:
        self.controller.type(text)
        await asyncio.sleep(SETTLE_S)


EMPTY_READS = 3
EMPTY_READ_GAP_S = 1.0


class DesktopPage:
    url = "desktop://windows"

    def __init__(self) -> None:
        # Per-monitor DPI awareness, so screenshot pixels and pointer coordinates are the same pixels.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        width, height = ImageGrab.grab().size
        # The model sees the screen at its own aspect ratio, 1280 wide.
        VIEWPORT["height"] = round(VIEWPORT["width"] * height / width)
        self.mouse = DesktopMouse()
        self.keyboard = DesktopKeyboard()
        # Note (Jiaxin Deng): reading the control tree of a game costs 250 ms a step and always finds nothing. One empty
        # read proves little, though: a window that is still opening has no controls yet.
        self.empty_window = (0, "")
        self.empty_read_times: list[float] = []

    async def screenshot(
        self, type: str = "jpeg", quality: int = 70, timeout: float = 0
    ) -> bytes:
        def grab() -> bytes:
            image = (
                ImageGrab.grab()
                .convert("RGB")
                .resize((VIEWPORT["width"], VIEWPORT["height"]))
            )
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=quality)
            return buffer.getvalue()

        return await asyncio.to_thread(grab)

    async def wait_for_load_state(self, state: str, timeout: float = 0) -> None:
        pass

    def foreground(self) -> int:
        return ctypes.windll.user32.GetForegroundWindow()

    async def title(self) -> str:
        return window_title(self.foreground()) or "Windows desktop"

    async def elements(self) -> list[dict]:
        """The controls of the window in front; empty for windows that expose none (custom-drawn apps, games)."""
        from gateway import uia

        self.mouse.controls = []
        window = self.foreground()
        title = window_title(window)
        if self.empty_window != (window, title):
            self.empty_window, self.empty_read_times = (window, title), []
        else:
            pass
        if len(self.empty_read_times) == EMPTY_READS:
            return []
        else:
            pass
        try:
            found = await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.read, window
            )
        except Exception:
            # Note (Jiaxin Deng): an app too busy to answer has not shown that it has no controls.
            return []
        read_at = time.perf_counter()
        if found:
            self.empty_read_times = []
        elif (
            not self.empty_read_times
            or read_at - self.empty_read_times[-1] >= EMPTY_READ_GAP_S
        ):
            self.empty_read_times.append(read_at)
        else:
            pass
        self.mouse.controls = found
        return found

    async def focused_label(self) -> str:
        """The name of the focused control, for judging whether Enter or Space would send something."""
        from gateway import uia

        try:
            return await asyncio.get_running_loop().run_in_executor(
                uia.THREAD, uia.focused
            )
        except Exception:
            return ""

    async def open_app(self, name: str) -> None:
        window = open_window(name)
        if window is not None:
            if user32.IsIconic(window):
                user32.ShowWindowAsync(window, SW_RESTORE)
            else:
                pass
            user32.SetForegroundWindow(window)
            for _ in range(3):
                await asyncio.sleep(0.05)
                if self.foreground() == window:
                    await asyncio.sleep(SETTLE_S)
                    return
                else:
                    pass
        else:
            pass
        # Note (Jiaxin Deng): through Start search, as a person would. A direct launch from this background process is
        # not allowed to take the foreground (Windows only flashes its taskbar button), so typing would land elsewhere.
        before = self.foreground()
        self.keyboard.send([keyboard.Key.cmd])
        for _ in range(20):
            await asyncio.sleep(0.05)
            # Note (Jiaxin Deng): an open window that is slow to come forward is not Start.
            if self.foreground() not in (before, window, 0):
                break
            else:
                pass
        else:
            raise PlaywrightError("Start search did not open")
        await self.keyboard.type_keys(name)
        # Search needs a moment to list the app; an Enter that arrives first opens nothing.
        await asyncio.sleep(0.3)
        # Note (Jiaxin Deng): read this late because Start may hand over to a separate search window during the typing.
        start = self.foreground()
        if start in (before, window):
            raise PlaywrightError("Start search closed before the name was entered")
        else:
            pass
        await self.keyboard.press("enter")
        for tick in range(40):
            await asyncio.sleep(0.1)
            if self.foreground() not in (before, start, 0):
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
MOUSE_INTERRUPTS = (
    mouse.Listener.WM_LBUTTONDOWN,
    mouse.Listener.WM_RBUTTONDOWN,
    mouse.Listener.WM_MBUTTONDOWN,
    mouse.Listener.WM_XBUTTONDOWN,
    mouse.Listener.WM_MOUSEWHEEL,
    mouse.Listener.WM_MOUSEHWHEEL,
)


def on_physical_input(callback) -> tuple:
    """Call callback(is_escape) for physical key presses, mouse clicks and scrolling."""

    def key_filter(message: int, data) -> bool:
        if message in (WM_KEYDOWN, WM_SYSKEYDOWN) and not data.flags & LLKHF_INJECTED:
            callback(data.vkCode == 0x1B)
        else:
            pass
        return True

    def mouse_filter(message: int, data) -> bool:
        if message in MOUSE_INTERRUPTS and not data.flags & LLMHF_INJECTED:
            callback(False)
        else:
            pass
        return True

    listeners = keyboard.Listener(win32_event_filter=key_filter), mouse.Listener(
        win32_event_filter=mouse_filter
    )
    for listener in listeners:
        listener.start()
    return listeners
