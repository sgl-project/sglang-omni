"""The status bar on Windows: a picture above every window. With --controls it takes clicks and text, and otherwise neither."""

from __future__ import annotations

import ctypes
import json
import math
import os
import queue
import sys
import time
import tkinter
from ctypes import wintypes
from dataclasses import replace

from gateway.bar.image import (
    BUTTON_LEFT,
    STATUS_LEFT,
    BarFonts,
    BoxLayout,
    Control,
    box_layout,
    control_at,
    draw_base,
    draw_wave,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    BOX_HEIGHT,
    CARD_HEIGHT,
    GAP,
    GLASS,
    TEXT,
    WIDTH,
    BarView,
    BoxDrag,
    Phase,
    box_edges,
    button_command,
    start_reading,
)
from PIL import Image, ImageFont

MARGIN = 12
POLL_MILLISECONDS = 50
GA_ROOT = 2
GWL_EXSTYLE = -20
# Layered lets the window show a picture with an opacity of its own for every pixel; transparent lets clicks fall through; no-activate keeps the focus where it was; a tool window has no taskbar button.
CLICK_THROUGH = 0x00000020
BAR_STYLE = 0x00080000 | CLICK_THROUGH | 0x08000000 | 0x00000080
SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
DRAG_THRESHOLD_POINTS = 4
# As high as the task and the step together, which it covers.
FIELD_HEIGHT = 38
WHEEL_DELTA, WHEEL_LINES = 120, 3
SPI_GETWORKAREA = 0x0030
PER_MONITOR_AWARE = 2
MONITOR_DEFAULTTOPRIMARY = 1
MDT_EFFECTIVE_DPI = 0
# Leaves the window out of screen captures, so the model never sees the bar. Windows 10 version 2004 or later.
WDA_EXCLUDEFROMCAPTURE = 0x11
ULW_ALPHA = 2
AC_SRC_ALPHA = 1
LABEL_FONTS = ("consolab.ttf", "consola.ttf", "lucon.ttf")
BODY_FONTS = ("msyh.ttc", "segoeui.ttf", "arial.ttf")
EDGE_CURSORS = {
    (-1, 0): "size_we",
    (1, 0): "size_we",
    (0, -1): "size_ns",
    (-1, -1): "size_nw_se",
    (1, -1): "size_ne_sw",
}


class BITMAPINFOHEADER(ctypes.Structure):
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


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


user32, gdi32, shcore = (
    ctypes.windll.user32,
    ctypes.windll.gdi32,
    ctypes.windll.shcore,
)
user32.MonitorFromRect.restype = wintypes.HMONITOR
user32.MonitorFromRect.argtypes = [ctypes.POINTER(wintypes.RECT), wintypes.DWORD]
shcore.GetDpiForMonitor.argtypes = [
    wintypes.HMONITOR,
    ctypes.c_int,
    ctypes.POINTER(wintypes.UINT),
    ctypes.POINTER(wintypes.UINT),
]
user32.GetAncestor.restype, user32.GetAncestor.argtypes = wintypes.HWND, [
    wintypes.HWND,
    wintypes.UINT,
]
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.GetWindowDisplayAffinity.argtypes = [
    wintypes.HWND,
    ctypes.POINTER(wintypes.DWORD),
]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetDC.restype, user32.GetDC.argtypes = wintypes.HDC, [wintypes.HWND]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC,
    ctypes.POINTER(BITMAPINFOHEADER),
    wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p),
    wintypes.HANDLE,
    wintypes.DWORD,
]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND,
    wintypes.HDC,
    ctypes.POINTER(wintypes.POINT),
    ctypes.POINTER(wintypes.SIZE),
    wintypes.HDC,
    ctypes.POINTER(wintypes.POINT),
    wintypes.COLORREF,
    ctypes.POINTER(BLENDFUNCTION),
    wintypes.DWORD,
]


def load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def send_message(message: dict[str, str | int]) -> None:
    try:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()
    except OSError:
        # The gateway is gone, and the end of its events closes the bar.
        pass


def send_command(command: str) -> None:
    send_message({"type": "bar_command", "command": command})


def is_hidden_from_capture(window: int) -> bool:
    """Leaves the window out of screen captures, and says whether this Windows can."""
    affinity = wintypes.DWORD()
    user32.SetWindowDisplayAffinity(window, WDA_EXCLUDEFROMCAPTURE)
    user32.GetWindowDisplayAffinity(window, ctypes.byref(affinity))
    return affinity.value == WDA_EXCLUDEFROMCAPTURE


def line_with(layout: BoxLayout, character: int) -> int:
    """The line that this character is in, by counting the characters of the lines before it."""
    for index, line in enumerate(layout.lines):
        character -= len(line)
        if character < 0:
            return index
        else:
            pass
    return layout.last_first_line


class TextField:
    """A text field over the status line, in a window of its own, as a picture cannot hold one. It has the keyboard only while it is open."""

    def __init__(self, root: tkinter.Tk, scale: float) -> None:
        self.window = tkinter.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        # A negative size is in pixels, so it follows the scaling of the bar and not that of Tk.
        self.entry = tkinter.Entry(
            self.window,
            font=("Microsoft YaHei UI", -round(13.5 * scale)),
            background=GLASS,
            foreground=TEXT,
            insertbackground=TEXT,
            borderwidth=0,
            highlightthickness=0,
        )
        self.entry.pack(fill="both", expand=True)
        self.window.update_idletasks()
        self.handle = user32.GetAncestor(self.window.winfo_id(), GA_ROOT)
        self.is_open = False
        self.question_id: int | None = None
        self.return_to: int | None = None
        self.entry.bind("<Return>", lambda event: self.close(submit=True))
        self.entry.bind("<Escape>", lambda event: self.stop())
        self.entry.bind("<FocusOut>", lambda event: self.close(submit=False))

    def open(self, question_id: int | None, geometry: str) -> None:
        # The gateway holds the task while the user types.
        send_command("compose")
        self.is_open = True
        self.question_id = question_id
        self.return_to = user32.GetForegroundWindow()
        self.window.geometry(geometry)
        self.window.deiconify()
        # Hidden again each time, as Tk can make a new window when it shows one.
        self.handle = user32.GetAncestor(self.window.winfo_id(), GA_ROOT)
        is_hidden_from_capture(self.handle)
        user32.SetForegroundWindow(self.handle)
        self.entry.focus_force()

    def stop(self) -> None:
        send_command("stop")
        self.close(submit=False)

    def close(self, submit: bool) -> None:
        if not self.is_open:
            return
        else:
            self.is_open = False
        text = self.entry.get().strip()
        if user32.GetForegroundWindow() == self.handle:
            # Tk takes two seconds to hide a window that still has the keyboard.
            user32.SetForegroundWindow(self.return_to)
        else:
            # The user has left for another window, which keeps the keyboard.
            pass
        self.window.withdraw()
        if submit and text:
            self.entry.delete(0, "end")
            if self.question_id is None:
                send_message({"type": "bar_text", "text": text})
            else:
                send_message(
                    {"type": "question_response", "id": self.question_id, "text": text}
                )
        else:
            # The text stays for the next time.
            send_command("cancel_compose")


def main() -> None:
    has_controls = "--controls" in sys.argv
    in_use = user32.GetForegroundWindow()
    # Note (Yanchuan Tang): per monitor, as in the gateway. With one setting for the whole process, Windows stretches the bar on a monitor whose scaling differs from it, which blurs it.
    shcore.SetProcessDpiAwareness(PER_MONITOR_AWARE)
    # The work area leaves out the taskbar, so the bar sits just above it.
    work_area = wintypes.RECT()
    user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work_area), 0)
    # Nothing rescales the bar now, so it is drawn at the scaling of the monitor it sits on.
    dots = wintypes.UINT()
    shcore.GetDpiForMonitor(
        user32.MonitorFromRect(ctypes.byref(work_area), MONITOR_DEFAULTTOPRIMARY),
        MDT_EFFECTIVE_DPI,
        ctypes.byref(dots),
        ctypes.byref(wintypes.UINT()),
    )
    scale = dots.value / 96
    width = capsule_width = round(WIDTH * scale)
    height = round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale)
    middle = work_area.left + (work_area.right - work_area.left - width) // 2
    left = capsule_left = middle
    top = work_area.bottom - height - round(MARGIN * scale)
    fonts = BarFonts(
        label=load_font(LABEL_FONTS, round(11 * scale)),
        body=load_font(BODY_FONTS, round(13.5 * scale)),
    )
    # Note (Yanchuan Tang): the window only holds the place and runs the loop. Its own canvas cannot draw a smooth edge or a half-opaque pixel, so the bar is a picture handed to the window as a whole.
    root = tkinter.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry(f"{width}x{height}+{left}+{top}")
    root.update_idletasks()
    window = user32.GetAncestor(root.winfo_id(), GA_ROOT)
    if has_controls:
        # Note (Jiaxin Deng): nothing is connected yet. Hidden only after it is layered, the window refuses every picture.
        user32.ShowWindow(window, SW_HIDE)
    else:
        pass
    user32.SetWindowLongW(
        window, GWL_EXSTYLE, user32.GetWindowLongW(window, GWL_EXSTYLE) | BAR_STYLE
    )
    if not is_hidden_from_capture(window):
        # Note (Yanchuan Tang): an older Windows would capture the bar, as itself or as a black box, and the model would act on what it sees. No bar is the safe way out.
        sys.exit(
            "The status bar needs Windows 10 version 2004 or later; running without it."
        )
    # Note (Yanchuan Tang): reading starts only now that the bar is sure to stay. Python aborts a process that leaves while a thread of it waits on the input, with a fatal error after the message above.
    views = start_reading()
    field = TextField(root, scale) if has_controls else None
    # How far the user has dragged the bar from its place.
    moved_x = moved_y = 0
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    pixels = ctypes.c_void_p()
    bitmap = original_bitmap = None
    bitmap_size = None
    opacity = BLENDFUNCTION(0, 0, 255, AC_SRC_ALPHA)

    def place() -> None:
        """Puts the bar where the user left it, inside the work area. A wider box has its middle over the capsule as far as it fits."""
        nonlocal left, top, capsule_left
        lowest = work_area.bottom - height - round(MARGIN * scale)
        capsule_left = max(
            work_area.left, min(middle + moved_x, work_area.right - capsule_width)
        )
        over_capsule = capsule_left - (width - capsule_width) // 2
        left = max(work_area.left, min(over_capsule, work_area.right - width))
        top = max(work_area.top, min(lowest + moved_y, work_area.bottom - height))
        root.geometry(f"{width}x{height}+{left}+{top}")

    def show(picture: Image.Image) -> None:
        nonlocal bitmap, original_bitmap, bitmap_size, width, height
        if bitmap_size != picture.size:
            width, height = picture.size
            # A negative height puts the first row at the top, as in the picture.
            header = BITMAPINFOHEADER(
                biSize=ctypes.sizeof(BITMAPINFOHEADER),
                biWidth=width,
                biHeight=-height,
                biPlanes=1,
                biBitCount=32,
            )
            replacement = gdi32.CreateDIBSection(
                memory, ctypes.byref(header), 0, ctypes.byref(pixels), None, 0
            )
            if not replacement:
                raise ctypes.WinError()
            previous = gdi32.SelectObject(memory, replacement)
            if not previous or previous == ctypes.c_void_p(-1).value:
                gdi32.DeleteObject(replacement)
                raise ctypes.WinError()
            if bitmap is None:
                original_bitmap = previous
            else:
                gdi32.DeleteObject(bitmap)
            bitmap = replacement
            bitmap_size = picture.size
            place()
        # Windows wants blue first, and every color already multiplied by its opacity.
        data = picture.convert("RGBa").tobytes("raw", "BGRa")
        ctypes.memmove(pixels, data, len(data))
        user32.UpdateLayeredWindow(
            window,
            screen,
            ctypes.byref(wintypes.POINT(left, top)),
            ctypes.byref(wintypes.SIZE(width, height)),
            memory,
            ctypes.byref(wintypes.POINT(0, 0)),
            0,
            ctypes.byref(opacity),
            ULW_ALPHA,
        )

    phase = Phase.IDLE
    base: Image.Image | None = None
    current: BarView | None = None
    is_shown = not has_controls
    layout: BoxLayout | None = None
    first_line = 0
    shown_revision, closed_revision = 0, -1
    max_height = work_area.bottom - work_area.top - round(2 * MARGIN * scale)
    pressed_at: tuple[int, int] | None = None
    drag_from: tuple[int, int] | None = None
    # Note (Jiaxin Deng): a reader keeps the text they were at while a resize changes its lines.
    box_size: tuple[float, float] = (WIDTH, BOX_HEIGHT)
    resizing: BoxDrag | None = None
    kept_character: int | None = None
    drawn_capsule = 0.0

    def redraw() -> None:
        """Draws the view again. A new reply starts at its first line, and new lines are followed only from the end."""
        nonlocal base, layout, first_line, shown_revision, width
        nonlocal kept_character, drawn_capsule
        view = current
        if view.assistant_revision == closed_revision and view.question_id is None:
            view = replace(view, rows=(), assistant_text="")
        else:
            pass
        was_at_end = layout is None or first_line >= layout.last_first_line
        layout = (
            box_layout(view, scale, fonts, max_height, box_size)
            if has_controls
            else None
        )
        if layout is None:
            first_line = 0
        elif view.assistant_revision != shown_revision:
            first_line = layout.reply_line
            kept_character = None
        elif resizing is not None and kept_character is not None:
            first_line = line_with(layout, kept_character)
        elif was_at_end:
            first_line = layout.last_first_line
        else:
            pass
        shown_revision = view.assistant_revision
        first_line = min(first_line, layout.last_first_line) if layout else 0
        width = layout.width if layout is not None else capsule_width
        place()
        drawn_capsule = (capsule_left - left) / scale
        base = draw_base(
            view,
            scale,
            fonts,
            max_height=max_height,
            controls=has_controls,
            first_line=first_line,
            box=layout,
            capsule_left=drawn_capsule,
        )
        show_wave()

    def show_wave() -> None:
        show(draw_wave(base, phase, time.monotonic(), scale, drawn_capsule))

    def scroll(event: tkinter.Event) -> None:
        nonlocal first_line
        if layout is not None:
            wanted = first_line - round(event.delta / WHEEL_DELTA * WHEEL_LINES)
            first_line = max(0, min(wanted, layout.last_first_line))
            redraw()
        else:
            pass

    def set_click_through(is_through: bool) -> None:
        style = user32.GetWindowLongW(window, GWL_EXSTYLE)
        wanted = style | CLICK_THROUGH if is_through else style & ~CLICK_THROUGH
        if wanted != style:
            user32.SetWindowLongW(window, GWL_EXSTYLE, wanted)
        else:
            pass

    def edges_at(event: tkinter.Event) -> tuple[int, int] | None:
        if layout is None or not current.interactive:
            return None
        else:
            return box_edges(
                (event.x, event.y), (layout.width, layout.height), -1, scale
            )

    def hover(event: tkinter.Event) -> None:
        root.configure(cursor=EDGE_CURSORS.get(edges_at(event), ""))

    def press(event: tkinter.Event) -> None:
        nonlocal pressed_at, drag_from, resizing, kept_character
        pressed_at, drag_from = (event.x_root, event.y_root), None
        edges = edges_at(event)
        if edges is not None:
            kept_character = sum(map(len, layout.lines[:first_line]))
            resizing = BoxDrag(
                size=box_size,
                frame=points(left, top, layout.width, layout.height),
                edges=edges,
                pointer=points(*pressed_at),
                center=(capsule_left + capsule_width / 2) / scale,
                screen=points(
                    work_area.left,
                    work_area.top,
                    work_area.right - work_area.left,
                    work_area.bottom - work_area.top,
                ),
                minimum_width=WIDTH,
            )
        else:
            pass

    def points(*pixels: float) -> tuple[float, ...]:
        return tuple(value / scale for value in pixels)

    def drag(event: tkinter.Event) -> None:
        nonlocal moved_x, moved_y, drag_from, box_size
        if pressed_at is None:
            return
        elif resizing is not None:
            chosen = resizing.size_at(points(event.x_root, event.y_root))
            if chosen != box_size:
                box_size = chosen
                redraw()
            else:
                pass
            return
        elif drag_from is None:
            distance = math.dist(pressed_at, (event.x_root, event.y_root))
            if distance < DRAG_THRESHOLD_POINTS * scale:
                return
            else:
                drag_from = pressed_at
                # The field is a window of its own and would stay behind.
                field.close(submit=False)
        else:
            pass
        start_left, start_top = capsule_left, top
        step_x, step_y = event.x_root - drag_from[0], event.y_root - drag_from[1]
        drag_from = event.x_root, event.y_root
        moved_x, moved_y = moved_x + step_x, moved_y + step_y
        place()
        # A step past the edge of the work area is dropped, so the way back starts at once.
        moved_x += capsule_left - start_left - step_x
        moved_y += top - start_top - step_y
        if base is None:
            pass
        elif (capsule_left - left) / scale != drawn_capsule:
            # Note (Jiaxin Deng): the box has reached the edge of the screen, and the capsule goes on under it.
            redraw()
        else:
            show_wave()

    def release(event: tkinter.Event) -> None:
        nonlocal pressed_at, resizing
        was_pressed = pressed_at is not None and drag_from is None and resizing is None
        pressed_at = resizing = None
        if was_pressed and current is not None and current.interactive:
            view = current if layout is not None else None
            x, y, picture_height, picture_width = points(
                event.x, event.y, height, width
            )
            click(
                control_at(
                    x,
                    y,
                    picture_height,
                    view,
                    width=picture_width,
                    capsule_left=drawn_capsule,
                )
            )
        else:
            pass

    def click(control: Control | None) -> None:
        nonlocal closed_revision
        if control is Control.DISMISS:
            closed_revision = current.assistant_revision
            redraw()
        elif control is Control.CLOSE:
            field.close(submit=False)
            send_command("end")
        elif control is Control.BUTTON:
            command = button_command(current)
            if command is not None:
                send_command(command)
            else:
                pass
        elif control is Control.COMPOSE and not field.is_open:
            field_height = round(FIELD_HEIGHT * scale)
            field_top = top + height - round((BAR_HEIGHT + FIELD_HEIGHT) / 2 * scale)
            field_left = capsule_left + round(STATUS_LEFT * scale)
            field_width = round((BUTTON_LEFT - 8 - STATUS_LEFT) * scale)
            field.open(
                None if current.confirming else current.question_id,
                f"{field_width}x{field_height}+{field_left}+{field_top}",
            )
        else:
            pass

    if has_controls:
        send_message({"type": "bar_process", "id": os.getpid()})
        root.bind("<ButtonPress-1>", press)
        root.bind("<B1-Motion>", drag)
        root.bind("<Motion>", hover)
        root.bind("<ButtonRelease-1>", release)
        root.bind("<MouseWheel>", scroll)
    else:
        pass

    def hand_back() -> None:
        nonlocal in_use
        if field is not None and field.is_open:
            # The user is typing into the bar.
            return
        else:
            pass
        # Note (Yanchuan Tang): the first window of a new process comes up in front and takes the keyboard, whatever its styles say, so it is handed back to the window that had it.
        in_front = user32.GetForegroundWindow()
        if in_front == window:
            user32.SetForegroundWindow(in_use)
        else:
            in_use = in_front

    # Keys typed while the bar holds the keyboard are lost, so it goes back the moment the bar is shown or focused. The poll only catches what these two miss.
    for moment in ("<Map>", "<FocusIn>"):
        root.bind(moment, lambda event: hand_back())

    def refresh() -> None:
        nonlocal phase, current, is_shown, pressed_at, resizing
        hand_back()
        latest = None
        ack_ids = []
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                root.destroy()
                return
            latest = view
            if view.pointer_ack_id is not None:
                ack_ids.append(view.pointer_ack_id)
            else:
                pass
        if latest is not None:
            current, phase = latest, latest.phase
        else:
            pass
        if latest is not None and has_controls:
            set_click_through(not latest.interactive)
            for ack_id in ack_ids:
                send_message({"type": "bar_ack", "id": ack_id})
            if latest.connected != is_shown:
                is_shown = latest.connected
                user32.ShowWindow(window, SW_SHOWNOACTIVATE if is_shown else SW_HIDE)
            else:
                pass
            if not latest.interactive:
                # A click of the agent must not land in the text field either.
                field.close(submit=False)
                if resizing is not None:
                    pressed_at = resizing = None
                else:
                    pass
            else:
                pass
        else:
            pass
        # An idle wave stands still, so the window is left alone until the view changes.
        if latest is not None:
            redraw()
        elif base is not None and phase is not Phase.IDLE:
            show_wave()
        else:
            pass
        root.after(POLL_MILLISECONDS, refresh)

    try:
        refresh()
        root.mainloop()
    finally:
        if bitmap is not None:
            gdi32.SelectObject(memory, original_bitmap)
            gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory)
        user32.ReleaseDC(None, screen)


if __name__ == "__main__":
    main()
