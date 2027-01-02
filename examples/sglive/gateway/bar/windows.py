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
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import replace
from tkinter import font as tkinter_font
from tkinter import ttk

from gateway.bar.annotate import draw_annotations
from gateway.bar.colors import COLORS
from gateway.bar.image import (
    BUTTON_LEFT,
    STATUS_LEFT,
    BarFonts,
    BoxLayout,
    Control,
    Selection,
    box_layout,
    capsule_height,
    character_at,
    command_line_height,
    command_lines,
    control_at,
    copy_button_frame,
    draw_base,
    draw_request,
    draw_step,
    draw_wave,
    is_over_text,
    request_layout,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    BOX_HEIGHT,
    BOX_MIN_WIDTH,
    BOX_WIDTH,
    CAPTION_GAP,
    CARD_HEIGHT,
    GAP,
    INPUT_LINES,
    INPUT_WIDTH,
    LINE_HEIGHT,
    PADDING,
    PREVIEW_LINES,
    SCREEN_MARGIN,
    TEXT_SIZE,
    WIDTH,
    BarView,
    BoxDrag,
    Phase,
    Rectangle,
    ReplyTimer,
    ReplyTyping,
    bar_height_over_edge,
    beside_pointer,
    box_content,
    box_edges,
    box_height_limit,
    brief_at,
    button_command,
    caption_area,
    clear_height,
    clear_of,
    grown_box,
    height_for_next_reply,
    held_view,
    inside_screen,
    is_at_caption,
    is_inside,
    reply_view,
    room_beside_bar,
    room_to_grow,
    start_reading,
)
from PIL import Image, ImageFont

MARGIN = 12
POLL_MILLISECONDS = 50
COPIED_SECONDS = 2
GA_ROOT = 2
GWL_EXSTYLE = -20
# Layered lets the window show a picture with an opacity of its own for every pixel; transparent lets clicks fall through; no-activate keeps the focus where it was; a tool window has no taskbar button.
CLICK_THROUGH = 0x00000020
BAR_STYLE = 0x00080000 | CLICK_THROUGH | 0x08000000 | 0x00000080
SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
DRAG_THRESHOLD_POINTS = 4
# From the text field to the upper and the lower edge of the capsule, whose text it covers.
FIELD_MARGIN = 5
# Beside the text that is typed, which keeps room for the cursor at its end.
SCROLLER_WIDTH, CURSOR_ROOM = 8, 4
WHEEL_DELTA, WHEEL_LINES = 120, 3
SPI_GETWORKAREA = 0x0030
PER_MONITOR_AWARE = 2
MONITOR_DEFAULTTOPRIMARY = 1
MDT_EFFECTIVE_DPI = 0
# Leaves the window out of screen captures, so the model never sees the bar. Windows 10 version 2004 or later.
WDA_EXCLUDEFROMCAPTURE = 0x11
ULW_ALPHA = 2
AC_SRC_ALPHA = 1
SCROLLER_STYLE = "Input.Vertical.TScrollbar"
LABEL_FONTS = ("consolab.ttf", "consola.ttf", "lucon.ttf")
BODY_FONTS = ("msyh.ttc", "segoeui.ttf", "arial.ttf")
EDGE_CURSORS = {
    (-1, 0): "size_we",
    (1, 0): "size_we",
    (0, -1): "size_ns",
    (0, 1): "size_ns",
    (-1, -1): "size_nw_se",
    (1, 1): "size_nw_se",
    (1, -1): "size_ne_sw",
    (-1, 1): "size_ne_sw",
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


class PictureWindow:
    """A window over every other one that shows a picture, with an opacity of its own for every pixel, and never takes the keyboard."""

    # Note (Yanchuan Tang): the window only holds the place and runs the loop. Its own canvas cannot draw a smooth edge or a half-opaque pixel, so the bar is a picture handed to the window as a whole.
    def __init__(
        self, window: tkinter.Tk | tkinter.Toplevel, geometry: str, is_shown: bool
    ) -> None:
        self.window = window
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.geometry(geometry)
        window.update_idletasks()
        self.handle = user32.GetAncestor(window.winfo_id(), GA_ROOT)
        self.is_shown = is_shown
        user32.SetWindowLongW(
            self.handle,
            GWL_EXSTYLE,
            user32.GetWindowLongW(self.handle, GWL_EXSTYLE) | BAR_STYLE,
        )
        # On Windows 10, SetWindowDisplayAffinity fails once a layered window is hidden or already updated via
        # UpdateLayeredWindow, while hiding before the first UpdateLayeredWindow causes later updates to fail.
        # Set capture exclusion first, seed a 1x1 transparent layered surface when starting hidden, and then hide.
        self.is_excluded = is_hidden_from_capture(self.handle)
        self.memory = gdi32.CreateCompatibleDC(None)
        self.pixels = ctypes.c_void_p()
        self.bitmap = self.original_bitmap = None
        self.size: tuple[int, int] | None = None
        if not is_shown:
            self.show(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0)
            user32.ShowWindow(self.handle, SW_HIDE)
        else:
            pass

    def show(self, picture: Image.Image, left: int, top: int) -> None:
        width, height = picture.size
        if self.size != picture.size:
            # A negative height puts the first row at the top, as in the picture.
            header = BITMAPINFOHEADER(
                biSize=ctypes.sizeof(BITMAPINFOHEADER),
                biWidth=width,
                biHeight=-height,
                biPlanes=1,
                biBitCount=32,
            )
            replacement = gdi32.CreateDIBSection(
                self.memory, ctypes.byref(header), 0, ctypes.byref(self.pixels), None, 0
            )
            if not replacement:
                raise ctypes.WinError()
            previous = gdi32.SelectObject(self.memory, replacement)
            if not previous or previous == ctypes.c_void_p(-1).value:
                gdi32.DeleteObject(replacement)
                raise ctypes.WinError()
            if self.bitmap is None:
                self.original_bitmap = previous
            else:
                gdi32.DeleteObject(self.bitmap)
            self.bitmap = replacement
            self.size = picture.size
        self.window.geometry(f"{width}x{height}+{left}+{top}")
        # Windows wants blue first, and every color already multiplied by its opacity.
        data = picture.convert("RGBa").tobytes("raw", "BGRa")
        ctypes.memmove(self.pixels, data, len(data))
        user32.UpdateLayeredWindow(
            self.handle,
            None,
            ctypes.byref(wintypes.POINT(left, top)),
            ctypes.byref(wintypes.SIZE(width, height)),
            self.memory,
            ctypes.byref(wintypes.POINT(0, 0)),
            0,
            ctypes.byref(BLENDFUNCTION(0, 0, 255, AC_SRC_ALPHA)),
            ULW_ALPHA,
        )

    def set_visible(self, is_shown: bool) -> None:
        if is_shown != self.is_shown:
            self.is_shown = is_shown
            user32.ShowWindow(self.handle, SW_SHOWNOACTIVATE if is_shown else SW_HIDE)
        else:
            pass

    def set_click_through(self, is_through: bool) -> None:
        style = user32.GetWindowLongW(self.handle, GWL_EXSTYLE)
        wanted = style | CLICK_THROUGH if is_through else style & ~CLICK_THROUGH
        if wanted != style:
            user32.SetWindowLongW(self.handle, GWL_EXSTYLE, wanted)
        else:
            pass

    def close(self) -> None:
        if self.bitmap is not None:
            gdi32.SelectObject(self.memory, self.original_bitmap)
            gdi32.DeleteObject(self.bitmap)
        else:
            pass
        gdi32.DeleteDC(self.memory)


def scrolled_line(first_line: int, delta: int, visible: int, last: int) -> int:
    """The first line to show after a turn of the wheel, which goes as far as the last one of these."""
    lines = round(delta / WHEEL_DELTA * WHEEL_LINES)
    wanted = first_line - max(-visible, min(lines, visible))
    return max(0, min(wanted, last))


class RequestBox:
    """The last request that SGLive took, under the capsule and as wide. A long one shows its end, and the user scrolls to the rest."""

    def __init__(self, panel: PictureWindow, scale: float, fonts: BarFonts) -> None:
        self.panel = panel
        self.scale = scale
        self.fonts = fonts
        self.request = ""
        self.first_line = 0
        self.layout: BoxLayout | None = None
        self.picture: Image.Image | None = None
        self.placed: tuple[Image.Image, int, int] | None = None

    @property
    def room(self) -> int:
        """The height in pixels that it takes under the capsule, with the gap."""
        if self.layout is None:
            return 0
        else:
            return round(GAP * self.scale) + int(self.layout.height)

    def lay_out(self, request: str, width: int, max_height: float) -> None:
        if not request:
            self.request, self.layout, self.picture = "", None, None
            return
        else:
            layout = request_layout(request, width, self.scale, self.fonts, max_height)
        if layout == self.layout and request == self.request:
            return
        elif request != self.request or self.first_line == self.layout.last_first_line:
            # A reader at the end stays there when the capsule gets another width.
            self.request, self.first_line = request, layout.last_first_line
        else:
            self.first_line = min(self.first_line, layout.last_first_line)
        self.layout = layout
        self.draw()

    def draw(self) -> None:
        self.picture = draw_request(
            self.layout, self.first_line, self.scale, self.fonts
        )

    def scroll(self, delta: int) -> bool:
        if self.layout is None:
            return False
        else:
            previous = self.first_line
        self.first_line = scrolled_line(
            previous, delta, self.layout.visible_lines, self.layout.last_first_line
        )
        if self.first_line != previous:
            self.draw()
            return True
        else:
            return False

    def show(self, left: int, capsule_bottom: int) -> None:
        if self.picture is None:
            self.panel.set_visible(False)
            return
        else:
            wanted = self.picture, left, capsule_bottom + round(GAP * self.scale)
        if wanted != self.placed:
            self.placed = wanted
            self.panel.show(*wanted)
        else:
            pass
        self.panel.set_visible(True)


class TextBox:
    """A text that the user scrolls, resizes and closes: over the capsule, or free beside the pointer."""

    def __init__(
        self,
        scale: float,
        fonts: BarFonts,
        width: float,
        screen_height: float,
        is_free: bool = False,
    ) -> None:
        self.scale = scale
        self.fonts = fonts
        self.minimum_width = min(width, BOX_MIN_WIDTH) if is_free else width
        self.is_free = is_free
        # The height is infinite until the user chooses one.
        self.size: tuple[float, float] = width, math.inf
        # The height before a drag of the text that shows now.
        self.height_before = 0.0
        self.room: tuple[float, float] = width, BOX_HEIGHT
        self.screen_height = screen_height
        self.layout: BoxLayout | None = None
        self.first_line = 0
        self.shown_revision, self.closed_revision = 0, -1
        self.drag: BoxDrag | None = None
        # Note (Jiaxin Deng): a reader keeps the text they were at while a resize changes its lines.
        self.kept_character: int | None = None
        # Where the selection began and where it goes to, as places in the text.
        self.selected: tuple[int, int] | None = None
        self.is_selecting = self.is_copy_pressed = self.shows_copy = False
        self.pointer: tuple[float, float] = 0, 0
        self.copied_at: float | None = None
        self.chinese = False

    @property
    def is_selected_in(self) -> bool:
        """Whether the user holds the button of the mouse over the text or over the copy button."""
        return self.is_selecting or self.is_copy_pressed

    @property
    def is_in_hand(self) -> bool:
        return self.drag is not None or self.is_selected_in

    def clear_selection(self) -> None:
        self.selected = self.copied_at = None
        self.is_selecting = self.is_copy_pressed = self.shows_copy = False

    def selection(self) -> Selection | None:
        if self.selected is None:
            return None
        elif not self.shows_copy:
            label = ""
        elif self.copied_at is not None:
            label = "已复制" if self.chinese else "Copied"
        else:
            label = "复制" if self.chinese else "Copy"
        return Selection(
            start=min(self.selected),
            end=max(self.selected),
            label=label,
            is_copied=self.copied_at is not None,
        )

    def is_on_copy(self, x: float, y: float) -> bool:
        if not self.shows_copy:
            return False
        else:
            left, top, right, bottom = copy_button_frame(
                self.layout, self.selection().label, self.scale, self.fonts
            )
            return left <= x <= right and top <= y <= bottom

    def press_copy(self, x: float, y: float) -> bool:
        self.is_copy_pressed = self.is_on_copy(x, y)
        return self.is_copy_pressed

    def place_at(self, x: float, y: float) -> int:
        return character_at(
            self.layout, self.first_line, (x, y), self.scale, self.fonts
        )

    def start_selecting(self, x: float, y: float) -> bool:
        """Whether there is text at this pixel of the box, which a drag then selects."""
        if self.layout is None or not is_over_text(
            self.layout, self.first_line, (x, y), self.scale, self.fonts
        ):
            return False
        else:
            self.clear_selection()
            self.selected = (self.place_at(x, y),) * 2
            self.pointer, self.is_selecting = (x, y), True
            return True

    def select_to(self, x: float, y: float) -> bool:
        previous = self.selected
        self.pointer = x, y
        self.selected = previous[0], self.place_at(x, y)
        return self.selected != previous

    def finish_selecting(self) -> None:
        if self.is_selecting and self.selected[0] != self.selected[1]:
            self.shows_copy = True
        elif self.is_selecting:
            self.selected = None
        else:
            pass
        self.is_selecting = self.is_copy_pressed = False

    def release_copy(self, x: float, y: float) -> str:
        """The text to copy, if the button was pressed and let go."""
        was_pressed, self.is_copy_pressed = self.is_copy_pressed, False
        if was_pressed and self.is_on_copy(x, y):
            self.copied_at = time.monotonic()
            selection = self.selection()
            return self.layout.text[selection.start : selection.end]
        else:
            return ""

    def tick(self, now: float) -> bool:
        """Scrolls under a selection that has left the text, and takes the button away some time after the copy. Whether anything changed."""
        if self.is_selecting:
            line_height = self.layout.line_height
            top = PADDING * self.scale + self.layout.header_height
            y = self.pointer[1] - top
            if y < 0:
                step = -1
            elif y >= self.layout.visible_lines * line_height:
                step = 1
            else:
                step = 0
            first = max(0, min(self.first_line + step, self.layout.last_first_line))
            if first != self.first_line:
                self.first_line = first
                self.select_to(*self.pointer)
                return True
            else:
                return False
        elif (
            self.shows_copy
            and self.copied_at is not None
            and now - self.copied_at >= COPIED_SECONDS
        ):
            self.shows_copy, self.copied_at = False, None
            return True
        else:
            return False

    def lay_out(self, view: BarView, most_height: float | None = None) -> BarView:
        """The view as the box shows it. A new reply shows its end, and new lines are followed only from the end."""
        layout = self.layout
        shown_text = layout.text if layout is not None else ""
        was_at_end = layout is None or self.first_line >= layout.last_first_line
        if view.assistant_revision != self.shown_revision and self.drag is None:
            height = height_for_next_reply(
                self.size[1], self.height_before, self.screen_height
            )
            self.size = self.size[0], height
            self.height_before = 0.0
        else:
            pass
        if view.assistant_revision == self.closed_revision and view.question_id is None:
            view = replace(view, rows=(), assistant_text="", notice="")
        else:
            pass
        width, height = self.shown_size()
        self.layout = layout = box_layout(
            view,
            self.scale,
            self.fonts,
            None,
            (width, height if most_height is None else min(height, most_height)),
        )
        self.chinese = view.chinese
        if self.selected is None:
            pass
        elif layout is None or view.assistant_revision != self.shown_revision:
            self.clear_selection()
        elif layout.text[: max(self.selected)] != shown_text[: max(self.selected)]:
            # More text after the selection leaves it as it is.
            self.clear_selection()
        else:
            pass
        if layout is None:
            self.first_line = 0
        elif view.assistant_revision != self.shown_revision:
            self.first_line = layout.last_first_line
            self.kept_character = None
        elif self.drag is not None and self.kept_character is not None:
            self.first_line = line_with(layout, self.kept_character)
        elif was_at_end:
            self.first_line = layout.last_first_line
        else:
            pass
        self.shown_revision = view.assistant_revision
        if layout is not None:
            self.first_line = min(self.first_line, layout.last_first_line)
        else:
            pass
        return view

    def shown_size(self) -> tuple[float, float]:
        width = max(self.size[0], self.minimum_width)
        height = box_height_limit(self.size[1], self.screen_height)
        return min(width, self.room[0]), min(height, self.room[1])

    def scroll(self, delta: int) -> bool:
        previous = self.first_line
        self.first_line = scrolled_line(
            previous, delta, self.layout.visible_lines, self.layout.last_first_line
        )
        return self.first_line != previous

    def edges_at(self, event: tkinter.Event) -> tuple[int, int] | None:
        if self.layout is None:
            return None
        else:
            return box_edges(
                (event.x, event.y),
                (self.layout.width, self.layout.height),
                0 if self.is_free else -1,
                self.scale,
            )

    def hold(
        self,
        edges: tuple[int, int],
        pointer: tuple[float, float],
        origin: tuple[float, float],
        screen: Rectangle,
        center: float | None = None,
    ) -> None:
        """Begins a drag, with all lengths in points."""
        is_at_end = self.first_line >= self.layout.last_first_line
        self.kept_character = (
            None if is_at_end else sum(map(len, self.layout.lines[: self.first_line]))
        )
        self.height_before = max(self.height_before, self.size[1])
        size = self.layout.width / self.scale, self.layout.height / self.scale
        self.drag = BoxDrag(
            size=self.shown_size(),
            frame=(*origin, *size),
            edges=edges,
            pointer=pointer,
            center=center,
            screen=screen,
            minimum_width=self.minimum_width,
        )


class TextField:
    """A text field over the status line, in a window of its own, as a picture cannot hold one. It has the keyboard only while it is open.

    It grows with its text. Each change of what it needs calls changed, which fits and places it.
    """

    def __init__(self, root: tkinter.Tk, scale: float) -> None:
        self.window = tkinter.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.configure(background=COLORS.face)
        self.scale = scale
        # A negative size is in pixels, so it follows the scaling of the bar and not that of Tk.
        self.font = tkinter_font.Font(
            root=self.window,
            family="Microsoft YaHei UI",
            size=-round(TEXT_SIZE * scale),
        )
        self.entry = tkinter.Text(
            self.window,
            font=self.font,
            background=COLORS.face,
            foreground=COLORS.text,
            insertbackground=COLORS.text,
            borderwidth=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            wrap="word",
            undo=True,
        )
        # Tk breaks a line only at spaces or anywhere, and Chinese has no spaces.
        self.entry.tag_configure("anywhere", wrap="char")
        style = ttk.Style(self.window)
        # The themes of Windows draw a scroller in their own colors.
        style.theme_use("clam")
        style.layout(
            SCROLLER_STYLE,
            [
                (
                    "Vertical.Scrollbar.trough",
                    {
                        "sticky": "ns",
                        "children": [
                            (
                                "Vertical.Scrollbar.thumb",
                                {"expand": True, "sticky": "nswe"},
                            )
                        ],
                    },
                )
            ],
        )
        style.configure(
            SCROLLER_STYLE,
            background=COLORS.secondary,
            troughcolor=COLORS.face,
            bordercolor=COLORS.face,
            lightcolor=COLORS.secondary,
            darkcolor=COLORS.secondary,
            gripcount=0,
            arrowsize=round(SCROLLER_WIDTH * scale),
        )
        style.map(SCROLLER_STYLE, background=[("active", COLORS.text)])
        self.scroller = ttk.Scrollbar(
            self.window, style=SCROLLER_STYLE, command=self.entry.yview
        )
        self.entry.configure(yscrollcommand=self.scroller.set)
        self.changed: Callable[[], None] = lambda: None
        self.fitted: tuple[object, ...] | None = None
        self.size = 0, 0
        self.window.update_idletasks()
        self.handle = user32.GetAncestor(self.window.winfo_id(), GA_ROOT)
        self.is_open = False
        self.question_id: int | None = None
        self.return_to: int | None = None
        self.escape_stops = True
        self.entry.bind("<Return>", self.submit)
        self.entry.bind("<Escape>", lambda event: self.stop())
        self.entry.bind("<<Modified>>", self.note_change)
        self.entry.bind("<FocusOut>", lambda event: self.close(submit=False))

    def text(self) -> str:
        return self.entry.get("1.0", "end-1c")

    def submit(self, event: tkinter.Event) -> str:
        self.close(submit=True)
        # Otherwise the key also adds a line to the text.
        return "break"

    def note_change(self, event: tkinter.Event) -> None:
        # Tk reports only the first change until this is reset, which is reported too.
        if self.entry.edit_modified():
            self.entry.edit_modified(False)
            if self.is_open:
                self.changed()
            else:
                pass
        else:
            pass

    def fit(self, least_width: int, most_width: int, most_lines: int) -> int:
        """The width in pixels that the text gets. Its height is in size, and its cursor stays in sight."""
        text = self.text()
        wanted = text, least_width, most_width, most_lines
        if wanted == self.fitted:
            return self.size[0]
        else:
            self.fitted = wanted
        longest = max(self.font.measure(line) for line in text.split("\n"))
        needed = longest + round(CURSOR_ROOM * self.scale)
        width = max(least_width, min(needed, most_width))
        self.entry.tag_remove("anywhere", "1.0", "end")
        for number, line in enumerate(text.split("\n"), 1):
            if max(line, default="") >= "\u2e80":
                self.entry.tag_add("anywhere", f"{number}.0", f"{number}.end")
            else:
                pass
        line_height = self.font.metrics("linespace")
        scroller_width = round(SCROLLER_WIDTH * self.scale)

        def count_lines(text_width: int) -> int:
            self.entry.place(x=0, width=text_width, height=line_height * most_lines)
            self.window.update_idletasks()
            return 1 + (self.entry.count("1.0", "end-1c", "displaylines") or (0,))[0]

        line_count = count_lines(width)
        if line_count > most_lines:
            line_count = most_lines
            count_lines(width - 2 * scroller_width)
            self.scroller.place(
                relx=1, rely=0.5, anchor="e", width=scroller_width, relheight=1
            )
        else:
            self.scroller.place_forget()
        height = line_count * line_height
        self.entry.place(rely=0.5, anchor="w", height=height)
        self.window.update_idletasks()
        # Note (Jiaxin Deng): Tk scrolls before the field has grown, so it starts again at the first line.
        self.entry.yview_moveto(0)
        self.entry.see("insert")
        self.size = width, height
        return width

    def place(self, left: int, top: int, width: int, height: int) -> None:
        self.window.geometry(f"{width}x{height}+{left}+{top}")

    def open(self, question_id: int | None) -> None:
        # The gateway holds the task while the user types.
        send_command("compose")
        self.is_open = True
        self.question_id = question_id
        self.return_to = user32.GetForegroundWindow()
        self.changed()
        self.entry.see("insert")
        self.window.deiconify()
        # Hidden again each time, as Tk can make a new window when it shows one.
        self.handle = user32.GetAncestor(self.window.winfo_id(), GA_ROOT)
        is_hidden_from_capture(self.handle)
        user32.SetForegroundWindow(self.handle)
        self.entry.focus_force()

    def stop(self) -> None:
        if self.escape_stops:
            send_command("stop")
        else:
            pass
        self.close(submit=False)

    def close(self, submit: bool) -> None:
        if not self.is_open:
            return
        else:
            self.is_open = False
        text = self.text().strip()
        if user32.GetForegroundWindow() == self.handle:
            # Tk takes two seconds to hide a window that still has the keyboard.
            user32.SetForegroundWindow(self.return_to)
        else:
            # The user has left for another window, which keeps the keyboard.
            pass
        self.window.withdraw()
        if submit and text:
            self.entry.delete("1.0", "end")
            self.entry.edit_reset()
            if self.question_id is None:
                send_message({"type": "bar_text", "text": text})
            else:
                send_message(
                    {"type": "question_response", "id": self.question_id, "text": text}
                )
        else:
            # The text stays for the next time.
            send_command("cancel_compose")
        self.changed()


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
    width = capsule_width = usual_width = round(WIDTH * scale)
    height = round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale)
    middle = work_area.left + (work_area.right - work_area.left - width) // 2
    left = capsule_left = middle
    work_height = work_area.bottom - work_area.top
    # What is always free under the capsule for the request, and as much over it for a caption.
    room = (
        math.ceil(room_beside_bar(work_height / scale, BAR_HEIGHT) * scale)
        if has_controls
        else 0
    )
    # Only the user moves the capsule, and a confirmation that does not fit over it.
    capsule_bottom = work_area.bottom - room - round(MARGIN * scale)
    top = capsule_bottom - height
    fonts = BarFonts(
        label=load_font(LABEL_FONTS, round(11 * scale)),
        body=load_font(BODY_FONTS, round(TEXT_SIZE * scale)),
    )
    root = tkinter.Tk()
    panel = PictureWindow(
        root, f"{width}x{height}+{left}+{top}", is_shown=not has_controls
    )
    if not panel.is_excluded:
        # Note (Yanchuan Tang): an older Windows would capture the bar, as itself or as a black box, and the model would act on what it sees. No bar is the safe way out.
        sys.exit(
            "The status bar needs Windows 10 version 2004 or later; running without it."
        )
    # Note (Yanchuan Tang): reading starts only now that the bar is sure to stay. Python aborts a process that leaves while a thread of it waits on the input, with a fatal error after the message above.
    views = start_reading()
    field = TextField(root, scale) if has_controls else None
    # How far the user has dragged the bar to the side.
    moved_x = 0
    if has_controls:
        reply_panel, step_panel, request_panel = (
            PictureWindow(tkinter.Toplevel(root), f"1x1+{left}+{top}", is_shown=False)
            for _ in range(3)
        )
        panels = panel, reply_panel, step_panel, request_panel
        request_box = RequestBox(request_panel, scale, fonts)
    else:
        panels = (panel,)
        request_box = None
    # Kept separate from interactive panels so clicks always pass through the full-screen overlay.
    annotate_panel: PictureWindow | None = None
    annotate_revision = 0
    raw_w = user32.GetSystemMetrics(0)
    raw_h = user32.GetSystemMetrics(1)
    screen_w = (
        raw_w
        if isinstance(raw_w, int) and raw_w > 0
        else (work_area.right - work_area.left)
    )
    screen_h = (
        raw_h
        if isinstance(raw_h, int) and raw_h > 0
        else (work_area.bottom - work_area.top)
    )

    def request_room() -> int:
        return request_box.room if request_box is not None else 0

    def place() -> None:
        """Keeps the bar where the user left it, with room for the boxes over and under it. A wider box has its middle over the capsule as far as it fits."""
        nonlocal left, top, capsule_left, capsule_bottom
        # The capsule grows to both sides.
        wanted_left = middle + moved_x - (capsule_width - usual_width) // 2
        capsule_left = max(
            work_area.left, min(wanted_left, work_area.right - capsule_width)
        )
        over_capsule = capsule_left - (width - capsule_width) // 2
        left = max(work_area.left, min(over_capsule, work_area.right - width))
        has_card = current is None or not has_controls or current.confirming
        capsule_bottom = work_area.bottom - round(
            bar_height_over_edge(
                work_area.bottom - capsule_bottom,
                height if has_card else 0,
                BAR_HEIGHT * scale,
                work_height,
                room,
            )
        )
        top = capsule_bottom - height

    def show(picture: Image.Image) -> None:
        nonlocal width, height
        if picture.size != panel.size:
            width, height = picture.size
            place()
        else:
            pass
        panel.show(picture, left, top)
        if request_box is not None:
            request_box.show(capsule_left, top + height)
        else:
            pass

    def points(*pixels: float) -> tuple[float, ...]:
        return tuple(value / scale for value in pixels)

    phase = Phase.IDLE
    base: Image.Image | None = None
    # The last view, and the one that is drawn while the user holds a caption.
    received: BarView | None = None
    current: BarView | None = None
    max_height = work_height - (room or round(2 * MARGIN * scale))
    screen = points(
        work_area.left,
        work_area.top,
        work_area.right - work_area.left,
        work_area.bottom - work_area.top,
    )
    pressed_at: tuple[int, int] | None = None
    drag_from: tuple[int, int] | None = None
    box = TextBox(scale, fonts, WIDTH, screen[3])
    reply = TextBox(scale, fonts, BOX_WIDTH, screen[3], is_free=True)
    reply_left = reply_top = 0
    reply_picture: Image.Image | None = None
    # The task of the caption, the point it is beside, and whether the user has put it somewhere else.
    caption_id = -1
    caption_point: tuple[float, float] | None = None
    is_caption_held = False
    # Where the bar was when the caption was last put beside it.
    bar_by_caption: Rectangle = (0, 0, 0, 0)
    # The height of the capsule in points, which long words add to.
    capsule_points: float = BAR_HEIGHT
    preview_lines = PREVIEW_LINES
    # The lines of the live words in the capsule. Without a first line they are the newest.
    shown_words: list[str] = []
    first_word_line: int | None = None
    last_first_word_line = 0
    step_text = ""
    step_picture: Image.Image | None = None
    step_place: tuple[object, ...] | None = None
    # The reply whose cross the last press was on.
    pressed_cross: int | None = None
    drawn_capsule = 0.0
    reply_timer = ReplyTimer(sys.argv)
    typing = ReplyTyping()

    def most_lines(line_height: float) -> int:
        """How far the capsule grows, which leaves a line of a caption over it."""
        least_caption = GAP + 2 * PADDING + LINE_HEIGHT
        more = capsule_bottom - work_area.top - (BAR_HEIGHT + least_caption) * scale
        return 1 + max(0, int(more / line_height))

    def caption_room() -> tuple[float, float]:
        over = (capsule_bottom - work_area.top) / scale
        return screen[2], over - GAP - capsule_points

    def fit_capsule() -> None:
        """Gives the capsule the room of what the user says, or of what the user types."""
        nonlocal capsule_width, capsule_points, preview_lines
        nonlocal shown_words, first_word_line, last_first_word_line
        preview_lines = min(
            PREVIEW_LINES, most_lines(command_line_height(scale, fonts))
        )
        words = command_lines(current, scale, fonts)
        last_first_word_line = max(0, len(words) - preview_lines)
        if first_word_line is None or first_word_line >= last_first_word_line:
            first_word_line = None
            shown_words = words[last_first_word_line:]
        else:
            shown_words = words[first_word_line : first_word_line + preview_lines]
        capsule_points = capsule_height(shown_words, scale, fonts)
        capsule_width = usual_width
        if field.is_open:
            line_height = field.font.metrics("linespace")
            least_width = round((BUTTON_LEFT - 8 - STATUS_LEFT) * scale)
            most_width = min(
                round(INPUT_WIDTH * scale),
                least_width + work_area.right - work_area.left - usual_width,
            )
            line_limit = min(INPUT_LINES, most_lines(line_height))
            capsule_width += (
                field.fit(least_width, most_width, line_limit) - least_width
            )
            more_height = field.size[1] - line_height
            capsule_points = max(capsule_points, BAR_HEIGHT + more_height / scale)
        else:
            pass
        box.minimum_width = capsule_width / scale

    def place_field() -> None:
        field_height = round((capsule_points - 2 * FIELD_MARGIN) * scale)
        field.place(
            capsule_left + round(STATUS_LEFT * scale),
            top + height - field_height - round(FIELD_MARGIN * scale),
            field.size[0],
            field_height,
        )

    def redraw() -> None:
        nonlocal base, width, drawn_capsule
        if has_controls:
            fit_capsule()
            request_box.lay_out(
                current.request, capsule_width, room - round(GAP * scale)
            )
            box.room = caption_room()
            view = box.lay_out(current)
        else:
            view = current
        width = box.layout.width if box.layout is not None else capsule_width
        place()
        drawn_capsule = (capsule_left - left) / scale
        base = draw_base(
            view,
            scale,
            fonts,
            max_height=max_height,
            controls=has_controls,
            first_line=box.first_line,
            box=box.layout,
            capsule_left=drawn_capsule,
            capsule_size=points(capsule_width, capsule_points * scale),
            selection=box.selection(),
            words=shown_words,
        )
        show_wave()
        if has_controls and field.is_open:
            place_field()
        else:
            pass

    def show_wave() -> None:
        show(draw_wave(base, phase, time.monotonic(), scale, drawn_capsule))

    def capsule_frame() -> Rectangle:
        """With the request under it."""
        pixels = round(capsule_points * scale)
        return points(
            capsule_left,
            top + height - pixels,
            capsule_width,
            pixels + request_room(),
        )

    def bar_frame() -> Rectangle:
        """With the box over the capsule and the request under it."""
        return points(left, top, width, height + request_room())

    def reply_frame() -> Rectangle:
        return points(reply_left, reply_top, *reply_panel.size)

    def redraw_reply() -> None:
        nonlocal reply_picture
        # Note (Jiaxin Deng): the capsule is drawn too and cut off, so that both boxes have one drawing.
        reply_picture = draw_base(
            replace(reply_view(current), preview=""),
            scale,
            fonts,
            controls=True,
            first_line=reply.first_line,
            box=reply.layout,
            selection=reply.selection(),
        ).crop((0, 0, reply.layout.width, round(reply.layout.height)))
        reply_panel.show(reply_picture, reply_left, reply_top)

    def can_follow() -> bool:
        """Whether the caption goes along with the pointer of the agent, which it does not while the user has it or is at it."""
        if reply.is_in_hand:
            return False
        elif caption_id != current.box_id:
            return True
        elif is_caption_held:
            return False
        else:
            return not is_at_caption(
                points(*root.winfo_pointerxy()),
                reply_frame(),
                points(*current.reply_point),
            )

    def show_caption(view: BarView) -> None:
        nonlocal reply_left, reply_top, caption_id, caption_point, is_caption_held
        follows = can_follow()
        # More of the same text in the same place.
        grows = (
            reply_panel.is_shown
            and caption_id == view.box_id
            and caption_point == current.reply_point
            and reply.shown_revision == view.assistant_revision
        )
        if caption_id != view.box_id:
            # Another task takes nothing out of the hand of the user.
            caption_id, is_caption_held = view.box_id, reply.drag is not None
        else:
            pass
        goes = follows and not grows
        if goes:
            caption_point = current.reply_point
        else:
            pass
        if goes or reply.drag is not None or not reply_panel.is_shown:
            area = screen
        else:
            area = room_to_grow(
                reply_frame(), screen, bar_frame(), bar_by_caption, is_y_down=True
            )
        if follows:
            point = points(*caption_point)
            area = caption_area(point, screen, bar_frame(), is_y_down=True) or area
        else:
            pass
        if goes:
            reply.room = (
                screen[2] - 2 * SCREEN_MARGIN,
                clear_height(area, capsule_frame()),
            )
        else:
            pass
        reply.lay_out(view, area[3])
        size = points(reply.layout.width, round(reply.layout.height))
        if follows and grows:
            place = grown_box(reply_frame(), size, points(*caption_point), area)
            # It can grow as far as the bar, which must stay free.
            place = clear_of((*place, *size), screen, bar_frame())
        elif follows:
            place = beside_pointer(
                points(*caption_point),
                size,
                area,
                capsule_frame(),
                (bar_frame(),),
                is_y_down=True,
                gap=CAPTION_GAP,
            )
        else:
            place = inside_screen(points(reply_left, reply_top), size, area)
            if reply.drag is None:
                place = clear_of((*place, *size), screen, bar_frame())
            else:
                pass
        reply_left, reply_top = (round(value * scale) for value in place)
        redraw_reply()
        reply_panel.set_visible(True)

    def show_step() -> None:
        nonlocal step_text, step_picture, step_place
        if current.step != step_text:
            step_text, step_place = current.step, None
            step_picture = draw_step(step_text, scale, fonts)
        else:
            pass
        point = current.cursor_point if current.has_acted else root.winfo_pointerxy()
        others = (
            (bar_frame(), reply_frame()) if reply_panel.is_shown else (bar_frame(),)
        )
        wanted = point, capsule_frame(), others
        if wanted != step_place:
            step_place = wanted
            place_left, place_top = beside_pointer(
                points(*point),
                points(*step_picture.size),
                screen,
                capsule_frame(),
                others,
                is_y_down=True,
            )
            step_panel.show(
                step_picture, round(place_left * scale), round(place_top * scale)
            )
        else:
            pass
        step_panel.set_visible(True)

    def scroll(event: tkinter.Event) -> None:
        nonlocal first_word_line
        if last_first_word_line and event.y >= height - capsule_points * scale:
            shown = first_word_line
            first_word_line = scrolled_line(
                last_first_word_line if shown is None else shown,
                event.delta,
                preview_lines,
                last_first_word_line,
            )
            if first_word_line != shown:
                redraw()
            else:
                pass
        elif box.layout is not None and box.scroll(event.delta):
            redraw()
        else:
            pass

    def scroll_reply(event: tkinter.Event) -> None:
        if reply_panel.is_shown and reply.scroll(event.delta):
            redraw_reply()
        else:
            pass

    def scroll_request(event: tkinter.Event) -> None:
        if request_box.scroll(event.delta):
            request_box.show(capsule_left, top + height)
        else:
            pass

    def edges_at(target: TextBox, event: tkinter.Event) -> tuple[int, int] | None:
        return target.edges_at(event) if current and current.interactive else None

    def hover(shown: PictureWindow, target: TextBox, event: tkinter.Event) -> None:
        shown.window.configure(cursor=EDGE_CURSORS.get(edges_at(target, event), ""))

    def is_on_cross(event: tkinter.Event) -> bool:
        x, y, box_width = points(event.x, event.y, reply.layout.width)
        control = control_at(x, y, y, reply_view(current), width=box_width)
        return control is Control.DISMISS

    def press_reply(event: tkinter.Event) -> None:
        nonlocal pressed_cross
        pressed_cross = None
        if not reply_panel.is_shown or not current.interactive:
            return
        elif reply.press_copy(event.x, event.y):
            return
        else:
            edges = edges_at(reply, event)
        if edges is None and reply.start_selecting(event.x, event.y):
            redraw_reply()
            return
        elif edges is None and is_on_cross(event):
            pressed_cross = reply.shown_revision
            return
        else:
            reply.hold(
                edges or (0, 0),
                points(event.x_root, event.y_root),
                points(reply_left, reply_top),
                screen,
            )
        if edges is not None:
            # What the capsule left no room for ends with the first drag of an edge.
            reply.size, reply.room = reply.shown_size(), screen[2:]
        else:
            pass

    def drag_reply(event: tkinter.Event) -> None:
        nonlocal reply_left, reply_top, is_caption_held
        if reply.is_selecting:
            if reply.select_to(event.x, event.y):
                redraw_reply()
            else:
                pass
            return
        elif reply.drag is None:
            return
        else:
            is_caption_held = True
            pointer = points(event.x_root, event.y_root)
        if reply.drag.edges != (0, 0):
            reply.size = reply.drag.size_at(pointer)
            reply.lay_out(reply_view(current))
        else:
            pass
        size = points(reply.layout.width, round(reply.layout.height))
        wanted = reply.drag.origin_at(pointer, size, is_y_down=True)
        reply_left, reply_top = (
            round(value * scale) for value in inside_screen(wanted, size, screen)
        )
        if reply.drag.edges != (0, 0):
            redraw_reply()
        else:
            reply_panel.show(reply_picture, reply_left, reply_top)

    def finish_selecting(target: TextBox, event: tkinter.Event) -> None:
        text = target.release_copy(event.x, event.y)
        target.finish_selecting()
        if text:
            root.clipboard_clear()
            root.clipboard_append(text)
        else:
            pass

    def release_reply(event: tkinter.Event) -> None:
        if reply.is_selected_in:
            finish_selecting(reply, event)
            redraw_reply()
        elif reply.drag is not None:
            reply.drag = None
        elif (
            reply_panel.is_shown
            and current.interactive
            and pressed_cross == reply.shown_revision
            and is_on_cross(event)
        ):
            close_caption()
        else:
            pass

    def press(event: tkinter.Event) -> None:
        nonlocal pressed_at, drag_from
        pressed_at, drag_from = (event.x_root, event.y_root), None
        if current and current.interactive and box.press_copy(event.x, event.y):
            return
        else:
            edges = edges_at(box, event)
        if edges is None and current and current.interactive:
            if box.start_selecting(event.x, event.y):
                redraw()
            else:
                pass
        elif edges is not None:
            box.hold(
                edges,
                points(*pressed_at),
                points(left, top),
                screen,
                (capsule_left + capsule_width / 2) / scale,
            )
        else:
            pass

    def press_request(event: tkinter.Event) -> None:
        """The box goes where the bar goes, so a drag of it moves the bar."""
        nonlocal pressed_at, drag_from
        pressed_at, drag_from = (event.x_root, event.y_root), None

    def release_request(event: tkinter.Event) -> None:
        nonlocal pressed_at
        pressed_at = None

    def drag(event: tkinter.Event) -> None:
        nonlocal moved_x, capsule_bottom, drag_from
        if pressed_at is None or box.is_copy_pressed:
            return
        elif box.is_selecting:
            if box.select_to(event.x, event.y):
                redraw()
            else:
                pass
            return
        elif box.drag is not None:
            chosen = box.drag.size_at(points(event.x_root, event.y_root))
            if chosen != box.size:
                box.size = chosen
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
        start_left, start_size = capsule_left, box.shown_size()
        step_x, step_y = event.x_root - drag_from[0], event.y_root - drag_from[1]
        drag_from = event.x_root, event.y_root
        moved_x, capsule_bottom = moved_x + step_x, capsule_bottom + step_y
        place()
        box.room = caption_room()
        # A step past the edge of the work area is dropped, so the way back starts at once.
        moved_x += capsule_left - start_left - step_x
        if base is None:
            pass
        elif (
            capsule_left - left
        ) / scale != drawn_capsule or box.shown_size() != start_size:
            # Note (Jiaxin Deng): the box has reached the edge of the screen, and the capsule goes on under it.
            redraw()
        else:
            show_wave()

    def release(event: tkinter.Event) -> None:
        nonlocal pressed_at
        if box.is_selected_in:
            finish_selecting(box, event)
            pressed_at = None
            redraw()
            return
        else:
            pass
        was_pressed = pressed_at is not None and drag_from is None and box.drag is None
        pressed_at = box.drag = None
        if was_pressed and current is not None and current.interactive:
            view = current if box.layout is not None else None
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
                    capsule_height=capsule_points,
                    capsule_width=capsule_width / scale,
                )
            )
        else:
            pass

    def click(control: Control | None) -> None:
        if control is Control.DISMISS:
            close_caption()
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
            field.open(None if current.confirming else current.question_id)
        else:
            pass

    is_refreshing = False

    def field_changed() -> None:
        if not is_refreshing:
            redraw()
        else:
            pass

    if has_controls:
        field.changed = field_changed
        send_message({"type": "bar_process", "id": os.getpid()})
        root.bind("<ButtonPress-1>", press)
        root.bind("<B1-Motion>", drag)
        root.bind("<Motion>", lambda event: hover(panel, box, event))
        root.bind("<ButtonRelease-1>", release)
        root.bind("<MouseWheel>", scroll)
        reply_window = reply_panel.window
        reply_window.bind("<ButtonPress-1>", press_reply)
        reply_window.bind("<B1-Motion>", drag_reply)
        reply_window.bind("<Motion>", lambda event: hover(reply_panel, reply, event))
        reply_window.bind("<ButtonRelease-1>", release_reply)
        reply_window.bind("<MouseWheel>", scroll_reply)
        request_window = request_panel.window
        request_window.bind("<ButtonPress-1>", press_request)
        request_window.bind("<B1-Motion>", drag)
        request_window.bind("<ButtonRelease-1>", release_request)
        request_window.bind("<MouseWheel>", scroll_request)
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
        if in_front in [shown.handle for shown in panels]:
            user32.SetForegroundWindow(in_use)
        else:
            in_use = in_front

    # Keys typed while the bar holds the keyboard are lost, so it goes back the moment the bar is shown or focused. The poll only catches what these two miss.
    for moment in ("<Map>", "<FocusIn>"):
        root.bind(moment, lambda event: hand_back())

    def close_caption() -> None:
        """Closes what the user should read, wherever it is now, until there is something new."""
        box.closed_revision = reply.closed_revision = current.assistant_revision
        reply_panel.set_visible(False)
        redraw()

    def show_beside_pointer(is_new: bool) -> None:
        nonlocal bar_by_caption
        view = reply_view(current)
        is_closed = (
            current.assistant_revision == reply.closed_revision
            and current.question_id is None
        )
        if view is None or box_content(view) is None or is_closed:
            reply.drag = None
            reply_panel.set_visible(False)
        elif is_new or (current.reply_point != caption_point and can_follow()):
            show_caption(view)
        elif not reply.is_in_hand:
            # The capsule has grown or moved under a caption that stays.
            frame = reply_frame()
            if clear_of(frame, screen, bar_frame()) != frame[:2]:
                show_caption(view)
            else:
                pass
        else:
            pass
        bar_by_caption = bar_frame()
        if current.step:
            show_step()
        else:
            step_panel.set_visible(False)

    def is_reading() -> bool:
        """Whether the pointer is at a box."""
        pointer = points(*root.winfo_pointerxy())
        return bool(
            box.is_in_hand
            or reply.is_in_hand
            or (box.layout is not None and is_inside(pointer, bar_frame()))
            or (reply_panel.is_shown and is_inside(pointer, reply_frame()))
        )

    def close_old_reply() -> None:
        if box.closed_revision != current.assistant_revision and reply_timer.is_over(
            current, time.monotonic(), lambda: typing.is_typing or is_reading()
        ):
            close_caption()
        else:
            pass

    def update_annotations() -> None:
        nonlocal annotate_panel, annotate_revision
        if current is None:
            return
        elif not current.annotations_json or (
            current.annotate_deadline is not None
            and time.monotonic() >= current.annotate_deadline
        ):
            if annotate_panel is not None:
                annotate_panel.set_visible(False)
            else:
                pass
        elif current.annotate_revision != annotate_revision:
            annotate_revision = current.annotate_revision
            try:
                items = json.loads(current.annotations_json)
            except ValueError:
                items = []
            if items:
                if annotate_panel is None:
                    annotate_panel = PictureWindow(
                        tkinter.Toplevel(root), "1x1+0+0", is_shown=False
                    )
                else:
                    pass
                picture = draw_annotations(
                    items,
                    (screen_w, screen_h),
                    scale,
                    fonts.body,
                )
                annotate_panel.show(picture, 0, 0)
                annotate_panel.set_visible(True)
            elif annotate_panel is not None:
                annotate_panel.set_visible(False)
            else:
                pass
        else:
            pass

    # Whether the boxes show an older view, which they do while the user selects text in one.
    is_behind = False

    def refresh() -> None:
        nonlocal phase, received, current, pressed_at, is_behind, is_refreshing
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
                if view.pointer_ack_id not in ack_ids:
                    ack_ids.append(view.pointer_ack_id)
                else:
                    pass
            elif view.interactive or (
                not view.connected and view.pointer_lock_id is None
            ):
                ack_ids.clear()
            else:
                pass
        if latest is not None:
            received, phase = latest, latest.phase
        else:
            pass
        if latest is not None and has_controls:
            for shown in (panel, reply_panel, request_panel):
                shown.set_click_through(not latest.interactive)
            panel.set_visible(latest.connected)
            field.escape_stops = latest.stop_keys == "Esc"
            if not latest.interactive:
                # A click or hit test of the agent must not land in the text field either.
                is_refreshing = True
                try:
                    field.close(submit=False)
                finally:
                    is_refreshing = False
                if box.is_in_hand:
                    pressed_at = box.drag = None
                else:
                    pass
                reply.drag = None
                for target in (box, reply):
                    target.finish_selecting()
            else:
                pass
            for ack_id in ack_ids:
                send_message({"type": "bar_ack", "id": ack_id})
        else:
            pass
        is_new = latest is not None or is_behind
        is_behind = False
        if box.is_selected_in or reply.is_selected_in:
            is_new, is_behind = False, is_new
        elif received is not None:
            now = time.monotonic()
            typed = typing.shown(received, now) if has_controls else received
            view = held_view(
                replace(typed, brief=brief_at(received, now)),
                pressed_at is not None and box.layout is not None,
                caption_point if reply.drag is not None else None,
            )
            is_new = (
                is_new
                or view.reply_point != current.reply_point
                or view.assistant_text != current.assistant_text
                or view.brief != current.brief
            )
            current = view if is_new else current
        else:
            pass
        # An idle wave stands still, so the window is left alone until the view changes.
        if is_new:
            redraw()
        elif base is not None and phase is not Phase.IDLE:
            show_wave()
        else:
            pass
        if has_controls and current is not None:
            show_beside_pointer(is_new)
            close_old_reply()
            now = time.monotonic()
            if box.tick(now):
                redraw()
            else:
                pass
            if reply_panel.is_shown and reply.tick(now):
                redraw_reply()
            else:
                pass
        else:
            pass
        update_annotations()
        root.after(POLL_MILLISECONDS, refresh)

    try:
        refresh()
        root.mainloop()
    finally:
        for shown in panels:
            shown.close()
        if annotate_panel is not None:
            annotate_panel.close()
        else:
            pass


if __name__ == "__main__":
    main()
