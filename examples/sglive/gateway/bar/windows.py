"""The status bar on Windows: a picture above every window that takes no click and no focus."""

from __future__ import annotations

import ctypes
import queue
import sys
import time
import tkinter
from ctypes import wintypes

from gateway.bar.image import BarFonts, draw_base, draw_wave
from gateway.bar.state import BAR_HEIGHT, CARD_HEIGHT, GAP, WIDTH, Phase, start_reading
from PIL import Image, ImageFont

MARGIN = 12
POLL_MILLISECONDS = 50
GA_ROOT = 2
GWL_EXSTYLE = -20
# Layered lets the window show a picture with an opacity of its own for every pixel; transparent lets clicks fall through; no-activate keeps the focus where it was; a tool window has no taskbar button.
BAR_STYLE = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080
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


def main() -> None:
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
    width = round(WIDTH * scale)
    height = round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale)
    left = work_area.left + (work_area.right - work_area.left - width) // 2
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
    user32.SetWindowLongW(
        window, GWL_EXSTYLE, user32.GetWindowLongW(window, GWL_EXSTYLE) | BAR_STYLE
    )
    affinity = wintypes.DWORD()
    user32.SetWindowDisplayAffinity(window, WDA_EXCLUDEFROMCAPTURE)
    user32.GetWindowDisplayAffinity(window, ctypes.byref(affinity))
    if affinity.value != WDA_EXCLUDEFROMCAPTURE:
        # Note (Yanchuan Tang): an older Windows would capture the bar, as itself or as a black box, and the model would act on what it sees. No bar is the safe way out.
        sys.exit(
            "The status bar needs Windows 10 version 2004 or later; running without it."
        )
    # Note (Yanchuan Tang): reading starts only now that the bar is sure to stay. Python aborts a process that leaves while a thread of it waits on the input, with a fatal error after the message above.
    views = start_reading()
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    pixels = ctypes.c_void_p()
    bitmap = original_bitmap = None
    bitmap_size = None
    opacity = BLENDFUNCTION(0, 0, 255, AC_SRC_ALPHA)

    def show(picture: Image.Image) -> None:
        nonlocal bitmap, original_bitmap, bitmap_size, width, height, left, top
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
            left = work_area.left + (work_area.right - work_area.left - width) // 2
            top = work_area.bottom - height - round(MARGIN * scale)
            root.geometry(f"{width}x{height}+{left}+{top}")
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

    def hand_back() -> None:
        nonlocal in_use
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
        nonlocal phase, base
        hand_back()
        latest = None
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                root.destroy()
                return
            latest = view
        if latest is not None:
            phase, base = latest.phase, draw_base(
                latest,
                scale,
                fonts,
                max_height=work_area.bottom - work_area.top - round(2 * MARGIN * scale),
            )
        # An idle wave stands still, so the window is left alone until the view changes.
        if base is not None and (latest is not None or phase is not Phase.IDLE):
            show(draw_wave(base, phase, time.monotonic(), scale))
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
