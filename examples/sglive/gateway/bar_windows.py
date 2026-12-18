"""The status bar of desktop mode on Windows: a picture above every window that takes no click and no focus."""

from __future__ import annotations

import ctypes
import queue
import sys
import time
import tkinter
from ctypes import wintypes

from gateway.bar import BAR_HEIGHT, CARD_HEIGHT, GAP, WIDTH, Phase, start_reading
from gateway.bar_image import BarFonts, draw_base, draw_wave
from PIL import Image, ImageFont

MARGIN = 12
POLL_MILLISECONDS = 50
GA_ROOT = 2
GWL_EXSTYLE = -20
# Layered lets the window show a picture with an opacity of its own for every pixel; transparent lets clicks fall through; no-activate keeps the focus where it was; a tool window has no taskbar button.
BAR_STYLE = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080
SPI_GETWORKAREA = 0x0030
# Leaves the window out of screen captures, so the model never sees the bar. Windows 10 version 2004 or later.
WDA_EXCLUDEFROMCAPTURE = 0x11
ULW_ALPHA = 2
AC_SRC_ALPHA = 1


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


user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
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


def main() -> None:
    views = start_reading()
    in_use = user32.GetForegroundWindow()
    # Without this the bar is drawn at 96 dots per inch and stretched, which blurs it.
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    # Note (Yanchuan Tang): the window only holds the place and runs the loop. Its own canvas cannot draw a smooth edge or a half-opaque pixel, so the bar is a picture handed to the window as a whole.
    root = tkinter.Tk()
    scale = root.winfo_fpixels("1i") / 96
    width = round(WIDTH * scale)
    height = round((CARD_HEIGHT + GAP + BAR_HEIGHT) * scale)
    fonts = BarFonts(
        label=ImageFont.truetype("consolab.ttf", round(11 * scale)),
        body=ImageFont.truetype("msyh.ttc", round(13.5 * scale)),
    )
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    # The work area leaves out the taskbar, so the bar sits just above it.
    work_area = wintypes.RECT()
    user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work_area), 0)
    left = work_area.left + (work_area.right - work_area.left - width) // 2
    top = work_area.bottom - height - round(MARGIN * scale)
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
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    # A negative height puts the first row at the top, as in the picture.
    header = BITMAPINFOHEADER(
        biSize=ctypes.sizeof(BITMAPINFOHEADER),
        biWidth=width,
        biHeight=-height,
        biPlanes=1,
        biBitCount=32,
    )
    pixels = ctypes.c_void_p()
    gdi32.SelectObject(
        memory,
        gdi32.CreateDIBSection(
            memory, ctypes.byref(header), 0, ctypes.byref(pixels), None, 0
        ),
    )
    opacity = BLENDFUNCTION(0, 0, 255, AC_SRC_ALPHA)

    def show(picture: Image.Image) -> None:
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

    def refresh() -> None:
        nonlocal phase, base, in_use
        # Note (Yanchuan Tang): the first window of a new process comes up in front and takes the keyboard, whatever its styles say, so it is handed back to the window that had it.
        in_front = user32.GetForegroundWindow()
        if in_front == window:
            user32.SetForegroundWindow(in_use)
        else:
            in_use = in_front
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
            phase, base = latest.phase, draw_base(latest, scale, fonts)
        # An idle wave stands still, so the window is left alone until the view changes.
        if base is not None and (latest is not None or phase is not Phase.IDLE):
            show(draw_wave(base, phase, time.monotonic(), scale))
        root.after(POLL_MILLISECONDS, refresh)

    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
