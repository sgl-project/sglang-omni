"""The status bar of desktop mode on Windows: a window above every other that takes no click and no focus."""

from __future__ import annotations

import ctypes
import queue
import sys
import time
import tkinter
import tkinter.font
from ctypes import wintypes

from gateway.bar import (
    BAR_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    GAP,
    GLASS,
    MUTED,
    PHASE_COLORS,
    PILL_HEIGHT,
    PILL_WIDTH,
    TEXT,
    VOICE_COLOR,
    VOICE_TITLE,
    WAVE_BAR_GAP,
    WAVE_BAR_WIDTH,
    WAVE_WEIGHTS,
    WIDTH,
    Phase,
    start_reading,
    wave_heights,
)

MARGIN = 12
POLL_MILLISECONDS = 50
# Every pixel of this color is see-through, which is what rounds the corners.
CLEAR = "#010101"
GA_ROOT = 2
GWL_EXSTYLE = -20
# Layered and transparent together let clicks fall through; no-activate keeps the focus where it was; a tool window has no taskbar button.
CLICK_THROUGH = 0x00080000 | 0x00000020 | 0x08000000 | 0x00000080
SPI_GETWORKAREA = 0x0030
# Leaves the window out of screen captures, so the model never sees the bar. Windows 10 version 2004 or later.
WDA_EXCLUDEFROMCAPTURE = 0x11
user32 = ctypes.windll.user32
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


def blend(hex_color: str, alpha: float) -> str:
    """The color over the glass at this opacity: a canvas has no opacity of its own."""
    mixed = (
        round(
            int(hex_color[i : i + 2], 16) * alpha
            + int(GLASS[i : i + 2], 16) * (1 - alpha)
        )
        for i in (1, 3, 5)
    )
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def fit(text: str, font: tkinter.font.Font, width: int) -> str:
    if font.measure(text) <= width:
        return text
    while text and font.measure(f"{text}…") > width:
        text = text[:-1]
    return f"{text}…"


def main() -> None:
    views = start_reading()
    in_use = user32.GetForegroundWindow()
    # Without this the bar is drawn at 96 dots per inch and stretched, which blurs its text.
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tkinter.Tk()
    scale = root.winfo_fpixels("1i") / 96

    def pixels(points: float) -> int:
        return round(points * scale)

    def rounded(
        left: float, top: float, right: float, bottom: float, radius: float, inset: int
    ) -> str:
        """Draws a rounded rectangle from circles and rectangles, which a canvas fills cleanly, and returns their tag."""
        tag = f"shape{len(canvas.find_all())}"
        x1, y1 = pixels(left) + inset, pixels(top) + inset
        x2, y2 = pixels(right) - inset, pixels(bottom) - inset
        r = pixels(radius) - inset
        for x in (x1, x2 - 2 * r):
            for y in (y1, y2 - 2 * r):
                canvas.create_oval(x, y, x + 2 * r, y + 2 * r, width=0, tags=tag)
        canvas.create_rectangle(x1 + r, y1, x2 - r, y2, width=0, tags=tag)
        canvas.create_rectangle(x1, y1 + r, x2, y2 - r, width=0, tags=tag)
        return tag

    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-transparentcolor", CLEAR)
    root.attributes("-alpha", 0.94)
    width, height = pixels(WIDTH), pixels(CARD_HEIGHT + GAP + BAR_HEIGHT)
    canvas = tkinter.Canvas(
        root, width=width, height=height, bg=CLEAR, highlightthickness=0
    )
    canvas.pack()
    small = tkinter.font.Font(family="Consolas", size=-pixels(11), weight="bold")
    body = tkinter.font.Font(family="Microsoft YaHei UI", size=-pixels(13.5))

    # An outline is the same shape in the outline's color under a slightly smaller one in the fill's color.
    line = max(1, pixels(1.4))
    card_edge = rounded(0, 0, WIDTH, CARD_HEIGHT, 16, 0)
    card_fill = rounded(0, 0, WIDTH, CARD_HEIGHT, 16, line)
    canvas.itemconfigure(card_edge, fill=blend(VOICE_COLOR, 0.72))
    canvas.itemconfigure(card_fill, fill=GLASS)
    dot = canvas.create_oval(
        pixels(14), pixels(15), pixels(20), pixels(21), fill=VOICE_COLOR, width=0
    )
    title = canvas.create_text(
        pixels(26),
        pixels(18),
        anchor="w",
        text=VOICE_TITLE,
        font=small,
        fill=VOICE_COLOR,
    )
    voice = canvas.create_text(
        pixels(14), pixels(CARD_HEIGHT - 18), anchor="w", font=body, fill=MUTED
    )
    top = CARD_HEIGHT + GAP
    bar_edge = rounded(0, top, WIDTH, top + BAR_HEIGHT, BAR_HEIGHT / 2, 0)
    bar_fill = rounded(0, top, WIDTH, top + BAR_HEIGHT, BAR_HEIGHT / 2, line)
    canvas.itemconfigure(bar_fill, fill=GLASS)
    pill_top = top + (BAR_HEIGHT - PILL_HEIGHT) / 2
    pill_box = (7, pill_top, 7 + PILL_WIDTH, pill_top + PILL_HEIGHT, PILL_HEIGHT / 2)
    pill_edge = rounded(*pill_box, 0)
    pill_fill = rounded(*pill_box, line)
    circle = canvas.create_oval(
        pixels(10),
        pixels(pill_top + 3),
        pixels(10 + CIRCLE),
        pixels(pill_top + 3 + CIRCLE),
        width=0,
    )
    waves = [canvas.create_rectangle(0, 0, 0, 0, width=0) for _ in WAVE_WEIGHTS]
    wave_left = (
        10
        + (CIRCLE - len(waves) * WAVE_BAR_WIDTH - (len(waves) - 1) * WAVE_BAR_GAP) / 2
    )
    middle = top + BAR_HEIGHT / 2
    phase_label = canvas.create_text(
        pixels(CIRCLE + 17), pixels(middle), anchor="w", font=small
    )
    status_left = PILL_WIDTH + 19
    status = canvas.create_text(
        pixels(status_left), pixels(middle), anchor="w", font=body, fill=TEXT
    )
    # The work area leaves out the taskbar, so the bar sits just above it.
    work_area = wintypes.RECT()
    user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work_area), 0)
    left = work_area.left + (work_area.right - work_area.left - width) // 2
    root.geometry(
        f"{width}x{height}+{left}+{work_area.bottom - height - pixels(MARGIN)}"
    )
    root.update_idletasks()
    window = user32.GetAncestor(root.winfo_id(), GA_ROOT)
    user32.SetWindowLongW(
        window, GWL_EXSTYLE, user32.GetWindowLongW(window, GWL_EXSTYLE) | CLICK_THROUGH
    )
    affinity = wintypes.DWORD()
    user32.SetWindowDisplayAffinity(window, WDA_EXCLUDEFROMCAPTURE)
    user32.GetWindowDisplayAffinity(window, ctypes.byref(affinity))
    if affinity.value != WDA_EXCLUDEFROMCAPTURE:
        # Note (Yanchuan Tang): an older Windows would capture the bar, as itself or as a black box, and the model would act on what it sees. No bar is the safe way out.
        sys.exit(
            "The status bar needs Windows 10 version 2004 or later; running without it."
        )
    phase = Phase.IDLE

    def refresh() -> None:
        nonlocal phase, in_use
        # Note (Yanchuan Tang): the first window of a new process comes up in front and takes the keyboard, whatever its styles say, so it is handed back to the window that had it.
        in_front = user32.GetForegroundWindow()
        if in_front == window:
            user32.SetForegroundWindow(in_use)
        else:
            in_use = in_front
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                root.destroy()
                return
            phase, tint = view.phase, PHASE_COLORS[view.phase]
            for part in (card_edge, card_fill, dot, title, voice):
                canvas.itemconfigure(part, state="normal" if view.voice else "hidden")
            canvas.itemconfigure(voice, text=fit(view.voice, body, pixels(WIDTH - 28)))
            canvas.itemconfigure(
                status,
                text=fit(view.status, body, pixels(WIDTH - status_left - 18)),
            )
            canvas.itemconfigure(phase_label, text=phase.value, fill=tint)
            for edge in (bar_edge, pill_edge):
                canvas.itemconfigure(edge, fill=blend(tint, 0.72))
            canvas.itemconfigure(pill_fill, fill=blend(tint, 0.15))
            canvas.itemconfigure(circle, fill=blend(tint, 0.18))
            for wave in waves:
                canvas.itemconfigure(wave, fill=tint)
        for index, wave_height in enumerate(wave_heights(phase, time.monotonic())):
            wave_x = pixels(wave_left + index * (WAVE_BAR_WIDTH + WAVE_BAR_GAP))
            canvas.coords(
                waves[index],
                wave_x,
                pixels(middle - wave_height / 2),
                wave_x + max(2, pixels(WAVE_BAR_WIDTH)),
                pixels(middle + wave_height / 2),
            )
        root.after(POLL_MILLISECONDS, refresh)

    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
