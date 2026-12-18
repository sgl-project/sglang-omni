"""The status bar of desktop mode on Windows: a window above every other that takes no click and no focus."""

from __future__ import annotations

import ctypes
import queue
import tkinter
from ctypes import wintypes

from gateway.bar import (
    BACKGROUND,
    LABEL,
    PHASE_COLORS,
    STATUS_LABEL,
    TEXT,
    VOICE_LABEL,
    start_reading,
)

WIDTH_FRACTION = 0.45
MARGIN = 12
POLL_MILLISECONDS = 50
FONT = ("Microsoft YaHei UI", 11)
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


def main() -> None:
    views = start_reading()
    # Without this the bar is drawn at 96 dots per inch and stretched, which blurs its text.
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tkinter.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.9)
    frame = tkinter.Frame(root, bg=BACKGROUND, padx=MARGIN, pady=MARGIN // 2)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)

    def add_row(row: int, name: str) -> tuple[tkinter.Label, tkinter.Label]:
        name_label = tkinter.Label(frame, text=name, bg=BACKGROUND, fg=LABEL, font=FONT)
        name_label.grid(row=row, column=0, sticky="w", padx=(0, MARGIN))
        text = tkinter.Label(frame, bg=BACKGROUND, fg=TEXT, font=FONT, anchor="w")
        text.grid(row=row, column=1, sticky="we")
        return name_label, text

    voice = add_row(0, VOICE_LABEL)[1]
    status_label, status = add_row(1, STATUS_LABEL)
    root.update_idletasks()
    # The work area leaves out the taskbar, so the bar sits just above it.
    work_area = wintypes.RECT()
    user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work_area), 0)
    width = round((work_area.right - work_area.left) * WIDTH_FRACTION)
    height = root.winfo_reqheight()
    left = work_area.left + (work_area.right - work_area.left - width) // 2
    root.geometry(f"{width}x{height}+{left}+{work_area.bottom - height - MARGIN}")
    root.update_idletasks()
    window = user32.GetAncestor(root.winfo_id(), GA_ROOT)
    user32.SetWindowLongW(
        window, GWL_EXSTYLE, user32.GetWindowLongW(window, GWL_EXSTYLE) | CLICK_THROUGH
    )
    user32.SetWindowDisplayAffinity(window, WDA_EXCLUDEFROMCAPTURE)

    def refresh() -> None:
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                root.destroy()
                return
            voice.configure(text=view.voice)
            status.configure(text=view.status)
            status_label.configure(fg=PHASE_COLORS[view.phase])
        root.after(POLL_MILLISECONDS, refresh)

    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
