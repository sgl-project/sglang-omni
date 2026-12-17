"""Captures one window by title without bringing it to the front (PrintWindow). Usage: python tests/grab_window.py TITLE OUT.png"""

import ctypes
import sys
from ctypes import wintypes

from PIL import Image

ctypes.windll.shcore.SetProcessDpiAwareness(2)
user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
window = user32.FindWindowW(None, sys.argv[1])
rect = wintypes.RECT()
user32.GetClientRect(window, ctypes.byref(rect))
width, height = rect.right, rect.bottom
source = user32.GetDC(window)
memory = gdi32.CreateCompatibleDC(source)
bitmap = gdi32.CreateCompatibleBitmap(source, width, height)
gdi32.SelectObject(memory, bitmap)
user32.PrintWindow(window, memory, 3)  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
buffer = ctypes.create_string_buffer(width * height * 4)
gdi32.GetBitmapBits(bitmap, len(buffer), buffer)
image = (
    Image.frombuffer("RGBA", (width, height), buffer, "raw", "BGRA", 0, 1)
    .convert("RGB")
    .resize((1280, 720))
)
image.save(sys.argv[2])
gdi32.DeleteObject(bitmap), gdi32.DeleteDC(memory), user32.ReleaseDC(window, source)
print(width, height, "mean", sum(image.convert("L").getdata()) / (1280 * 720))
