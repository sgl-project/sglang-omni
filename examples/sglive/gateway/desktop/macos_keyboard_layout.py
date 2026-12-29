"""What the keys of a Mac give with Command held, in the keyboard layout in use."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Iterable

from playwright.async_api import Error as PlaywrightError

carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
carbon.TISCopyCurrentKeyboardLayoutInputSource.restype = ctypes.c_void_p
carbon.TISCopyCurrentKeyboardLayoutInputSource.argtypes = []
carbon.TISGetInputSourceProperty.restype = ctypes.c_void_p
carbon.TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
carbon.CFDataGetBytePtr.restype = ctypes.c_void_p
carbon.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
carbon.CFRelease.restype = None
carbon.CFRelease.argtypes = [ctypes.c_void_p]
carbon.UCKeyTranslate.restype = ctypes.c_int32
carbon.UCKeyTranslate.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint16,
    ctypes.c_uint16,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_uint16),
]
LAYOUT_DATA = ctypes.c_void_p.in_dll(carbon, "kTISPropertyUnicodeKeyLayoutData")
# What UCKeyTranslate takes, from UnicodeUtilities.h and Events.h.
KEY_DOWN = 0
COMMAND_HELD = 0x0100 >> 8
NO_DEAD_KEYS = 1
MAX_STRING_LENGTH = 255


def characters_with_command(
    key_codes: Iterable[int], keyboard_type: int
) -> dict[int, str]:
    """The lowercase character that each key gives with Command held. An input method answers with the layout it uses."""
    if threading.current_thread() is not threading.main_thread():
        # TextInputSources.h: not thread safe, and a UI application must call it on the main thread.
        raise PlaywrightError(
            "The keyboard layout can only be read on the main thread; nothing was pressed"
        )
    else:
        source = carbon.TISCopyCurrentKeyboardLayoutInputSource()
    if not source:
        raise PlaywrightError("There is no keyboard layout in use; nothing was pressed")
    else:
        pass
    try:
        layout_data = carbon.TISGetInputSourceProperty(source, LAYOUT_DATA)
        layout_bytes = carbon.CFDataGetBytePtr(layout_data) if layout_data else None
        if not layout_bytes:
            raise PlaywrightError(
                "The keyboard layout in use has no key data; nothing was pressed"
            )
        else:
            pass
        string = (ctypes.c_uint16 * MAX_STRING_LENGTH)()
        string_length = ctypes.c_ulong(0)
        characters = {}
        for key_code in key_codes:
            status = carbon.UCKeyTranslate(
                layout_bytes,
                key_code,
                KEY_DOWN,
                COMMAND_HELD,
                keyboard_type,
                NO_DEAD_KEYS,
                ctypes.byref(ctypes.c_uint32(0)),
                MAX_STRING_LENGTH,
                ctypes.byref(string_length),
                string,
            )
            if status != 0:
                raise PlaywrightError(
                    f"The keyboard layout in use cannot be read (error {status}); nothing was pressed"
                )
            else:
                characters[key_code] = "".join(
                    map(chr, string[: string_length.value])
                ).lower()
        return characters
    finally:
        carbon.CFRelease(source)
