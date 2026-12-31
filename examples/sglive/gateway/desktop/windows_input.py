"""Marks the input that SGLive sends on Windows, as macos_input does on the Mac."""

from __future__ import annotations

from collections.abc import Callable

from pynput._util.win32 import INPUT
from pynput.keyboard import _win32 as keyboard_backend
from pynput.mouse import _win32 as mouse_backend

# Voxt's helper names it sgliveInputMarker: these keys fire no shortcut of Voxt, and it releases them after a crash.
MARKER = int.from_bytes(b"SGLive", "big")


def marked(send: Callable) -> Callable:
    """send, which takes the arguments of SendInput, with MARKER as the extra information of every event."""

    def send_marked(count: int, inputs, size: int) -> int:
        # pynput passes one INPUT with byref, and an array of them for a character of two units.
        for item in inputs if count > 1 else [inputs._obj]:
            value = item.value.ki if item.type == INPUT.KEYBOARD else item.value.mi
            value.dwExtraInfo = MARKER
        return send(count, inputs, size)

    return send_marked


def mark_input() -> None:
    """Mark all that this process sends from now on. pynput has no option for the extra information."""
    for backend in (keyboard_backend, mouse_backend):
        backend.SendInput = marked(backend.SendInput)
