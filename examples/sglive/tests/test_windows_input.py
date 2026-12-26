"""The mark on the input that SGLive sends on Windows."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("Windows input", allow_module_level=True)

from gateway.desktop import windows, windows_input


@pytest.fixture
def sent(monkeypatch) -> list[int]:
    """The extra information of what is sent. Nothing reaches Windows."""
    marks: list[int] = []

    def send(count: int, inputs, size: int) -> int:
        for item in inputs if count > 1 else [inputs._obj]:
            is_key = item.type == windows_input.INPUT.KEYBOARD
            marks.append((item.value.ki if is_key else item.value.mi).dwExtraInfo)
        return count

    for backend in (windows_input.keyboard_backend, windows_input.mouse_backend):
        monkeypatch.setattr(backend, "SendInput", windows_input.marked(send))
    return marks


def test_keys_and_clicks_carry_the_mark(sent) -> None:
    keys, pointer = windows.keyboard.Controller(), windows.mouse.Controller()
    keys.press("w")
    keys.release("w")
    keys.press("😀")
    pointer.press(windows.mouse.Button.left)
    pointer.release(windows.mouse.Button.left)
    pointer.scroll(0, 1)
    assert sent == [windows_input.MARKER] * 7


def test_the_desktop_marks_its_input() -> None:
    for backend in (windows_input.keyboard_backend, windows_input.mouse_backend):
        assert backend.SendInput.__qualname__ == "marked.<locals>.send_marked"


def test_the_mark_is_no_touch_or_pen() -> None:
    assert (windows_input.MARKER & windows.SIGNATURE_MASK) != windows.MI_WP_SIGNATURE
