"""Windows physical input: Alt combinations and the extra mouse buttons must stop the agent, injected events must not."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

if sys.platform == "win32":
    from gateway import desktop
else:
    pytest.skip("Windows physical input", allow_module_level=True)


def _filters(callback):
    """Start on_physical_input with mocked pynput listeners; return (key_filter, mouse_filter)."""
    captured = {}

    def keyboard_listener(win32_event_filter=None, **_):
        captured["key"] = win32_event_filter
        return Mock()

    def mouse_listener(win32_event_filter=None, **_):
        captured["mouse"] = win32_event_filter
        return Mock()

    with (
        patch.object(desktop.keyboard, "Listener", side_effect=keyboard_listener),
        patch.object(desktop.mouse, "Listener", side_effect=mouse_listener),
    ):
        desktop.on_physical_input(callback)
    return captured["key"], captured["mouse"]


@pytest.mark.parametrize(
    "message,vk",
    [
        (0x100, 0x41),  # WM_KEYDOWN, a plain key
        (0x104, 0x09),  # WM_SYSKEYDOWN, Alt+Tab
        (0x104, 0x12),  # WM_SYSKEYDOWN, Alt alone (VK_MENU)
    ],
)
def test_physical_keys_stop_the_agent(message: int, vk: int) -> None:
    callback = Mock()
    key_filter, _ = _filters(callback)
    assert key_filter(message, SimpleNamespace(vkCode=vk, flags=0)) is True
    callback.assert_called_once_with(False)


def test_physical_escape_is_reported_as_escape() -> None:
    callback = Mock()
    key_filter, _ = _filters(callback)
    key_filter(0x100, SimpleNamespace(vkCode=0x1B, flags=0))
    callback.assert_called_once_with(True)


@pytest.mark.parametrize("message", [0x100, 0x104])
def test_injected_keys_are_ignored(message: int) -> None:
    callback = Mock()
    key_filter, _ = _filters(callback)
    assert key_filter(message, SimpleNamespace(vkCode=0x1B, flags=0x10)) is True
    callback.assert_not_called()


@pytest.mark.parametrize("message", [0x201, 0x204, 0x207, 0x20B, 0x20A])
def test_physical_mouse_buttons_stop_the_agent(message: int) -> None:
    callback = Mock()
    _, mouse_filter = _filters(callback)
    assert mouse_filter(message, SimpleNamespace(flags=0)) is True
    callback.assert_called_once_with(False)


@pytest.mark.parametrize("message", [0x201, 0x207, 0x20A])
def test_injected_mouse_events_are_ignored(message: int) -> None:
    callback = Mock()
    _, mouse_filter = _filters(callback)
    assert mouse_filter(message, SimpleNamespace(flags=0x01)) is True
    callback.assert_not_called()
