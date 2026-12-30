"""Windows desktop support for held keys and modifier clicks without leaving keys stuck."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor import actions, browser, executor
from gateway.executor.actions import is_command, parse_action
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError

if sys.platform == "win32":
    from gateway.desktop import windows as windows_desktop
    from pynput import keyboard as pynput_keyboard

ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")


def patch_windows_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (actions, browser, executor):
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
        monkeypatch.setattr(module, "CLIENT", False)


@pytest.mark.parametrize(
    "line, expected_keys",
    [
        ("click Control 500 500 Budget", ["ControlOrMeta"]),
        ("click Shift 500 500 Budget", ["Shift"]),
        ("click Alt 500 500 Budget", ["Alt"]),
        ("click Control+Shift 500 500 Budget", ["ControlOrMeta", "Shift"]),
    ],
)
def test_windows_held_click_holds_and_releases_modifiers_in_order(
    monkeypatch: pytest.MonkeyPatch, line: str, expected_keys: list[str]
) -> None:
    patch_windows_desktop(monkeypatch)
    events: list[tuple[str, object]] = []

    class FakeKeyboard:
        async def down(self, key: str) -> None:
            events.append(("down", key))

        async def up(self, key: str) -> None:
            events.append(("up", key))

    class FakeMouse:
        async def click(self, x: float, y: float) -> None:
            events.append(("click", (round(x), round(y))))

    page = SimpleNamespace(keyboard=FakeKeyboard(), mouse=FakeMouse())

    async def run() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        await agent.execute(parse_action(line))

    asyncio.run(run())
    downs = [("down", key) for key in expected_keys]
    ups = [("up", key) for key in reversed(expected_keys)]
    assert events[: len(downs)] == downs
    assert events[len(downs)][0] == "click"
    assert events[len(downs) + 1 :] == ups


def test_windows_held_click_releases_keys_on_error_and_partial_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    events: list[tuple[str, str]] = []

    class FailingClickKeyboard:
        async def down(self, key: str) -> None:
            events.append(("down", key))

        async def up(self, key: str) -> None:
            events.append(("up", key))

    class FailingMouse:
        async def click(self, x: float, y: float) -> None:
            raise PlaywrightError("lost")

    page = SimpleNamespace(keyboard=FailingClickKeyboard(), mouse=FailingMouse())

    async def run_click_error() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        with pytest.raises(PlaywrightError, match="lost"):
            await agent.execute(parse_action("click Control+Shift 500 500 Budget"))

    asyncio.run(run_click_error())
    assert events == [
        ("down", "ControlOrMeta"),
        ("down", "Shift"),
        ("up", "Shift"),
        ("up", "ControlOrMeta"),
    ]

    partial_events: list[tuple[str, str]] = []

    class SecondKeyFailsKeyboard:
        async def down(self, key: str) -> None:
            if key == "Shift":
                raise PlaywrightError("guard blocked")
            partial_events.append(("down", key))

        async def up(self, key: str) -> None:
            partial_events.append(("up", key))

    page2 = SimpleNamespace(keyboard=SecondKeyFailsKeyboard(), mouse=FailingMouse())

    async def run_partial() -> None:
        agent = Executor("", "local", Tabs([page2]), AsyncMock(), AsyncMock())
        with pytest.raises(PlaywrightError, match="guard blocked"):
            await agent.execute(parse_action("click Control+Shift 500 500 Budget"))

    asyncio.run(run_partial())
    assert partial_events == [("down", "ControlOrMeta"), ("up", "ControlOrMeta")]


def test_windows_keys_down_raises_when_keyboard_lacks_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    page = SimpleNamespace(keyboard=SimpleNamespace(), mouse=SimpleNamespace())

    async def run() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        with pytest.raises(PlaywrightError, match="Holding a key is not supported"):
            await agent.execute(parse_action("click Shift 500 500 Budget"))

    asyncio.run(run())


def test_windows_hold_delegates_to_desktop_keyboard_and_checks_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    calls: list[tuple[list[str], int]] = []

    class HoldKeyboard:
        async def hold(self, keys: list[str], ms: int) -> None:
            calls.append((keys, ms))

    page = SimpleNamespace(keyboard=HoldKeyboard(), mouse=SimpleNamespace())

    async def run() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        await agent.execute(parse_action("hold ArrowRight+d 600"))
        await agent.execute({"action": "hold", "key": "Space + d", "ms": 200})
        with pytest.raises(PlaywrightError, match="hold takes 1 to 3000"):
            await agent.execute({"action": "hold", "key": "d", "ms": 0})
        with pytest.raises(PlaywrightError, match="hold takes 1 to 3000"):
            await agent.execute({"action": "hold", "key": "d", "ms": 3001})

    asyncio.run(run())
    assert calls == [(["ArrowRight", "d"], 600), (["Space", "d"], 200)]


class FakePynputController:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def press(self, key: object) -> None:
        self.events.append(("press", key))

    def release(self, key: object) -> None:
        self.events.append(("release", key))


@ON_WINDOWS
def test_resolve_key_maps_windows_keys_and_rejects_unknown() -> None:
    resolve = windows_desktop.resolve_key
    assert resolve("ControlOrMeta") == pynput_keyboard.Key.ctrl
    assert resolve("Option") == pynput_keyboard.Key.alt
    assert resolve("Shift") == pynput_keyboard.Key.shift
    assert resolve("ArrowRight") == pynput_keyboard.Key.right
    assert resolve(" ") == pynput_keyboard.Key.space
    assert resolve("D") == "d"
    assert resolve("plus") == "+"
    with pytest.raises(PlaywrightError, match="unknown key"):
        resolve("Nope")


@ON_WINDOWS
def test_desktop_keyboard_down_checks_guard_and_up_always_releases() -> None:
    blocked = False

    def guard() -> None:
        if blocked:
            raise PlaywrightError("system prompt")

    kb = windows_desktop.DesktopKeyboard(guard=guard)
    controller = FakePynputController()
    kb.controller = controller

    async def run() -> None:
        nonlocal blocked
        await kb.down("ControlOrMeta")
        blocked = True
        with pytest.raises(PlaywrightError, match="system prompt"):
            await kb.down("Shift")
        # Release must still succeed even while a system prompt is active.
        await kb.up("ControlOrMeta")

    asyncio.run(run())
    assert controller.events == [
        ("press", pynput_keyboard.Key.ctrl),
        ("release", pynput_keyboard.Key.ctrl),
    ]


@ON_WINDOWS
def test_desktop_keyboard_hold_presses_waits_and_releases_in_reverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    kb = windows_desktop.DesktopKeyboard()
    controller = FakePynputController()
    kb.controller = controller

    async def run() -> float:
        started = time.perf_counter()
        await kb.hold(["ArrowRight", "d"], 120)
        return (time.perf_counter() - started) * 1000

    elapsed_ms = asyncio.run(run())
    assert elapsed_ms >= 100
    assert controller.events == [
        ("press", pynput_keyboard.Key.right),
        ("press", "d"),
        ("release", "d"),
        ("release", pynput_keyboard.Key.right),
    ]


@ON_WINDOWS
def test_desktop_keyboard_hold_unknown_key_presses_nothing() -> None:
    kb = windows_desktop.DesktopKeyboard()
    controller = FakePynputController()
    kb.controller = controller

    async def run() -> None:
        with pytest.raises(PlaywrightError, match="unknown key"):
            await kb.hold(["ArrowRight", "Nope"], 200)

    asyncio.run(run())
    assert controller.events == []


@ON_WINDOWS
def test_desktop_keyboard_hold_releases_all_keys_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    kb = windows_desktop.DesktopKeyboard()
    controller = FakePynputController()
    kb.controller = controller

    async def run() -> None:
        task = asyncio.create_task(kb.hold(["Shift", "ArrowRight", "d"], 2000))
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert controller.events == [
        ("press", pynput_keyboard.Key.shift),
        ("press", pynput_keyboard.Key.right),
        ("press", "d"),
        ("release", "d"),
        ("release", pynput_keyboard.Key.right),
        ("release", pynput_keyboard.Key.shift),
    ]


@ON_WINDOWS
def test_desktop_keyboard_hold_releases_on_guard_error_and_foreground_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def flaky_guard() -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise PlaywrightError("Windows is asking you")

    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    kb = windows_desktop.DesktopKeyboard(guard=flaky_guard)
    controller = FakePynputController()
    kb.controller = controller

    async def run_guard() -> None:
        with pytest.raises(PlaywrightError, match="Windows is asking you"):
            await kb.hold(["ArrowRight", "d"], 500)

    asyncio.run(run_guard())
    assert controller.events == [
        ("press", pynput_keyboard.Key.right),
        ("press", "d"),
        ("release", "d"),
        ("release", pynput_keyboard.Key.right),
    ]

    hwnds = iter([100, 100, 200])
    monkeypatch.setattr(
        windows_desktop.user32, "GetForegroundWindow", lambda: next(hwnds, 200)
    )
    kb2 = windows_desktop.DesktopKeyboard()
    controller2 = FakePynputController()
    kb2.controller = controller2

    async def run_focus_change() -> None:
        with pytest.raises(PlaywrightError, match="Foreground window changed"):
            await kb2.hold(["d"], 500)

    asyncio.run(run_focus_change())
    assert controller2.events == [("press", "d"), ("release", "d")]


@ON_WINDOWS
def test_windows_executor_end_to_end_held_click_and_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_windows_desktop(monkeypatch)
    monkeypatch.setattr(windows_desktop.user32, "GetForegroundWindow", lambda: 100)
    page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
    kb = windows_desktop.DesktopKeyboard()
    controller = FakePynputController()
    kb.controller = controller
    page.keyboard = kb
    clicked: list[tuple[float, float]] = []

    class FakeMouse:
        async def click(self, x: float, y: float) -> None:
            controller.events.append(("click", (round(x), round(y))))
            clicked.append((x, y))

    page.mouse = FakeMouse()

    async def run() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        await agent.execute(parse_action("click Control+Shift 500 500 Budget"))
        await agent.execute(parse_action("hold ArrowRight+d 80"))

    asyncio.run(run())
    assert len(clicked) == 1
    assert controller.events[:5] == [
        ("press", pynput_keyboard.Key.ctrl),
        ("press", pynput_keyboard.Key.shift),
        ("click", (round(clicked[0][0]), round(clicked[0][1]))),
        ("release", pynput_keyboard.Key.shift),
        ("release", pynput_keyboard.Key.ctrl),
    ]
    assert controller.events[5:] == [
        ("press", pynput_keyboard.Key.right),
        ("press", "d"),
        ("release", "d"),
        ("release", pynput_keyboard.Key.right),
    ]


@ON_WINDOWS
def test_windows_desktop_prompts_and_tools_offer_hold_and_held_click() -> None:
    sglive_root = Path(__file__).resolve().parent.parent
    probe = (
        "import json, sys; "
        "from gateway import config; "
        "config.settings = config.from_command_line(sys.argv[1:]); "
        "from gateway.executor import prompts; "
        "print(json.dumps({"
        "'prompt': prompts.SYSTEM_PROMPT, "
        "'tools': [t['function']['name'] for t in prompts.TOOLS]"
        "}))"
    )
    desktop_out = subprocess.check_output(
        [sys.executable, "-c", probe, "--desktop"],
        cwd=sglive_root,
        text=True,
    )
    desktop_data = json.loads(desktop_out)
    assert "Windows computer" in desktop_data["prompt"]
    assert "hold ArrowRight+d 800" in desktop_data["prompt"]
    assert "click Control X Y NAME" in desktop_data["prompt"]
    assert "hold X Y MS NAME" in desktop_data["prompt"]
    assert "hold" in desktop_data["tools"]

    client_out = subprocess.check_output(
        [sys.executable, "-c", probe, "--desktop", "--client-screen"],
        cwd=sglive_root,
        text=True,
    )
    client_data = json.loads(client_out)
    assert "hold ArrowRight+d 800" not in client_data["prompt"]
    assert "click Control X Y NAME" not in client_data["prompt"]
    assert "click Command X Y NAME" not in client_data["prompt"]
    assert "hold X Y MS NAME" not in client_data["prompt"]
    assert "hold" not in client_data["tools"]


@pytest.mark.parametrize("line", ["hold 500 500 800 Record", "hold 500 500 800"])
def test_a_desktop_holds_the_mouse_button(
    monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    """The line was refused in desktop mode, and four refusals in a row ended the task."""
    patch_windows_desktop(monkeypatch)
    page = SimpleNamespace(mouse=SimpleNamespace(long_press=AsyncMock()))

    async def run() -> None:
        agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        await agent.execute(parse_action(line))
        with pytest.raises(PlaywrightError, match="hold takes 1 to"):
            await agent.execute(parse_action("hold 500 500 60000 Record"))

    assert is_command(line)
    asyncio.run(run())
    page.mouse.long_press.assert_awaited_once()
    assert page.mouse.long_press.await_args.args[2] == 800


@pytest.mark.parametrize("name", ["MACOS", "CLIENT"])
def test_a_desktop_without_a_long_press_refuses_the_line(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    patch_windows_desktop(monkeypatch)
    monkeypatch.setattr(actions, name, True)
    assert not is_command("hold 500 500 800 Record")


@ON_WINDOWS
@pytest.mark.parametrize(
    "ending, error",
    [
        ("time", None),
        ("pointer trembled", None),
        ("stop", asyncio.CancelledError),
        ("system prompt", PlaywrightError),
        ("pointer moved", PlaywrightError),
    ],
)
def test_windows_long_press_always_releases_the_button(
    monkeypatch: pytest.MonkeyPatch, ending: str, error: type[BaseException] | None
) -> None:
    times_s: list[float] = []
    controller = Mock()
    controller.press.side_effect = lambda _: times_s.append(time.monotonic())
    controller.release.side_effect = lambda _: times_s.append(time.monotonic())
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1280, 720))
    )

    def guard() -> None:
        if ending == "system prompt" and times_s:
            raise PlaywrightError("A system prompt is open")
        else:
            pass

    async def run() -> None:
        mouse = windows_desktop.DesktopMouse(guard=guard)
        press = asyncio.create_task(mouse.long_press(100, 100, 300))
        while not times_s:
            await asyncio.sleep(0.01)
        if ending == "stop":
            press.cancel()
        elif ending == "pointer moved":
            controller.position = (500, 500)
        elif ending == "pointer trembled":
            x, y = controller.position
            controller.position = (x + 2, y - 2)
        else:
            pass
        if error is None:
            await press
        else:
            with pytest.raises(error):
                await press
        assert not mouse.is_held

    asyncio.run(run())
    pressed_at_s, released_at_s = times_s
    assert (released_at_s - pressed_at_s >= 0.3) == (error is None)


@ON_WINDOWS
def test_a_long_press_does_not_start_where_the_user_moved_the_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = Mock()
    monkeypatch.setattr(windows_desktop.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(
        windows_desktop.ImageGrab, "grab", lambda: Mock(size=(1280, 720))
    )

    async def run() -> None:
        press = asyncio.create_task(
            windows_desktop.DesktopMouse().long_press(100, 100, 300)
        )
        await asyncio.sleep(0.05)
        controller.position = (500, 500)
        with pytest.raises(PlaywrightError, match="pointer moved"):
            await press

    asyncio.run(run())
    controller.press.assert_not_called()
