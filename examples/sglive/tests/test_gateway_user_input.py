"""The user goes on using the computer beside a task: their clicks, keys and scrolling never stop it. Only a stop that they mean does."""

import asyncio
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from gateway.executor import executor
from gateway.executor.browser import UserActed
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import patch_all
from test_desktop import ButtonDesktop, LargeDisplay

if sys.platform == "darwin":
    from gateway.desktop import macos, macos_input
elif sys.platform == "win32":
    from gateway.desktop import windows

on_mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input")
on_windows = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows physical input"
)
on_both_systems = pytest.mark.parametrize("system", ["MACOS", "WINDOWS"])


@pytest.mark.parametrize("is_mac", [True, False])
@pytest.mark.parametrize(
    "state", ["task", "pending", "speech", "question", "confirmation"]
)
def test_the_users_own_input_does_not_stop_a_task(
    monkeypatch: pytest.MonkeyPatch, state: str, is_mac: bool
) -> None:
    """Moving the mouse, with a little scrolling in it, ended the task at once."""
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", is_mac)

    async def run() -> None:
        gateway = Gateway()
        await gateway.http.aclose()
        gateway.stop = AsyncMock()
        loop = asyncio.get_running_loop()
        gateway.task = loop.create_future()
        if state == "pending":
            gateway.pending = loop.create_future()
        elif state == "speech":
            gateway.speech.append(bytes(640))
        elif state == "question":
            gateway.pending_question = loop.create_future()
        elif state == "confirmation":
            gateway.pending_confirm = loop.create_future()
        else:
            pass
        for _ in range(5):
            gateway.on_input(False)
            await asyncio.sleep(0)
        gateway.stop.assert_not_called()
        assert gateway.input_stop is None
        for waiting in (gateway.pending_question, gateway.pending_confirm):
            assert waiting is None or not waiting.done()
        gateway.on_input(True)
        await asyncio.sleep(0)
        assert gateway.stop.call_args.args[0] == "key"

    asyncio.run(run())


@dataclass(frozen=True)
class SharedDisplay(LargeDisplay):
    generation: int = 0


@dataclass
class SharedDesktop(ButtonDesktop):
    """A computer that the user goes on using."""

    inputs: int = 0
    refusals: int = 0
    waits: int = 0

    def foreground(self) -> SharedDisplay:
        return SharedDisplay(generation=self.inputs)

    def has_user_acted(self, target: SharedDisplay) -> bool:
        return target.generation != self.inputs

    def is_same_window(self, target: SharedDisplay) -> bool:
        return replace(target, generation=self.inputs) == self.foreground()

    async def wait_for_user(self) -> None:
        self.waits += 1

    async def act(self, target: SharedDisplay, action: dict, *args, **options) -> None:
        self.press(action["action"])

    def press(self, action: str) -> None:
        if self.refusals:
            self.refusals -= 1
            raise UserActed()
        else:
            self.actions.append(action)


@dataclass
class SharedWindowsDesktop(SharedDesktop):
    """It presses through its mouse, inside the check of the user's input."""

    planned_on: SharedDisplay | None = None

    def __post_init__(self) -> None:
        async def click(x: float, y: float) -> None:
            assert self.planned_on == self.foreground()
            self.press("click")

        self.mouse = SimpleNamespace(
            size=(2560, 1440), click=click, point=lambda x, y: (x * 2, y * 2)
        )

    @contextmanager
    def acting(self, target: SharedDisplay) -> Iterator[None]:
        self.planned_on = target
        try:
            yield
        finally:
            self.planned_on = None

    async def elements(self) -> list[dict]:
        return await super().elements(self.foreground())

    async def action_hits(self, target: SharedDisplay, action: dict) -> tuple:
        return ()

    def same_hits(self, target: SharedDisplay, before: tuple, after: tuple) -> bool:
        return True


DESKTOPS = {"MACOS": SharedDesktop, "WINDOWS": SharedWindowsDesktop}


def run_beside_the_user(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    desktop: SharedDesktop,
    during_reply: Callable[[int], None] = lambda reply: None,
    confirm: Callable[[dict], bool] = lambda action: True,
    steps: int = 3,
) -> tuple[str | None, int]:
    """Clicks Save until it was clicked. Returns the answer and the number of replies."""
    replies = 0

    async def deltas(self, *args) -> AsyncIterator[str]:
        nonlocal replies
        replies += 1
        assert replies < 50
        during_reply(replies)
        yield "done Saved" if desktop.actions else "click #1"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "MAX_STEPS", steps)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", system, True)
    runner = Executor(
        "", "local", Tabs([desktop]), AsyncMock(), AsyncMock(side_effect=confirm)
    )
    runner.may_act.set()
    return asyncio.run(runner.run("Save this file")), replies


@on_both_systems
def test_actions_that_meet_the_users_input_do_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
) -> None:
    """Three refused steps in a row end a task as stuck, but the user in the way is no fault of the step."""
    desktop = DESKTOPS[system](refusals=8)
    assert run_beside_the_user(monkeypatch, system, desktop)[0] is None
    desktop = DESKTOPS[system](refusals=5)
    assert run_beside_the_user(monkeypatch, system, desktop, steps=6) == ("Saved", 7)
    assert desktop.waits == 5


@on_both_systems
def test_input_during_every_reply_does_not_hold_up_an_unchanged_screen(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
) -> None:
    """A mouse that is moved scrolls a little all the time, and every step was given up for it."""
    desktop = DESKTOPS[system]()

    def scroll(reply: int) -> None:
        desktop.inputs += 1

    assert run_beside_the_user(monkeypatch, system, desktop, scroll) == ("Saved", 2)


@on_both_systems
def test_steps_given_up_for_the_user_are_given_back(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
) -> None:
    desktop = DESKTOPS[system]()

    def change(reply: int) -> None:
        if reply <= 5:
            desktop.inputs += 1
            desktop.label = "Save" if reply % 2 == 0 else "MMMMMMMM"
        else:
            pass

    assert (
        run_beside_the_user(monkeypatch, system, desktop, change, steps=6)[0] == "Saved"
    )
    assert desktop.waits == 5 and desktop.actions == ["click"]


@on_both_systems
def test_input_before_the_yes_asks_again_and_does_not_fail_the_task(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
) -> None:
    desktop = DESKTOPS[system]()
    monkeypatch.setattr(Executor, "is_risky", AsyncMock(return_value=True))
    asked = 0

    def click_elsewhere(action: dict) -> bool:
        nonlocal asked
        asked += 1
        desktop.inputs += asked <= 3
        return True

    answer, _ = run_beside_the_user(
        monkeypatch, system, desktop, confirm=click_elsewhere, steps=5
    )
    assert (answer, asked, desktop.actions) == ("Saved", 4, ["click"])


@on_mac
@pytest.mark.parametrize(
    "kind", ["LeftMouseDown", "RightMouseDown", "OtherMouseDown", "ScrollWheel"]
)
def test_a_click_or_scroll_makes_the_next_action_look_again(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    q = macos_input.Q
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.generation, monitor.acted_at, monitor.composing = 0, 0.0, False
    monitor.ignored_process_id = monitor.client_process_id = None
    monitor.callback = Mock()
    monkeypatch.setattr(q, "CGEventGetIntegerValueField", lambda event, name: 0)
    monkeypatch.setattr(q, "CGEventGetLocation", lambda event: Mock(x=1, y=1))
    monitor.receive(None, getattr(q, f"kCGEvent{kind}"), None, None)
    assert monitor.generation == 1 and monitor.acted_at > 0
    monitor.callback.assert_called_once_with(False, False)


@on_mac
def test_the_mouse_can_move_without_any_effect_on_a_task() -> None:
    moves = ("MouseMoved", "LeftMouseDragged", "RightMouseDragged", "OtherMouseDragged")
    for name in moves:
        kind = getattr(macos_input.Q, f"kCGEvent{name}")
        assert not macos_input.EVENT_MASK & (1 << kind)


@on_mac
@pytest.mark.parametrize("held,quiet_after", [(False, 0.5), (True, 10)])
def test_the_next_look_waits_until_the_user_pauses(
    monkeypatch: pytest.MonkeyPatch, held: bool, quiet_after: float
) -> None:
    """A user who holds a button for long does not hold the task forever."""
    now = [100.0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds

    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = Mock(acted_at=100.0)
    monkeypatch.setattr(macos, "user_holds_button", lambda: held)
    monkeypatch.setattr(macos.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(macos.asyncio, "sleep", sleep)
    waiting = page.wait_for_user()
    with pytest.raises(StopIteration):
        waiting.send(None)
    assert now[0] - 100 == pytest.approx(quiet_after, abs=0.06)


@on_windows
@pytest.mark.parametrize("kind", ["click", "scroll", "key", "escape in Voxt"])
@pytest.mark.parametrize("where", ["desktop", "injected", "bar"])
def test_input_outside_the_windows_bar_makes_the_next_action_look_again(
    monkeypatch: pytest.MonkeyPatch, kind: str, where: str
) -> None:
    monkeypatch.setattr(windows, "process_at", lambda x, y: 42 if where == "bar" else 7)
    monkeypatch.setattr(
        windows, "window_process_id", lambda window: 42 if where == "bar" else 7
    )
    monkeypatch.setattr(windows, "process_executable", lambda pid: "notepad.exe")
    monkeypatch.setattr(
        windows,
        "user32",
        Mock(GetAsyncKeyState=Mock(return_value=0)),
    )
    with (
        patch("gateway.desktop.windows.keyboard.Listener") as keyboard_listener,
        patch("gateway.desktop.windows.mouse.Listener") as mouse_listener,
    ):
        listeners = windows.on_physical_input(Mock())
    listeners.bar = Mock(window_process_id=42)
    listeners.escape_stops = False
    # Bit 4 marks a key that a program pressed, and bit 0 such a click.
    if kind in ("key", "escape in Voxt"):
        keyboard_listener.call_args.kwargs["win32_event_filter"](
            windows.WM_KEYDOWN,
            Mock(
                flags=0x10 if where == "injected" else 0,
                vkCode=0x41 if kind == "key" else 0x1B,
            ),
        )
    else:
        mouse_listener.call_args.kwargs["win32_event_filter"](
            0x201 if kind == "click" else 0x20A,
            Mock(
                flags=1 if where == "injected" else 0,
                dwExtraInfo=None,
                pt=Mock(x=1, y=1),
            ),
        )
    # Escape inside Voxt is for the app in front, wherever that is.
    expected = where == "desktop" or (where, kind) == ("bar", "escape in Voxt")
    assert listeners.generation == expected
    assert (listeners.acted_at > 0) == expected


def windows_page(monkeypatch: pytest.MonkeyPatch, held: bool = False) -> object:
    """A desktop page whose pointer and keys only count what they are told."""
    monkeypatch.setattr(windows, "user_holds_button", lambda: held)
    monkeypatch.setattr(windows.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(
        windows,
        "user32",
        Mock(
            GetForegroundWindow=Mock(return_value=10),
            GetAsyncKeyState=Mock(return_value=0),
        ),
    )
    page = windows.DesktopPage.__new__(windows.DesktopPage)
    page.leave_system_prompts = Mock()
    page.monitor = Mock(generation=0, acted_at=0.0)
    page.mouse = windows.DesktopMouse.__new__(windows.DesktopMouse)
    page.mouse.controller, page.mouse.size = Mock(), (1280, 720)
    page.mouse.is_held, page.mouse.bar = False, None
    page.keyboard = windows.DesktopKeyboard.__new__(windows.DesktopKeyboard)
    page.keyboard.controller = Mock()
    page.mouse.guard = page.keyboard.guard = page.check_action
    return page


@on_windows
def test_the_users_input_cuts_a_windows_drag_short_and_lets_go_of_the_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_page(monkeypatch)
    moves = 0
    move = page.mouse.move

    def move_until_the_user_clicks(x: float, y: float) -> None:
        nonlocal moves
        moves += 1
        page.monitor.generation += moves == 3
        move(x, y)

    page.mouse.move = move_until_the_user_clicks
    with pytest.raises(UserActed), page.acting(page.foreground()):
        asyncio.run(page.mouse.drag(10, 10, 200, 200))
    assert moves == 3 and not page.mouse.is_held
    page.mouse.controller.press.assert_called_once()
    page.mouse.controller.release.assert_called_once()
    # It is over, so the user's input is no reason to refuse what comes outside an action.
    page.check_action()


@on_windows
def test_the_users_input_cuts_a_held_windows_key_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_page(monkeypatch)

    async def act(seconds: float) -> None:
        page.monitor.generation += 1

    monkeypatch.setattr(windows.asyncio, "sleep", act)
    with pytest.raises(UserActed), page.acting(page.foreground()):
        asyncio.run(page.keyboard.hold(["d"], 60_000))
    page.keyboard.controller.press.assert_called_once_with("d")
    page.keyboard.controller.release.assert_called_once_with("d")


@on_windows
def test_nothing_is_pressed_on_windows_while_the_user_drags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = windows_page(monkeypatch, held=True)
    with pytest.raises(UserActed), page.acting(page.foreground()):
        asyncio.run(page.mouse.click(10, 10))
    page.mouse.controller.press.assert_not_called()


@on_windows
@pytest.mark.parametrize("held,quiet_after", [(False, 0.5), (True, 10)])
def test_the_next_look_at_windows_waits_until_the_user_pauses(
    monkeypatch: pytest.MonkeyPatch, held: bool, quiet_after: float
) -> None:
    now = [100.0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds

    page = windows_page(monkeypatch, held)
    page.monitor.acted_at = 100.0
    monkeypatch.setattr(windows.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(windows.asyncio, "sleep", sleep)
    waiting = page.wait_for_user()
    with pytest.raises(StopIteration):
        waiting.send(None)
    assert now[0] - 100 == pytest.approx(quiet_after, abs=0.06)
