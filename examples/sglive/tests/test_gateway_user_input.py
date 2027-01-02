"""The user goes on using the computer beside a task: their clicks, keys and scrolling never stop it. Only a stop that they mean does.

Chenyang Zhao approved each of these behaviours. Do not change or remove a test here without their permission.
"""

import asyncio
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from gateway.desktop import beside_user
from gateway.executor import executor
from gateway.executor.browser import UserActed
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import patch_all
from test_desktop import ButtonDesktop, LargeDisplay

if sys.platform == "darwin":
    from gateway.desktop import macos_input
elif sys.platform == "win32":
    from gateway.desktop import windows
else:
    pass

on_windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows input")
on_mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input")


@pytest.mark.parametrize("is_mac", [True, False], ids=["mac", "windows"])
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
    pressed_at: float = 0.0

    def __post_init__(self) -> None:
        # The executor clicks with the mouse on Windows, and calls act() on a Mac.
        self.mouse = Mock(
            size=(2560, 1440),
            click=AsyncMock(side_effect=lambda x, y: self.actions.append("click")),
        )

    async def title(self) -> str:
        return "Editor"

    async def elements(self, target: SharedDisplay | None = None) -> list[dict]:
        return await super().elements(target)

    async def wait_for_load_state(self, *args, **options) -> None:
        pass

    @contextmanager
    def acting_on(
        self, target: SharedDisplay, *, beside_drag: bool = False
    ) -> Iterator[None]:
        if self.refusals:
            self.refusals -= 1
            raise UserActed()
        else:
            yield

    def foreground(self) -> SharedDisplay:
        return SharedDisplay(generation=self.inputs)

    def has_user_acted(self, target: SharedDisplay) -> bool:
        return target.generation != self.inputs

    def is_same_window(self, target: SharedDisplay) -> bool:
        return replace(target, generation=self.inputs) == self.foreground()

    async def wait_for_user(self, *, shares_keys: bool) -> None:
        self.waits += 1
        monitor = Mock(acted_at=time.monotonic(), pressed_at=self.pressed_at)
        await beside_user.wait_beside_user(
            monitor, lambda: False, shares_keys=shares_keys
        )

    async def act(self, target: SharedDisplay, action: dict, *args, **options) -> None:
        if self.refusals:
            self.refusals -= 1
            raise UserActed()
        else:
            self.actions.append(action["action"])


@pytest.fixture(params=[True, False], ids=["mac", "windows"])
def is_mac(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    patch_all(monkeypatch, "executor", "MACOS", request.param)
    patch_all(monkeypatch, "executor", "WINDOWS", not request.param)
    return request.param


def run_beside_the_user(
    monkeypatch: pytest.MonkeyPatch,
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
    runner = Executor(
        "", "local", Tabs([desktop]), AsyncMock(), AsyncMock(side_effect=confirm)
    )
    runner.may_act.set()
    return asyncio.run(runner.run("Save this file")), replies


def test_actions_that_meet_the_users_input_do_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch, is_mac: bool
) -> None:
    """Three refused steps in a row end a task as stuck, but the user in the way is no fault of the step."""
    desktop = SharedDesktop(refusals=8)
    assert run_beside_the_user(monkeypatch, desktop)[0] is None
    desktop = SharedDesktop(refusals=5)
    assert run_beside_the_user(monkeypatch, desktop, steps=6) == ("Saved", 7)
    assert desktop.waits == 5


def test_input_during_every_reply_does_not_hold_up_an_unchanged_screen(
    monkeypatch: pytest.MonkeyPatch, is_mac: bool
) -> None:
    """A mouse that is moved scrolls a little all the time, and every step was given up for it."""
    desktop = SharedDesktop()

    def scroll(reply: int) -> None:
        desktop.inputs += 1

    assert run_beside_the_user(monkeypatch, desktop, scroll) == ("Saved", 2)


@pytest.fixture
def shared_editor(monkeypatch: pytest.MonkeyPatch, is_mac: bool) -> SharedDesktop:
    """Windows compares foreground handles independently of the input generation."""

    @dataclass(frozen=True)
    class EditorWindow(SharedDisplay):
        generation: int = field(default=0, compare=is_mac)

    desktop = SharedDesktop()
    monkeypatch.setattr(
        desktop,
        "foreground",
        lambda: EditorWindow(window=desktop.window, generation=desktop.inputs),
    )
    patch_all(monkeypatch, "executor", "STYLE", "line")
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    return desktop


def test_a_user_edit_in_the_same_window_is_not_a_window_switch(
    monkeypatch: pytest.MonkeyPatch, shared_editor: SharedDesktop
) -> None:
    """A skipped write told the model and the user that another window was in front."""
    desktop = shared_editor
    desktop.label = "Room B"
    prompts: list[str] = []

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        prompts.append(text)
        if len(prompts) == 1:
            desktop.inputs += 1
            desktop.label = "Room C"
            yield "type Wednesday"
        else:
            yield "done Checked"

    monkeypatch.setattr(Executor, "deltas", deltas)
    emit = AsyncMock()
    runner = Executor("", "local", Tabs([desktop]), emit, AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("Change the day to Wednesday")) == "Checked"
    assert not desktop.actions
    assert "SKIPPED: the screen changed before type" in prompts[1]
    (feedback,) = [
        call.args[0]
        for call in emit.await_args_list
        if call.args[0]["type"] == "action_feedback"
    ]
    assert feedback["status"] == "skipped" and "screen changed" in feedback["message"]


@pytest.mark.parametrize("switch_window", [False, True], ids=["same", "other"])
def test_user_input_between_a_click_and_a_write(
    monkeypatch: pytest.MonkeyPatch, shared_editor: SharedDesktop, switch_window: bool
) -> None:
    """Input after a successful click was reported as a window switch even in the same field."""
    desktop = shared_editor
    prompts: list[str] = []
    feedback: list[str] = []

    async def emit(event: dict) -> None:
        if event["type"] == "action" and event["status"] == "succeeded":
            desktop.inputs += 1
            desktop.window += int(switch_window)
        elif event["type"] == "action_feedback":
            feedback.append(event["message"])
        else:
            pass

    async def deltas(self, client, image: str, text: str) -> AsyncIterator[str]:
        prompts.append(text)
        yield "click #1\ntype Wednesday" if len(prompts) == 1 else "done Checked"

    monkeypatch.setattr(Executor, "deltas", deltas)
    runner = Executor("", "local", Tabs([desktop]), emit, AsyncMock())
    runner.may_act.set()
    assert asyncio.run(runner.run("Change the day to Wednesday")) == "Checked"
    assert desktop.actions == ["click"]
    reason = (
        "the active window changed"
        if switch_window
        else "user input interrupted the action"
    )
    assert f"SKIPPED: {reason} before type" in prompts[1]
    assert len(feedback) == 1 and reason in feedback[0].lower()


def test_a_button_that_the_user_has_just_pressed_is_not_pressed_again(
    monkeypatch: pytest.MonkeyPatch, is_mac: bool
) -> None:
    """An app shows a press a moment later. Until then the screen looks as if nobody had pressed Send."""
    desktop = SharedDesktop()
    done_at_look = []

    def press(reply: int) -> None:
        done_at_look.append(list(desktop.actions))
        if reply == 1:
            desktop.inputs += 1
            desktop.pressed_at = time.monotonic()
            asyncio.get_running_loop().call_later(
                0.3, setattr, desktop, "label", "MMMMMMMM"
            )
        else:
            pass

    run_beside_the_user(monkeypatch, desktop, press)
    assert done_at_look[:2] == [[], []]


def test_steps_given_up_for_the_user_are_given_back(
    monkeypatch: pytest.MonkeyPatch, is_mac: bool
) -> None:
    desktop = SharedDesktop()

    def change(reply: int) -> None:
        if reply <= 5:
            desktop.inputs += 1
            desktop.label = "Save" if reply % 2 == 0 else "MMMMMMMM"
        else:
            pass

    assert run_beside_the_user(monkeypatch, desktop, change, steps=6)[0] == "Saved"
    assert desktop.waits == 5 and desktop.actions == ["click"]


def test_input_before_the_yes_asks_again_and_does_not_fail_the_task(
    monkeypatch: pytest.MonkeyPatch, is_mac: bool
) -> None:
    desktop = SharedDesktop()
    monkeypatch.setattr(Executor, "is_risky", AsyncMock(return_value=True))
    asked = 0

    def click_elsewhere(action: dict) -> bool:
        nonlocal asked
        asked += 1
        desktop.inputs += asked <= 3
        return True

    answer, _ = run_beside_the_user(
        monkeypatch, desktop, confirm=click_elsewhere, steps=5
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
    monitor.pressed_at = 0.0
    monitor.ignored_process_id = monitor.client_process_id = None
    monitor.callback = Mock()
    monkeypatch.setattr(q, "CGEventGetIntegerValueField", lambda event, name: 0)
    monkeypatch.setattr(q, "CGEventGetLocation", lambda event: Mock(x=1, y=1))
    monitor.receive(None, getattr(q, f"kCGEvent{kind}"), None, None)
    assert monitor.generation == 1 and monitor.acted_at > 0
    assert bool(monitor.pressed_at) == (kind != "ScrollWheel")
    monitor.callback.assert_called_once_with(False, False)


@on_mac
def test_the_mouse_can_move_without_any_effect_on_a_task() -> None:
    moves = ("MouseMoved", "LeftMouseDragged", "RightMouseDragged", "OtherMouseDragged")
    for name in moves:
        kind = getattr(macos_input.Q, f"kCGEvent{name}")
        assert not macos_input.EVENT_MASK & (1 << kind)


@pytest.mark.parametrize(
    "held,pressed,shares_keys,waited",
    [
        # Scrolling, or typing beside a click.
        (False, False, False, 0),
        (False, False, True, 0.5),
        (False, True, False, 0.5),
        # A user who holds a button for long does not hold the task forever.
        (True, False, False, 10),
    ],
)
def test_what_sglive_waits_for_beside_the_user(
    monkeypatch: pytest.MonkeyPatch,
    held: bool,
    pressed: bool,
    shares_keys: bool,
    waited: float,
) -> None:
    now = [100.0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds

    monitor = Mock(acted_at=100.0, pressed_at=100.0 * pressed)
    monkeypatch.setattr(beside_user.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(beside_user.asyncio, "sleep", sleep)
    waiting = beside_user.wait_beside_user(
        monitor, lambda: held, shares_keys=shares_keys
    )
    with pytest.raises(StopIteration):
        waiting.send(None)
    assert now[0] - 100 == pytest.approx(waited, abs=0.06)


@pytest.fixture
def windows_page(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The real page of Windows with stand-ins for the pointer, the window in front and the buttons that are down."""
    controller = Mock(position=(0, 0))
    user32 = Mock()
    user32.GetForegroundWindow.return_value = 7
    user32.GetAsyncKeyState.return_value = 0
    monkeypatch.setattr(windows, "user32", user32)
    monkeypatch.setattr(windows.mouse, "Controller", lambda: controller)
    monkeypatch.setattr(windows.ImageGrab, "grab", lambda: Mock(size=(1280, 720)))
    for name in ("HOVER_S", "HOLD_S", "DRAG_STEP_S", "CLICK_SETTLE_S", "SETTLE_S"):
        monkeypatch.setattr(windows, name, 0)
    page = windows.DesktopPage.__new__(windows.DesktopPage)
    page.leave_system_prompts = Mock()
    page.monitor = Mock(generation=0, acted_at=0.0)
    page.mouse = windows.DesktopMouse(guard=page.check_input)
    page.user32 = user32
    return page


@on_windows
def test_input_cuts_a_windows_drag_short_and_releases_the_button(
    windows_page: Mock,
) -> None:
    page, controller = windows_page, windows_page.mouse.controller

    def press(button: object) -> None:
        page.monitor.generation += 1

    controller.press.side_effect = press
    target = page.foreground()
    assert target == 7 and not page.has_user_acted(target)
    with pytest.raises(UserActed), page.acting_on(target):
        asyncio.run(page.mouse.drag(10, 10, 500, 500))
    controller.release.assert_called_once()
    assert controller.position[0] == 10
    # The next action of the same reply was planned on a screen from before the input.
    with pytest.raises(UserActed), page.acting_on(target):
        pytest.fail("acted after the user")
    with page.acting_on(page.foreground()):
        page.check_input()


@on_windows
@pytest.mark.parametrize("is_open", [True, False])
def test_a_windows_app_opens_while_the_user_drags(
    monkeypatch: pytest.MonkeyPatch, windows_page: Mock, is_open: bool
) -> None:
    """Keys for the Start search would go into the drag. An app that is open needs none."""
    page = windows_page
    page.user32.GetAsyncKeyState.return_value = 0x8000
    page.user32.IsIconic.return_value = False
    page.user32.SetForegroundWindow.side_effect = lambda window: setattr(
        page.user32.GetForegroundWindow, "return_value", window
    )
    page.keyboard = AsyncMock()
    monkeypatch.setattr(windows, "matching_windows", lambda name: [43] * is_open)
    with nullcontext() if is_open else pytest.raises(UserActed):
        with page.acting_on(page.foreground(), beside_drag=True):
            asyncio.run(page.open_app("Chrome"))
    assert (page.foreground() == 43) is is_open
    page.keyboard.press.assert_not_called()


@on_windows
@pytest.mark.parametrize("kind", ["click", "dblclick", "wheel"])
def test_a_windows_pointer_that_the_user_moved_presses_nothing(
    monkeypatch: pytest.MonkeyPatch, windows_page: Mock, kind: str
) -> None:
    """A button acts where the pointer is, and that was no longer where the model aimed."""
    page, controller = windows_page, windows_page.mouse.controller

    async def move_away() -> None:
        controller.position = (900, 300)

    # The bar lies over the point, and the user moves the mouse while it lets the action through.
    monkeypatch.setattr(windows, "process_at", lambda x, y: 42)
    page.mouse.bar = Mock(
        window_process_id=42, lock_pointer=AsyncMock(side_effect=move_away)
    )

    async def act() -> None:
        with page.acting_on(page.foreground()):
            if kind == "wheel":
                page.mouse.move(100, 100)
                await page.mouse.wheel(0, 400)
            else:
                await getattr(page.mouse, kind)(100, 100)

    with pytest.raises(UserActed):
        asyncio.run(act())
    for sent in (controller.press, controller.click, controller.scroll):
        sent.assert_not_called()


@on_windows
def test_only_what_the_user_does_counts_as_their_input_on_windows() -> None:
    """Moving the mouse is no input, but the next look waits for it too. What the gateway sends is not the user."""
    callback = Mock()
    with (
        patch("gateway.desktop.windows.keyboard.Listener") as keyboard,
        patch("gateway.desktop.windows.mouse.Listener") as mouse,
    ):
        listeners = windows.on_physical_input(callback)
    press = keyboard.call_args.kwargs["win32_event_filter"]
    move = mouse.call_args.kwargs["win32_event_filter"]
    event = Mock(flags=0, dwExtraInfo=None, vkCode=0x41, pt=Mock(x=1, y=1))
    own = Mock(flags=0x01, dwExtraInfo=None, pt=Mock(x=1, y=1))
    move(0x200, own)
    assert (listeners.generation, listeners.acted_at) == (0, 0.0)
    move(0x200, event)
    assert listeners.generation == 0 and listeners.acted_at > 0
    callback.assert_not_called()
    press(windows.WM_KEYDOWN, event)
    assert listeners.generation == 1
    # Neither a letter nor the wheel can press a button. Enter and a click can.
    assert listeners.pressed_at == 0.0
    move(0x20A, Mock(flags=0, dwExtraInfo=None, pt=Mock(x=1, y=1)))
    assert listeners.generation == 2 and listeners.pressed_at == 0.0
    event.vkCode = 0x0D
    press(windows.WM_KEYDOWN, event)
    assert listeners.pressed_at == listeners.acted_at
    listeners.pressed_at = 0.0
    move(0x201, event)
    assert listeners.pressed_at == listeners.acted_at
