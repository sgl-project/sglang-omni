"""The user goes on using the Mac beside a task: their clicks, keys and scrolling never stop it. Only a stop that they mean does."""

import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from unittest.mock import AsyncMock, Mock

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

on_mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS physical input")


@pytest.mark.parametrize(
    "state", ["task", "pending", "speech", "question", "confirmation"]
)
def test_the_users_own_input_does_not_stop_a_mac_task(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Moving the mouse, with a little scrolling in it, ended the task at once."""
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", True)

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
    """A Mac that the user goes on using."""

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
        if self.refusals:
            self.refusals -= 1
            raise UserActed()
        else:
            self.actions.append(action["action"])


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
    patch_all(monkeypatch, "executor", "MACOS", True)
    runner = Executor(
        "", "local", Tabs([desktop]), AsyncMock(), AsyncMock(side_effect=confirm)
    )
    runner.may_act.set()
    return asyncio.run(runner.run("Save this file")), replies


def test_actions_that_meet_the_users_input_do_not_end_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three refused steps in a row end a task as stuck, but the user in the way is no fault of the step."""
    desktop = SharedDesktop(refusals=8)
    assert run_beside_the_user(monkeypatch, desktop)[0] is None
    desktop = SharedDesktop(refusals=5)
    assert run_beside_the_user(monkeypatch, desktop, steps=6) == ("Saved", 7)
    assert desktop.waits == 5


def test_input_during_every_reply_does_not_hold_up_an_unchanged_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mouse that is moved scrolls a little all the time, and every step was given up for it."""
    desktop = SharedDesktop()

    def scroll(reply: int) -> None:
        desktop.inputs += 1

    assert run_beside_the_user(monkeypatch, desktop, scroll) == ("Saved", 2)


def test_steps_given_up_for_the_user_are_given_back(
    monkeypatch: pytest.MonkeyPatch,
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
    monkeypatch: pytest.MonkeyPatch,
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
