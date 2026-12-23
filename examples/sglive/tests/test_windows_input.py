"""Timing of the Windows input, on a pretend desktop and a clock that jumps; nothing reaches the real desktop."""

import asyncio
import selectors
import sys
import time
from collections.abc import Coroutine
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

if sys.platform != "win32":
    pytest.skip("the Windows input module", allow_module_level=True)

import gateway
from gateway import desktop, executor
from gateway.executor import Executor, Tabs
from PIL import Image
from pynput.keyboard import Key, KeyCode

SCREEN = (2560, 1440)
APP, START, SEARCH, LAUNCHED = 1, 90, 91, 92
SAVE = {"role": "button", "name": "Save", "rect": (100, 100, 300, 160)}
NAME = {"role": "field", "name": "Name", "rect": (400, 100, 600, 160)}
CLOSE = {"role": "button", "name": "Close", "rect": (2500, 0, 2560, 40)}
DOCUMENT = {"role": "text", "name": "Board", "rect": (0, 200, 2560, 1400)}


class JumpingLoop(asyncio.SelectorEventLoop):
    """A loop whose clock jumps to the next timer and whose thread work runs at once, so every duration is exact."""

    def __init__(self) -> None:
        self.now = 1000.0
        selector = selectors.SelectSelector()
        select = selector.select

        def jump(timeout: float | None) -> list:
            self.now += timeout or 0
            return select(0)

        selector.select = jump
        super().__init__(selector)

    def time(self) -> float:
        return self.now

    def run_in_executor(self, pool, function, *arguments) -> asyncio.Future:
        done = self.create_future()
        try:
            done.set_result(function(*arguments))
        except Exception as exc:
            done.set_exception(exc)
        return done


@dataclass
class Window:
    title: str
    cloaked: bool = False
    minimized: bool = False
    # How long it takes to come to the front when asked; None when Windows refuses.
    front_lag_s: float | None = 0.0


class PretendWindows:
    """The windows, pointer, keys and clipboard of a desktop, with the time of everything that happened to them."""

    def __init__(self) -> None:
        self.windows = {APP: Window("Untitled - Editor")}
        self.front = APP
        self.controls: list[dict] | Exception = [SAVE, NAME, CLOSE, DOCUMENT]
        self.focus = ""
        self.log: list[tuple[str, float]] = []
        # What follows an event: the delay, the function and its arguments.
        self.reactions: dict[str, tuple] = {}
        self.keys: list[Key | KeyCode | str] = []
        self.held: list[Key | KeyCode | str] = []
        self.typed, self.typed_into = "", 0
        self.clipboard, self.sequence = "mine", 0
        self.pasted: list[str] = []
        # An app reads the clipboard when it gets to the key press, not when the key is sent.
        self.paste_lag_s = 0.2
        self.start_lag_s: float | None = 0.1
        self.launch_lag_s = 0.3
        self.has_search_window = False

    def note(self, event: str) -> None:
        self.log.append((event, time.perf_counter()))
        if event in self.reactions:
            self.later(*self.reactions[event])
        else:
            pass

    def times(self, event: str) -> list[float]:
        return [at for name, at in self.log if name == event]

    def later(self, delay_s: float, callback, *arguments) -> None:
        asyncio.get_running_loop().call_later(delay_s, callback, *arguments)

    # The screen and the control tree.
    def grab(self) -> Image.Image:
        self.note("look")
        return Image.new("RGB", SCREEN)

    def read(self, window: int) -> list[dict]:
        self.note("read")
        if isinstance(self.controls, Exception):
            raise self.controls
        else:
            return self.controls

    # user32 and dwmapi.
    def GetForegroundWindow(self) -> int:
        return self.front

    def GetWindowTextW(self, window: int, buffer, size: int) -> None:
        buffer.value = self.windows[window].title

    def EnumWindows(self, visit, argument: int) -> None:
        for window in list(self.windows):
            if not visit(window, argument):
                break
            else:
                pass

    def IsWindowVisible(self, window: int) -> bool:
        return True

    def IsIconic(self, window: int) -> bool:
        return self.windows[window].minimized

    def ShowWindowAsync(self, window: int, command: int) -> None:
        self.windows[window].minimized = False

    def SetForegroundWindow(self, window: int) -> None:
        if self.windows[window].front_lag_s is not None:
            self.later(self.windows[window].front_lag_s, setattr, self, "front", window)
        else:
            pass

    def DwmGetWindowAttribute(self, window: int, attribute: int, value, size) -> None:
        value._obj.value = self.windows[window].cloaked

    def GetClipboardSequenceNumber(self) -> int:
        return self.sequence

    def swap_clipboard(self, text: str | None) -> str | None:
        previous, self.clipboard = self.clipboard, text
        self.sequence += 1
        return previous

    # The pointer.
    @property
    def position(self) -> tuple[int, int]:
        raise AssertionError("the pointer belongs to the user, who may be moving it")

    @position.setter
    def position(self, point: tuple[int, int]) -> None:
        self.note("move")


class PretendMouse:
    def __init__(self, windows: PretendWindows) -> None:
        object.__setattr__(self, "windows", windows)

    def __setattr__(self, name: str, value: tuple[int, int]) -> None:
        setattr(self.windows, name, value)

    def press(self, button) -> None:
        self.windows.note("down")

    def release(self, button) -> None:
        self.windows.note("up")


class PretendKeyboard:
    def __init__(self, windows: PretendWindows) -> None:
        self.windows = windows

    def press(self, key: Key | KeyCode | str) -> None:
        windows = self.windows
        windows.note("key")
        windows.keys.append(key)
        windows.held.append(key)
        if windows.held == [Key.ctrl, "v"]:
            windows.note("paste")
            windows.later(
                windows.paste_lag_s, lambda: windows.pasted.append(windows.clipboard)
            )
        elif key == Key.cmd and windows.start_lag_s is not None:
            windows.windows[START] = Window("Search")
            windows.later(windows.start_lag_s, setattr, windows, "front", START)
        elif key == Key.enter and windows.front in (START, SEARCH):
            windows.windows[LAUNCHED] = Window(f"New - {windows.typed}")
            windows.later(windows.launch_lag_s, setattr, windows, "front", LAUNCHED)
        else:
            pass

    def release(self, key: Key | KeyCode | str) -> None:
        self.windows.held.remove(key)

    def type(self, text: str) -> None:
        self.windows.note("name typed")
        self.windows.typed += text
        self.windows.typed_into = self.windows.front
        if self.windows.has_search_window:
            self.windows.windows[SEARCH] = Window("Search")
            self.windows.front = SEARCH
        else:
            pass


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> PretendWindows:
    pretend = PretendWindows()
    libraries = SimpleNamespace(
        user32=pretend, shcore=SimpleNamespace(SetProcessDpiAwareness=lambda level: 0)
    )
    monkeypatch.setattr(desktop.ctypes, "windll", libraries)
    monkeypatch.setattr(desktop, "user32", pretend)
    monkeypatch.setattr(desktop, "kernel32", None)
    monkeypatch.setattr(desktop, "dwmapi", pretend, raising=False)
    monkeypatch.setattr(desktop, "swap_clipboard", pretend.swap_clipboard)
    monkeypatch.setattr(desktop.ImageGrab, "grab", pretend.grab)
    monkeypatch.setattr(desktop.mouse, "Controller", lambda: PretendMouse(pretend))
    monkeypatch.setattr(
        desktop.keyboard, "Controller", lambda: PretendKeyboard(pretend)
    )
    controls = SimpleNamespace(
        THREAD=None, read=pretend.read, focused=lambda: pretend.focus
    )
    monkeypatch.setattr(gateway, "uia", controls, raising=False)
    # DesktopPage fits the viewport to the screen; this puts the old height back afterwards.
    monkeypatch.setitem(executor.VIEWPORT, "height", executor.VIEWPORT["height"])
    monkeypatch.setattr(executor, "DESKTOP", True)
    monkeypatch.setattr(executor, "MACOS", False)
    monkeypatch.setattr(executor, "STYLE", "line")
    return pretend


def run(monkeypatch: pytest.MonkeyPatch, scenario: Coroutine) -> None:
    async def on_this_clock() -> None:
        monkeypatch.setattr(time, "perf_counter", asyncio.get_running_loop().time)
        await scenario

    with asyncio.Runner(loop_factory=JumpingLoop) as runner:
        runner.run(on_this_clock())


def run_script(
    monkeypatch: pytest.MonkeyPatch,
    replies: list[str],
    may_act: asyncio.Event | None = None,
) -> tuple[list[dict], list[str]]:
    """Runs one request whose model turns are replies; returns its actions and the text of every model call."""
    texts: list[str] = []
    events: list[dict] = []

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield [*replies, "done ok"][len(texts) - 1]

    async def emit(event: dict) -> None:
        events.append(event)

    async def scenario() -> None:
        monkeypatch.setattr(Executor, "deltas", deltas)
        tabs = Tabs([desktop.DesktopPage()])
        # A client of our own, never used: making a real one reads the certificate store for every test.
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "local", tabs, emit, confirm, http=AsyncMock())
        runner.may_act = may_act or runner.may_act
        runner.may_act.set()
        assert await runner.run("request") == "ok"
        # Whatever the last action left for later still happens.
        await asyncio.sleep(1)

    run(monkeypatch, scenario())
    return [event for event in events if event["type"] == "action"], texts


@pytest.mark.parametrize(
    "line,hover_s,hold_s,took_ms",
    [
        ("click #1", 0, 0.015, 65),
        ("click 78 90 Save", 0, 0.015, 65),
        ("click 500 500 card", 0.15, 0.08, 280),
        ("click 20 30 wall", 0.15, 0.08, 280),
    ],
    ids=["listed", "position in a listed control", "in a document", "not listed"],
)
def test_only_a_click_on_a_listed_control_skips_the_hover_and_the_hold(
    monkeypatch: pytest.MonkeyPatch,
    windows: PretendWindows,
    line: str,
    hover_s: float,
    hold_s: float,
    took_ms: float,
) -> None:
    # The title bar is listed too, which must not make the game under it an ordinary app.
    actions, _ = run_script(monkeypatch, [line])
    (moved,), (down,), (up,) = map(windows.times, ("move", "down", "up"))
    assert (down - moved, up - down) == pytest.approx((hover_s, hold_s))
    assert actions[0]["exec_ms"] == pytest.approx(took_ms)


def test_a_click_cancelled_while_the_button_is_down_releases_it(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    async def scenario() -> None:
        click = asyncio.create_task(desktop.DesktopPage().mouse.click(640, 360))
        await asyncio.sleep(desktop.HOVER_S + desktop.HOLD_S / 2)
        click.cancel()
        await asyncio.wait([click])

    run(monkeypatch, scenario())
    assert [event for event, _ in windows.log[-3:]] == ["move", "down", "up"]


def test_a_window_that_a_click_opens_gets_none_of_the_next_input(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    windows.windows[2] = Window("Discard the changes?")
    windows.reactions["up"] = (0.03, setattr, windows, "front", 2)
    _, texts = run_script(monkeypatch, ["click #1\nkey Control+w"])
    assert windows.keys == []
    assert "SKIPPED: the active window changed before key" in texts[1]


def test_enter_is_judged_by_the_control_that_a_click_moved_the_focus_to(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    windows.reactions["up"] = (0.03, setattr, windows, "focus", "Send")
    _, texts = run_script(monkeypatch, ["click #1\nenter"])
    # Only an action that the user confirmed is noted like this.
    assert "enter   (it happened and cannot be undone)" in texts[1]


@pytest.mark.parametrize("copied", [None, "theirs"])
def test_two_texts_in_a_row_arrive_and_leave_the_clipboard_to_the_user(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, copied: str | None
) -> None:
    """A copy the user made while text was being typed was replaced by what the clipboard held before."""
    if copied:
        windows.reactions["paste"] = (0.3, windows.swap_clipboard, copied)
    else:
        pass
    run_script(monkeypatch, ["click #1\ntype one\nclick #2\ntype two"])
    assert windows.pasted == ["one", "two"]
    assert windows.clipboard == (copied or "mine")


@pytest.mark.parametrize("line", ["type two", "key Control+w", "enter"])
def test_input_after_a_text_waits_for_the_app_to_take_the_text(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, line: str
) -> None:
    """A list that is filtered as one types opened its old first entry when Enter came at once."""
    run_script(monkeypatch, [f"type one\n{line}"])
    assert windows.times("key")[2] - windows.times("paste")[0] >= 0.4 - 1e-6


@pytest.mark.parametrize("line", ["type two", "key Control+w"])
def test_input_after_a_text_is_held_while_the_user_speaks(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, line: str
) -> None:
    may_act = asyncio.Event()

    def speak() -> None:
        windows.reactions.clear()
        may_act.clear()
        windows.note("speech")
        windows.later(2, lambda: (windows.note("silence"), may_act.set()))

    windows.reactions["paste"] = (0.1, speak)
    run_script(monkeypatch, [f"type one\n{line}"], may_act)
    events = [event for event, _ in windows.log]
    assert events[events.index("speech") + 1] == "silence"
    assert windows.keys[2:]


@pytest.mark.parametrize("line", ["type two", "key Control+w"])
def test_input_after_a_text_stays_out_of_a_window_that_has_just_opened(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, line: str
) -> None:
    windows.windows[2] = Window("Chat with somebody else")
    windows.reactions["paste"] = (0.1, setattr, windows, "front", 2)
    _, texts = run_script(monkeypatch, [f"type one\n{line}"])
    assert windows.keys == [Key.ctrl, "v"]
    assert "SKIPPED: the active window changed before" in texts[1]


PLUS = KeyCode.from_vk(0x6B)


@pytest.mark.parametrize(
    "combination,keys",
    [
        ("Control++", [Key.ctrl, PLUS]),
        ("+", [PLUS]),
        ("Shift+Insert", [Key.shift, Key.insert]),
        ("PrintScreen", [Key.print_screen]),
        ("AudioVolumeUp", [Key.media_volume_up]),
        ("MediaPlayPause", [Key.media_play_pause]),
    ],
)
def test_keys_that_could_not_be_pressed(
    monkeypatch: pytest.MonkeyPatch,
    windows: PretendWindows,
    combination: str,
    keys: list[Key | KeyCode],
) -> None:
    run_script(monkeypatch, [f"key {combination}"])
    assert (windows.keys, windows.held) == (keys, [])


def test_a_combination_without_its_last_key_is_refused(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    actions, _ = run_script(monkeypatch, ["key Control+"])
    assert actions[0]["status"] == "failed" and not windows.keys


def test_one_empty_control_read_does_not_hide_the_controls_of_the_next_step(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    """A window read while it was still opening lost its numbered controls for the whole session."""
    windows.controls = []
    windows.reactions["paste"] = (0, setattr, windows, "controls", [SAVE])
    _, texts = run_script(monkeypatch, ["type hello"])
    assert "Controls:" not in texts[0] and "#1 button Save" in texts[1]


def test_a_window_without_controls_is_read_three_times_and_again_under_a_new_title(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    async def scenario() -> None:
        page = desktop.DesktopPage()

        async def reads(*waits_s: float) -> int:
            before = len(windows.times("read"))
            for wait_s in waits_s:
                await asyncio.sleep(wait_s)
                assert await page.elements() == []
            return len(windows.times("read")) - before

        windows.controls = OSError("busy")
        assert await reads(1, 1, 1, 1) == 4
        windows.controls = []
        # The second of these comes too soon after the first to say anything new.
        assert await reads(1, 0.5, 1, 1, 1, 1) == 4
        windows.windows[APP].title = "Settings - Editor"
        assert await reads(0) == 1

    run(monkeypatch, scenario())


@pytest.mark.parametrize(
    "name,window",
    [
        ("notepad", Window("*notes.txt - Notepad")),
        ("calc", Window("计算器")),
        ("Edge", Window("News - Microsoft\u200b Edge", minimized=True)),
    ],
    ids=["by its title", "in Chinese", "minimized"],
)
def test_an_open_app_comes_forward_without_start(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, name: str, window: Window
) -> None:
    windows.windows[2] = window
    actions, _ = run_script(monkeypatch, [f"open {name}"])
    assert (windows.front, window.minimized, windows.keys) == (2, False, [])
    assert actions[0]["exec_ms"] == pytest.approx(450)


@pytest.mark.parametrize(
    "name,window",
    [
        ("notepad", Window("Untitled - Notepad", front_lag_s=None)),
        ("notepad", Window("Untitled - Notepad", front_lag_s=0.17)),
        ("notepad", Window("Untitled - Notepad", cloaked=True)),
        ("notepad", Window("Untitled - Notepad - Google Chrome")),
        ("word", Window("A better word")),
        ("edge", Window("SGLive and 1 more page - Personal - Microsoft\u200b Edge")),
    ],
    ids=["refused", "slow", "suspended", "a page", "a document", "the client page"],
)
def test_other_windows_are_left_alone_and_start_opens_the_app(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, name: str, window: Window
) -> None:
    windows.windows[2] = window
    run_script(monkeypatch, [f"open {name}"])
    assert (windows.front, windows.typed) == (LAUNCHED, name)
    assert windows.typed_into == START


def test_the_name_is_typed_as_soon_as_start_is_in_front(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    run_script(monkeypatch, ["open paint"])
    (typed_at,) = windows.times("name typed")
    # The Win key goes out at the time of the first look, and Start needs 0.1 s to come up.
    assert 0.09 < typed_at - windows.times("look")[-2] < 0.2


def test_a_separate_search_window_is_not_taken_for_the_app(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    windows.has_search_window, windows.launch_lag_s = True, 1.0
    _, texts = run_script(monkeypatch, ["open paint"])
    assert "Active window: New - paint" in texts[1]


def test_no_name_is_typed_into_the_users_window_when_start_does_not_open(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows
) -> None:
    windows.start_lag_s = None
    _, texts = run_script(monkeypatch, ["open paint"])
    assert windows.typed == "" and Key.enter not in windows.keys
    assert "open paint   FAILED: Start search did not open" in texts[1]


@pytest.mark.parametrize("window", [APP, 2])
def test_no_enter_is_pressed_in_another_window_when_start_closes_early(
    monkeypatch: pytest.MonkeyPatch, windows: PretendWindows, window: int
) -> None:
    windows.windows[2] = Window("Untitled - Notepad", front_lag_s=None)
    windows.reactions["name typed"] = (0.2, setattr, windows, "front", window)
    _, texts = run_script(monkeypatch, ["open notepad"])
    assert Key.enter not in windows.keys
    assert "FAILED: Start search closed before the name was entered" in texts[1]
