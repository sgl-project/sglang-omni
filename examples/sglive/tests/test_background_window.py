"""Inside Voxt on a Mac, SGLive works in a window of its own and leaves the pointer and the app in front to the user."""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from playwright.async_api import Error as PlaywrightError

if sys.platform != "darwin":
    pytest.skip("macOS events", allow_module_level=True)

from gateway.desktop import accessibility as ax
from gateway.desktop import macos, macos_input

Q = macos_input.Q
TASK, USER, OTHER, DOCK = 11, 22, 33, 44
FIELD = "the focused field"
POINTER_KINDS = (
    Q.kCGEventMouseMoved,
    Q.kCGEventLeftMouseDown,
    Q.kCGEventLeftMouseUp,
    Q.kCGEventLeftMouseDragged,
    Q.kCGEventScrollWheel,
)


class Event:
    def __init__(self, kind: int, place: tuple[float, float] = (-5, -5)) -> None:
        self.kind, self.place = kind, place
        # A new event has what the user holds down.
        self.flags, self.fields, self.local = Q.kCGEventFlagMaskShift, {}, None
        self.text = ""

    def __c_void_p__(self) -> Event:
        return self


def window(pid: int, number: int, bounds: tuple, layer: int = 0) -> dict:
    left, top, right, bottom = bounds
    return {
        "kCGWindowOwnerPID": pid,
        "kCGWindowNumber": number,
        "kCGWindowLayer": layer,
        "kCGWindowBounds": {
            "X": left,
            "Y": top,
            "Width": right - left,
            "Height": bottom - top,
        },
    }


class Mac:
    """A Mac on which the app of the task is in front. Nothing reaches the real one."""

    def __init__(self) -> None:
        self.front = TASK
        self.windows = [window(TASK, 1, (100, 50, 600, 550))]
        self.hid: list[Event] = []
        self.sent: list[tuple[int, Event]] = []
        self.records: list[tuple[int, int, int]] = []
        self.hit_apps: list[int | None] = []

    def user_opens(self, page: macos.DesktopPage, pid: int = USER) -> None:
        """The user clicks another window, which covers that of the task."""
        page.monitor.acted_at = time.monotonic()
        self.comes_to_front(pid)

    def comes_to_front(self, pid: int) -> None:
        self.front = pid
        self.windows.insert(0, window(pid, pid * 10, (0, 0, 1000, 1000)))


def replace_events(monkeypatch: pytest.MonkeyPatch, mac: Mac) -> None:
    def set_place(event: Event, place: tuple[float, float]) -> None:
        event.place = place

    def set_flags(event: Event, flags: int) -> None:
        event.flags = flags

    def set_text(event: Event, length: int, text: str) -> None:
        event.text = text

    def set_local(event: Event, place: macos_input.Point) -> None:
        event.local = place.x, place.y

    def find_process(pid: int, process) -> None:
        process[0] = pid

    def post_record(process, record) -> None:
        number = int.from_bytes(bytes(record[0x3C:0x40]), "little")
        assert number == 1
        mac.records.append((process[0], record[0x08], record[0x8A]))

    def below(place: tuple[float, float], number: int) -> int:
        x, y = place[0], 1000 - place[1]
        numbers = [shown["kCGWindowNumber"] for shown in mac.windows]
        for shown in mac.windows[numbers.index(number) + 1 if number else 0 :]:
            rect = shown["kCGWindowBounds"]
            if (
                0 <= x - rect["X"] < rect["Width"]
                and 0 <= y - rect["Y"] < rect["Height"]
            ):
                return shown["kCGWindowNumber"]
        return 0

    def list_windows(option: int, number: int) -> list[dict]:
        if option == Q.kCGWindowListOptionIncludingWindow:
            return [w for w in mac.windows if w["kCGWindowNumber"] == number]
        else:
            return list(mac.windows)

    replacements = {
        "CGEventCreateMouseEvent": lambda source, kind, place, button: Event(
            kind, place
        ),
        "CGEventCreateKeyboardEvent": lambda source, key, is_down: Event(
            Q.kCGEventKeyDown if is_down else Q.kCGEventKeyUp
        ),
        "CGEventCreateScrollWheelEvent": lambda *_: Event(Q.kCGEventScrollWheel),
        "CGEventGetType": lambda event: event.kind,
        "CGEventGetLocation": lambda event: event.place,
        "CGEventSetLocation": set_place,
        "CGEventSetFlags": set_flags,
        "CGEventKeyboardSetUnicodeString": set_text,
        "CGEventSetIntegerValueField": lambda event, name, value: event.fields.update(
            {name: value}
        ),
        "CGEventGetIntegerValueField": lambda event, name: event.fields.get(name, 0),
        "CGEventPost": lambda tap, event: mac.hid.append(event),
        "CGEventPostToPid": lambda pid, event: mac.sent.append((pid, event)),
        "CGWindowListCopyWindowInfo": list_windows,
        "CGMainDisplayID": lambda: 1,
        "CGDisplayBounds": lambda display: SimpleNamespace(
            origin=(0, 0), size=SimpleNamespace(width=1000, height=1000)
        ),
        "CGGetActiveDisplayList": lambda *_: (0, [1], 1),
        "CGEventTapIsEnabled": lambda tap: True,
        "CGPreflightScreenCaptureAccess": lambda: True,
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(Q, name, replacement)
    monkeypatch.setattr(
        macos_input.AppKit,
        "NSWindow",
        SimpleNamespace(windowNumberAtPoint_belowWindowWithWindowNumber_=below),
    )
    functions = SimpleNamespace(
        SLEventPostToPid=lambda pid, event: mac.sent.append((pid, event)),
        SLEventSetIntegerValueField=lambda event, name, value: event.fields.update(
            {name: value}
        ),
        CGEventSetWindowLocation=set_local,
        GetProcessForPID=find_process,
        SLPSPostEventRecordTo=post_record,
    )
    monkeypatch.setattr(macos_input, "skylight", lambda: functions)


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mac]:
    mac = Mac()
    replace_events(monkeypatch, mac)
    monkeypatch.setattr(macos_input, "settings", SimpleNamespace(supervised=True))
    monkeypatch.setattr(macos_input, "ACTIVATE_S", 0)
    monkeypatch.setattr(macos_input, "HOVER_S", 0)
    monkeypatch.setattr(macos_input, "HOLD_S", 0)
    yield mac
    ax.hit_pid = None


@pytest.fixture
def page(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> macos.DesktopPage:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = SimpleNamespace(
        generation=0, acted_at=0, pressed_at=0, task_process_id=None, tap=1
    )
    page.asked, page.building, page.clicked = {TASK, USER, OTHER, DOCK}, set(), {}
    page.focused_fields = deque(maxlen=8)
    page.hidden_process_id = None
    page.has_task = lambda: True
    page.leave_system_prompts = lambda: None

    def hit(x: float, y: float) -> None:
        mac.hit_apps.append(ax.hit_pid)

    monkeypatch.setattr(
        macos, "front_app", lambda: Mock(processIdentifier=lambda: mac.front)
    )
    monkeypatch.setattr(macos, "user_holds_button", lambda: False)
    monkeypatch.setattr(macos, "has_chromium_pages", lambda pid: True)
    monkeypatch.setattr(macos, "is_chromium", lambda pid: True)
    monkeypatch.setattr(macos, "page_answers", AsyncMock(return_value=True))
    monkeypatch.setattr(macos, "bundle_id", lambda pid: "com.google.Chrome")
    monkeypatch.setattr(macos.AX, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(ax, "attribute", lambda element, name: None)
    monkeypatch.setattr(ax, "focus", lambda pid: FIELD)
    monkeypatch.setattr(ax, "hit", hit)
    monkeypatch.setattr(ax, "check_input", lambda *_, **__: None)
    monkeypatch.setattr(ax, "optional_attribute", lambda *_, **__: (True, None))
    monkeypatch.setattr(ax, "wait_for_paste", AsyncMock())
    return page


async def no_check() -> None:
    pass


@pytest.mark.parametrize(
    "act",
    [
        lambda: macos_input.click(300, 400, False, no_check),
        lambda: macos_input.click(300, 400, True, no_check, Q.kCGEventFlagMaskCommand),
        lambda: macos_input.drag(300, 400, 350, 450, no_check),
        lambda: macos_input.hover(300, 400),
        lambda: asyncio.to_thread(macos_input.scroll, 30),
        lambda: asyncio.to_thread(macos_input.keypress, "Return"),
        lambda: macos_input.hold("w", 1, lambda: None),
        lambda: macos_input.type_characters("hi"),
        lambda: macos_input.type_keys("Hi", lambda: None),
    ],
    ids=[
        *("click", "double click", "drag", "hover", "scroll"),
        *("key", "hold", "characters", "keys"),
    ],
)
def test_every_event_goes_to_the_window_and_none_to_the_pointer(
    mac: Mac, act: Callable
) -> None:
    async def run() -> None:
        macos_input.DELIVERY.set(
            macos_input.Delivery(TASK, 1, (100, 50), point=(300, 400))
        )
        await act()

    asyncio.run(run())
    assert mac.sent and not mac.hid
    gestures = set()
    for pid, event in mac.sent:
        assert pid == TASK
        assert event.fields[Q.kCGEventSourceUserData] == macos_input.MARKER
        if event.kind in POINTER_KINDS:
            assert [event.fields[number] for number in (51, 91, 92)] == [1, 1, 1]
            assert event.fields[40] == TASK
            assert event.local == (event.place[0] - 100, event.place[1] - 50)
            # Not the Shift that the user holds down in their own app.
            assert event.flags == 0
            gestures.add(event.fields[58])
        else:
            pass
    assert len(gestures) <= 1

    mac.sent.clear()
    asyncio.run(act())
    assert mac.hid and not mac.sent


def test_a_double_click_is_two_clicks_of_one_gesture(mac: Mac) -> None:
    async def run() -> None:
        macos_input.DELIVERY.set(
            macos_input.Delivery(TASK, 1, (100, 50), flags=Q.kCGEventFlagMaskCommand)
        )
        await macos_input.click(300, 400, True, no_check, Q.kCGEventFlagMaskCommand)

    asyncio.run(run())
    presses = [
        (event.fields[Q.kCGMouseEventClickState], event.flags)
        for _, event in mac.sent
        if event.kind == Q.kCGEventLeftMouseDown
    ]
    assert presses == [
        (1, Q.kCGEventFlagMaskCommand),
        (2, Q.kCGEventFlagMaskCommand),
    ]


def test_the_task_stays_in_its_app_when_the_user_opens_another_one(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    mac.user_opens(page)
    assert page.foreground() == target
    assert page.is_same_window(target)
    page.check(target)
    assert page.is_behind
    assert page.monitor.task_process_id == ax.hit_pid == TASK
    assert "only the windows of this one" in page.windows_on_screen((1000, 1000))

    # It is no task of its own that the user came back.
    mac.front = TASK
    assert page.foreground() == target and not page.is_behind
    assert page.monitor.task_process_id is None and ax.hit_pid is None


def test_a_click_that_opens_an_app_takes_the_task_there(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    page.monitor.acted_at = time.monotonic() - 60
    asyncio.run(page.act(target, {"action": "click", "x": 300, "y": 300}))
    mac.comes_to_front(OTHER)
    assert page.foreground().pid == OTHER and not page.is_behind


def test_an_app_that_the_user_opened_slowly_is_not_taken_for_one_of_sglive(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    page.monitor.acted_at = time.monotonic()
    asyncio.run(page.act(target, {"action": "click", "x": 300, "y": 300}))
    mac.comes_to_front(USER)
    assert page.foreground() == target


def test_without_a_window_of_its_app_or_a_task_sglive_looks_at_the_front(
    mac: Mac, page: macos.DesktopPage
) -> None:
    page.foreground()
    mac.user_opens(page)
    assert page.foreground().pid == TASK
    del mac.windows[1]
    assert page.foreground().pid == USER

    mac.windows.append(window(TASK, 1, (100, 50, 600, 550)))
    mac.front = TASK
    page.has_task = lambda: False
    assert page.foreground().pid == TASK
    mac.user_opens(page, OTHER)
    assert page.foreground().pid == OTHER
    # The next task begins in the app that is in front then.
    page.has_task = lambda: True
    assert page.foreground().pid == OTHER


def test_a_click_reaches_a_covered_window_and_finds_its_controls(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    mac.user_opens(page)
    asyncio.run(
        page.act(target, {"action": "click", "x": 300, "y": 300}, expected_hits=(None,))
    )
    assert not mac.hid
    assert {(pid, event.fields[51], event.local) for pid, event in mac.sent} == {
        (TASK, 1, (200, 250))
    }
    assert set(mac.hit_apps) == {TASK}
    assert mac.front == USER

    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(page.act(target, {"action": "click", "x": 900, "y": 900}))
    assert not mac.hid


def test_a_click_on_a_window_of_another_app_takes_the_task_there(
    mac: Mac, page: macos.DesktopPage
) -> None:
    mac.windows.append(window(OTHER, 3, (600, 50, 1000, 550)))
    target = page.foreground()
    asyncio.run(page.act(target, {"action": "click", "x": 800, "y": 300}))
    assert not mac.hid and {pid for pid, _ in mac.sent} == {OTHER}
    assert page.foreground().pid == OTHER and mac.front == TASK


def test_only_the_system_pointer_reaches_the_dock(
    mac: Mac, page: macos.DesktopPage
) -> None:
    mac.windows.insert(0, window(DOCK, 4, (0, 900, 1000, 1000), layer=20))
    target = page.foreground()
    asyncio.run(page.act(target, {"action": "click", "x": 500, "y": 950}))
    assert mac.hid and not mac.sent


def test_a_drag_to_another_window_needs_the_system_pointer(
    mac: Mac, page: macos.DesktopPage
) -> None:
    mac.windows.append(window(OTHER, 3, (600, 50, 1000, 550)))
    target = page.foreground()
    inside = {"action": "drag", "x": 200, "y": 200, "to_x": 400, "to_y": 400}
    across = {**inside, "to_x": 800}
    asyncio.run(page.act(target, inside))
    assert mac.sent and not mac.hid
    # A plain drag and no touch.
    assert {event.fields[7] for _, event in mac.sent} == {0}
    mac.sent.clear()
    asyncio.run(page.act(target, across))
    assert mac.hid and not mac.sent

    mac.hid.clear()
    mac.user_opens(page)
    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(page.act(target, across))
    assert not mac.hid and not mac.sent


def test_a_scroll_without_a_place_goes_where_sglive_last_clicked(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    scroll = {"action": "scroll", "dy": 30}

    def places() -> list[tuple[float, float]]:
        mac.sent.clear()
        result = asyncio.run(page.act(target, scroll))
        wheel = mac.sent[-1][1]
        assert wheel.kind == Q.kCGEventScrollWheel
        assert result["desktop_point"] == wheel.place
        return [event.place for _, event in mac.sent]

    assert places() == [(350, 300), (350, 300)]
    asyncio.run(page.act(target, {"action": "click", "x": 200, "y": 300}))
    assert places() == [(200, 300), (200, 300)]
    assert not mac.hid


def test_keys_go_to_the_app_of_the_task_which_counts_as_active_meanwhile(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    asyncio.run(page.act(target, {"action": "key", "key": "Return"}))
    assert [pid for pid, _ in mac.sent] == [TASK, TASK] and not mac.records

    mac.sent.clear()
    mac.user_opens(page)
    asyncio.run(page.act(target, {"action": "key", "key": "Return"}))
    assert [pid for pid, _ in mac.sent] == [TASK, TASK] and not mac.hid
    assert mac.records == [(TASK, 13, 1), (TASK, 1, 0), (TASK, 2, 0), (TASK, 13, 2)]


def test_an_app_that_the_user_came_back_to_stays_active(
    mac: Mac, page: macos.DesktopPage, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = page.foreground()
    mac.user_opens(page)

    def press(combo: str) -> None:
        mac.front = TASK

    monkeypatch.setattr(macos, "keypress", press)
    asyncio.run(page.act(target, {"action": "key", "key": "Return"}))
    assert (TASK, 13, 2) not in mac.records


def test_text_behind_another_app_does_not_touch_the_clipboard(
    mac: Mac, page: macos.DesktopPage, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = page.foreground()
    mac.user_opens(page)
    board = Mock()
    monkeypatch.setattr(
        ax.AppKit, "NSPasteboard", Mock(generalPasteboard=lambda: board)
    )
    asyncio.run(
        page.act(target, {"action": "type", "text": "hi"}, expected_text_focus=FIELD)
    )
    assert [(pid, event.text) for pid, event in mac.sent] == [
        *[(TASK, "h")] * 2,
        *[(TASK, "i")] * 2,
    ]
    assert not mac.hid and not board.method_calls


def test_a_system_shortcut_takes_the_old_way_and_never_behind_another_app(
    mac: Mac, page: macos.DesktopPage
) -> None:
    target = page.foreground()
    action = {"action": "key", "key": "Control+Up"}
    asyncio.run(page.act(target, action))
    assert mac.hid and not mac.sent
    mac.hid.clear()
    mac.user_opens(page)
    with pytest.raises(PlaywrightError, match="working in another app"):
        asyncio.run(page.act(target, action))
    assert not mac.hid and not mac.sent


@pytest.mark.parametrize("is_behind", [False, True])
def test_an_app_opens_under_the_one_that_the_user_works_in(
    mac: Mac, page: macos.DesktopPage, monkeypatch: pytest.MonkeyPatch, is_behind: bool
) -> None:
    target = page.foreground()
    if is_behind:
        mac.user_opens(page)
    else:
        pass
    config = Mock()

    def launch(url: object, config: object, answer: Callable) -> None:
        if is_behind:
            mac.windows.append(window(OTHER, 3, (600, 50, 1000, 550)))
        else:
            # The user types on while it opens.
            page.monitor.acted_at = time.monotonic()
            mac.comes_to_front(OTHER)
        answer(Mock(processIdentifier=lambda: OTHER), None)

    url = Mock(pathExtension=lambda: "app")
    workspace = Mock(
        URLForApplicationWithBundleIdentifier_=lambda bundle: url,
        openApplicationAtURL_configuration_completionHandler_=launch,
    )
    monkeypatch.setattr(
        macos.AppKit, "NSWorkspace", Mock(sharedWorkspace=lambda: workspace)
    )
    monkeypatch.setattr(
        macos.AppKit,
        "NSWorkspaceOpenConfiguration",
        Mock(configuration=lambda: config),
    )
    asyncio.run(page.act(target, {"action": "open_app", "name": "Notes"}))
    config.setActivates_.assert_called_once_with(not is_behind)
    assert page.foreground().pid == OTHER
    assert mac.front == (USER if is_behind else OTHER)


@pytest.mark.parametrize("is_behind", [False, True])
def test_the_picture_of_a_covered_app_has_only_its_windows(
    mac: Mac, page: macos.DesktopPage, monkeypatch: pytest.MonkeyPatch, is_behind: bool
) -> None:
    target = page.foreground()
    if is_behind:
        mac.user_opens(page)
        page.foreground()
    else:
        pass
    display = Mock(displayID=lambda: 1)
    apps = [Mock(processID=lambda pid=pid: pid) for pid in (USER, TASK)]
    content = Mock(
        displays=lambda: [display], windows=lambda: [], applications=lambda: apps
    )
    kit = Mock()
    kit.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_ = lambda desktop, shown, answer: answer(
        content, None
    )
    monkeypatch.setattr(macos, "SC", kit)
    keys = []

    def frame(key: tuple, discover: Callable, *_: object) -> tuple[Mock, float]:
        discover(time.monotonic() + 1)
        keys.append(key)
        return Mock(), 0.0

    page.screen_stream = Mock(generation=0, frame=frame, starts=0, stops=0, reads=0)
    sample = Mock(timestamp_kind="screen_frame", encoding_ms=0, encode=lambda: b"jpeg")
    monkeypatch.setattr(macos, "NativeSample", lambda *_: sample)
    asyncio.run(page.screenshot(target=target))

    created = kit.SCContentFilter.alloc.return_value
    only_app = created.initWithDisplay_includingApplications_exceptingWindows_
    whole_display = created.initWithDisplay_excludingWindows_
    if is_behind:
        only_app.assert_called_once_with(display, [apps[1]], [])
        whole_display.assert_not_called()
    else:
        whole_display.assert_called_once_with(display, [])
        only_app.assert_not_called()
    # With another key the stream starts again.
    assert (TASK in keys[0]) is is_behind


@pytest.mark.parametrize("supervised,missing", [(False, False), (True, True)])
def test_other_modes_and_an_older_macos_keep_the_pointer_and_the_front(
    mac: Mac,
    page: macos.DesktopPage,
    monkeypatch: pytest.MonkeyPatch,
    supervised: bool,
    missing: bool,
) -> None:
    monkeypatch.setattr(macos_input, "settings", SimpleNamespace(supervised=supervised))
    if missing:
        monkeypatch.setattr(macos_input, "skylight", lambda: None)
    else:
        pass
    target = page.foreground()
    asyncio.run(page.act(target, {"action": "click", "x": 300, "y": 300}))
    asyncio.run(page.act(target, {"action": "key", "key": "Return"}))
    assert mac.hid and not mac.sent and not mac.records
    mac.user_opens(page)
    assert page.foreground().pid == USER
    assert ax.hit_pid is None and not page.is_behind


def test_a_missing_function_is_told_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    macos_input.skylight.cache_clear()
    monkeypatch.setattr(macos_input.ctypes, "CDLL", lambda path: SimpleNamespace())
    try:
        with caplog.at_level(logging.WARNING):
            assert macos_input.skylight() is macos_input.skylight() is None
    finally:
        macos_input.skylight.cache_clear()
    assert len(caplog.records) == 1


@pytest.mark.parametrize("kind", [Q.kCGEventKeyDown, Q.kCGEventLeftMouseDown])
@pytest.mark.parametrize(
    "task,generation", [(None, 1), (TASK, 1), (OTHER, 0)], ids=["none", "same", "other"]
)
def test_input_in_another_app_does_not_make_the_task_look_again(
    mac: Mac, kind: int, task: int | None, generation: int
) -> None:
    monitor = macos_input.InputMonitor.__new__(macos_input.InputMonitor)
    monitor.generation, monitor.acted_at, monitor.pressed_at = 0, 0, 0
    monitor.ignored_process_id = monitor.client_process_id = None
    monitor.callback = Mock()
    if task is not None:
        monitor.task_process_id = task
    else:
        pass
    event = Event(kind)
    event.place = SimpleNamespace(x=300, y=300)
    event.fields[Q.kCGEventTargetUnixProcessID] = TASK
    monitor.receive(None, kind, event, None)
    assert monitor.generation == generation
    # It is still input of the user, so an app that opens now is theirs.
    assert monitor.acted_at > 0
    monitor.callback.assert_called_once_with(False, False)


@pytest.mark.parametrize("is_elsewhere", [True, False])
def test_only_input_in_the_app_of_the_task_is_waited_for(
    page: macos.DesktopPage,
    mac: Mac,
    monkeypatch: pytest.MonkeyPatch,
    is_elsewhere: bool,
) -> None:
    """A user who types on in another app held every step for 10 seconds."""
    wait = AsyncMock()
    monkeypatch.setattr(macos, "wait_beside_user", wait)
    page.foreground()
    if is_elsewhere:
        mac.user_opens(page)
    asyncio.run(page.wait_for_user(shares_keys=True))
    assert wait.await_count == (not is_elsewhere)
