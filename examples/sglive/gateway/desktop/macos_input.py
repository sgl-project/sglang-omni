"""Quartz mouse, keyboard and user takeover for the macOS desktop."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import itertools
import logging
import os
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from time import monotonic, monotonic_ns
from types import SimpleNamespace
from typing import Protocol

import AppKit
import Quartz as Q
from gateway.config import settings
from gateway.desktop.macos_keyboard_layout import characters_with_command
from gateway.executor.actions import split_shortcut
from playwright.async_api import Error as PlaywrightError

logger = logging.getLogger(__name__)

# Virtual key codes are positions on the ANSI keyboard. Text bypasses the key map.
ARROW_KEY_CODES = {"left": 123, "right": 124, "down": 125, "up": 126}
KEYS = {
    **dict(zip("asdfhgzxcv", range(10))),
    **dict(zip("bqweryt123465=97-80]ou[ip", range(11, 36))),
    **dict(zip("lj'k;\\,/nm.", range(37, 48))),
    "return": 36,
    "enter": 36,
    "numpadenter": 76,
    "tab": 48,
    "space": 49,
    "\u0060": 50,
    "backspace": 51,
    "delete": 51,
    "escape": 53,
    "esc": 53,
    "home": 115,
    "pageup": 116,
    "forwarddelete": 117,
    "end": 119,
    "pagedown": 121,
    **ARROW_KEY_CODES,
    **{f"arrow{direction}": code for direction, code in ARROW_KEY_CODES.items()},
    **{
        f"f{number}": code
        for number, code in enumerate(
            (122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111), 1
        )
    },
}
PRINTING_KEY_CODES = [key_code for name, key_code in KEYS.items() if len(name) == 1]
# Symbols typed with Shift on the ANSI keyboard, each with the key it shares.
SHIFTED_KEYS = dict(zip('~!@#$%^&*()_+{}|:"<>?', "\u00601234567890-=[]\\;',./"))
MODIFIERS = {
    "cmd": Q.kCGEventFlagMaskCommand,
    "command": Q.kCGEventFlagMaskCommand,
    "meta": Q.kCGEventFlagMaskCommand,
    "control": Q.kCGEventFlagMaskControl,
    "ctrl": Q.kCGEventFlagMaskControl,
    "option": Q.kCGEventFlagMaskAlternate,
    "alt": Q.kCGEventFlagMaskAlternate,
    "shift": Q.kCGEventFlagMaskShift,
}
MODIFIER_KEY_CODES = {
    Q.kCGEventFlagMaskCommand: 55,
    Q.kCGEventFlagMaskShift: 56,
    Q.kCGEventFlagMaskAlternate: 58,
    Q.kCGEventFlagMaskControl: 59,
}
# Note (Jiaxin Deng): macOS takes these before any app, so they do nothing in the app of a task.
SYSTEM_SHORTCUTS = frozenset(
    (flags, key)
    for flags, keys in (
        (Q.kCGEventFlagMaskCommand, ("tab", "space")),
        (Q.kCGEventFlagMaskCommand | Q.kCGEventFlagMaskShift, ("3", "4", "5")),
        (
            Q.kCGEventFlagMaskControl,
            (*ARROW_KEY_CODES, *(f"arrow{name}" for name in ARROW_KEY_CODES)),
        ),
    )
    for key in keys
)
EVENT_MASK = sum(
    1 << kind
    for kind in (
        Q.kCGEventKeyDown,
        Q.kCGEventLeftMouseDown,
        Q.kCGEventRightMouseDown,
        Q.kCGEventOtherMouseDown,
        Q.kCGEventScrollWheel,
    )
)
MODIFIER_FLAGS = Q.kCGEventFlagMaskSecondaryFn | sum(MODIFIER_KEY_CODES)
# Return, Space and the Enter of the number pad.
PRESSING_KEY_CODES = (KEYS["return"], KEYS["space"], 76)
MARKER = int.from_bytes(b"SGLive", "big")
# The mark on the keys Voxt posts itself, such as the Command+V of a paste. Voxt/helper names it InjectedEvent.marker.
VOXT_MARKER = int.from_bytes(b"VOXT", "big")
# The same pace as the Windows backend.
HOVER_S = 0.15
HOLD_S = 0.08
FAST_HOVER_S = 0.05
FAST_HOLD_S = 0.04
# Note (Jiaxin Deng): a page that replaces the button between press and release makes no click of them, and a web button
# needs no hold.
PAGE_HOLD_S = 0.005
# Note (Jiaxin Deng): an app needs this long to take in that it is active, and again that its window has the keys.
ACTIVATE_S = 0.15
DRAG_STEP_COUNT = 16
DRAG_STEP_S = 0.01
# How often a hold checks that it still has the window.
HOLD_CHECK_S = 0.1
# Let a queued Stop cross the socket and focus changes land between typing chunks.
TYPE_CHUNK_SLEEP_S = 0.05
NATIVE_DISPATCH: ContextVar[list[int] | None] = ContextVar(
    "native_dispatch", default=None
)


class Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


@cache
def skylight() -> SimpleNamespace | None:
    """The private functions that reach a window behind others, or None on a macOS without one of them."""
    frameworks = "/System/Library/{}.framework/{}"
    signatures = {
        "SLEventPostToPid": (None, ctypes.c_int, ctypes.c_void_p),
        "SLEventSetIntegerValueField": (
            None,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int64,
        ),
        "CGEventSetWindowLocation": (None, ctypes.c_void_p, Point),
        "SLPSPostEventRecordTo": (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p),
        "GetProcessForPID": (ctypes.c_int, ctypes.c_int, ctypes.c_void_p),
    }
    functions = SimpleNamespace()
    try:
        libraries = [
            ctypes.CDLL(frameworks.format(path, path.split("/")[-1]))
            for path in (
                "PrivateFrameworks/SkyLight",
                "Frameworks/CoreGraphics",
                "Frameworks/ApplicationServices",
            )
        ]
        for name, (result, *arguments) in signatures.items():
            library = next(
                (library for library in libraries if hasattr(library, name)), None
            )
            function = getattr(library, name)
            function.restype, function.argtypes = result, arguments
            setattr(functions, name, function)
    except (OSError, AttributeError) as error:
        logger.warning(
            f"SGLive uses the pointer and the app in front, as this macOS has no other way: {error}"
        )
        return None
    return functions


def delivers_to_windows() -> bool:
    """Whether SGLive works in a window of its own choice and leaves the pointer and the app in front to the user."""
    return settings.supervised and skylight() is not None


@dataclass(frozen=True)
class Delivery:
    """Where events go in place of the system pointer and the app in front. The field numbers follow trycua/cua (MIT).

    origin is the top left corner of the window on the screen, point the place of a scroll, and gesture one number for all
    events of an action.
    """

    pid: int
    window: int
    origin: tuple[float, float]
    point: tuple[float, float] | None = None
    flags: int = 0
    is_drag: bool = False
    gesture: int = field(default_factory=lambda: monotonic_ns() % 10**9)

    def send(self, event: Q.CGEventRef) -> None:
        kind = Q.CGEventGetType(event)
        if kind in (Q.kCGEventKeyDown, Q.kCGEventKeyUp, Q.kCGEventFlagsChanged):
            Q.CGEventPostToPid(self.pid, event)
            return
        else:
            pass
        # Note (Jiaxin Deng): a new event has the modifiers that the user holds down for their own app.
        Q.CGEventSetFlags(event, self.flags)
        x, y = Q.CGEventGetLocation(event)
        address = event.__c_void_p__()
        functions = skylight()
        functions.CGEventSetWindowLocation(
            address, Point(x - self.origin[0], y - self.origin[1])
        )
        fields = {51: self.window, 91: self.window, 92: self.window}
        fields |= {58: self.gesture, 40: self.pid}
        if kind != Q.kCGEventScrollWheel:
            fields |= {0: 2 if kind == Q.kCGEventMouseMoved else 3, 3: 0}
            fields[7] = 0 if self.is_drag else 3
        else:
            pass
        for number, value in fields.items():
            functions.SLEventSetIntegerValueField(address, number, value)
        functions.SLEventPostToPid(self.pid, address)

    def tell(self, kind: int, activation: int = 0) -> None:
        """Sends the app a record about its window. No other app gets it, and no window moves."""
        process, record = (ctypes.c_uint8 * 8)(), (ctypes.c_uint8 * 0xF8)()
        skylight().GetProcessForPID(self.pid, process)
        record[0x04], record[0x08] = 0xF8, kind
        record[0x3C:0x40] = list(self.window.to_bytes(4, "little"))
        record[0x8A] = activation
        if kind in (1, 2):
            record[0x3A], record[0x20:0x30] = 0x10, [0xFF] * 16
        else:
            pass
        skylight().SLPSPostEventRecordTo(process, record)

    async def take_keys(self) -> None:
        """The app counts itself active and the window takes its keys, while the user's app stays in front."""
        self.tell(0x0D, activation=1)
        await asyncio.sleep(ACTIVATE_S)
        for kind in (1, 2):
            self.tell(kind)
        await asyncio.sleep(ACTIVATE_S)

    def release_keys(self) -> None:
        self.tell(0x0D, activation=2)


DELIVERY: ContextVar[Delivery | None] = ContextVar("delivery", default=None)


def mark_dispatch() -> None:
    times = NATIVE_DISPATCH.get()
    if times is not None and not times:
        times.append(monotonic_ns())


def post(event: Q.CGEventRef) -> None:
    Q.CGEventSetIntegerValueField(event, Q.kCGEventSourceUserData, MARKER)
    if Q.CGEventGetType(event) in (
        Q.kCGEventLeftMouseDown,
        Q.kCGEventRightMouseDown,
        Q.kCGEventKeyDown,
        Q.kCGEventScrollWheel,
    ):
        mark_dispatch()
    delivery = DELIVERY.get()
    if delivery is None:
        Q.CGEventPost(Q.kCGHIDEventTap, event)
    else:
        delivery.send(event)


def create_key_downs(
    names: list[str], flags: int, can_move: bool
) -> list[Q.CGEventRef]:
    """A key-down for each name, all checked before any is posted. The review read the names, so with Command a key that gives another letter is refused; a named key such as Left only when it gives q or w."""
    events = [Q.CGEventCreateKeyboardEvent(None, KEYS[name], True) for name in names]
    if not flags & Q.kCGEventFlagMaskCommand:
        return events
    else:
        keyboard_type = Q.CGEventGetIntegerValueField(
            events[0], Q.kCGKeyboardEventKeyboardType
        )
        key_codes = [*PRINTING_KEY_CODES, *(KEYS[name] for name in names)]
        # Read once, so that one layout judges every name.
        characters = characters_with_command(key_codes, keyboard_type)
    for index, name in enumerate(names):
        character = characters[KEYS[name]]
        if len(name) > 1:
            # Left or Space means the key itself, so it is never moved to another one.
            is_refused = character in ("q", "w")
        elif character == name:
            is_refused = False
        elif can_move and name in characters.values():
            key_code = next(
                key_code for key_code in characters if characters[key_code] == name
            )
            events[index] = Q.CGEventCreateKeyboardEvent(None, key_code, True)
            is_refused = False
        else:
            # A symbol falls back to its place: on a French keyboard no key gives 1 with Command, and its place gives &.
            is_refused = (
                name.isalpha()
                or not character
                or (character.isascii() and character.isalpha())
            )
        if is_refused:
            raise PlaywrightError(
                f"Command+{name} was not pressed: its key gives {character!r} in the keyboard layout in use"
            )
        else:
            pass
    # Apple does not promise that every new event has the same keyboard type.
    if any(
        Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeyboardType)
        != keyboard_type
        for event in events
    ):
        raise PlaywrightError("The keyboard type changed; nothing was pressed")
    else:
        return events


def is_system_shortcut(combo: str) -> bool:
    modifiers, key = split_shortcut(combo)
    return (
        all(name in MODIFIERS for name in modifiers)
        and (modifier_flags(modifiers), key) in SYSTEM_SHORTCUTS
    )


def keypress(combo: str) -> None:
    modifiers, key = split_shortcut(combo)
    flags = 0
    if key in SHIFTED_KEYS:
        key = SHIFTED_KEYS[key]
        flags |= Q.kCGEventFlagMaskShift
    else:
        pass
    if key not in KEYS or any(name not in MODIFIERS for name in modifiers):
        raise PlaywrightError(f"Unknown macOS shortcut {combo!r}")
    flags |= modifier_flags(modifiers)
    [key_down] = create_key_downs([key], flags, can_move=True)
    key_code = Q.CGEventGetIntegerValueField(key_down, Q.kCGKeyboardEventKeycode)
    key_up = Q.CGEventCreateKeyboardEvent(None, key_code, False)
    for event, held_flags in ((key_down, flags), (key_up, 0)):
        # Note (Shuo Huang): macOS keeps the modifiers of the last key event as held. A key-up that still carries Command
        # turns every later click into a Command-click, which neither activates a window nor moves the caret.
        Q.CGEventSetFlags(event, held_flags)
        post(event)


async def hold(combo: str, milliseconds: int, check_target: Callable[[], None]) -> None:
    """Keep the keys of a combo down together. check_target runs during the hold and may raise to end it."""
    names = [part.strip().lower() for part in combo.split("+")]
    # Modifiers come first, as in keypress: the confirmation does not see the Command of w+Command.
    keys = list(itertools.dropwhile(MODIFIERS.__contains__, names))
    if not keys or any(name not in KEYS for name in keys):
        raise PlaywrightError(f"Unknown macOS keys to hold {combo!r}")
    flags = 0
    for name in names[: -len(keys)]:
        flags |= MODIFIERS[name]
    # hold is for games, so a key keeps its place on the ANSI keyboard, whatever letter it has.
    key_downs = create_key_downs(keys, flags, can_move=False)
    clock = asyncio.get_running_loop().time
    pressed: list[str] = []
    try:
        for name, event in zip(keys, key_downs):
            Q.CGEventSetFlags(event, flags)
            pressed.append(name)
            post(event)
        deadline = clock() + milliseconds / 1000
        while (remaining_s := deadline - clock()) > 0:
            check_target()
            await asyncio.sleep(min(HOLD_CHECK_S, remaining_s))
    finally:
        # A stop, an error or a changed window must not leave a key down, nor a modifier held as in keypress.
        for name in pressed:
            event = Q.CGEventCreateKeyboardEvent(None, KEYS[name], False)
            Q.CGEventSetFlags(event, 0)
            post(event)


def has_keys(text: str) -> bool:
    """Whether every character of a text is on the ANSI keyboard."""
    return all(
        character == " "
        or character in SHIFTED_KEYS
        or (character.isascii() and character.lower() in KEYS)
        for character in text
    )


def press_character(character: str) -> None:
    """Press the key of a character as a person does, with Shift down around it."""
    if character == " ":
        name = "space"
    else:
        name = SHIFTED_KEYS.get(character, character.lower())
    # Note (Wenxiang Lyu): the iPhone gets the keys one by one, so Shift is a key of its own here and not only a flag.
    shift = MODIFIER_KEY_CODES[Q.kCGEventFlagMaskShift]
    if name != character and character != " ":
        presses = [
            (shift, True, Q.kCGEventFlagMaskShift),
            (KEYS[name], True, Q.kCGEventFlagMaskShift),
            (KEYS[name], False, Q.kCGEventFlagMaskShift),
            (shift, False, 0),
        ]
    else:
        presses = [(KEYS[name], True, 0), (KEYS[name], False, 0)]
    for key_code, is_down, flags in presses:
        event = Q.CGEventCreateKeyboardEvent(None, key_code, is_down)
        Q.CGEventSetFlags(event, flags)
        post(event)


async def type_keys(text: str, check: Callable[[], None]) -> None:
    """Type by the places of the keys, for an app that passes on the keys and not their text. See type_characters for the chunks."""
    if not has_keys(text):
        raise PlaywrightError(
            f"Nothing was typed: this app takes only the letters, digits and symbols of a U.S. keyboard, not {text!r}. Tell the user to enter it on the phone."
        )
    else:
        pass
    for start in range(0, len(text), 16):
        if start:
            await asyncio.sleep(TYPE_CHUNK_SLEEP_S)
        else:
            pass
        check()
        for character in text[start : start + 16]:
            press_character(character)


async def type_characters(text: str, check: Callable[[], None] | None = None) -> None:
    """Type in small chunks, yielding so a queued Stop can run between them."""
    if "\n" in text or "\r" in text:
        raise PlaywrightError(
            "The clipboard could not be backed up, so typing newlines is refused"
        )
    for start in range(0, len(text), 16):
        if check is not None:
            result = check()
            if inspect.isawaitable(result):
                await result
        for character in text[start : start + 16]:
            for down in (True, False):
                event = Q.CGEventCreateKeyboardEvent(None, 0, down)
                Q.CGEventSetFlags(event, 0)
                length = len(character.encode("utf-16-le")) // 2
                Q.CGEventKeyboardSetUnicodeString(event, length, character)
                post(event)
        if start + 16 < len(text):
            await asyncio.sleep(TYPE_CHUNK_SLEEP_S)


def modifier_flags(names: list[str]) -> int:
    flags = 0
    for name in names:
        flags |= MODIFIERS[name]
    return flags


async def click(
    x: float,
    y: float,
    double: bool,
    before_press: Callable[[], Awaitable[None]],
    flags: int = 0,
    *,
    hover_s: float = HOVER_S,
    hold_s: float = HOLD_S,
) -> None:
    """Move, hover and press. before_press runs after the hover and may raise to leave the button alone."""
    post(
        Q.CGEventCreateMouseEvent(
            None, Q.kCGEventMouseMoved, (x, y), Q.kCGMouseButtonLeft
        )
    )
    # Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one. A hover and
    # a held press make the click visible.
    await asyncio.sleep(hover_s)
    await before_press()

    def button(kind: int, count: int) -> None:
        event = Q.CGEventCreateMouseEvent(None, kind, (x, y), Q.kCGMouseButtonLeft)
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, count)
        if flags:
            Q.CGEventSetFlags(event, flags)
        post(event)

    try:
        for count in range(1, 3 if double else 2):
            button(Q.kCGEventLeftMouseDown, count)
            try:
                await asyncio.sleep(hold_s)
            finally:
                # A task cancelled during the hold must not leave the button down.
                button(Q.kCGEventLeftMouseUp, count)
    finally:
        # Note (Shuo Huang): macOS keeps the modifiers of the last event as held, so every later click would extend the selection.
        for flag, key_code in MODIFIER_KEY_CODES.items():
            if flags & flag:
                event = Q.CGEventCreateKeyboardEvent(None, key_code, False)
                Q.CGEventSetFlags(event, 0)
                post(event)


async def drag(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    before_press: Callable[[], Awaitable[None]],
    step_count: int = DRAG_STEP_COUNT,
) -> None:
    """Move, hover, drag and release. before_press runs after the hover and may raise to leave the button alone."""
    post(
        Q.CGEventCreateMouseEvent(
            None, Q.kCGEventMouseMoved, (start_x, start_y), Q.kCGMouseButtonLeft
        )
    )
    await asyncio.sleep(HOVER_S)
    await before_press()
    down_event = Q.CGEventCreateMouseEvent(
        None, Q.kCGEventLeftMouseDown, (start_x, start_y), Q.kCGMouseButtonLeft
    )
    Q.CGEventSetIntegerValueField(down_event, Q.kCGMouseEventClickState, 1)
    post(down_event)
    last_point = (start_x, start_y)
    try:
        await asyncio.sleep(HOLD_S)
        for step_index in range(1, step_count + 1):
            progress = step_index / step_count
            point = (
                start_x + (end_x - start_x) * progress,
                start_y + (end_y - start_y) * progress,
            )
            post(
                Q.CGEventCreateMouseEvent(
                    None, Q.kCGEventLeftMouseDragged, point, Q.kCGMouseButtonLeft
                )
            )
            last_point = point
            await asyncio.sleep(DRAG_STEP_S)
    finally:
        # A task cancelled during the hold or drag must not leave the button down.
        up_event = Q.CGEventCreateMouseEvent(
            None, Q.kCGEventLeftMouseUp, last_point, Q.kCGMouseButtonLeft
        )
        Q.CGEventSetIntegerValueField(up_event, Q.kCGMouseEventClickState, 1)
        post(up_event)


async def hover(x: float, y: float) -> None:
    post(
        Q.CGEventCreateMouseEvent(
            None, Q.kCGEventMouseMoved, (x, y), Q.kCGMouseButtonLeft
        )
    )
    await asyncio.sleep(HOVER_S)


def scroll(pixels: int) -> None:
    event = Q.CGEventCreateScrollWheelEvent(None, Q.kCGScrollEventUnitPixel, 1, -pixels)
    # Mos, an app that smooths the mouse wheel, takes an event without this count for the wheel, and nothing scrolled.
    Q.CGEventSetIntegerValueField(event, Q.kCGScrollWheelEventScrollCount, 1)
    delivery = DELIVERY.get()
    if delivery is not None and delivery.point is not None:
        Q.CGEventSetLocation(event, delivery.point)
    else:
        pass
    post(event)


def window_frames(
    pid: int, *, on_screen_only: bool = True
) -> list[tuple[float, float, float, float]]:
    """Visible window frames, in the same Quartz coordinates as pointer events."""
    windows = Q.CGWindowListCopyWindowInfo(
        (
            Q.kCGWindowListOptionOnScreenOnly
            if on_screen_only
            else Q.kCGWindowListOptionAll
        ),
        Q.kCGNullWindowID,
    )
    frames = []
    for window in windows or []:
        if (
            window.get("kCGWindowOwnerPID") == pid
            and window.get("kCGWindowName") != "SGLive Agent Pointer"
        ):
            rect = window["kCGWindowBounds"]
            frames.append(
                (
                    rect["X"],
                    rect["Y"],
                    rect["X"] + rect["Width"],
                    rect["Y"] + rect["Height"],
                )
            )
    return frames


def windows_at(x: float, y: float) -> Iterator[dict]:
    """The windows that take a click at this point, from the top down; those that let clicks through do not count."""
    top = Q.CGDisplayBounds(Q.CGMainDisplayID()).size.height
    number = 0
    while number := AppKit.NSWindow.windowNumberAtPoint_belowWindowWithWindowNumber_(
        (x, top - y), number
    ):
        windows = Q.CGWindowListCopyWindowInfo(
            Q.kCGWindowListOptionIncludingWindow, number
        )
        if not windows:
            return
        else:
            yield windows[0]


def process_at(x: float, y: float) -> int | None:
    """The process whose window takes a click at this point."""
    window = next(windows_at(x, y), None)
    return window["kCGWindowOwnerPID"] if window else None


class OnInput(Protocol):
    def __call__(self, is_escape: bool, is_bar_input: bool = False, /) -> None:
        pass


def user_holds_button() -> bool:
    """Whether a mouse button is down on the device itself, as while the user drags."""
    return any(
        Q.CGEventSourceButtonState(Q.kCGEventSourceStateHIDSystemState, button)
        for button in (Q.kCGMouseButtonLeft, Q.kCGMouseButtonRight)
    )


class InputMonitor:
    """Listen on a dedicated run loop. Never suppress physical input."""

    # False while the user has another shortcut for stopping.
    # Voxt has a shortcut of its own for it.
    escape_stops = not settings.supervised
    # Note (Jiaxin Deng): set while the user works in another app, where their input changes nothing that the model saw.
    task_process_id: int | None = None

    def __init__(self, callback: OnInput) -> None:
        self.callback = callback
        self.generation = 0
        self.acted_at = self.pressed_at = 0.0
        self.ignored_process_id: int | None = None
        self.client_process_id: int | None = None
        # process_at returns nothing in a process that has not loaded AppKit.
        AppKit.NSApplicationLoad()
        self.composing = False
        error, current, _ = Q.CGGetEventTapList(256, None, None)
        if error:
            raise RuntimeError("Could not inspect event taps")
        existing = {tap.eventTapID for tap in current}
        self.tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap,
            # Voxt's tap swallows the shortcuts to Voxt, SGLive's own among them. At the tail they do not arrive here, so
            # they do not count as the user taking over. Voxt passes on an Esc that it swallows.
            (
                Q.kCGTailAppendEventTap
                if settings.supervised
                else Q.kCGHeadInsertEventTap
            ),
            Q.kCGEventTapOptionListenOnly,
            EVENT_MASK,
            self.receive,
            None,
        )
        if not self.tap:
            raise RuntimeError(
                "Allow Input Monitoring for the launching app and restart"
            )
        # macOS may silently remove keyboard events from a successfully created tap.
        error, installed, _ = Q.CGGetEventTapList(256, None, None)
        if error or not any(
            tap.eventTapID not in existing
            and tap.tappingProcess == os.getpid()
            and tap.tapPoint == Q.kCGSessionEventTap
            and tap.options == Q.kCGEventTapOptionListenOnly
            and tap.eventsOfInterest & EVENT_MASK == EVENT_MASK
            for tap in installed
        ):
            Q.CFMachPortInvalidate(self.tap)
            raise RuntimeError(
                "Missing keyboard or mouse events; check Input Monitoring"
            )
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        if not self.ready.wait(2):
            Q.CFMachPortInvalidate(self.tap)
            raise RuntimeError("Could not start the input monitor")

    def receive(self, proxy, kind: int, event: Q.CGEventRef, context) -> None:
        if kind == Q.kCGEventTapDisabledByTimeout:
            # Note (Zihao Wang): macOS disables a tap whose callback ran slowly and expects the callback to re-enable it.
            Q.CGEventTapEnable(self.tap, True)
            self.generation += 1
            # An Esc may have been missed.
            self.callback(self.escape_stops)
        elif kind == Q.kCGEventTapDisabledByUserInput:
            self.generation += 1
            self.callback(self.escape_stops)
        elif (
            mark := Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData)
        ) != MARKER:
            is_escape = (
                kind == Q.kCGEventKeyDown
                and Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode)
                == KEYS["escape"]
            )
            if is_escape and not self.escape_stops:
                if not Q.CGEventGetFlags(event) & MODIFIER_FLAGS:
                    # It may close something on the screen, but it is for the app in front.
                    self.generation += 1
                    return
                else:
                    is_escape = False
            else:
                pass
            is_bar_input = False
            if self.ignored_process_id is not None and not is_escape:
                target_pid = Q.CGEventGetIntegerValueField(
                    event, Q.kCGEventTargetUnixProcessID
                )
                is_bar_input = target_pid == self.ignored_process_id or (
                    not target_pid and kind == Q.kCGEventKeyDown and self.composing
                )
                if not is_bar_input and kind != Q.kCGEventKeyDown:
                    point = Q.CGEventGetLocation(event)
                    is_bar_input = any(
                        left <= point.x < right and top <= point.y < bottom
                        for left, top, right, bottom in window_frames(
                            self.ignored_process_id
                        )
                    )
            is_elsewhere = False
            if (
                (self.client_process_id, self.task_process_id) != (None, None)
                and not is_bar_input
                and not is_escape
            ):
                if kind == Q.kCGEventKeyDown:
                    process = Q.CGEventGetIntegerValueField(
                        event, Q.kCGEventTargetUnixProcessID
                    )
                else:
                    point = Q.CGEventGetLocation(event)
                    process = process_at(point.x, point.y)
                is_bar_input = process is not None and process == self.client_process_id
                is_elsewhere = bool(process) and self.task_process_id not in (
                    None,
                    process,
                )
            if not is_bar_input:
                if not is_elsewhere:
                    self.generation += 1
                else:
                    pass
                self.acted_at = monotonic()
                if kind == Q.kCGEventKeyDown:
                    key = Q.CGEventGetIntegerValueField(
                        event, Q.kCGKeyboardEventKeycode
                    )
                    is_press = key in PRESSING_KEY_CODES
                else:
                    is_press = kind != Q.kCGEventScrollWheel
                if is_press:
                    self.pressed_at = self.acted_at
                else:
                    pass
            # After a trackpad flick macOS scrolls on by itself. The page still moves, so a planned click must look again,
            # but no finger is on the trackpad, so the task goes on.
            if kind == Q.kCGEventScrollWheel and Q.CGEventGetIntegerValueField(
                event, Q.kCGScrollWheelEventMomentumPhase
            ):
                return
            # A key Voxt posts, such as the Command+V of a dictation, changes the screen, but the user did not take over.
            if (
                mark == VOXT_MARKER
                and kind == Q.kCGEventKeyDown
                and not is_escape
                and not is_bar_input
            ):
                return
            self.callback(is_escape, is_bar_input)

    def run(self) -> None:
        self.loop = Q.CFRunLoopGetCurrent()
        source = Q.CFMachPortCreateRunLoopSource(None, self.tap, 0)
        Q.CFRunLoopAddSource(self.loop, source, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(self.tap, True)
        self.ready.set()
        Q.CFRunLoopRun()

    def stop(self) -> None:
        Q.CFMachPortInvalidate(self.tap)
        Q.CFRunLoopStop(self.loop)
        self.thread.join(timeout=2)
