"""Which keys a shortcut with Command presses when the keyboard is not laid out like a U.S. one.

The events are intercepted before they are posted, and the layout data that macOS ships predicts what their keys give. No input source is switched, no other keyboard is attached, and neither the review of the gateway nor an app takes part.
"""

import asyncio
import collections
import ctypes
import functools
import itertools
import string
import sys
import threading
from collections.abc import Iterator
from unittest.mock import Mock

import pytest

if sys.platform != "darwin":
    pytest.skip("macOS keyboard layouts", allow_module_level=True)

import AppKit
import objc
import Quartz as Q
from gateway.desktop import macos_input
from gateway.desktop import macos_keyboard_layout as keyboard_layout
from playwright.async_api import Error as PlaywrightError

carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
carbon.TISCreateInputSourceList.restype = ctypes.c_void_p
carbon.TISCreateInputSourceList.argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
carbon.TISGetInputSourceProperty.restype = ctypes.c_void_p
carbon.TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
carbon.CFArrayGetCount.restype = ctypes.c_long
carbon.CFArrayGetCount.argtypes = [ctypes.c_void_p]
carbon.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
carbon.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
carbon.CFDataGetBytePtr.restype = ctypes.c_void_p
carbon.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
carbon.CFRetain.restype = ctypes.c_void_p
carbon.CFRetain.argtypes = [ctypes.c_void_p]
carbon.UCKeyTranslate.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint16,
    ctypes.c_uint16,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
INPUT_SOURCE_ID = ctypes.c_void_p.in_dll(carbon, "kTISPropertyInputSourceID")
LAYOUT_DATA = ctypes.c_void_p.in_dll(carbon, "kTISPropertyUnicodeKeyLayoutData")
LAYOUT_PREFIX = "com.apple.keylayout."
# Bytes that are no layout data.
DAMAGED_LAYOUT_DATA = (ctypes.c_ubyte * 4096)()
# Third-party keyboards with the U.S. and the Japanese form, from Gestalt.h.
ANSI_KEYBOARD, JIS_KEYBOARD = 40, 42
# Command alone, then with every set of Shift, Option and Control, as UCKeyTranslate takes them.
COMMAND = 1
COMMAND_STATES = [
    COMMAND | shift | option | control
    for shift in (0, 2)
    for option in (0, 8)
    for control in (0, 16)
]


def shipped_layouts() -> dict[str, int]:
    """Every keyboard layout that macOS ships, enabled or not, by the end of its identifier."""
    sources = carbon.TISCreateInputSourceList(None, True)
    layouts = {}
    for index in range(carbon.CFArrayGetCount(sources)):
        source = carbon.CFArrayGetValueAtIndex(sources, index)
        identifier = carbon.TISGetInputSourceProperty(source, INPUT_SOURCE_ID)
        name = str(objc.objc_object(c_void_p=identifier))
        if name.startswith(LAYOUT_PREFIX):
            layouts[name.removeprefix(LAYOUT_PREFIX)] = source
        else:
            pass
    return layouts


LAYOUTS = shipped_layouts()


@functools.cache
def character(layout: str, keyboard_type: int, key_code: int, state: int) -> str:
    """What a key gives, by the layout data and with no dead key before it."""
    dead_key, character_count = ctypes.c_uint32(0), ctypes.c_ulong(0)
    characters = (ctypes.c_uint16 * 8)()
    layout_data = carbon.TISGetInputSourceProperty(LAYOUTS[layout], LAYOUT_DATA)
    status = carbon.UCKeyTranslate(
        carbon.CFDataGetBytePtr(layout_data),
        key_code,
        0,
        state,
        keyboard_type,
        0,
        ctypes.byref(dead_key),
        len(characters),
        ctypes.byref(character_count),
        characters,
    )
    assert status == 0
    return "".join(map(chr, characters[: character_count.value])).lower()


class Keyboard:
    """The layout that the gateway reads as the one in use, and the events that it would have posted.

    Every new event takes the next keyboard type, which is only a number in the event; None leaves the type that this Mac gives.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.layout = "US"
        self.keyboard_types: Iterator[int | None] = itertools.repeat(ANSI_KEYBOARD)
        self.events: list[Q.CGEventRef] = []
        create_event = Q.CGEventCreateKeyboardEvent

        def create_typed_event(
            source: Q.CGEventSourceRef | None, key_code: int, is_down: bool
        ) -> Q.CGEventRef:
            event = create_event(source, key_code, is_down)
            keyboard_type = next(self.keyboard_types)
            if keyboard_type is not None:
                Q.CGEventSetIntegerValueField(
                    event, Q.kCGKeyboardEventKeyboardType, keyboard_type
                )
            else:
                pass
            return event

        monkeypatch.setattr(Q, "CGEventCreateKeyboardEvent", create_typed_event)
        monkeypatch.setattr(
            Q, "CGEventPost", lambda tap, event: self.events.append(event)
        )
        monkeypatch.setattr(
            keyboard_layout.carbon,
            "TISCopyCurrentKeyboardLayoutInputSource",
            lambda: carbon.CFRetain(LAYOUTS[self.layout]),
        )

    async def press(self, way: str, shortcut: str) -> list[tuple[str, int]]:
        """Press or hold a shortcut; the key-downs and key-ups that it posts, with their key codes."""
        self.events.clear()
        if way == "key":
            macos_input.keypress(shortcut)
        else:
            await macos_input.hold(shortcut, 0, lambda: None)
        return [
            (
                "down" if Q.CGEventGetType(event) == Q.kCGEventKeyDown else "up",
                Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode),
            )
            for event in self.events
        ]


@pytest.fixture
def keyboard(monkeypatch: pytest.MonkeyPatch) -> Keyboard:
    return Keyboard(monkeypatch)


@pytest.mark.parametrize(
    "layout,keyboard_type,shortcut,key_code",
    [
        ("French", ANSI_KEYBOARD, "Command+a", 12),
        ("French", ANSI_KEYBOARD, "Command+z", 13),
        # Other modifiers do not change the key.
        ("French", ANSI_KEYBOARD, "Command+Shift+z", 13),
        ("French", ANSI_KEYBOARD, "Command+Option+Control+z", 13),
        ("German", ANSI_KEYBOARD, "Command+z", 16),
        ("Dvorak", ANSI_KEYBOARD, "Command+v", 47),
        ("Dvorak", ANSI_KEYBOARD, "Command+,", 13),
        # These two are laid out like a U.S. keyboard only while Command is held.
        ("DVORAK-QWERTYCMD", ANSI_KEYBOARD, "Command+x", 7),
        ("Russian", ANSI_KEYBOARD, "Command+v", 9),
        # A Japanese keyboard has [ on another key, also with the U.S. layout.
        ("US", JIS_KEYBOARD, "Command+[", 30),
    ],
)
def test_a_shortcut_presses_the_key_that_gives_its_character(
    keyboard: Keyboard, layout: str, keyboard_type: int, shortcut: str, key_code: int
) -> None:
    """A key code is a place. The place that was pressed for Command+a gives q in the French layout data."""
    keyboard.layout = layout
    keyboard.keyboard_types = itertools.repeat(keyboard_type)
    posted = asyncio.run(keyboard.press("key", shortcut))
    assert posted == [("down", key_code), ("up", key_code)]
    assert character(layout, keyboard_type, key_code, COMMAND) == shortcut[-1]


@pytest.mark.parametrize(
    "way,layout,shortcut",
    [
        # Typed text is pasted with this shortcut, and no key of this layout gives v.
        ("key", "Turkmen", "Command+v"),
        # No key gives [ here, and its place gives q. { is the same key with Shift.
        ("key", "Turkish-Standard", "Command+["),
        ("key", "Turkish-Standard", "Command+{"),
        # hold keeps the place of a key, and these places give q or w.
        ("hold", "French", "Command+a"),
        ("hold", "French", "Command+Shift+Option+z"),
        ("hold", "Dvorak", "Command+,"),
        # s alone would pass, but it must not go down before a is refused.
        ("hold", "French", "Command+s+a"),
    ],
)
def test_a_key_that_gives_another_letter_is_not_pressed(
    keyboard: Keyboard, way: str, layout: str, shortcut: str
) -> None:
    keyboard.layout = layout
    with pytest.raises(PlaywrightError, match="keyboard layout"):
        asyncio.run(keyboard.press(way, shortcut))
    assert not keyboard.events


@pytest.mark.parametrize("letter", ["q", "w"])
@pytest.mark.parametrize(
    "way,shortcut",
    [
        ("key", "Command+Space"),
        ("key", "Command+Shift+Space"),
        ("hold", "Command+Space"),
        # Left alone would pass, but it must not go down before Space is refused.
        ("hold", "Command+Left+Space"),
    ],
)
def test_a_named_key_that_gives_q_or_w_is_not_pressed(
    keyboard: Keyboard,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
    shortcut: str,
    letter: str,
) -> None:
    """This simulates a custom layout. In the system layouts tested on one Mac (macOS 26.6.2), Space did not give q or w."""
    # A key can give several characters. The A key gives the name of Space here, and must not be pressed for it.
    custom_layout = {macos_input.KEYS["space"]: letter, macos_input.KEYS["a"]: "space"}
    monkeypatch.setattr(
        macos_input,
        "characters_with_command",
        lambda key_codes, keyboard_type: {
            key_code: custom_layout.get(key_code, "") for key_code in key_codes
        },
    )
    with pytest.raises(PlaywrightError, match="keyboard layout"):
        asyncio.run(keyboard.press(way, shortcut))
    assert not keyboard.events
    for other_shortcut, key_code in (("Command+Left", 123), ("Space", 49)):
        posted = asyncio.run(keyboard.press(way, other_shortcut))
        assert posted == [("down", key_code), ("up", key_code)]


@pytest.mark.parametrize("way", ["key", "hold"])
@pytest.mark.parametrize(
    "shortcut,key_code",
    [
        # No key of this layout gives 1 with Command held. The place of 1 gives &, which is no letter.
        ("Command+1", 18),
        ("Command+s", 1),
        ("Command+Left", 123),
        ("Command+Space", 49),
        ("Command+Enter", 36),
        ("Command+Backspace", 51),
        # Without Command every key keeps its place, as a game expects.
        ("w", 13),
        ("Shift+w", 13),
    ],
)
def test_other_keys_keep_their_place(
    keyboard: Keyboard, way: str, shortcut: str, key_code: int
) -> None:
    keyboard.layout = "French"
    posted = asyncio.run(keyboard.press(way, shortcut))
    assert posted == [("down", key_code), ("up", key_code)]


def test_layout_data_gives_q_or_w_only_when_asked_for(
    keyboard: Keyboard,
) -> None:
    """The keys of the intercepted events, looked up in every layout that macOS ships. Named keys such as Left are pressed in all of them."""
    requests = [
        *(("key", name) for name in (*macos_input.KEYS, *macos_input.SHIFTED_KEYS)),
        *(("hold", name) for name in macos_input.KEYS),
    ]
    wrong, pressed = [], collections.Counter()

    async def press_everything(layout: str) -> None:
        for way, name in requests:
            shortcut = f"Command+{name}"
            try:
                [(_, key_code), _] = await keyboard.press(way, shortcut)
            except PlaywrightError:
                assert len(name) == 1 and not keyboard.events
                continue
            given = [
                character(layout, ANSI_KEYBOARD, key_code, state)
                for state in COMMAND_STATES
            ]
            may_move = way == "key" and len(name) == 1
            is_moved = not may_move and key_code != macos_input.KEYS[name]
            is_other_letter = name in string.ascii_lowercase and given[0] != name
            is_close_or_quit = not {"q", "w"}.isdisjoint(given)
            if (
                is_moved
                or is_other_letter
                or (is_close_or_quit and name not in ("q", "w"))
            ):
                wrong.append((layout, way, shortcut, key_code, given))
            else:
                pressed[layout, way] += 1

    for layout in LAYOUTS:
        keyboard.layout = layout
        asyncio.run(press_everything(layout))
    assert not wrong
    # An empty list of layouts, or one where every key is refused, must not pass.
    assert "French" in LAYOUTS
    assert all(pressed[layout, way] for layout in LAYOUTS for way in ("key", "hold"))


@pytest.mark.parametrize(
    "way,shortcut", [("key", "Command+a"), ("hold", "Command+s+d")]
)
def test_a_key_down_has_the_keyboard_type_that_the_layout_was_read_for(
    keyboard: Keyboard, monkeypatch: pytest.MonkeyPatch, way: str, shortcut: str
) -> None:
    """Apple promises no common type for new events, so here it changes after each number of them. Once the keys are down, they come up whatever the type is."""
    read_layout = macos_input.characters_with_command
    types_read = []

    def record_type(key_codes: list[int], keyboard_type: int) -> dict[int, str]:
        types_read.append(keyboard_type)
        return read_layout(key_codes, keyboard_type)

    monkeypatch.setattr(macos_input, "characters_with_command", record_type)
    keyboard.layout = "French"
    refused_count = 0
    changes = [
        itertools.repeat(None),
        *(
            itertools.chain([ANSI_KEYBOARD] * count, itertools.repeat(JIS_KEYBOARD))
            for count in range(6)
        ),
    ]
    for keyboard_types in changes:
        keyboard.keyboard_types = keyboard_types
        types_read.clear()
        try:
            posted = asyncio.run(keyboard.press(way, shortcut))
        except PlaywrightError as error:
            assert "keyboard type" in str(error) and not keyboard.events
            refused_count += 1
        else:
            key_downs = keyboard.events[: len(posted) // 2]
            types_posted = [
                Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeyboardType)
                for event in key_downs
            ]
            assert set(types_posted) == set(types_read)
            pressed = [key_code for kind, key_code in posted if kind == "down"]
            released = [key_code for kind, key_code in posted if kind == "up"]
            assert pressed == released
    assert 0 < refused_count < len(changes)


def test_every_request_reads_the_layout_in_use(keyboard: Keyboard) -> None:
    key_codes = []
    for layout in ("US", "French", "US"):
        keyboard.layout = layout
        [(_, key_code), _] = asyncio.run(keyboard.press("key", "Command+a"))
        key_codes.append(key_code)
    assert key_codes == [0, 12, 0]


@pytest.mark.parametrize("read_count", [1, 2])
def test_the_keys_of_a_hold_are_judged_by_one_layout(
    keyboard: Keyboard, monkeypatch: pytest.MonkeyPatch, read_count: int
) -> None:
    """Dvorak passes a but not x, and French x but not a. A switch after any number of look-ups must not pass both."""
    layouts = itertools.chain(["Dvorak"] * read_count, itertools.repeat("French"))
    monkeypatch.setattr(
        keyboard_layout.carbon,
        "TISCopyCurrentKeyboardLayoutInputSource",
        lambda: carbon.CFRetain(LAYOUTS[next(layouts)]),
    )
    with pytest.raises(PlaywrightError, match="keyboard layout"):
        asyncio.run(keyboard.press("hold", "Command+a+x"))
    assert not keyboard.events


@pytest.mark.parametrize("way", ["key", "hold"])
@pytest.mark.parametrize(
    "function,answer,release_count,message",
    [
        ("TISCopyCurrentKeyboardLayoutInputSource", None, 0, "no keyboard layout"),
        ("TISGetInputSourceProperty", None, 1, "no key data"),
        # macOS is not known to do this. A null pointer must not reach UCKeyTranslate all the same.
        ("CFDataGetBytePtr", None, 1, "no key data"),
        # UCKeyTranslate answers with an error, and what it leaves in its buffer means nothing.
        (
            "CFDataGetBytePtr",
            ctypes.addressof(DAMAGED_LAYOUT_DATA),
            1,
            "cannot be read",
        ),
    ],
)
def test_an_unreadable_layout_presses_nothing_with_command(
    keyboard: Keyboard,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
    function: str,
    answer: int | None,
    release_count: int,
    message: str,
) -> None:
    system = keyboard_layout.carbon
    # Only the damaged data goes to the real function, which answers it with an error.
    translate = Mock(wraps=system.UCKeyTranslate) if answer else Mock(return_value=0)
    release = Mock(wraps=system.CFRelease)
    monkeypatch.setattr(system, "UCKeyTranslate", translate)
    monkeypatch.setattr(system, "CFRelease", release)
    monkeypatch.setattr(system, function, Mock(return_value=answer))
    for shortcut in ("Command+a", "Command+,", "Command+Shift+z", "Command+Left"):
        release.reset_mock()
        with pytest.raises(PlaywrightError, match=message):
            asyncio.run(keyboard.press(way, shortcut))
        assert not keyboard.events
        assert release.call_count == release_count
    assert translate.called == bool(answer)
    # Without Command no layout is needed.
    for shortcut, key_code in (("Left", 123), ("a", 0)):
        posted = asyncio.run(keyboard.press(way, shortcut))
        assert posted == [("down", key_code), ("up", key_code)]


def test_a_shortcut_from_another_thread_is_refused(keyboard: Keyboard) -> None:
    """TextInputSources.h: not thread safe, and a UI application must call it on the main thread."""
    errors = []

    def press() -> None:
        try:
            macos_input.keypress("Command+a")
        except PlaywrightError as error:
            errors.append(str(error))

    thread = threading.Thread(target=press, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(errors) == 1 and "main thread" in errors[0]
    assert not keyboard.events


def test_typing_refuses_a_newline_before_posting_any_key(keyboard: Keyboard) -> None:
    """A chat Return must not send half a dictated message during clipboard fallback."""
    with pytest.raises(PlaywrightError, match="clipboard.*newline"):
        asyncio.run(macos_input.type_characters("半句话\n不要发送"))
    assert not keyboard.events


def test_typing_for_the_iphone_presses_the_key_of_each_character(
    keyboard: Keyboard,
) -> None:
    """iPhone Mirroring sends the phone the key and not its text, so every Unicode key event was an A there."""
    asyncio.run(macos_input.type_keys("Le 7?", lambda: None))
    pressed = [
        (
            Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode),
            bool(Q.CGEventGetFlags(event) & Q.kCGEventFlagMaskShift),
        )
        for event in keyboard.events
    ]
    shift, letter_l, letter_e, space, seven, slash = 56, 37, 14, 49, 26, 44
    assert pressed == [
        *((shift, True), (letter_l, True), (letter_l, True), (shift, False)),
        *((letter_e, False), (letter_e, False)),
        *((space, False), (space, False)),
        *((seven, False), (seven, False)),
        *((shift, True), (slash, True), (slash, True), (shift, False)),
    ]
    # The Kelvin sign has a K as its small letter.
    assert not macos_input.has_keys("柠檬水") and not macos_input.has_keys("\u212a")


def test_typing_counts_surrogate_pairs_as_utf16(
    keyboard: Keyboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CGEventKeyboardSetUnicodeString takes UTF-16 units, not Python code points."""
    lengths = []
    set_unicode = Q.CGEventKeyboardSetUnicodeString

    def capture_length(event, length: int, text: str) -> None:
        lengths.append(length)
        set_unicode(event, length, text)

    monkeypatch.setattr(Q, "CGEventKeyboardSetUnicodeString", capture_length)
    asyncio.run(macos_input.type_characters("😀"))
    assert lengths == [2, 2]


def test_typing_checks_between_chunks(keyboard: Keyboard) -> None:
    """A stop or focus change is noticed after a small chunk, not after the whole text."""
    checks = []

    def check() -> None:
        checks.append(len(keyboard.events))
        if len(checks) == 2:
            raise PlaywrightError("stop")

    with pytest.raises(PlaywrightError, match="stop"):
        asyncio.run(macos_input.type_characters("a" * 33, check))
    assert checks == [0, 32]
    assert len(keyboard.events) == 32


def test_typing_yields_to_a_stop_queued_after_the_first_character(
    keyboard: Keyboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real key loop must let a queued Stop run instead of typing all 128 characters."""
    post = macos_input.post

    async def run() -> None:
        task = asyncio.current_task()
        assert task is not None

        def stop() -> None:
            task.cancel()

        def post_and_queue_stop(event) -> None:
            post(event)
            if len(keyboard.events) == 1:
                asyncio.get_running_loop().call_soon(stop)

        monkeypatch.setattr(macos_input, "post", post_and_queue_stop)
        with pytest.raises(asyncio.CancelledError):
            await macos_input.type_characters("a" * 128)
        assert 0 < len(keyboard.events) < 256

    asyncio.run(run())


def test_typing_waits_long_enough_for_a_delayed_stop(
    keyboard: Keyboard, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sleep(0) yields one turn; Stop arrives after the socket and a focus update instead."""
    post = macos_input.post

    async def run() -> None:
        task = asyncio.current_task()
        assert task is not None

        def post_and_queue_stop(event) -> None:
            post(event)
            if len(keyboard.events) == 1:
                asyncio.get_running_loop().call_later(0.005, task.cancel)

        monkeypatch.setattr(macos_input, "post", post_and_queue_stop)
        with pytest.raises(asyncio.CancelledError):
            await macos_input.type_characters("a" * 128)
        assert 0 < len(keyboard.events) < 256

    asyncio.run(run())


def test_the_layout_in_use_has_the_letters_that_appkit_reads() -> None:
    """The one test that reads the input source of this Mac. UnicodeUtilities.h recommends this AppKit method to applications."""
    key_codes = macos_input.PRINTING_KEY_CODES
    events = [
        AppKit.NSEvent.eventWithCGEvent_(
            Q.CGEventCreateKeyboardEvent(None, key_code, True)
        )
        for key_code in key_codes
    ]
    keyboard_type = Q.CGEventGetIntegerValueField(
        events[0].CGEvent(), Q.kCGKeyboardEventKeyboardType
    )
    read_by_appkit = {
        key_code: event.charactersByApplyingModifiers_(
            AppKit.NSEventModifierFlagCommand
        )
        for key_code, event in zip(key_codes, events)
    }
    read_by_gateway = keyboard_layout.characters_with_command(key_codes, keyboard_type)
    letters = set(string.ascii_lowercase)
    assert letters & set(read_by_gateway.values())
    for key_code in key_codes:
        given = {read_by_gateway[key_code], read_by_appkit[key_code]}
        assert len(given) == 1 or not given & letters
