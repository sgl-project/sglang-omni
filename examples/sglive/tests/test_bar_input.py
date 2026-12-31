"""The field of the capsule grows with the text that the user types, and then scrolls."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace

import pytest
from gateway.bar.image import (
    BUTTON_LEFT,
    CLOSE_LEFT,
    STATUS_LEFT,
    BarFonts,
    Control,
    control_at,
    draw_base,
)
from gateway.bar.state import (
    BAR_HEIGHT,
    INPUT_LINES,
    INPUT_WIDTH,
    WIDTH,
    BarView,
    Phase,
)
from PIL import ImageFont
from test_windows_bar import FakeWindows

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import macos as bar_macos
    from gateway.bar.fonts import bar_points
    from gateway.bar.input import LINE_POINTS
    from test_native_confirmation_position import NativePanelSession, input_of
elif sys.platform == "win32":
    import tkinter

    from gateway.bar import windows as bar_windows
else:
    pass

ON_A_MAC = pytest.mark.skipif(sys.platform != "darwin", reason="Native AppKit layout")
ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Tk on Windows")
VIEW = BarView(
    voice="", status="", phase=Phase.IDLE, brief="Click to type", connected=True
)
SHORT = "打开日历"
WIDER = "打开日历，把周三下午的评审会改到周四上午十点，地点换成三楼"
CHINESE = "打开日历，把周三下午的评审会改到周四上午十点，然后给参加的人发一封邮件。"
ENGLISH = "Open the calendar, move the Wednesday review to Thursday and write a mail. "


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_the_buttons_of_a_larger_capsule_are_where_they_are_drawn(scale: float) -> None:
    fonts = BarFonts(
        label=ImageFont.load_default(11 * scale),
        body=ImageFont.load_default(14 * scale),
    )
    size = WIDTH + 190, BAR_HEIGHT + 120
    plain, controls = (
        draw_base(VIEW, scale, fonts, controls=has_controls, capsule_size=size)
        for has_controls in (False, True)
    )
    assert plain.size == controls.size and plain.width == round(size[0] * scale)
    height = plain.height / scale
    middle = height - BAR_HEIGHT / 2
    for left, control in ((BUTTON_LEFT, Control.BUTTON), (CLOSE_LEFT, Control.CLOSE)):
        x = left + 190 + 3
        pixel = round(x * scale), round(middle * scale)
        assert controls.getpixel(pixel) != plain.getpixel(pixel)
        for y, reached in ((middle, control), (height - size[1] + 5, Control.COMPOSE)):
            found = control_at(
                x, y, height, capsule_width=size[0], capsule_height=size[1]
            )
            assert found is reached


def test_the_capsule_on_windows_grows_around_the_field_and_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("tkinter")
    bar = FakeWindows(monkeypatch)
    least_width = BUTTON_LEFT - 8 - STATUS_LEFT

    def script() -> None:
        bar.show(VIEW)
        left, top = bar.places[-1]
        # A question over the capsule must not end up under the field.
        question = replace(VIEW, question_id=1, assistant_text="哪一天？")
        bar.show(question)
        question_top = bar.places[-1][1]
        bar.field.is_open = True
        bar.field.font.metrics.return_value = 20
        bar.field.fit.return_value = least_width + 100
        bar.field.size = least_width + 100, 60
        bar.field.changed()
        assert bar.field.fit.call_args.args == (least_width, INPUT_WIDTH, INPUT_LINES)
        assert bar.places[-1] == (left - 50, question_top - 40)
        field_left, field_top, *field_size = bar.field.place.call_args.args
        assert field_left == left - 50 + STATUS_LEFT
        assert field_size == [least_width + 100, BAR_HEIGHT + 40 - 10]
        # The lower end stays where it was.
        assert field_top + field_size[1] == 800 - bar.module.MARGIN - 5
        bar.field.is_open = False
        bar.field.changed()
        assert bar.places[-1] == (left, question_top)

    bar.run(script)


@pytest.fixture(scope="module")
def windows_root() -> Iterator[tkinter.Tk]:
    # The Windows bar has one Tk interpreter. Repeatedly loading Tcl and
    # its themes in the same process can fail before the field is built.
    root = tkinter.Tk()
    try:
        root.withdraw()
        yield root
    finally:
        root.destroy()


@pytest.fixture
def windows_field(windows_root: tkinter.Tk) -> Iterator[bar_windows.TextField]:
    field = bar_windows.TextField(windows_root, 1.0)
    try:
        yield field
    finally:
        field.window.destroy()
        windows_root.update_idletasks()


@ON_WINDOWS
def test_windows_fields_do_not_share_text_or_undo_history(
    windows_root: tkinter.Tk,
) -> None:
    for text in (SHORT, ENGLISH, CHINESE):
        field = bar_windows.TextField(windows_root, 1.0)
        try:
            assert not field.text()
            assert not field.entry.edit_modified()
            field.entry.insert("1.0", text)
            field.entry.edit_separator()
            assert field.text() == text
            field.entry.edit_undo()
            assert not field.text()
        finally:
            field.window.destroy()
        windows_root.update_idletasks()
        assert not windows_root.winfo_children()


def fitted(field: bar_windows.TextField, text: str) -> tuple[int, int]:
    field.entry.delete("1.0", "end")
    field.entry.insert("1.0", text)
    field.fit(349, INPUT_WIDTH, INPUT_LINES)
    line_height = field.font.metrics("linespace")
    assert field.size[1] % line_height == 0
    return field.size[0], field.size[1] // line_height


@ON_WINDOWS
def test_the_windows_field_gets_wider_then_higher_then_scrolls(
    windows_field: bar_windows.TextField,
) -> None:
    field = windows_field
    assert fitted(field, "") == fitted(field, SHORT) == (349, 1)
    width, lines = fitted(field, WIDER)
    assert 349 < width < INPUT_WIDTH and lines == 1
    for text in (CHINESE, ENGLISH):
        width, lines = fitted(field, text * 4)
        assert width == INPUT_WIDTH and 1 < lines < INPUT_LINES
        assert field.entry.yview() == (0, 1) and not field.scroller.winfo_manager()
        assert fitted(field, text * 40) == (INPUT_WIDTH, INPUT_LINES)
        assert field.scroller.winfo_manager()
        # The end of the text, where the cursor is, is in sight.
        first, last = field.entry.yview()
        assert 0 < first and last == 1
    assert fitted(field, "一\n二\n") == (349, 3)
    assert fitted(field, SHORT) == (349, 1)


@ON_WINDOWS
def test_an_update_leaves_a_scrolled_windows_field_where_it_is(
    windows_field: bar_windows.TextField,
) -> None:
    fitted(windows_field, CHINESE * 40)
    windows_field.entry.yview_moveto(0)
    windows_field.fit(349, INPUT_WIDTH, INPUT_LINES)
    assert windows_field.entry.yview()[0] == 0


@ON_WINDOWS
def test_the_windows_field_fits_again_after_each_paste_and_undo(
    windows_field: bar_windows.TextField,
) -> None:
    field = windows_field
    texts: list[str] = []
    field.changed = lambda: texts.append(field.text())
    field.is_open = True
    for text in (SHORT, CHINESE * 40):
        field.entry.insert("insert", text)
        field.entry.edit_separator()
        field.window.update()
    for event in ("<<Undo>>", "<<Undo>>", "<<Redo>>"):
        field.entry.event_generate(event)
        field.window.update()
    assert texts == [SHORT, SHORT + CHINESE * 40, SHORT, "", SHORT]


@ON_A_MAC
def test_the_mac_capsule_gets_wider_then_higher_then_scrolls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.controls.begin_editing()
        capsule = session.content.subviews()[1]
        field = input_of(capsule)
        scroll_view = field.enclosingScrollView()
        usual = session.frame
        close = session.content.subviews()[2]

        # The hint shows before the first letter, on the line of the text.
        placeholder = next(
            view
            for view in capsule.subviews()
            if isinstance(view, AppKit.NSTextField)
            and view.stringValue() == "输入指令…"
        )
        assert not placeholder.isHidden()
        assert placeholder.frame() == scroll_view.frame()
        assert placeholder.frame().origin.x == 16
        assert placeholder.frame().size.width > placeholder.fittingSize().width

        def size(text: str) -> tuple[float, float]:
            field.selectAll_(None)
            field.insertText_replacementRange_(text, field.selectedRange())
            session.tick()
            shown, whole = scroll_view.contentView().bounds(), field.frame()
            # The cursor is at the end of the text.
            assert shown.origin.y + shown.size.height == whole.size.height
            frame = scroll_view.frame()
            assert frame.origin.y == (bar_macos.BAR_HEIGHT - LINE_POINTS) / 2
            buttons = bar_macos.ACTION_SIZE + bar_macos.ACTION_RIGHT_INSET
            room = capsule.frame().size.width - buttons
            assert frame.origin.x + frame.size.width <= room
            top = capsule.frame().size.height
            assert top - frame.origin.y - frame.size.height == frame.origin.y
            assert close.frame().origin.y + close.frame().size.height == (
                top + bar_macos.CLOSE_OVERHANG
            )
            assert session.frame.size.height == top + bar_macos.CLOSE_OVERHANG
            assert session.frame.origin.y == usual.origin.y
            return session.frame.size.width, frame.size.height / LINE_POINTS

        width = usual.size.width
        widest = bar_points(INPUT_WIDTH) + (
            bar_macos.INPUT_INSET_POINTS + bar_macos.CLOSE_OVERHANG
        )
        assert size("") == size(SHORT) == (width, 1)
        wider, lines = size(WIDER)
        assert width < wider < widest and lines == 1
        for text in (CHINESE, ENGLISH):
            wider, lines = size(text * 4)
            assert wider == widest and 1 < lines < INPUT_LINES
            assert not scroll_view.hasVerticalScroller()
            assert size(text * 40) == (widest, INPUT_LINES)
            assert scroll_view.hasVerticalScroller()
        # A new state does not take the user back to the cursor.
        scroll_view.contentView().scrollToPoint_((0, 0))
        session.event({"type": "language", "language": "zh"})
        assert scroll_view.contentView().bounds().origin.y == 0
        assert size("一\n二\n") == (width, 3)
        field.insertText_replacementRange_(CHINESE * 40, field.selectedRange())
        # The text waits for the next time, and the capsule is small until then.
        session.controls.cancel_editing()
        assert session.frame.size == usual.size and session.frame.origin == usual.origin
        session.controls.begin_editing()
        assert scroll_view.frame().size.height == INPUT_LINES * LINE_POINTS
        session.controls.finish_editing()
        assert session.frame.size == usual.size and field.string() == ""

    session.run(scenario)


@ON_A_MAC
def test_the_mac_field_fits_what_an_input_method_composes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = NativePanelSession(monkeypatch, (0, 0, 1440, 900), 2)

    def scenario() -> None:
        session.event({"type": "session_state", "connected": True})
        session.controls.begin_editing()
        field = input_of(session.content.subviews()[1])
        width = session.frame.size.width
        field.setMarkedText_selectedRange_replacementRange_(
            WIDER, (len(WIDER), 0), (AppKit.NSNotFound, 0)
        )
        assert session.frame.size.width > width
        # The first send only ends the composing.
        session.controls.finish_editing()
        assert session.panel.editing and not field.hasMarkedText()
        assert field.string() == WIDER
        session.controls.finish_editing()
        bar_macos.send_message.assert_called_with({"type": "bar_text", "text": WIDER})

    session.run(scenario)


@ON_A_MAC
def test_the_mac_field_undoes_a_paste_and_grows_with_it() -> None:
    AppKit.NSApplication.sharedApplication().setActivationPolicy_(
        AppKit.NSApplicationActivationPolicyAccessory
    )
    panel = (
        bar_macos.FloatingPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((-3000, -3000), (606, 44)),
            AppKit.NSWindowStyleMaskBorderless
            | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered,
            False,
        )
    )
    heights: list[float] = []
    text_input = bar_macos.TextInput(
        AppKit.NSFont.systemFontOfSize_(14),
        AppKit.NSColor.blackColor(),
        None,
        lambda: heights.append(text_input.fit(INPUT_WIDTH, INPUT_LINES) / LINE_POINTS),
    )
    pasteboard = AppKit.NSPasteboard.pasteboardWithUniqueName()
    try:
        panel.contentView().addSubview_(text_input.scroll_view)
        panel.makeFirstResponder_(text_input.view)
        pasteboard.clearContents()
        pasteboard.setString_forType_(CHINESE * 40, AppKit.NSPasteboardTypeString)
        text_input.view.readSelectionFromPasteboard_type_(
            pasteboard, AppKit.NSPasteboardTypeString
        )
        assert text_input.text() == CHINESE * 40 and heights[-1] == INPUT_LINES
        manager = text_input.view.undoManager()
        manager.undo()
        assert text_input.text() == "" and heights[-1] == 1
        manager.redo()
        assert text_input.text() == CHINESE * 40 and heights[-1] == INPUT_LINES
        text_input.clear()
        assert text_input.text() == "" and not manager.canUndo()
    finally:
        panel.close()
        pasteboard.releaseGlobally()


@ON_A_MAC
def test_the_large_mac_bar_grows_the_same_way() -> None:
    # The size of the bar is chosen once, when its process starts.
    code = "import sys, pytest; sys.argv.append('--large-bar'); sys.exit(pytest.main(sys.argv[1:-1]))"
    names = "the_mac_capsule or the_mac_field"
    result = subprocess.run(
        [sys.executable, "-c", code, "-q", "-p", "no:cacheprovider", __file__]
        + ["-k", names],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout
    assert "3 passed" in result.stdout
